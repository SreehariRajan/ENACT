#!/usr/bin/env python3
"""
dposer_x.py
===========
Single entry point for all DPoser-X functionality used in ENACT.

    from dposer_x import DPoserX

    dposer = DPoserX(root="src/DPoser-X", device="cuda")

    # ── During contact optimisation ─────────────────────────────────────
    loss = dposer.prior_loss(body_pose_aa, betas, t=0.10)

    # ── Pose initialisation from image + keypoints ──────────────────────
    body_pose = dposer.fit(
        image_path  = "generated.jpg",
        kpt_json    = "vitpose_keypoints.json",
        output_dir  = "outputs/action_01/dposerx_fit",
    )   # → torch.Tensor [1, 63], CPU, detached

DPoser-X does two distinct jobs here:
  1. Prior  — DPoserPrior wraps the diffusion score network.  Called every
              optimisation step to keep body_pose in a plausible distribution.
  2. Fit    — calls  run.tester.wholebody.demo_fit  (as subprocess) to
              fit SMPL-X to 2D keypoints from a generated image.
              Returns body_pose [1, 63] axis-angle as the initialisation
              point for the contact optimisation.

Using a subprocess for `fit` isolates DPoser-X's PyTorch-Lightning 2.1
environment from the pipeline's own imports and avoids version conflicts.

Setup
-----
    git clone https://github.com/moonbow721/DPoser-X.git  src/DPoser-X
    cd src/DPoser-X
    python download_models.py body wholebody
    pip install ml-collections
    conda install pytorch-lightning=2.1.0 -c conda-forge
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# DPoserPrior  (diffusion regularisation loss)
# ──────────────────────────────────────────────────────────────────────────────

class DPoserPrior(nn.Module):
    """
    Wraps the DPoser-X diffusion score network as a pose regularisation loss.

    forward(body_pose_aa, betas, t) → scalar loss tensor

    Args:
        root:        Path to DPoser-X repo root.
        device:      Torch device string.
        batch_size:  Optimisation batch size (almost always 1).
        config_path: Python import path for the diffusion config.
        ckpt_path:   Override checkpoint path  (default: <root>/pretrained_models/body/BaseMLP/last.ckpt).
        data_path:   Override normaliser data  (default: <root>/data/body_data).
    """

    def __init__(
        self,
        root: str,
        device: str = "cuda",
        batch_size: int = 1,
        config_path: str = "configs.body.subvp.timefc.get_config",
        ckpt_path: Optional[str] = None,
        data_path: Optional[str] = None,
    ):
        super().__init__()
        self.device     = device
        self.batch_size = batch_size
        root_path       = Path(root)

        if ckpt_path is None:
            ckpt_path = str(root_path / "pretrained_models" / "body" / "BaseMLP" / "last.ckpt")
        if data_path is None:
            data_path = str(root_path / "data" / "body_data")

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"DPoser-X checkpoint not found: {ckpt_path}\n"
                f"Run:  cd {root_path}  &&  python download_models.py body"
            )

        # DPoser-X internal imports
        from lib.algorithms.advanced import sde_lib
        from lib.algorithms.advanced import utils as mutils
        from lib.algorithms.advanced.model import create_model
        from lib.dataset.body import N_POSES
        from lib.dataset.utils import Posenormalizer
        from lib.utils.generic import import_configs, load_model

        config = import_configs(config_path)

        self.Normalizer = Posenormalizer(
            data_path=os.path.join(data_path, "body_normalizer"),
            min_max=config.data.min_max,
            rot_rep=config.data.rot_rep,
            device=device,
        )

        POSE_DIM        = 3 if config.data.rot_rep == "axis" else 6
        diffusion_model = create_model(config.model, N_POSES, POSE_DIM)
        diffusion_model.to(device)
        diffusion_model.eval()
        load_model(diffusion_model, config.model, ckpt_path, device, is_ema=True)

        kw = dict(
            beta_min=config.model.beta_min,
            beta_max=config.model.beta_max,
            N=config.model.num_scales,
        )
        sde_type = config.training.sde.lower()
        if sde_type == "subvpsde":
            sde = sde_lib.subVPSDE(**kw)
        elif sde_type == "vpsde":
            sde = sde_lib.VPSDE(**kw)
        else:
            raise NotImplementedError(f"Unsupported SDE: {config.training.sde}")

        self.sde      = sde
        self.score_fn = mutils.get_score_fn(
            sde, diffusion_model, train=False, continuous=config.training.continuous
        )
        self.rsde    = sde.reverse(self.score_fn, False)
        self.loss_fn = nn.MSELoss(reduction="none")
        self.N_POSES = N_POSES   # 21 body joints

        print(f"[DPoserPrior] Loaded  ckpt: {ckpt_path}")

    # ── Diffusion loss ────────────────────────────────────────────────────────

    def _one_step_denoise(self, x_t: torch.Tensor, t: torch.Tensor):
        _, _, alpha, sigma_2, score = self.rsde.sde(x_t, t, guide=True)
        x_0_hat = (x_t + sigma_2[:, None] * score) / alpha
        SNR     = alpha / torch.sqrt(sigma_2)[:, None]
        return x_0_hat.detach(), SNR

    def _dposer_loss(self, x_0: torch.Tensor, vec_t: torch.Tensor) -> torch.Tensor:
        z             = torch.randn_like(x_0)
        mean, std     = self.sde.marginal_prob(x_0, vec_t)
        perturbed     = mean + std[:, None] * z
        denoised, SNR = self._one_step_denoise(perturbed, vec_t)
        weight        = 0.5 * torch.sqrt(1 + SNR ** 2)
        return torch.sum(weight * self.loss_fn(x_0, denoised)) / self.batch_size

    def forward(
        self,
        body_pose_aa: torch.Tensor,   # [1, 63]  axis-angle
        betas: torch.Tensor,          # [1, 10]  (unused, kept for API compat)
        t: float,                     # diffusion timestep (recommended 0.08–0.12)
    ) -> torch.Tensor:
        poses_norm = self.Normalizer.offline_normalize(
            body_pose_aa[:, : self.N_POSES * 3], from_axis=True
        )
        vec_t = torch.ones(self.batch_size, device=self.device) * t
        return self._dposer_loss(poses_norm, vec_t)


# ──────────────────────────────────────────────────────────────────────────────
# DPoserFit  (pose estimation via demo_fit subprocess)
# ──────────────────────────────────────────────────────────────────────────────

class DPoserFit:
    """
    Runs DPoser-X  run.tester.wholebody.demo_fit  as a subprocess and
    returns body_pose [1, 63] axis-angle extracted from the output npz.

    Why subprocess?
    ---------------
    DPoser-X depends on PyTorch-Lightning 2.1.  Running it in-process
    can conflict with the pipeline's own PL version.  Subprocess keeps
    both environments completely isolated.

    DPoser-X demo_fit call (from README):
        python -m run.tester.wholebody.demo_fit
            --img            <image.jpg>
            --kpt_path       <vitpose_keypoints.json>
            --bodymodel-path <smplx_model_folder>
            --outdir         <output_dir>
            --device         cuda
    """

    def __init__(self, root: str, smplx_model_path: str, device: str = "cuda"):
        self.root             = Path(root)
        self.smplx_model_path = smplx_model_path
        self.device           = device
        self.smplx_model_path = os.path.join(self.smplx_model_path,"smplx")
        if not self.root.exists():
            raise FileNotFoundError(
                f"DPoser-X root not found: {root}\n"
                f"Clone:  git clone https://github.com/moonbow721/DPoser-X.git  {root}"
            )
        print(f"[DPoserFit] Root: {self.root}")

    def fit(
        self,
        image_path: str,
        kpt_json: str,
        output_dir: str,
    ) -> torch.Tensor:
        """
        Fit SMPL-X to a single image + ViTPose keypoints JSON.

        Args:
            image_path : path to the input image  (generated by Flux or raw crop)
            kpt_json   : path to ViTPose whole-body JSON
                         schema: {"keypoints": [[x,y,score],...], "bbox": [...]}
            output_dir : directory where DPoser-X writes the result npz

        Returns:
            body_pose : torch.Tensor [1, 63]  axis-angle, CPU, detached.
                        Returns zeros (A-pose) on any failure.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "run.tester.wholebody.demo_fit",
            "--img",            str(image_path),
            "--kpt_path",       str(kpt_json),
            "--bodymodel-path", str(self.smplx_model_path),
            "--outdir",         str(out),
            "--device",         self.device,
        ]
        print(f"[DPoserFit] Running demo_fit ...")
        print(f"  cwd: {self.root}")
        print(f"  cmd: {' '.join(cmd)}")

        result = subprocess.run(cmd, cwd=str(self.root))

        if result.returncode != 0:
            print("[DPoserFit] demo_fit failed – returning A-pose.")
            return torch.zeros(1, 63)

        return self._read_body_pose(out, Path(image_path).stem)

    def _read_body_pose(self, output_dir: Path, image_stem: str) -> torch.Tensor:
        """Find the output npz and extract body_pose [1, 63]."""
        candidates = (
            list(output_dir.glob(f"*{image_stem}*.npz")) +
            list(output_dir.glob("*.npz"))
        )
        if not candidates:
            print(f"[DPoserFit] No .npz found in {output_dir} – A-pose.")
            return torch.zeros(1, 63)

        npz_path = candidates[0]
        print(f"[DPoserFit] Reading: {npz_path}")
        data = np.load(str(npz_path), allow_pickle=True)

        # ── Try direct body_pose key ──────────────────────────────────────
        for key in ("body_pose", "smplx_body_pose","wholebody_params"):
            if key in data:
                p = np.asarray(data[key]).reshape(1, -1)[:, :63]
                print(f"[DPoserFit] Loaded from key '{key}'  shape={p.shape}")
                return torch.tensor(p, dtype=torch.float32)

        # ── Try flat poses key [165] (SMPL-X layout) ─────────────────────
        # Layout: global_orient[0:3] | body_pose[3:66] | hands/jaw/face...
        if "poses" in data:
            p = np.asarray(data["poses"]).reshape(1, -1)[:, 3:66]
            print(f"[DPoserFit] Loaded from 'poses' key  shape={p.shape}")
            return torch.tensor(p, dtype=torch.float32)

        print(f"[DPoserFit] Unknown npz keys: {list(data.keys())} – A-pose.")
        return torch.zeros(1, 63)


# ──────────────────────────────────────────────────────────────────────────────
# DPoserX  — unified access point
# ──────────────────────────────────────────────────────────────────────────────

class DPoserX:
    """
    Single class for all DPoser-X functionality in ENACT.

        dposer = DPoserX(
            root             = "src/DPoser-X",
            smplx_model_path = "./deps/body_models",
            device           = "cuda",
        )

    Prior (regularisation during optimisation)
    ------------------------------------------
        loss = dposer.prior_loss(body_pose_aa, betas, t=0.10)
        # body_pose_aa : [1, 63]  axis-angle
        # t            : float diffusion timestep (schedule: 0.08 → 0.12)

    Fit (pose estimation from image)
    ---------------------------------
        body_pose = dposer.fit(
            image_path = "generated.jpg",
            kpt_json   = "vitpose_keypoints.json",
            output_dir = "outputs/action_01/dposerx_fit",
        )
        # body_pose : [1, 63] CPU tensor, detached
        # → caller:  body_pose.clone().to(device).requires_grad_(True)

    Timestep schedule
    -----------------
        t = dposer.sample_t(iteration, total_iters)
        # Linear annealing 0.12 → 0.08 (DPoser-X paper, strategy 3)
    """

    def __init__(
        self,
        root: str,
        smplx_model_path: str = "./deps/body_models",
        device: str = "cuda",
        # Prior config overrides
        prior_config_path: str = "configs.body.subvp.timefc.get_config",
        prior_ckpt_path: Optional[str] = None,
        prior_data_path: Optional[str] = None,
        prior_batch_size: int = 1,
        # Whether to load the prior at all (set False to save VRAM during init)
        load_prior: bool = True,
    ):
        self.root   = Path(root)
        self.device = device

        # Make DPoser-X importable for the prior
        sys.path.insert(0, str(self.root))

        # ── Prior (lazy — loaded on first call to prior_loss) ─────────────
        # Deliberately NOT loaded here so Flux can run first on the same GPU.
        # Call load_prior_now() explicitly once Flux has finished and released
        # its VRAM, or just call prior_loss() which triggers it automatically.
        self._prior             = None
        self._should_load_prior = load_prior
        self._prior_batch_size  = prior_batch_size
        self._prior_config_path = prior_config_path
        self._prior_ckpt_path   = prior_ckpt_path
        self._prior_data_path   = prior_data_path

        if not load_prior:
            print("[DPoserX] Prior disabled (load_prior=False).")

        # ── Fit ───────────────────────────────────────────────────────────
        self._fit = DPoserFit(
            root=str(self.root),
            smplx_model_path=smplx_model_path,
            device=device,
        )

    # ── Prior API ─────────────────────────────────────────────────────────────

    def load_prior_now(self):
        """
        Explicitly load the DPoser prior into GPU memory.

        Call this AFTER Flux has finished and released its VRAM so both
        models never compete for the same memory budget.  If you never call
        this, prior_loss() will trigger it automatically on first use.
        """
        if self._prior is not None:
            return   # already loaded
        if not self._should_load_prior:
            print("[DPoserX] load_prior=False — prior will not be loaded.")
            return

        print("[DPoserX] Loading DPoser prior into GPU memory ...")
        self._prior = DPoserPrior(
            root=str(self.root),
            device=self.device,
            batch_size=self._prior_batch_size,
            config_path=self._prior_config_path,
            ckpt_path=self._prior_ckpt_path,
            data_path=self._prior_data_path,
        )
        print("[DPoserX] Prior ready.")

    def prior_loss(
        self,
        body_pose_aa: torch.Tensor,   # [1, 63]
        betas: torch.Tensor,          # [1, 10]
        t: float,
    ) -> torch.Tensor:
        """
        Compute the DPoser regularisation loss for the current body_pose.

        Triggers lazy loading of the prior on the very first call, which
        happens at the start of the optimisation loop — after Flux has
        already run and released its VRAM.
        """
        if self._prior is None:
            self.load_prior_now()
        if self._prior is None:
            raise RuntimeError(
                "DPoser prior is disabled (load_prior=False). "
                "Set load_prior=True in DPoserX constructor."
            )
        return self._prior(body_pose_aa, betas, t)

    def sample_t(self, iteration: int, total_iters: int) -> float:
        """
        Linearly anneal the diffusion timestep from t_max to t_min.
        Strategy 3 from the DPoser-X paper (recommended).
        """
        t_max, t_min = 0.12, 0.08
        return t_min + (total_iters - iteration - 1) / total_iters * (t_max - t_min)

    # ── Fit API ───────────────────────────────────────────────────────────────

    def fit(
        self,
        image_path: str,
        kpt_json: str,
        output_dir: str,
    ) -> torch.Tensor:
        """
        Fit SMPL-X to the person visible in image_path using DPoser-regularised
        SMPLify (wholebody demo_fit).

        Args:
            image_path : path to the image to fit (Flux-generated or raw crop)
            kpt_json   : ViTPose whole-body keypoints JSON
                         {"keypoints": [[x,y,score],...], "bbox": [x1,y1,x2,y2,score]}
            output_dir : directory for DPoser-X output npz

        Returns:
            body_pose  : torch.Tensor [1, 63] axis-angle, CPU, detached.
                         Returns zeros on failure.
        """
        return self._fit.fit(image_path, kpt_json, output_dir)

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def prior(self) -> DPoserPrior:
        """Direct access to the DPoserPrior nn.Module (triggers lazy load)."""
        if self._prior is None:
            self.load_prior_now()
        if self._prior is None:
            raise RuntimeError("Prior disabled (load_prior=False).")
        return self._prior