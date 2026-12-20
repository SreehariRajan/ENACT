<div align="center">

# ENACT: Single-Image Human-Scene Interaction Motion from Language via Foundation-Model Orchestration

**Sreehari Rajan**<sup>1</sup> &nbsp; **Kunal Bhosikar**<sup>1</sup> &nbsp; **Charu Sharma**<sup>1</sup> &nbsp; **Nikos Athanasiou**<sup>2</sup>

<sup>1</sup>Machine Learning Lab, IIIT Hyderabad &nbsp;&nbsp; <sup>2</sup>Max Planck Institute for Intelligent Systems, Germany

### NeurIPS 2026

[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb)](https://sreeharirajan.github.io/projects/ENACT/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.02234-b31b1b)](https://arxiv.org/abs/2612.02234)

</div>

Generate 3D human–scene interaction from a **single image + text prompt**. One prompt can chain
several interactions; the output is one continuous SMPL-X motion sequence grounded in the scene.

Pipeline: VLM action parsing → Grounded-SAM + MoGe 3D scene lift → SAM3D object mesh →
FLUX pose init + GVHMR → InteractVLM contacts → contact fitting (DPoser-X prior) →
trajectory planning → motion infill (Kimodo) → render.

---

## 1. Install

All commands are run from the repository root.

```bash
git clone https://github.com/SreehariRajan/ENACT.git && cd ENACT

# fetch the third-party repos into src/ at their pinned commits
bash setup/fetch_thirdparty.sh

# conda env + all python deps
bash setup/setup_environment.sh

# InteractVLM and SAM3D each build their own conda env
bash src/InteractVLM/setup.sh
bash src/sam-3d-objects/setup.sh
```

ENACT does not redistribute third-party code. `setup/fetch_thirdparty.sh` clones each
dependency from upstream at the exact commit pinned in
[`setup/thirdparty/manifest.tsv`](setup/thirdparty/manifest.tsv) and applies ENACT's local
changes from `setup/thirdparty/patches/`. Each repository stays under its own licence —
see [`src/README.md`](src/README.md).

## 2. Weights

```bash
# SAM
wget -O deps/sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# Grounding DINO + its BERT text encoder
python setup/download_groundingdino.py
python setup/download_vlm.py --model bert-base-uncased -o deps

# VLM for action parsing
python setup/download_vlm.py --model Qwen/Qwen3-VL-8B-Instruct -o deps

# detector + wholebody 2D pose
mim download mmdet  --config rtmdet_m_8xb32-300e_coco                    --dest ./deps
mim download mmpose --config rtmpose-l_8xb64-270e_coco-wholebody-256x192 --dest ./deps

# gated models (FLUX.1-Kontext, Kimodo)
huggingface-cli login
```

Manual downloads:

| What | Where it goes | Source |
|------|---------------|--------|
| SMPL-X + SMPL body models | `deps/body_models/{smplx,smpl}/` | smpl-x.is.tue.mpg.de (register) |
| InteractVLM checkpoints | `src/InteractVLM/trained_models/interactvlm-3d-hcontact-damon/`, `.../interactvlm-3d-oafford-lemon-piad/` | `bash src/InteractVLM/fetch_data.sh` |
| SAM3D checkpoints | `src/sam-3d-objects/checkpoints/` | `bash src/sam-3d-objects/setup.sh` |
| DPoser-X priors | `src/DPoser-X/pretrained_models/` | `python src/DPoser-X/download_models.py body wholebody` |
| GVHMR checkpoints | `src/GVHMR/inputs/checkpoints/` | `python src/GVHMR/downlaod_models.py` |

Use an API VLM instead of a local one:

```bash
export ANTHROPIC_API_KEY=...   # --vlm-provider anthropic
export OPENAI_API_KEY=...      # --vlm-provider openai
```

## 3. Run

### Prompt structure

The prompt is parsed on two levels. It is first split into **sentences** on `.`, `!` and `?` —
one sentence per keyframe, in the order written. Each sentence is then split on **` and `**, and
those chunks become the phase prompts for that keyframe.

Every keyframe runs as up to three phases: a **transition** out of the previous pose, a **walk**
to the next target, and the **interaction** itself. The first keyframe has nothing to transition
from, so it takes two parts; every later keyframe takes three.

```
First sentence   (KF1)      <walk> and <interaction>
Later sentences  (KF2..N)   <transition> and <walk> and <interaction>
```

```text
"A person walks forward and grabs the bag.
 Turns around and walks forward and grabs the fridge handle."

 KF1   walk        = "A person walks forward"
       interaction = "A person grabs the bag"

 KF2   transition  = "A person turns around"
       walk        = "A person walks forward"
       interaction = "A person grabs the fridge handle"
```

Each chunk is normalised to begin with `A person …`, so write the clauses plainly — `turns
around`, `Person turns around` and `A person turns around` all end up identical.

Name the target object the way it appears in the image: the interaction clause is what the VLM
grounds against the scene and what Grounded-SAM then segments, so `grabs the yellow cup` resolves
where `grabs it` does not.

**If a sentence has the wrong number of parts** the missing phases are filled in rather than
erroring, which is usually not what you want:

| Sentence | ` and ` parts | What you get |
|---|---|---|
| first | 2 | `[walk, interaction]` — correct |
| first | 1 | interaction repeats the walk clause |
| later | 3 | `[transition, walk, interaction]` — correct |
| later | 2 | ambiguous: the first chunk is used as **both** transition and walk |
| later | 1 | transition and walk fall back to `stands up` / `walks forward` |

Two things to watch. The split is on the literal string ` and `, so a target containing "and"
(`picks up the cup and saucer`) splits into the wrong phases — rephrase it. And keep to **five
interactions or fewer**: the VLM call is budgeted near 800 tokens per keyframe against a 4096
cap, and over-long prompts report `expected N keyframes, got M`.

You do not write the FLUX or Kimodo prompts. The VLM emits `flux_prompt` per keyframe, and the
phase prompts above are derived from your sentence; the parsed plan lands in
`outputs/<run>/<image_name>/vlm_parser/`, and each run prints the resolved transition, walk and
interaction prompts — worth checking before a long run.

Single interaction:

```bash
python enact/scripts/run_end_to_end.py \
    -i sample-data/courtyard_1/courtyard_1.jpg \
    -t "A person walks forward and bends down to pick the pillow." \
    -o outputs/demo \
    --device cuda \
    --vlm-provider local \
    --vlm-model Qwen/Qwen3-VL-8B-Instruct \
    --no-snap-start \
    --use-static-human-contacts
```

Multiple sequential interactions — one sentence per keyframe:

```bash
python enact/scripts/run_end_to_end.py \
    -i sample-data/courtyard_1/courtyard_1.jpg \
    -t "A person walks forward and bends down to pick the pillow. Straightens up, turns around and walks forward and grabs the handle of the door." \
    -o outputs/courtyard \
    --device cuda \
    --vlm-provider local \
    --vlm-model Qwen/Qwen3-VL-8B-Instruct \
    --no-snap-start \
    --use-static-human-contacts
```

Useful flags:

```bash
--no-flux                       # A-pose init instead of FLUX -> pose extraction
--no-dposer                     # contact fitting without the DPoser-X prior
--use-sam3d-object              # use the SAM3D mesh instead of MoGe points
--use-static-human-contacts     # fixed contact vertices instead of InteractVLM
--tail-frames 45                # longer interaction transition
--interaction-frames 60         # frames per interaction phase
--walkable-clearance 0.60       # A* clearance from obstacles (m)
--fps 30 --seed 42 --gpu 0
```

Resume a run (reuses everything already on disk):

```bash
--skip-vlm --skip-3d --skip-sam3d          # rerun from pose fitting
... --skip-flux --skip-interactvlm --skip-gvhmr --skip-contact   # rerun motion + viz
... --skip-trajectory --skip-motion        # rerun viz only
```

Other skip flags: `--skip-get-scene-scale`, `--skip-floor`, `--skip-align-world`,
`--skip-trajectory`, `--skip-motion`, `--skip-viz`.

## 4. Individual stages

```bash
# VLM action parsing
python enact/scripts/run_vlm_parse.py -i scene.jpg -t "walk to chair and sit down" \
    -o outputs/demo --vlm-provider local --vlm-model Qwen/Qwen3-VL-8B-Instruct

# Grounded-SAM
python enact/scripts/run_grounded_sam.py -i scene.jpg -t "chair seat" -o outputs/gsam \
    --sam-checkpoint deps/sam_vit_h_4b8939.pth --device cuda

# MoGe depth / point map
python enact/scripts/run_moge.py -i scene.jpg -o outputs/moge --device cuda

# lift mask to 3D
python enact/scripts/run_lift_mask.py -m outputs/moge/scene \
    -g outputs/gsam/scene/target_object_mask.png -o outputs/lifted_3d/scene

# SAM3D object mesh
python enact/scripts/run_sam3d_align.py --output-root outputs/demo --image-name courtyard_1 \
    --object-key "pillow" --sam3d-root src/sam-3d-objects --seed 42

# InteractVLM contacts
python enact/scripts/run_interactvlm.py --output-root outputs/demo --image-name courtyard_1 \
    --object-key "pillow" --keyframe-idx 1 --verb pick \
    --interactvlm-root src/InteractVLM

# trajectory
python enact/scripts/run_trajectory_gen.py --output-root outputs/demo --image-name courtyard_1 \
    --tail-frames 30 --walkable-clearance 0.60 --save-ply

# motion infill
python enact/scripts/run_constraints_to_motion.py --output-root outputs/demo \
    --image-name courtyard_1 --prompt "A person walks forward and bends down to pick the pillow." \
    --smpl-model deps/body_models --fps 30 --gpu 0

# render
python enact/scripts/run_visualize_motion.py --output-root outputs/demo \
    --image-name courtyard_1 --smpl-model deps/body_models --with-scene
```

## 5. Interactive viewer

```bash
python enact/scripts/run_visualize_interactive.py \
    --output-root outputs/demo --image-name courtyard_1 --smpl-model deps/body_models

# options: --no-scene  --phase walk|interaction|transition|all  --keyframe 2
#          --use-sam3d-object  --port 8081
```

Opens at `http://localhost:8080`.

## Layout

```
enact/          pipeline — scripts/ (stages), modules/ (core), utils/, data/
src/            third-party repos (vendored) + standalone helpers
setup/          environment setup + weight downloads
deps/           model weights (gitignored)
sample-data/    demo input
outputs/        pipeline outputs (gitignored)
tools/          debug helpers
```

Results land in `outputs/<run>/<image_name>/`: `motion/world_space/output.npz` (final motion),
`render.mp4` / `render_scene.mp4`, plus per-stage folders
(`vlm_parser/`, `scene/`, `objects/`, `human_fitting/`, `trajectory/`).

## Licences

**ENACT is for noncommercial use only.** ENACT's own code is released under the
[PolyForm Noncommercial License 1.0.0](LICENSE): any noncommercial purpose is permitted,
including academic research, teaching, and use by educational institutions, public research
organisations and government institutions, regardless of funding source. Commercial use is not
permitted — a patent application covering this pipeline has been filed, and the licence grants
no patent rights for commercial use. For commercial licensing, contact the authors.

Third-party code is **not redistributed**; `setup/fetch_thirdparty.sh` fetches it from upstream
and each repository stays under its own licence — see [`src/README.md`](src/README.md). Several
are themselves noncommercial, so the pipeline as a whole cannot be used commercially even with a
separate ENACT licence:

| Component | Restriction |
|-----------|-------------|
| GVHMR | research / education / non-profit only; derivatives must be open-source |
| InteractVLM | MPI noncommercial; no redistribution |
| sam-3d-objects | [Meta SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE) — acceptable-use and trade-control terms |
| FLUX.1-Kontext-dev | [noncommercial](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) |
| `Kimodo-SMPLX-RP-v1` | [NVIDIA Internal Scientific R&D Model License](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1) — internal, non-production R&D only |
| SMPL-X / SMPL body models | separate [registration](https://smpl-x.is.tue.mpg.de/modellicense.html); research use only |

If you publish results produced with SAM 3D Objects, acknowledge the SAM Materials as its licence
requires.

## Acknowledgements

ENACT orchestrates existing foundation models and research code; it would not exist without them.
We thank the authors of the following, and refer users to each project's own citation:

**Scene understanding**
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and
  [Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything) — IDEA-Research — open-vocabulary detection and grounded segmentation
- [Segment Anything](https://github.com/facebookresearch/segment-anything) — Meta AI — promptable segmentation
- [MoGe](https://github.com/microsoft/MoGe) — Microsoft — monocular geometry and scene point maps
- [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) — Meta AI — single-view object mesh reconstruction. *This work uses the SAM Materials, as its licence requires us to acknowledge.*

**Human pose, contact and motion**
- [GVHMR](https://github.com/zju3dv/GVHMR) — 3D Vision Group, Zhejiang University — world-grounded human motion recovery
- [InteractVLM](https://github.com/saidwivedi/InteractVLM) — Max Planck Institute for Intelligent Systems — human contact and object affordance prediction
- [DPoser-X](https://github.com/moonbow721/DPoser-X) — diffusion-based whole-body pose prior
- [Kimodo](https://github.com/nv-tlabs/kimodo) — NVIDIA Toronto AI Lab — controllable kinematic motion diffusion
- [SMPL-X](https://smpl-x.is.tue.mpg.de/) — Max Planck Institute for Intelligent Systems — expressive body model
- [RTMDet / RTMPose](https://github.com/open-mmlab/mmpose) — OpenMMLab — detection and wholebody 2D pose

**Generative and language models**
- [FLUX.1 Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) — Black Forest Labs — image editing for pose initialisation
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) — Alibaba — vision-language action parsing
- [BERT](https://huggingface.co/google-bert/bert-base-uncased) — Google — text encoder for Grounding DINO

Pinned commits, licences and the exact local changes for each vendored repository are recorded in
[`src/README.md`](src/README.md) and [`setup/thirdparty/`](setup/thirdparty/).

## Citation

```bibtex
@article{rajan2026enact,
  title={ENACT: Single-Image Human-Scene Interaction Motion from Language via Foundation-Model Orchestration},
  author={Rajan, Sreehari and Bhosikar, Kunal and Sharma, Charu and Athanasiou, Nikos},
  journal={arXiv preprint arXiv:2612.02234},
  year={2026}
}
```
