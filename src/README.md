# src/

## Third-party components

**Not redistributed by ENACT.** `bash setup/fetch_thirdparty.sh` clones each repository from
upstream at the commit pinned in [`../setup/thirdparty/manifest.tsv`](../setup/thirdparty/manifest.tsv),
then applies ENACT's changes from `../setup/thirdparty/patches/<name>.patch` and copies any
ENACT-authored files from `../setup/thirdparty/overlay/<name>/`. Each repository keeps its own
upstream licence; model weights and datasets are not included either — see the weights table in
the [README](../README.md).

| Directory | Upstream | Pinned | Licence | Used for |
|-----------|----------|--------|---------|----------|
| `Grounded-Segment-Anything/` | [IDEA-Research](https://github.com/IDEA-Research/Grounded-Segment-Anything) | `126abe63` | Apache-2.0 | Grounding DINO + SAM object-part segmentation |
| `MoGe/` | [microsoft](https://github.com/microsoft/MoGe) | `07444410` | MIT | monocular geometry / scene point map |
| `GVHMR/` | [zju3dv](https://github.com/zju3dv/GVHMR) | `088caff4` | **non-commercial** (research/education/non-profit; derivatives must be open-source) | body pose initialisation from the edited frame |
| `DPoser-X/` | [moonbow721](https://github.com/moonbow721/DPoser-X) | `c373fce3` | MIT | pose prior for contact fitting |
| `InteractVLM/` | [saidwivedi](https://github.com/saidwivedi/InteractVLM) | `ea516170` | **MPI non-commercial** (no redistribution; modification needs written permission) | human contact + object affordance prediction |
| `sam-3d-objects/` | [facebookresearch](https://github.com/facebookresearch/sam-3d-objects) | `a59c8606` | **Meta SAM License** (acceptable-use + trade-control terms) | single-view object mesh reconstruction |
| `kimodo/` | [nv-tlabs](https://github.com/nv-tlabs/kimodo) | `7410abea` | Apache-2.0 (code); weights licensed separately | constraint-conditioned motion infill |

Only `Grounded-Segment-Anything/GroundingDINO/` and `.../segment_anything/` are installed from
that tree. The fetch script clones without submodules, so `grounded-sam-osx/`, `VISAM/` and
`recognize-anything/` — which upstream carries as submodules — are not fetched at all.

## ENACT's changes to those trees

Applied by the fetch script. Verified against upstream history: every other file in each tree is
byte-identical to its pinned upstream revision.

### Patches (`setup/thirdparty/patches/`)

| File | Change |
|------|--------|
| `Grounded-Segment-Anything/GroundingDINO/.../bertwarper.py` | `get_head_mask` fallback for newer `transformers` |
| `Grounded-Segment-Anything/GroundingDINO/util/inference.py` | split `BoxAnnotator`/`LabelAnnotator` for newer `supervision` |
| `Grounded-Segment-Anything/GroundingDINO/config/GroundingDINO_SwinB.py` | added `bert_base_uncased_path` for a locally cached BERT |
| `Grounded-Segment-Anything/requirements.txt` | dependency set adjusted |
| `GVHMR/tools/demo/demo.py` | per-stage runtime written to `timing_run.json` |
| `GVHMR/hmr4d/utils/smplx_utils.py` | body models resolved from `deps/body_models` |
| `GVHMR/hmr4d/utils/body_model/smplx_lite.py` | body models resolved from `deps/body_models` |
| `InteractVLM/run_demo.py` | per-stage runtime written to `timing_run.json` |
| `InteractVLM/model/InteractVLM.py` | `ModifiedSAM` kept out of the module tree so `.cuda()` skips it |
| `InteractVLM/fetch_data.sh` | credentials via `MPG_USERNAME` / `MPG_PASSWORD`, else prompt |
| `InteractVLM/scripts/run_demo.sh` | demo paths for the ENACT layout |
| `MoGe/moge/scripts/infer.py` | per-stage runtime written to `timing_run.json` |
| `MoGe/requirements.txt` | dependency set adjusted |
| `DPoser-X/download_models.py` | `HfFolder.get_token` → `huggingface_hub.utils.get_token` |
| `DPoser-X/lib/body_model/body_model.py` | evaluation assets resolved from `bm_path` |
| `DPoser-X/run/tester/wholebody/demo_fit.py` | saves fitted parameters to `smplify_results.npz` |
| `DPoser-X/requirements.txt` | dependency set adjusted |
| `sam-3d-objects/demo.py` | exports `mesh.obj` instead of a gaussian splat |
| `sam-3d-objects/sam3d_objects/pipeline/inference_pipeline_pointmap.py` | offloads unused models to CPU before decoding |
| `sam-3d-objects/notebook/inference.py` | `with_layout_postprocess=True` |
| `sam-3d-objects/notebook/mesh_alignment.py` | mesh alignment helper for the ENACT scene frame |

### Overlay — ENACT-authored files (`setup/thirdparty/overlay/`)

| File | What it is |
|------|------------|
| `GVHMR/setup.sh`, `GVHMR/downlaod_models.py` | env setup + checkpoint download for the ENACT layout |
| `InteractVLM/setup.sh` | builds the `interactvlm` conda env |
| `MoGe/example.py` | minimal inference example |
| `sam-3d-objects/setup.sh` | builds the `sam3d-objects` conda env and fetches checkpoints |
| `sam-3d-objects/demo_with_alignment.py` | standalone SAM3D + MoGe alignment demo; not called by the pipeline |

## Standalone helpers

ENACT's own code, checked in here, not called by the end-to-end pipeline:

| Directory | What it is |
|-----------|------------|
| `lift_mask_to_3d/` | original mask→3D lifting script; the pipeline uses `enact/scripts/run_lift_mask.py` |
| `human_fitting/` | SMPL-X part-contact fitting and part-segmentation visualisation experiments |
| `contact_visualizer/` | EgoBody dataset viewers / Kinect renderers from earlier exploration; expects an EgoBody copy in `data/EgoBody` and body models in `deps/body_models` |

Paths in these scripts are relative to the repository root — run them from there.
