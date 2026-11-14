# Declarations: Team IIT_6621

## Public datasets

**None.** No public dataset (DEM, Sentinel-2, OpenStreetMap or other imagery) and no synthetic training data was used. No model was trained or fine-tuned by the team.

Data used:
- **Development thermal images and Cartosat-3 reference supplied by the organisers.** Used for development, calibration and evaluation only. Not included in this submission.
- **Fitted from the development set:**
  - a 4-parameter camera calibration (`models/camera_calibration.json`);
  - four small logistic confidence models (`models/confidence_model*.json`);
  - the cascade decision settings (`models/hybrid_decision.json`).

  These are plain numeric parameters fitted by our own scripts, not neural network weights.

## Pretrained models

| Model | Used for | Source | Licence | File (in `models/`) |
|---|---|---|---|---|
| **MINIMA-LightGlue** | Cross-modal keypoint matching (satwarp and LightGlue branches) | *MINIMA: Modality Invariant Image Matching* (CVPR 2025), https://github.com/LSXI7/MINIMA | Apache-2.0 (MINIMA repository) | `minima_lightglue.pth`, sha256 `bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126` |
| **SuperPoint** | Keypoint detection and description | DeTone et al., CVPR-W 2018; weights distributed with cvg/LightGlue v0.1 (`superpoint_v1.pth`, from Magic Leap's SuperPointPretrainedNetwork) | Magic Leap SuperPoint licence: **non-commercial research use** (permitted by the problem statement) | `torch_cache/hub/checkpoints/superpoint_v1.pth` |
| **LightGlue (SuperPoint)** | Initialisation by the LightGlue loader (overwritten by MINIMA weights) | Lindenberger et al., ICCV 2023, https://github.com/cvg/LightGlue (release v0.1_arxiv) | Apache-2.0 | `torch_cache/hub/checkpoints/superpoint_lightglue_v0-1_arxiv.pth` |
| **Swin-Tiny** (`swin_tiny_patch4_window7_224`, ImageNet-1k) | Window descriptors for extra satwarp candidates | Liu et al., ICCV 2021, https://github.com/microsoft/Swin-Transformer, loaded with timm | MIT (weights); timm Apache-2.0. Pretrained on ImageNet-1k (non-commercial research terms) | `swin_tiny_patch4_window7_224.pth` |

## Third-party code

| Code | Licence | Where |
|---|---|---|
| LightGlue (cvg/LightGlue @ 5a650c4), vendored unchanged | Apache-2.0 (LICENSE included) | `code/app/third_party/lightglue/` |
| Team fine-search kit ("A" profile), vendored, 3 marked edits | Team code | `code/app/src/geoloc/lg_fine/` |
| CFOG descriptor (Ye et al., IEEE TGRS 2019): own implementation of the published method | Own code | `code/app/src/geoloc/features.py` |

## Software added to the base image (`container/requirements.txt`)

From the kit's starter Dockerfile (pinned in `base/versions.env`): torch 2.8.0, torchvision 0.23.0 (NVIDIA Jetson wheels, BSD-3), numpy 1.26.4 (BSD-3), opencv-contrib-python-headless 4.10.0.84 (Apache-2.0).

Added by us:

| Package | Version | Licence |
|---|---|---|
| scipy | 1.13.1 | BSD-3 |
| rasterio (bundles GDAL) | 1.4.4 | BSD-3 (GDAL: MIT) |
| pyproj (bundles PROJ) | 3.7.1 | MIT |
| affine | 2.4.0 | BSD-3 |
| pandas | 2.2.3 | BSD-3 |
| PyYAML | 6.0.2 | MIT |
| packaging | 24.2 | Apache-2.0 / BSD |
| kornia | 0.8.1 | Apache-2.0 |
| timm | 1.0.15 | Apache-2.0 |

No network access is used at run time. All weights are read from `/data/models`, and downloads are blocked in code.
