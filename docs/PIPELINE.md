# Hybrid Thermal-to-Satellite Pipeline

The midterm pipeline (10 Nov 2026), with `online.mode: "hybrid"` in `configs/pipeline_config.yaml`; git tag `midterm-hybrid`. Results are in `docs/MIDTERM_RESULTS.md`. The final-phase development version (v3, `configs/pipeline_config_v3.yaml`) is described in `docs/PIPELINE_V3.md` with its results in `docs/V3_RESULTS.md`; this document is unchanged and still describes exactly what the midterm configuration runs.

## 1. The problem in one paragraph

Each query is one 16-bit thermal frame (320 × 256, not undistorted) with a metadata row:
- altitude above take-off;
- yaw, pitch and roll;
- camera intrinsics and distortion;
- an approximate position that is up to 5 km from the truth.

We must return the UAV's own position (its nadir, not the image centre) in WGS-84, or `no_match`. A wrong answer (> 8σ) costs −20, twice what a correct one earns. Declining is therefore part of the design, not a failure.

**Key idea.** Altitude and full attitude are known. Once the thermal frame is projected onto the ground, its scale and orientation match the map, and only a 2-D translation inside the 5 km disc is unknown. The pipeline:
1. searches that disc **exhaustively** to get candidate positions;
2. **verifies** candidates with up to three independent methods;
3. answers only when a method is confident.

## 2. Overview

```
                    ┌──────────────── OFFLINE (once per map) ────────────────┐
satellite GeoTIFFs ─┤ mosaics 2 m · 1 m · 0.5 m (UTM)    CFOG features @ 2 m    │
                    │ Swin-Tiny window descriptors       800 m tile grid        │
                    └─────────────────────────────────────────────────────────┘

ONLINE (per image, 25 s budget)
thermal frame + metadata
   │
   ├─ 1. Preprocess      normalise → undistort → orthorectify north-up (altitude, yaw/pitch/roll, mount, calibration)
   │
   ├─ 2. Coarse search   CFOG descriptors → one masked FFT correlation over the whole 5 km disc → 60 peaks
   │
   ├─ 3. Cascade         altitude < 200 m :  satwarp → LightGlue → v2
   │                     altitude ≥ 200 m :  LightGlue → v2
   │                     (stop at the first branch whose gate accepts; skip a branch if time is short)
   │
   ├─ 4. Agreement rule  no gate accepted, but two branches within max(3σ, 25 m) → answer
   │
   └─ 5. Output          nadir → WGS-84 lat/lon + confidence, or no_match
```

## 3. Offline preparation

The organisers release the map 24–48 h before the final evaluation. We then run these steps automatically (`scripts/geolocate.py prepare`):

| Artefact | What | Used by |
|---|---|---|
| 1 m mosaic | All satellite rasters reprojected into one UTM grid, merged, contrast-normalised, 8-bit | tiles (LightGlue), Swin index |
| 2 m CFOG cache | 9-orientation CFOG descriptors of the map, uint8 memory-mapped array | coarse search |
| 0.5 m mosaic | Same grid origin, finer resolution (native data are about 0.28 m) | satwarp rendering |
| Swin-Tiny index | 768-d descriptors of every mostly-valid square window at 150, 210, 300, 420 and 590 m (half-window stride), stored as memory-mapped arrays | satwarp candidates |
| Tile grid | 800 m tiles at a 400 m stride, cut from the 1 m mosaic on demand | LightGlue |

No manual steps are involved, and nothing depends on the test images.

## 4. Online stages

### 4.1 Preprocessing and orthorectification (`src/geoloc/geometry.py`)

1. **Normalise:** the 16-bit thermal frame is normalised robustly to 8-bit.
2. **Undistort:** lens distortion is removed with the supplied intrinsics and k1, k2, p1, p2.
3. **Pixel-to-ground homography:** each pixel ray is rotated into NED as R = Rz(yaw)·Ry(pitch)·Rx(roll) · R<sub>body←cam</sub> · K⁻¹·[u, v, 1]ᵀ, where R<sub>body←cam</sub> is the −90° mount from the problem statement. The ray is intersected with flat ground at the altitude. The result is one 3×3 homography from pixel to (east, north) relative to the nadir.
4. **Calibration:** a camera calibration is applied, estimated once from dev flights (`weights/camera_calibration.json`). The problem statement says boresight and lever arm are not supplied.
   - altitude/focal scale ×1.05
   - yaw bias −1°
   - pitch +0.31°
   - roll −0.95°
5. **Warp:** the homography warps the frame onto a north-up ground grid. It also gives the nadir pixel and the ground sample distance.

After this step the thermal frame has the same scale and orientation as the map.

### 4.2 Dense coarse search (`src/geoloc/localizer.py`, `matcher.py`, `features.py`)

- **Descriptor:** CFOG (channel features of oriented gradients). These are absolute directional derivatives in 9 orientations over 0–180°, smoothed and normalised.
  - Using the absolute value makes them **invariant to contrast reversal**: a road can be hot in thermal and dark in optical.
  - They describe structure (edges, field boundaries, roads, buildings), not intensity.
- **Search:**
  - **Correlation:** masked normalised cross-correlation of the query descriptors against the whole 5 km disc (plus a 150 m margin) at 2 m/px, using the precomputed map spectrum.
  - **Size and backend:** the search is tiled so each FFT is at most 3072² px. It runs on the GPU with torch FFT, or on the CPU with scipy otherwise.
  - **Speed:** one search scores every position in the disc in about 2.6 s on the development GPU.
- **Output:** the **60 best-separated peaks** (non-maximum suppression). These are the candidate positions shared by all branches. Their 800 m tiles, ranked by peak score, are the LightGlue candidates.

The search is exhaustive, so the true position cannot be skipped by a retrieval step. It can still be outscored by look-alike places, which is why every answer is verified.

### 4.3 Branch: satwarp (below 200 m) (`src/geoloc/satwarp.py`)

At low altitude the frame covers little ground (about 160 × 130 m at 100 m), tilt and perspective are strong, and a flat-ground ortho is distorted. Instead of flattening the photo, satwarp **renders the satellite into the camera's own view** and compares like with like.

1. **Candidates** (at most 40):
   - the dense peaks, interleaved with the top 10 **Swin-Tiny** windows (ImageNet-pretrained descriptor of the ortho crop compared with the window index);
   - merged when closer than 0.2 × footprint.
2. **Render:**
   - For each candidate, a virtual camera 1.5× larger than the real frame is placed at that nadir, with the real altitude and attitude.
   - The 0.5 m satellite is warped into it (inverse perspective warp, anti-aliased).
   - The render therefore has the same perspective and tilt as the thermal frame.
3. **Match:** SuperPoint keypoints with **MINIMA-LightGlue** (a LightGlue trained for cross-modal matching), on both images upscaled 2×. Keypoints are kept only in valid image areas.
4. **Fit in ground coordinates:**
   - Matched points from both images are mapped to the ground with their own homographies.
   - A RANSAC similarity transform is fitted, with a threshold of 3 × max(GSD, map resolution).
   - The fit must be geometrically plausible: scale 0.8–1.25 and rotation within ±10°.
   - Its translation corrects the candidate position.
5. **Decide:**
   - Among geometry-valid fits, take the one with the most inliers.
   - Average it with fits that agree within max(3σ, 25 m), weighting by inliers.
   - The **rival** is the best inlier count farther away.
   - **Accept** if inliers ≥ 25 and inliers ≥ 1.5 × rival.

Candidates are verified in order until the time budget runs out.

### 4.4 Branch: LightGlue tile matching (`src/geoloc/lg_localizer.py`, `src/geoloc/lg_fine/`)

The team's SuperPoint + MINIMA-LightGlue fine search ("A" profile), run on the **top-10 coarse tiles**:
- **Proposals:** bird's-eye rectification of the frame (with the same camera calibration), then learned proposals (LightGlue matches) and structural FFT proposals.
- **Fit:** similarity/homography fit with RANSAC, maximum rotation 15°, at least 9 inliers.
- **Local rescue:** around the best hypotheses.
- **Budget:** at most 20 s, and never more than the time left in the image's budget.
- **Gate:** a logistic model on fit features decides acceptance (`weights/confidence_model_dense_lg.json`, threshold 0.93). The features are:
  - inliers, inlier fraction, cluster size, RMSE, scale, rotation, coverage;
  - alternatives, two-source agreement, rescue flag;
  - coarse tile rank and score ratio;
  - altitude and tilt.

This branch is strongest from about 160 m up, where the frame covers enough distinctive ground.

### 4.5 Branch: v2 dense refinement (`src/geoloc/localizer.py`)

- **Verify:** every coarse peak is re-scored at fine resolution, max(1 m, GSD).
- **Refine:** the best 6 peaks are refined with small yaw offsets (−4° to +4°) and scale factors (0.96, 1.00, 1.04) within ±6 m, then a sub-pixel peak fit.
- **Gate:** a logistic model on peak-distinctiveness features decides acceptance (`weights/confidence_model.json`, threshold 0.82). The features are:
  - coarse, fine and verification scores, with their margins and ratios to the best competing peak;
  - the winning peak's coarse rank and its shift from the coarse peak;
  - the yaw and scale offsets;
  - altitude and tilt.

This branch is the fallback when LightGlue finds no valid fit, mostly at higher altitude.

### 4.6 Cascade, agreement rule and output

- **Order by altitude:**
  - below 200 m: satwarp → LightGlue → v2;
  - 200 m and above: LightGlue → v2.
- **First accept wins:** the first branch whose own gate accepts gives the answer, and later branches are not run.
- **Time budget:** 25 s wall clock per image, covering the coarse search and all branches. A branch is skipped when the remaining time is below its minimum: LightGlue 8 s, satwarp 1.5 s, v2 1.5 s.
- **Agreement rule:** if no gate accepted, but two branches that ran produced positions within max(3σ, 25 m) of each other, the higher-priority branch answers. Two independent methods agreeing on a place is strong evidence even when neither is confident alone.
- **Otherwise:** `no_match`, with the best guess kept for logging only.
- **Output:** the nadir position is converted from UTM to WGS-84, with a confidence in [0, 1].

### 4.7 Where the decision settings come from

The cascade settings were fitted once on half of the dev set (Set A: even rows, seed 7) with `scripts/fit_hybrid.py`, frozen in `weights/hybrid_decision.json`, and then confirmed on the other half (Set B). The settings:
- split altitude;
- branch orders;
- satwarp rule vs a logistic gate;
- the agreement rule.

The confidence thresholds were chosen with cross-validation to maximise official points, so the −20 penalty is built into them.

## 5. Runtime behaviour

| Stage | Runs on | Mean time (development laptop, RTX 3050) |
|---|---|---|
| Preprocess + orthorectify | every image | < 0.2 s |
| Dense coarse search | every image | 2.6 s |
| satwarp | images below 200 m | 4.5 s |
| LightGlue tile search | 376 of 500 images | 3.9 s |
| v2 refinement | 216 of 500 images | 2.9 s |
| **Whole image** | | **9.7 s mean, 23.4 s max** |

- **Process and timing:**
  - **One process:** a single persistent process loads the models and map once, then answers images strictly one at a time, each independently. Nothing is carried from one image to the next.
  - **Watchdog:** a 29 s hard watchdog guards the 30 s limit, on top of the internal 25 s budget.
- **Memory:**
  - the map rasters, CFOG cache and Swin descriptors are memory-mapped, not loaded into RAM;
  - the GPU cache is released after the coarse search and after every image;
  - the process uses about 4 GB of host memory.
- **Robustness:** corrupt or missing images, attitude outside the valid range (for example 80° roll), altitude 0, missing yaw, and a position off the map all return `no_match` without crashing.

## 6. Models and code

| Component | Source | File |
|---|---|---|
| SuperPoint | pretrained keypoint detector (via the vendored LightGlue package) | `weights/torch_cache/` |
| MINIMA-LightGlue | cross-modal LightGlue matcher, pretrained | `weights/minima_lightglue.pth` |
| LightGlue | `cvg/LightGlue`, vendored | `third_party/lightglue/` |
| Swin-Tiny | ImageNet-pretrained (`swin_tiny_patch4_window7_224`) | `weights/swin_tiny_patch4_window7_224.pth` |
| CFOG, FFT search, v2 refinement | own code | `src/geoloc/features.py`, `matcher.py`, `localizer.py` |
| satwarp | own code (idea from the team's XoFTR experiments) | `src/geoloc/satwarp.py` |
| Cascade and gates | own code | `src/geoloc/lg_localizer.py`, `weights/*.json` |

No model was trained or fine-tuned for this pipeline. The learned parts are the four logistic gates and the camera calibration, all fitted on dev data.

## 7. Known weak points

- **Below 120 m:** the coarse candidates often miss the true position entirely. The frame is small and low-texture compared with a 5 km disc, so no verifier can recover it. About one third of these frames are answered.
- **v2 at about 350 m on repetitive terrain:** v2 can be confidently wrong when LightGlue finds no fit (4 of the 5 wrong answers in the 500-image evaluation).
- **Flat-ground assumption:** relief is ignored (no elevation model is used). This matters more at low altitude and in hilly areas.
- **Untested conditions:**
  - altitudes above 351 m;
  - night frames, seasons, water and cloud beyond the dev set;
  - the target Jetson Orin NX.
