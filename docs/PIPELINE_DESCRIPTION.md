# UAV Thermal → Satellite Geo-Localisation: Design (v2, dense matching)

> ideaForge UAV Visual Geo-Localisation Challenge, Inter-IIT Tech Meet 15.0
> Target: NVIDIA Jetson Orin NX 16 GB, 15 W. Code: `src/geoloc/`, entry point `scripts/geolocate.py`.

## 1. Why v1 scored 0

v1 (embedding retrieval → ORB/RANSAC) declined all 500 dev images. The failure was structural, not a
threshold problem:

| # | v1 problem | Effect |
|---|---|---|
| 1 | Image rotated by `yaw − 90°`; the PS mount (image right = UAV left, image down = UAV front) needs ≈ `yaw + 180°`; pitch, roll and lens distortion (k1 = −0.26) ignored | Every match was attempted on a mis-rotated, distorted image |
| 2 | Reported the **image centre**; ground truth is the UAV GPS (**nadir**) | 10–40 m bias from pitch/roll alone, while σ ≈ 8–10 m |
| 3 | Swin/ConvNeXt ImageNet embeddings of a thermal composite vs. Sobel maps of optical tiles; no cross-modal training | Top-10 tile retrieval ≈ random, so the right tile was usually never checked |
| 4 | ORB + Hamming cross-check across thermal/optical | Contrast polarity flips between modalities, so putative matches were noise |
| 5 | Known scale ignored (altitude / focal length give m/px); 1250 px tiles squashed to 512 px | Unnecessary ~2–3× scale mismatch |
| 6 | Dev metadata has `lat_sc == lat_gtruth`; evaluation never offset it | Dev numbers not representative of the blind test (offset ≤ 5 km) |
| 7 | Distortion coefficients never passed to the pipeline; `cam_fx` assumed 250 (actual 200) | |
| 8 | Unknown boresight / scale bias not estimated | ≈ 5 % scale and ≈ 1° heading/roll bias (measured, §4) |
| 9 | Confidence = ad-hoc mix of ORB inlier stats with hand thresholds | No calibration against the +10/−20 payoff |
| 10 | Thread-pool "timeout" cannot stop a running thread; heavy imports (torch/faiss) even when unused | |

## 2. Approach

Altitude and full attitude are supplied, so **scale and rotation are known**. Localisation therefore
reduces to a **2-D translation search** inside the 5 km disc, which we solve densely and exhaustively
instead of with a learned retrieval step that can drop the correct place.

```
thermal 16-bit ─► robust 8-bit ─► undistort (K, k1,k2,p1,p2)
             ─► orthorectify onto north-up ground grid using R = Rz(yaw)·Ry(pitch)·Rx(roll),
                camera mount Rz(−90°), flat ground at altitude h (+ calibrated bias), UTM grid convergence
             ─► CFOG descriptors (9 unsigned gradient orientations: polarity invariant)
                                    │
reference mosaic (offline) ─► precomputed 2 m CFOG cache (uint8 memmap)
                                    │
COARSE  masked-NCC by FFT over the whole 5 km disc at 2 m/px (tiled to bound RAM) → top-60 distinct peaks
VERIFY  re-score every peak at fine resolution (max(1 m, GSD)) with the nominal hypothesis
REFINE  top-6: yaw ∈ {−4..4}°, scale ∈ {0.96,1,1.04}, ±6 m, sub-pixel peak
OUTPUT  UAV nadir point (tracked through the ortho warp) → WGS-84
GATE    calibrated logistic P(error ≤ 8σ) from peak-distinctiveness features → match / no_match
```

### 2.1 Geometry (`src/geoloc/geometry.py`)
Pixel → NED ray: `d = Rz(yaw) Ry(pitch) Rx(roll) · R_body←cam · K⁻¹ [u v 1]ᵀ`, with
`R_body←cam` columns `x_c = −y_b, y_c = x_b, z_c = z_b` (PS mount). The ground intersection at depth h
gives a 3×3 homography pixel → (E, N) relative to the nadir. That one homography is used to warp, to
locate the nadir pixel in the ortho image, and for the GSD. Unit tests in `tests/test_geoloc.py` cover
the mount conventions.

### 2.2 Descriptor (`src/geoloc/features.py`)
CFOG (Ye et al., TGRS 2019): local contrast normalisation, then |directional derivative| in 9 orientations
over 0–180°, Gaussian smoothing in space and orientation, and L2 normalisation with a noise floor.
Taking the absolute value makes it invariant to the thermal/optical contrast reversal.

### 2.3 Matching (`src/geoloc/matcher.py`)
Masked normalised cross-correlation summed over channels; one inverse FFT per hypothesis. The map spectrum
is shared across hypotheses. Backends: torch-CUDA on the Jetson (auto-detected), scipy.fft on CPU. The
coarse search is split into tiles so each FFT is ≤ 3072² px (~1 GB peak).

### 2.4 Camera calibration (`scripts/calibrate_camera.py` → `weights/camera_calibration.json`)
The PS states the boresight and lever arm are not supplied. From 100 dev frames (dense yaw × scale search
around GT):

| parameter | value | evidence |
|---|---|---|
| altitude/focal scale | ×1.05 | median over 98 frames, IQR 1.025–1.075 |
| yaw bias | −1° | per-frame heading noise σ ≈ 3° (handled by refinement) |
| roll boresight | −0.95° | lateral residual ∝ altitude (r = −0.61) |
| pitch boresight | +0.31° | |

This calibrates the *camera*, not the test region, and is re-estimable whenever new dev flights arrive.

### 2.5 Confidence (`scripts/calibrate_confidence.py` → `weights/confidence_model.json`)
Logistic regression on peak-distinctiveness features (coarse / verify / fine scores, margins and ratios to
the best competing peak, rank of the winning coarse peak, altitude, tilt) predicting P(error ≤ 8σ). The
threshold is chosen from 5-fold cross-validated predictions to maximise official points (+10/+6/+3/0/−20),
biased toward the conservative side because the blind region differs.

### 2.6 LightGlue fine search: `swin_lg` and `dense_lg` (`src/geoloc/lg_localizer.py`, `src/geoloc/lg_fine/`)
Two further online modes replace the dense fine stage with the team's frozen SuperPoint + MINIMA-LightGlue
"A" profile (`hp3_midterm_team/hp3_fine_search`, vendored unchanged except for 3 marked lines). They differ
only in how the ten candidate tiles are chosen.

```
reference mosaic ─► kit tile grid: 800 m tiles, 400 m stride, 1 m/px (ids r{row}_c{col}, cut on demand)
COARSE  swin_lg : Swin-Tiny (ImageNet) descriptor of a footprint-sized north-up ortho crop vs pre-computed
                  window descriptors (150/210/300/420/590 m, half-size stride) → each window votes for the
                  tile containing its implied nadir → top-10 usable tiles
        dense_lg: the dense CFOG/FFT coarse search (§2.3, 60 peaks) → nearest usable tile per peak → first 10
FINE    kit A profile: BEV rectification (with the camera calibration of §2.4), SuperPoint, MINIMA-LightGlue
        learned proposals + structural FFT proposals, similarity fit, local rescue, cooperative budget
        (≤ 20 s, and ≤ 25 s − coarse time)
GATE    logistic regression on LightGlue fit features (inliers, cluster, RMSE, scale, coverage, alternatives,
        coarse tile rank / score ratio, altitude, tilt) → weights/confidence_model_{swin,dense}_lg.json,
        fitted exactly like §2.5 on Set A
```

## 3. Offline / advance window
`python scripts/geolocate.py prepare --reference-dir R --work-dir A`
1. `build_mosaic`: all rasters reprojected into one UTM grid at 1 m/px, merged, contrast-normalised, uint8
   tiled GeoTIFF (dev: 424 MB, ~5 min).
2. `build_feature_cache`: 2 m CFOG, uint8 (K, H, W) memmap (dev: 2.0 GB, ~75 s).
3. `swin_lg` only: Swin-Tiny descriptors of every mostly-valid reference window at 5 sizes
   (dev: 204k windows, 316 MB, ~27 min on the RTX 3050 laptop GPU).
Fully automatic, no manual steps. For a 100 km × 100 km region expect ~10 GB mosaic and ~22 GB cache.

## 4. Online
`python scripts/geolocate.py run --reference-dir R --input-dir I --output O.csv --work-dir A`
One persistent worker process; images are answered strictly one at a time and independently. A hard 29 s
watchdog kills and restarts the worker, and an internal 18 s budget stops peak verification early. Rows
are flushed after every image. `online.mode` in `configs/pipeline_config.yaml` selects `dense`, `swin_lg`
or `dense_lg`; results of all three are in `EVALUATION_RESULTS.md` §7.

## 5. Known limitations
* Flat-terrain assumption (no DEM supplied). Fine for the dev area; hilly regions would need SRTM
  (permitted if declared).
* Low altitude (≈100 m, 170 × 135 m footprint) is the hardest case: little structure relative to the
  ~80 km² search disc.
* All timings were measured on a laptop CPU (scipy backend). **Jetson timing is not yet verified**; the
  GPU FFT path is implemented and numerically checked against scipy but not run on CUDA.
* Calibration (camera and confidence) comes from one small dev area (~1.5 km²) and may be optimistic for
  the blind region; the gate is deliberately conservative.

## 6. Legacy code
The v1 embed / FAISS / ORB pipeline, its config, scripts and tests are archived in `archive/legacy_v1/`
and no longer selectable from `online.mode`.
