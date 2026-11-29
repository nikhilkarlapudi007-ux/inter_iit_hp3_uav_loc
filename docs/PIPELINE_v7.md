# The pipeline (v7.1), explained from scratch

> Superseded by **[PIPELINE_v7_7.md](PIPELINE_v7_7.md)** (current model v7.7, 29 Nov 2026).

Team document, 28 Nov 2026, branch `nikhil`. Config: `configs/pipeline_config_v7_1.yaml`.
What changed since v6b, why, and every result: [CHANGES_AND_RESULTS.md](CHANGES_AND_RESULTS.md).
The v6b explainer this builds on: [CURRENT_PIPELINE.md](CURRENT_PIPELINE.md).

## 0. In short

The pipeline locates a drone from one 320 x 256 16-bit thermal frame plus its metadata (altitude, yaw /
pitch / roll, camera intrinsics, a position prior up to 5 km off), or answers `no_match`.

1. It projects the thermal frame onto the ground with the metadata, so it has the same scale and north-up
   orientation as the satellite map.
2. It searches the whole 5 km disc around the prior and lists candidate positions.
3. It checks candidates one by one by rendering the satellite as the camera would see it and matching
   keypoints. It answers only when one place clearly wins, and refines the position with a camera-pose fit.

| On Pokhran (500 frames, 100-2017 m, H100) | Points | Score | /60 | Wrong | Mean time |
|---|---|---|---|---|---|
| v6b (pipeline-v3) | 3296 | 65.9 % | 39.6 | 0 | 3.6 s |
| v7 | 3781 | 75.6 % | 45.4 | 0 | 3.1 s |
| **v7.1 (current)** | **3813** | **76.3 %** | **45.8** | **0** | 3.2 s |

v7.1 by the organisers' bands: 0-300 m 85.9 %, 300-1000 m 83.5 %, 1000-2000 m 70.5 %, >= 2000 m 26.9 %.

## 1. The problem in the pipeline's terms

- **Output**: latitude / longitude of the nadir (the ground point under the drone), or `no_match`.
- **Scoring unit** sigma = sqrt(8^2 + (3 x max(altitude, 100) / focal length)^2): about 8 m at 100 m,
  17 m at 1000 m, 45 m at 3000 m. +10 / +6 / +3 / 0 within 1 / 2 / 4 / 8 sigma, **-20 beyond**, 0 for no_match.
- **One wrong answer cancels two perfect ones.** Every answer must be verified; declining is normal.
- **Time**: 30 s per frame on a Jetson Orin NX 16 GB at 15 W. We budget 25 s.
- **Final data**: 100-3000 m, day and night, about 100 x 100 km map (Cartosat-3 panchromatic, 0.28 m, per
  `team_kit/interface/SPEC.md`, tentative; the PS PDF says Airbus 6-band).

## 2. Map preparation (offline, in the 24-48 h window)

`python scripts/geolocate.py prepare --reference-dir <map> --work-dir <out> --config <config> [--bands 1,2,3]`

| Artefact | Used by | Pokhran (54.8 x 52 km) |
|---|---|---|
| 1 m mosaic (all rasters merged into one UTM grid, 8-bit) + overviews | coarse search, tiles | 1.8 GB |
| 0.5 m mosaic + overviews | satwarp renders | 7.1 GB |
| CFOG descriptor caches at 2 / 4 / 8 / 16 m (9 orientations) | coarse search | 8.5 GB |
| Swin-Tiny and DINOv2 window indices, 11 sizes 150 m - 4.65 km | candidate re-ranking, extra candidates | ~1.5 GB |

Time on the HPC: 63 min CPU (mosaics, caches) + 46 min GPU (indices). Multi-band rasters: bands 1-3 are
averaged by default; `--bands` chooses others (new). All caches are read as memory maps, not loaded into RAM.

## 3. One frame, step by step

```
frame + metadata
  |- 3.1 Prepare          normalise, undistort, camera model (+ fixed calibration)
  |- 3.2 Coarse search    CFOG + FFT correlation over the whole 5 km disc  -> up to 300 peaks
  |- 3.3 Candidate list   re-rank peaks with Swin + DINOv2 window similarity -> up to 100 candidates
  |- 3.4 satwarp          render satellite at each candidate, SuperPoint + LightGlue, RANSAC   (<= 12 s)  -.
  |- 3.5 LightGlue tiles  second matcher on 800 m tiles (only below ~700 m)                      (8 s)    | first branch
  |- 3.6 satwarp rescue   shifted re-checks + second look with other inputs                      (<= 4.5 s)| that accepts
  |- 3.7 v2               fine CFOG correlation, last fallback                                   (>= 2.5 s)-' answers
  |- 3.8 Decide           first confident branch, or two branches agreeing, else no_match
  '- 3.9 Position         camera-pose fit of the winning matches (v7)
```

### 3.1 Prepare
Robust 16 -> 8 bit stretch, lens undistortion, and a pixel-to-ground mapping from the altitude and the
attitude (body-to-NED rotation, -90 deg camera mount, per the PS). The fixed calibration in
`weights/camera_calibration.json` (fitted on Dahisar) is applied; on Pokhran it is wrong (see the changes
document), which v7's per-frame pose fit absorbs.

### 3.2 Coarse search
CFOG (edge strength in 9 directions, blind to whether an edge is hot or cold, so it survives day / night
contrast flips) of the projected frame is correlated by FFT against the whole disc at 2 m (4 / 8 / 16 m at
altitude). Below 200 m, yaw is also tried at -4 / +4 deg. Output: the best separated peaks.
**Verdict on Pokhran: works.** The right place is a candidate in 495 of 500 frames, usually the first one.

### 3.3 Candidate list
A small logistic re-ranker orders the peaks by CFOG score, Swin-Tiny similarity and DINOv2 similarity
(both networks pretrained, not trained on our data), interleaving a few top Swin windows. **v7.1**: the
window size now follows the camera footprint up to 4.65 km (it stopped at 590 m, while a 3 km frame sees
4.8 km).

### 3.4 satwarp (the main checker, 98 % of answers)
For each candidate: render the 0.5 m satellite map through a virtual copy of the drone camera placed there;
**v7**: blur the render by 1 px (it is sharper than the thermal frame); detect SuperPoint keypoints on both
(2x upscale, 1024 each); pair them with MINIMA-LightGlue (trained for cross-modal matching); fit a
similarity (shift, scale, rotation) with RANSAC in ground metres. Accept the best geometry-OK fit with >= 25
inliers and >= 1.5 x the best fit elsewhere (a clear winner); a "dominant" fit may have up to 20 deg
rotation if it has >= 60 inliers and >= 4 x every rival. Early stop when a fit is clearly strong; 12 s cap.

### 3.5 LightGlue tile branch
The team's tile matcher on 800 m map tiles with a logistic gate. On Pokhran it never answers; above about
700 m its 1 m ground image exceeds a 4 Mpx guard and it stops at once.

### 3.6 satwarp rescue
Only when nothing was accepted: (1) the 3 strongest fits re-checked at 4 m shifts; (2) a second look at the
first 5 candidates with an inverted thermal image and a 1.5x upscale. All fits are pooled and the accept
rule applied again. Worth +20 points on Pokhran; the inverted input is also our only night insurance.

### 3.7 v2
Fine CFOG correlation with its own gate; may answer alone only up to 370 m and only if satwarp has no
strong fit elsewhere (it is the branch most fooled by look-alike terrain).

### 3.8 Decide
First confident branch wins; else two branches within max(3 sigma, 25 m) of each other; else no_match.

### 3.9 Position from the camera-pose fit (v7)
satwarp's similarity fit trusts the metadata pitch and roll. The camera is not gimbal-stabilised: on
Pokhran they are off by about 1 deg per frame, which is 22 m at 1250 m. v7 fits the camera model itself
(nadir position, height scale, yaw, pitch, roll) to the winning fit's inlier matches by robust least
squares, with the tilt loosely tied to the metadata (0.5 deg Gaussian prior). About 3 ms per frame
(`src/geoloc/pose_refine.py`). If it disagrees with the similarity answer by more than max(3 sigma, 25 m),
the similarity answer is kept.

## 4. Configuration keys (all in `online.hybrid.satwarp`; missing = v6b behaviour)

| Key | v7.1 | Meaning |
|---|---|---|
| `pose_answer` | `p05_in` | position from the pose fit (inliers, 0.5 deg tilt prior) |
| `render_blur_px` | 1.0 | Gaussian blur of the satellite render |
| `window_sides` | 150 ... 4650 | window index sizes used at query time |
| `rescue.variants` | inverted, 1.5x | second-look inputs (may also set `blur`, `src`, `upscale`, `keypoints`) |
| `pose_record` | off | record all pose variants (experiments) |
| `src_px_per_px` | 2.0 | satellite source pixels per thermal pixel (pyramid level) |

## 5. Where it still loses points (v7, 1219 lost)

| Cause | Points | Where |
|---|---|---|
| Answers at 1-4 sigma (precision) | 639 | all altitudes |
| No answer: < 15 matches at the right place | 420 | mostly > 1000 m, high-contrast flights (soft, low-detail frames) |
| No answer: a branch was right but the rules declined | 110 | |
| No answer: right place never a candidate | 50 | |
| Wrong answers | 0 | |

## 6. Not measured yet (risks for the final)

| | Measured | Final |
|---|---|---|
| Altitude | 100-2017 m | 100-3000 m |
| Time of day | day only | day and night (round 5 tests a brightness-inverted proxy) |
| Map | 54.8 x 52 km | ~100 x 100 km (prep ~6.5 h on the HPC, ~65 GB on disk; caches are memory-mapped) |
| Hardware | H100 | Jetson Orin NX 16 GB at 15 W: timing and memory not measured yet |
| Region / camera | Pokhran (tuned), Dahisar (round 5, new) | unseen |

## 7. How to run

```bash
python scripts/geolocate.py prepare --reference-dir <satellite folder> --work-dir maps/<name> --config configs/pipeline_config_v7_1.yaml
python scripts/dev_benchmark.py --config configs/pipeline_config_v7_1.yaml --reference-dir maps/<name> \
    --images-dir <images> --metadata <images>/metadata.csv --seed 7 --trace-dir dump/trace --out dump/run.csv
python scripts/analyze_run.py --run dump/run.csv --metadata <images>/metadata.csv --images-dir <images> \
    --mosaic maps/<name>/mosaic_1m.tif --trace-dir dump/trace --out dump/analysis
```

On the HPC: `docs/HPC_RUNBOOK.md`. The competition container (`deploy/`) still holds the midterm pipeline;
packaging v7.1 is open.
