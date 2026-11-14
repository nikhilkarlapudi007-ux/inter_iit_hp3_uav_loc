# Evaluation Results: Dense Localiser v2

> Dev set: 500 thermal frames (dev flight area ≈ 1.5 km × 1.5 km, altitudes 100–351 m), reference = Cartosat-3 PAN
> scenes 268234931 + 268234921 merged into one 1 m/px UTM mosaic. Date: 2026-11-08.
> Hardware: development laptop CPU (scipy FFT backend). **Not yet measured on the Jetson Orin NX.**

## 1. Protocol

The dev metadata has `lat_sc == lat_gtruth` for every row. The blind test offsets the approximate fix by up
to 5 km (uniform), so every number below uses a **simulated uniform offset within a 5 km disc** (seeded).
Otherwise the search problem would be trivial and the results meaningless.

* **Set A** (even rows, 250 images, seed 7): used to fit the confidence gate (`scripts/calibrate_confidence.py`).
* **Set B** (odd rows, 250 images, seed 11): **held out**. The gate was frozen before this run.
* The camera calibration (4 global parameters: yaw/pitch/roll bias and altitude scale) was estimated on every 5th
  frame, so it overlaps a few Set B frames. It is a property of the camera, not of image positions.

Reproduce: `python scripts/dev_benchmark.py --start 1 --every 2 --seed 11 --out dump/bench_holdout_B.csv`
(or `scripts/run_evaluation.py ... --simulate-offset-m 5000`).

## 2. Held-out score (Set B, 250 images)

| | v1 (retrieval + ORB) | **v2 (dense)** |
|---|---|---|
| Answered | 0 | **109 (43.6 %)** |
| ≤ 1σ (+10) | 0 | **105** |
| 1–2σ (+6) | 0 | 3 |
| 2–4σ / 4–8σ | 0 | 0 / 0 |
| > 8σ (−20) | 0 | **1** |
| Total points | 0 | **1048 / 2500** |
| **Final PS score** | **0.00 / 60** | **25.15 / 60** |
| Median / p90 error of answers | n/a | 3.5 m / 6.2 m (σ ≈ 8.2–9.6 m) |
| Mean / max time per image | 1.5 s / 6.0 s | 12.8 s / 24.2 s (laptop CPU) |

Fit set A (cross-validated gate): 25.5 / 60. The held-out score is consistent with it, so the gate is not
over-fitted.

## 3. By altitude (Set B)

| altitude | n | correct if always answered (≤1σ) | answered | wrong answers | mean / max time |
|---|---|---|---|---|---|
| 100–115 m | 68 | 29 % | 10 % | 1 | 10.2 / 15.6 s |
| 115–160 m | 88 | 30 % | 14 % | 0 | 11.0 / 16.5 s |
| 160–230 m | 11 | 100 % | 82 % | 0 | 15.3 / 20.4 s |
| 230–351 m | 83 | 95 % | 98 % | 0 | 16.5 / 24.2 s |

Above ~160 m the system is close to solved. At ≤ 160 m (footprint ≤ 250 × 200 m in an ~80 km² search disc) the
truth is often not among the coarse peaks (~24 %), or it is but a look-alike scores within ~1 % of it. The gate
correctly declines most of those cases.

## 4. Ablation trail (20-image subset, same offsets)

| change | ≤1σ |
|---|---|
| v1 pipeline | 0 % |
| correct geometry + nadir + CFOG/FFT, coarse res up to 6 m, 3 peaks | 15 % |
| coarse fixed at 2 m, 10 peaks, precomputed map descriptors | 40 % |
| + camera calibration (scale ×1.05, yaw −1°, roll −0.95°) | 60 % |
| + 60 coarse peaks, two-tier verification (low-alt subset: 42 % → 75 %) | see §2 |

## 5. Open items
1. **Jetson timing**: run `scripts/geolocate.py run` inside the L4T container on the Orin NX. The torch-CUDA FFT
   path is implemented and numerically checked on CPU, but not yet on a GPU. The worker has a 29 s watchdog and an
   18 s internal budget either way.
2. **Low altitude**: the largest remaining gain (≈ 70 % of frames below 160 m are declined). The candidate fix is a
   learned cross-modal verifier (e.g. XoFTR / MINIMA weights, licence permitting) re-ranking the top ~10 verified peaks.
3. Calibration comes from one small dev area. Re-run `calibrate_camera.py` and `calibrate_confidence.py` when more
   dev flights are released.
