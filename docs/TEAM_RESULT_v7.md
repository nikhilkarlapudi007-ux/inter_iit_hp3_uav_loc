# v7 on Pokhran: 65.9 % -> 75.6 %, 0 wrong answers

Branch `nikhil` (GitHub), config `configs/pipeline_config_v7.yaml`. All numbers: the college HPC (H100 GPU),
all 500 Pokhran frames, the prior moved up to 5 km at random (seed 7) as in the real test.
Background and every intermediate result: `docs/POKHRAN_ANALYSIS.md`.

## 1. Summary

| | Points | Score | /60 | Answered | Wrong | Median error | Answers within 1 sigma | Mean time |
|---|---|---|---|---|---|---|---|---|
| v6b (pipeline-v3, unchanged) | 3296 | 65.9 % | 39.6 | 432 | 0 | 13.7 m | 47 % | 3.6 s |
| **v7** | **3781** | **75.6 %** | **45.4** | **442** | **0** | **9.9 m** | **67 %** | **3.1 s** |

+485 points, 10 more frames answered, no wrong answers, no extra time. Two changes, both inside satwarp,
both computed from each image alone. A teammate's independent v6b run on a laptop (seeds 23-26: 3258)
agrees with our v6b figure, so the setup is sound.

## 2. Results by altitude

Organisers' bands:

| Band | Frames | v6b | v7 | v7 answered | v7 wrong |
|---|---|---|---|---|---|
| 0-300 m | 110 | 81.5 % | **85.9 %** | 100 % | 0 |
| 300-1000 m | 199 | 72.0 % | **83.5 %** | 96.5 % | 0 |
| 1000-2000 m | 159 | 55.0 % | **68.9 %** | 81.1 % | 0 |
| >= 2000 m | 32 | 29.1 % | 24.7 % | 34.4 % | 0 |

Finer bands (v7):

| Altitude | Frames | v7 score | v6b score | Answered | Median error | sigma | Within 1 sigma | Wrong |
|---|---|---|---|---|---|---|---|---|
| 0-150 m | 40 | 81.8 % | 75.8 % | 100.0 % | 7.4 m | 8.2 m | 60 % | 0 |
| 150-200 m | 21 | 74.3 % | 70.0 % | 100.0 % | 11.4 m | 8.4 m | 43 % | 0 |
| 200-300 m | 49 | 94.3 % | 91.2 % | 100.0 % | 5.2 m | 9.0 m | 86 % | 0 |
| 300-500 m | 68 | 88.5 % | 75.6 % | 98.5 % | 6.8 m | 10.0 m | 75 % | 0 |
| 500-700 m | 66 | 86.7 % | 75.6 % | 100.0 % | 8.7 m | 12.5 m | 67 % | 0 |
| 700-1000 m | 65 | 74.9 % | 64.5 % | 90.8 % | 11.6 m | 14.2 m | 58 % | 0 |
| 1000-1250 m | 50 | 72.0 % | 61.6 % | 84.0 % | 11.6 m | 18.0 m | 71 % | 0 |
| 1250-1500 m | 54 | 76.1 % | 64.6 % | 88.9 % | 17.0 m | 21.9 m | 69 % | 0 |
| 1500-1750 m | 28 | 66.4 % | 48.2 % | 75.0 % | 20.5 m | 23.9 m | 71 % | 0 |
| 1750-2000 m | 27 | 51.5 % | 30.4 % | 66.7 % | 22.4 m | 28.9 m | 56 % | 0 |
| >= 2000 m | 32 | 24.7 % | 29.1 % | 34.4 % | 41.2 m | 30.9 m | 36 % | 0 |

sigma = sqrt(8^2 + (3 x altitude / focal length)^2), the PS scoring unit. Every band improved except >= 2000 m
(32 frames from a few flights, 4 frames' worth of difference): that band is the target of round 4 (section 7).

## 3. Where the points are lost

| Cause | v6b frames | v6b points lost | v7 frames | v7 points lost |
|---|---|---|---|---|
| Answered at 1-2 sigma (+6 instead of +10) | 194 | 776 | 130 | 520 |
| Answered at 2-4 sigma (+3) | 34 | 238 | 17 | 119 |
| Answered at 4-8 sigma (0) | 1 | 10 | 0 | 0 |
| **Precision total** | 229 | **1024** | 147 | **639** |
| Not answered: < 15 matching points at the right place | 53 | 530 | 42 | 420 |
| Not answered: a branch had the right place, the rules declined | 10 | 100 | 11 | 110 |
| Not answered: right place never a candidate | 5 | 50 | 5 | 50 |
| **No-answer total** | 68 | **680** | 58 | **580** |
| Wrong answers (-20 each) | 0 | 0 | 0 | 0 |
| **Total lost** | | **1704** | | **1219** |

What this says about each stage:

- **Coarse search (CFOG + FFT over the 5 km disc)**: works. In only 5 of 500 frames the right place never
  became a candidate. In most unanswered frames it is the first candidate.
- **Matcher (satwarp: SuperPoint + LightGlue against the satellite rendered into the camera view)**: the main
  remaining loss. The unanswered frames are almost all above 700 m from the "high-contrast" flights (thermal
  1-99 % range above 1100): soft, low-detail thermal images where few points match.
- **Decision rules**: 0 wrong answers in 500 at v6b and v7. They decline 11 frames that a branch had right
  (110 points); loosening them is not worth the -20 risk.
- **Position estimate**: was the biggest loss (1024); v7 cut it to 639.

## 4. What changed in v7

### 4.1 Position from a camera-pose fit (+342 points)

satwarp matches the thermal frame to the satellite and fits a "similarity" (shift, scale, rotation on the
ground). That fit takes the drone's pitch and roll from the metadata as exact. On Pokhran they are not: the
camera is not gimbal-stabilised and the readings are off by about 1 deg per frame (fitted: pitch +0.46 deg,
roll +0.67 deg median, spread about 1 deg). At 1250 m, 1 deg of tilt moves the ground point under the drone
by 22 m.

v7 (`src/geoloc/pose_refine.py`) fits the camera model itself to satwarp's inlier matches: position, height
scale, yaw, pitch, roll, with the tilt loosely tied to the metadata (Gaussian prior, 0.5 deg). Robust least
squares, about 3 ms per frame, one image at a time. A guard keeps the similarity answer if the two disagree
by more than max(3 sigma, 25 m). Config: `hybrid.satwarp.pose_answer: p05_in`.

Result: answers within 1 sigma 47 % -> 64 %; median error 13.7 m -> 10 m; the same frames answered.

### 4.2 1 px blur of the satellite render (+143 points)

The satellite render is sharper than the thermal frame. A 1 px Gaussian blur before SuperPoint gives more
matches at the right place and fewer at wrong places (probe: 281 vs 263 frames accepted, decoys fooling the
rule 9 vs 15). Config: `hybrid.satwarp.render_blur_px: 1.0`. Result: 10 more frames answered, also faster
(3.1 s vs 3.6 s mean), because strong matches let satwarp stop earlier.

## 5. How we checked it is not tuned to Pokhran

1. **Method**: no constant was fitted to Pokhran. Each frame estimates its own pose from its own matches. The
   only setting (0.5 deg prior width) changes little: with no prior at all the gain is still +262.
2. **Record first**: the pose answer was first recorded next to the v6b answer in the same run (decisions
   unchanged). That run reproduced v6b exactly (1645 / 1651). Predicted gain +338; real run +342.
3. **Choose on one set, confirm on the other**: chosen on Set A (even rows), confirmed on Set B (odd rows).
4. **Map halves** (midterm feedback: A / B are alternate rows of the same flights, so they share ground).
   Chosen on one half of the map, scored on the other half, which shares no ground:

   | Change | West | East | South | North |
   |---|---|---|---|---|
   | pose fit | +172 | +150 | +83 | +179 |
   | blur 1 px, on top | +123 | +20 | +44 | +99 |
   | 3x upscale, on top (rejected) | +117 | -42 | -36 | +111 |

   The 3x upscale scored more on A / B but lost points on two unseen halves, so it was not adopted.

5. **PS rules**: one image at a time, nothing carried between images, no extra time, no new data or models.

## 6. Other findings

- **Camera calibration**: the Dahisar calibration file (yaw -1 deg, height x1.05, pitch +0.3, roll -0.95) is
  wrong for the Pokhran camera: the fits show yaw +1.9 deg and height x1.025, and the intrinsics differ
  (fx 202.4 vs 200.3). Different camera, different mounting. Fixed calibration constants should not be
  trusted on the final's unseen flights; v7's per-frame pose fit absorbs these errors.
- **Branches**: satwarp gives 436 of 442 answers; v2 helps only through the agreement rule (6). The
  LightGlue kit never answers on Pokhran; above about 700 m its 1 m ground image exceeds its 4 Mpx guard.
  v2 cannot safely answer alone at altitude (right 32 times, wrong 36 times on the declined frames).
- **Measured dead ends**: thermal inversion (-79 accepted frames in the probe), plain normalisation, blur of
  2-3 px, 3x upscale + 2 px blur, the 3x upscale as a main setting (fails the map-half check).
- **Existing second-look pass** (v6: inverted image and 1.5x upscale on the first 5 candidates when nothing
  is accepted): ran on 71 frames, produced 4 answers. Both of its inputs measured poorly in the probe.

## 7. Timing

| Stage | Mean | 95 % |
|---|---|---|
| Whole frame | 3.1 s | 8.1 s (max 19.9 s) |
| Coarse search | 0.7 s | 2.2 s |
| satwarp | 2.1 s | 6.3 s |
| Second-look pass (71 frames) | 2.5 s | 4.6 s |
| v2 | 1.7 s | 2.7 s |

Answered frames take 2.4 s on average, declined frames 8.6 s. **These are H100 times.** The Jetson Orin NX
(final) is much slower; please run v7 on the Orin Nano 8 GB and note the time per frame and the peak memory.
The Orin Nano is slower than the Orin NX 16 GB, so it is a conservative test.

## 8. Running now (round 4, high altitude) and next

Round 4 compares on top of v7 (Set A + B each, one table):

| Run | What it tests |
|---|---|
| r4_novar | v7 without the second-look pass: what the current pass is worth |
| r4_up3 | second look with SuperPoint at 3x (probe: recovered 12 of 108 failing high-altitude frames) |
| r4_up3src1 | second look with 3x and a sharper satellite read, 4 s (uses spare time, declined frames only) |
| r4_win | Swin / DINOv2 windows matched to high-altitude footprints (830 m - 4.65 km; built, off by default) |

Next: timing and memory on the Jetson and with the official harness (midterm feedback point 1); size the
100 x 100 km map (Pokhran's 54.8 x 52 km took 1 h 50 min and about 20 GB); package v7 in the container
(it still holds the midterm pipeline).

## 9. How to run v7

```bash
python scripts/dev_benchmark.py --config configs/pipeline_config_v7.yaml --reference-dir <map folder from geolocate.py prepare> \
    --images-dir <images> --metadata <images>/metadata.csv --seed 7 --out dump/v7.csv
python scripts/analyze_run.py --run dump/v7.csv --metadata <images>/metadata.csv --images-dir <images> \
    --mosaic <map folder>/mosaic_1m.tif --out dump/v7_analysis
```

`pipeline_config_v7.yaml` = `pipeline_config_v6b.yaml` + two keys (`pose_answer`, `render_blur_px`); without
them the code behaves exactly as v6b.
