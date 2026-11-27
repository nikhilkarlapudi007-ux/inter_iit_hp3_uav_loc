# v7 on Pokhran: 65.9 % -> 75.6 %, 0 wrong answers

Branch `nikhil`, config `configs/pipeline_config_v7.yaml`. Run on the college HPC (H100), all 500 Pokhran
frames, 5 km simulated prior.

| | Points | Score | /60 | 0-300 m | 300-1000 m | 1000-2000 m | >= 2000 m | Wrong | Mean time |
|---|---|---|---|---|---|---|---|---|---|
| v6b (pipeline-v3) | 3296 | 65.9 % | 39.6 | 81.5 % | 72.0 % | 55.0 % | 29.1 % | 0 | 3.6 s |
| **v7** | **3781** | **75.6 %** | **45.4** | 85.9 % | 83.5 % | 68.9 % | 24.7 % | **0** | 3.1 s |

## Results by altitude (v7, finer bands; v6b score for comparison)

| Altitude | Frames | v7 score | v6b score | Answered | Median error | sigma | Answers within 1 sigma | Wrong |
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

Organisers' bands (v7): 0-300 m 85.9 %, 300-1000 m 83.5 %, 1000-2000 m 68.9 %, >= 2000 m 24.7 %.

## Where the 1219 lost points are now (v6b lost 1704)

| Cause | Frames | Points lost | v6b |
|---|---|---|---|
| Answered at 1-2 sigma (+6) | 130 | 520 | 776 |
| Answered at 2-4 sigma (+3) | 17 | 119 | 238 |
| Answered at 4-8 sigma (0) | 0 | 0 | 10 |
| **Precision total** | 147 | **639 (52 %)** | 1024 |
| Not answered: matcher found < 15 matching points at the right place | 42 | 420 | 530 |
| Not answered: a branch had the right place but was declined | 11 | 110 | 100 |
| Not answered: the right place was never among the candidates | 5 | 50 | 50 |
| **No-answer total** | 58 | **580 (48 %)** | 680 |
| Wrong answers (-20) | 0 | 0 | 0 |

Answers within 1 sigma: 295 of 442 (67 %; v6b 47 %). The remaining no-answers are mostly frames above
1500 m from the high-contrast flights, where the thermal image has little detail. Note: >= 2000 m is the one
band that did not improve (32 frames, all from a few flights); it is the next target.

## What changed (two settings in satwarp, both per image)

1. **Position from a camera-pose fit** (`pose_answer: p05_in`, new `src/geoloc/pose_refine.py`). satwarp's
   fit trusted the drone's pitch / roll; on Pokhran they are off by about 1 deg per frame (22 m at 1250 m).
   v7 fits the camera pose to satwarp's own matches. Gain: +342; answers within 1 sigma 47 % -> 64 %.
2. **1 px blur of the satellite render** (`render_blur_px: 1.0`). More matches between the thermal frame
   and the sharper satellite image. Gain: +143 more; 12 more frames answered.

## Why we think it is not Pokhran-specific

- No constants fitted to Pokhran: each image estimates its own pose from its own matches.
- Checked on map halves that share no ground (choose on one half, score on the other): gains on all four
  unseen halves, 0 wrong. A third candidate (3x upscale) failed this check and was dropped.
- Follows the PS rules: one image at a time, nothing shared between images, no extra time.

## Still open

- Timing on the Jetson: H100 times are far faster. Suggest running v7 on the Orin Nano 8 GB we got
  (config above) and with the official harness on the PC (midterm feedback point 1).
- Frames above 2000 m (32 frames) are the weakest band; a second-look matching pass is next.
- The container still holds the midterm pipeline; v7 needs packaging.

Details: `docs/POKHRAN_ANALYSIS.md`, `docs/TEAM_UPDATE_2026-11-27.md`.
