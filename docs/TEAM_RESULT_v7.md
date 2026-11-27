# v7 on Pokhran: 65.9 % -> 75.6 %, 0 wrong answers

Branch `nikhil`, config `configs/pipeline_config_v7.yaml`. Run on the college HPC (H100), all 500 Pokhran
frames, 5 km simulated prior.

| | Points | Score | /60 | 0-300 m | 300-1000 m | 1000-2000 m | >= 2000 m | Wrong | Mean time |
|---|---|---|---|---|---|---|---|---|---|
| v6b (pipeline-v3) | 3296 | 65.9 % | 39.6 | 81.5 % | 72.0 % | 55.0 % | 29.1 % | 0 | 3.6 s |
| **v7** | **3781** | **75.6 %** | **45.4** | 85.9 % | 83.5 % | 68.9 % | 24.7 % | **0** | 3.1 s |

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
