# Team update, 27 Nov 2026: v6b on Pokhran, and a confirmed +6.9 % fix

Branch `nikhil` (based on `pipeline-v3`). Full details: `docs/POKHRAN_ANALYSIS.md`.

## 1. v6b on the new Pokhran data

Run on the college HPC (H100), all 500 frames, 5 km simulated prior. It matches the independent laptop
run (seeds 23-26: 3258).

| | Value |
|---|---|
| Score | **3296 / 5000 (65.9 %)**, 39.6 / 60 |
| Answered / wrong | 432 / **0** |
| 0-300 m / 300-1000 / 1000-2000 / >= 2000 m | 81.5 / 72.0 / 55.0 / 29.1 % |

## 2. Where the 1704 lost points go

- **60 %: answers that are right but not precise enough** (+6 or +3 instead of +10). Only 47 % of answers
  land within 1 sigma.
- **40 %: frames not answered**, almost all above 700 m and all from one imaging condition (high thermal
  contrast, soft low-detail frames). The coarse search does find the right place (it is the first candidate
  in most of these frames); the matcher sees too few common points there.
- The coarse search and the reject step are fine: 0 wrong answers in 500.

## 3. Cause of the precision loss, and the fix

satwarp's fit corrects position, scale and rotation, but takes pitch and roll from the metadata. The
camera is not gimbal-stabilised: fitting the full camera pose to the same matches shows the tilt reading is
off by about **1 deg per frame** (pitch +0.5, roll +0.7 on average). At 1250 m, 1 deg = 22 m.

**Fix (E1)**: compute the position from a camera-pose fit of satwarp's own inlier matches (nadir, height
scale, yaw, pitch, roll; tilt loosely tied to the metadata, 0.5 deg). Per image, no dataset constants, no
information shared between images (PS rules).

| | Set A | Set B | Wrong | Answers within 1 sigma |
|---|---|---|---|---|
| v6b | 1645 | 1651 | 0 | 47 % |
| v6b + pose fit (estimated) | **+155** | **+183** | 0 | 64 % |

The setting was chosen on Set A and confirmed on Set B. Because A / B are alternate rows of the same
flights (midterm feedback), it was also checked on map halves that share no ground: +83 to +179 on each
unseen half, 0 wrong.

**Confirmed** in a real run (round 3, `pokhran_r3_1127_1620_v7p`, decisions made with the fix on):

| | Points | Score | 0-300 m | 300-1000 m | 1000-2000 m | >= 2000 m | Wrong | Mean time (H100) |
|---|---|---|---|---|---|---|---|---|
| v6b | 3296 | 65.9 % | 81.5 % | 72.0 % | 55.0 % | 29.1 % | 0 | 3.6 s |
| **v7p** | **3638** | **72.8 %** | 83.2 % | 82.0 % | 63.1 % | 27.5 % | **0** | 3.6 s |

**+342 points (+6.9 %), 0 wrong, no extra time.** 43.7 / 60 on the organisers' scale (v6b: 39.6). Same frames
answered (432); only the positions changed: 64 % within 1 sigma (was 47 %). Config key:
`hybrid.satwarp.pose_answer: p05_in` (unset = v6b).

## 4. Also found

- The Dahisar camera calibration (yaw -1 deg, height x1.05) is wrong for the Pokhran camera (the fits show
  yaw +1.9 deg, height x1.025). Fixed constants fitted on one flight campaign may not hold in the final;
  per-image estimation (above) avoids depending on them.
- Matcher variants at the true position (E2): SuperPoint at 3x upscale recovers 12 of 108 failing
  high-altitude frames; a 1 px satellite blur gives the most matches. Both are being tested in round 3.
- Dead ends (measured): v2 cannot safely answer the failing frames (32 right, 36 wrong); LightGlue kit
  never answers on Pokhran; thermal inversion and strong blur hurt.

## 5. Next

1. Round 3: the 3x-upscale and blur variants are still running; then pick v7.
2. A second matching attempt with other matcher settings when nothing was accepted (uses spare time).
3. Timing and memory in the official harness with the x86 twin of the Jetson image (midterm feedback):
   HPC times are far faster than the Orin NX.
4. 100 x 100 km map sizing: Pokhran (54.8 x 52 km) took 1 h 50 min and ~20 GB to prepare.
5. Package the winner in the container (it still holds the midterm pipeline).
