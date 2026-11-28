# v6b on Pokhran: where the points go (27 Nov 2026)

Run: HPC (H100), `pokhran_v6b_1127_0538_A` + `_B` (Set A = even rows, Set B = odd rows, seed 7, 5 km prior),
500 frames, 100-2017 m. Analysis: `scripts/analyze_run.py` (`runs/analysis_pokhran_v6b_1127_0538_AB/`).
A teammate's independent run (seeds 23-26, laptop) gave 3258 / 5000; the two agree.

## 1. Score

| | |
|---|---|
| Points | **3296 / 5000 (65.9 %)**, 39.6 / 60 |
| Answered | 432 (86.4 %), **0 wrong** |
| Time (H100; the Jetson is much slower) | mean 3.6 s, 95 % 9.2 s, max 24.8 s |

| Altitude band | Frames | Accuracy | Answered | Median error | sigma |
|---|---|---|---|---|---|
| 0-300 m | 110 | 81.5 % | 100 % | 6.9 m | 8.5 m |
| 300-1000 m | 199 | 72.0 % | 94.5 % | 13.2 m | 12.3 m |
| 1000-2000 m | 159 | 55.0 % | 76.7 % | 26.7 m | 22.0 m |
| >= 2000 m | 32 | 29.1 % | 37.5 % | 32.4 m | 30.9 m |

## 2. The 1704 lost points

| Cause | Frames | Points lost |
|---|---|---|
| Answered at 1-2 sigma (+6) | 194 | 776 |
| Answered at 2-4 sigma (+3) | 34 | 238 |
| Answered at 4-8 sigma (0) | 1 | 10 |
| **Precision total** | 229 | **1024 (60 %)** |
| Not answered, matcher found < 15 inliers at the truth | 58 | 580 |
| Not answered, a branch had the right place but was declined | 10 | 100 |
| **No-answer total** | 68 | **680 (40 %)** |

## 3. Findings

**F1. The coarse search is not the problem.** In 62 of the 68 unanswered frames a candidate lies within
1-3 % of the footprint from the truth (rank 0 in most) and satwarp verified it. The analysis label
`MISS_COARSE` (31 frames) is an artefact of its fixed 30 m radius at 16 m coarse resolution; these are
matcher failures. (To fix in `analyze_run.py`: radius relative to the footprint.)

**F2. The unanswered frames are one imaging condition, not altitude as such.** The thermal 1-99 % range is
bimodal. Group A (range < 1100, 304 frames, up to 1536 m): 97 % answered at every altitude, median 100+
inliers. Group B (range > 1100, 196 frames, up to 2017 m): 100 % answered below 700 m, then 59 / 54 / 40 /
38 % in 700-1000 / 1000-1500 / 1500-2000 / >= 2000 m, median 48 / 31 / 13 / 12 inliers. The thermal frames
of group B at height are low in detail (large soft structures); SuperPoint + LightGlue finds few keypoints
in common with the detailed satellite render.

**F3. Precision: the scatter grows with altitude like a per-frame tilt error.** Error of correct answers in
the drone frame (along / cross track), standard deviation: 6.6 / 4.6 m at 118 m, 9.0 / 9.4 m at 636 m,
17.7 / 14.1 m at 1250 m, 24 / 25 m above 1500 m: about sqrt(6^2 + (0.012 x altitude)^2), i.e. about 0.7 deg
of pitch / roll error per frame (the camera is not gimbal-stabilised; the similarity fit trusts the
metadata tilt). Share of answers within 1 sigma in group A: 73 % (0-300 m), 49 %, 30 %, 42 %, 12 % (1500-2000 m).

**F4. There is also a systematic offset, worth less than the scatter.** Mean error: along +5.7 m, cross
-7.2 m. Models fitted on one set and scored on the other (points gained over 3296, no new wrong answers):

| Correction | A->B | B->A | Total |
|---|---|---|---|
| fixed offset in the drone frame (2 numbers) | +63 | +99 | +162 |
| angle bias, offset proportional to altitude (2) | +71 | +98 | +169 |
| fixed + angle (4): +3.7 / -4.3 m and +0.15 / -0.22 deg | +123 | +112 | **+235** |
| + map shift east / north (6) | +193 | +186 | +379 |

After the 4-number correction 57 % of answers are within 1 sigma (now 47 %).

**F5. The camera calibration from Dahisar does not fit this camera.** Signed fit rotation: median -2.86 deg
(IQR -3.7 to -2.3, the same in every altitude band); fit scale 0.976. Implied yaw bias +1.86 deg (Dahisar:
-1.0), altitude scale 1.025 (Dahisar: 1.05). The intrinsics differ too (fx 202.4 vs 200.3). The similarity
fit absorbs yaw and scale about the nadir, so these do not shift the answer, but they cost matches and
coarse-search sharpness. Two cameras, two different boresights: constants fitted on one flight campaign
should not be expected to hold in the final.

**F6. v2 cannot fill the gap.** On the 68 unanswered frames v2's position is right 32 times and wrong 36
times; no threshold on its confidence or peak ratios fitted on Set A gives more than +16 points on Set B
without wrong answers. The v2-alone limit stays.

**F7. LightGlue kit: never answers on Pokhran** (ran on 83 frames, 0 accepted; above about 700 m its 1 m BEV
exceeds the 4 Mpx guard and it stops). satwarp gives 424 of 432 answers.

**F8. Time is not the limit.** Median 10 candidates verified, mean 3.6 s (H100).

## 4. Plan (measure first, then adopt; fit on Set A, confirm on Set B)

| # | Experiment | Targets | How |
|---|---|---|---|
| E1 | Per-frame camera pose from the inlier matches (position from the matches, tilt free or weakly tied to the metadata) recorded next to the current answer | F3 + F4 (up to 1024 points; no dataset constants) | record-only columns in the satwarp branch, one A + B run, compare offline |
| E2 | Matcher probe on the group B frames above 700 m at the true position: satellite blur matched to the thermal GSD, thermal upscale, keypoint count, inversion, CLAHE on / off | F2 (up to 580 points) | probe job: inliers at the truth vs at decoys for each variant |
| E3 | Yaw hypotheses at all altitudes and the high-altitude window indices (already built) | F5, robustness to an unknown boresight | config keys, A + B runs |
| E4 | Calibration constants refitted on Pokhran (F4, F5) | reference point only: shows what constants would give | config + JSON |

PS check: E1-E3 use one image at a time and no region-specific constants; E4 would be fixed constants
fitted on development data (allowed, but F5 says they may not transfer).

## 5. Round 2 results (27 Nov 2026, H100; runs `pokhran_r2_1127_1316_*`)

The record-only runs reproduce v6b exactly (Set A 1645, Set B 1651), so every difference below is the
experiment alone. A teammate's independent v6b run (seeds 23-26) shows the same precision pattern
(47 % of answers within 1 sigma, median error 1.04 sigma).

**E1, position from the camera-pose fit** (`scripts/pose_report.py`; chosen on Set A, confirmed on Set B):

| Variant | Set A | Set B | Wrong | Within 1 sigma (B) |
|---|---|---|---|---|
| current answer (similarity fit) | 1645 | 1651 | 0 | 47.0 % |
| `p05_in`: RANSAC inliers, tilt prior 0.5 deg | **+155** | **+183** | 0 | 63.5 % |
| `p05_w`: wider match set, prior 0.5 deg | +141 | +208 | 0 | 66.7 % |
| `free_in`: tilt free | +124 | +138 | 1 | 63.0 % |

Median error 13-15 m -> 10 m. Gains at 300-2000 m (300-700 m: 47 -> 71 % within 1 sigma); 0-300 m
unchanged; >= 2000 m (12 frames) -3 points. Fitted pose corrections (free): pitch median +0.46 deg
(10-90 %: -0.6 to +1.7), roll +0.67 (-0.4 to +1.4), yaw +2.9, scale 0.97: a per-frame tilt error of
about 1 deg on top of a small constant one, as F3 / F4 predicted. Losers: 19 frames, -72 points;
winners: 108 frames.

**E2, matcher variants** (`scripts/matcher_probe_alt.py`, 367 frames, accept emulated as >= 25 inliers
and >= 1.5 x the best decoy):

| Variant | Accepted (all) | Group B >= 700 m accepted / recovered | Fooled by a decoy | Below 700 m accepted |
|---|---|---|---|---|
| base (v6b) | 263 | 30 / 0 | 15 | 109 |
| `up3` (SuperPoint at 3x instead of 2x) | 277 | **43 / 12** | 10 | 110 |
| `blur1` (1 px render blur) | **281** | 40 / 4 | **9** | 111 |
| `src1_blur1` | 276 | 35 / 3 | 13 | 110 |
| `cal` (Pokhran boresight) | 270 | 33 / 0 | 10 | 110 |
| `blur3`, `up3_blur2`, `inv`, `plain_blur2` | 90-222 | worse | | worse |

Neither blur nor upscale alone closes the group-B gap (best 43 of 108 frames); they are worth a real
run. Inversion, plain normalisation and strong blur hurt.

## 6. Round 3 (decision-changing, `slurm/submit_round3.sh`)

`v7p` = v6b + `hybrid.satwarp.pose_answer: p05_in` (falls back to the similarity answer if the two differ
by more than max(3 sigma, 25 m)); `v7p_up3` = v7p + upscale 3; `v7p_blur1` = v7p + 1 px render blur.
Each on Set A + Set B, compared in one table with v6b. The pose fit is warmed up at start-up (the first
frame of the record run paid 3.7 s for the scipy import) and only the used variant is fitted (3 ms).

### Is the E1 gain Pokhran-specific? (map-block check, midterm feedback point 2)

Set A / B are alternate rows of the same flights, so neighbouring frames see the same ground. Choosing the
pose variant on one half of the map and scoring it on the other half (frames never cross):

| Chosen on | Variant | Gain on the unseen half | Wrong |
|---|---|---|---|
| west | p05_w | +172 | 0 |
| east | p05_in | +150 | 0 |
| south | p05_w | +83 | 0 |
| north | p05_in | +179 | 0 |

Every split gains, without wrong answers. The method has no dataset constants (one 0.5 deg prior width);
`free_in` (no prior at all) also gains +262. The Dahisar camera calibration is still applied before the fit
and is wrong for this camera (F5); the pose fit absorbs it per frame, which is the point.

## 7. Round 3 results: v7 (27 Nov 2026, runs `pokhran_r3_1127_1620_*`)

| Run | Points | Score | 0-300 | 300-1000 | 1000-2000 | >= 2000 | Answered | Wrong | Mean / max s |
|---|---|---|---|---|---|---|---|---|---|
| v6b | 3296 | 65.9 % | 81.5 | 72.0 | 55.0 | 29.1 | 432 | 0 | 3.6 / 24.8 |
| v7p (pose) | 3638 | 72.8 % | 83.2 | 82.0 | 63.1 | 27.5 | 432 | 0 | 3.6 / 25.3 |
| v7p + up3 | 3713 | 74.3 % | 84.4 | 82.1 | 66.4 | 30.3 | 441 | 0 | 3.4 / 23.6 |
| **v7p + blur1 = v7** | **3781** | **75.6 %** | 85.9 | 83.5 | 68.9 | 24.7 | 442 | 0 | 3.1 / 19.9 |

Map-half check against v7p (gain on each half): blur1 +123 / +20 / +44 / +99 (west / east / south / north);
up3 +117 / -42 / -36 / +111. blur1 is adopted, up3 is not. blur1 answers 12 frames v7p did not and loses
2. Weak spot: >= 2000 m drops to 24.7 % (32 frames, noisy). v7 = `configs/pipeline_config_v7.yaml`.
Note: job 102667 finished its benchmark and was killed (signal 9) in the analysis step; bench jobs now
request 96 GB.

## 8. Round 4 (high altitude, `slurm/submit_round4.sh`, configs in `configs/exp/`)

The v6 second-look pass (inverted image + 1.5x upscale on the first 5 candidates when satwarp declines) ran
on 71 v7 frames and produced 4 answers; the probe measured both inputs as harmful. The pass now accepts
`blur` and `src` per variant (render blur, satellite pyramid level). Candidates on top of v7: r4_novar (no
pass), r4_up3 (3x), r4_up3src1 (3x + 1 source px, 4 s), r4_win (window indices up to 4650 m, E3).
Tested locally: with the main pass forced to fail, the 3x variant found the true place (158 inliers, 12.7 m)
and the matcher state was restored.

### Round 4 results (28 Nov 2026, runs `pokhran_r4_1127_1912_*`)

| Run | Points | vs v7 | Map halves (W / E / S / N) | Answered | Wrong |
|---|---|---|---|---|---|
| v7 | 3781 | | | 442 | 0 |
| r4_novar (no second look) | 3761 | -20 | -20 / 0 / -3 / -17 | 439 | 0 |
| r4_up3 | 3791 | +10 | +10 / 0 / -3 / +13 | 442 | 0 |
| r4_up3src1 | 3797 | +16 | +16 / 0 / -3 / +19 | 443 | 0 |
| **r4_win = v7.1** | **3813** | **+32** | +32 / 0 / 0 / +32 | 445 | 0 |

Only 4-8 frames change per run (runs are deterministic: 0 changes below 300 m). v7.1 adopted; the existing
second look is kept (worth +20); 3x second-look variants not adopted (lose on the south half). Conclusion:
matcher settings are exhausted for the 42 hard frames; a different matcher is needed (dense matcher probe).
