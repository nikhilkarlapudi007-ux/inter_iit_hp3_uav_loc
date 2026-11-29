# The pipeline (v7.7), explained in full, with every change and result since 29 Nov

Team document, 29 Nov 2026, branch `nikhil`. Config: `configs/pipeline_config_v7_7.yaml`.
Builds on [PIPELINE_v7.md](PIPELINE_v7.md) (v7.1). Running log of every round: [CHANGES_AND_RESULTS.md](CHANGES_AND_RESULTS.md).
Jetson run instructions: [JETSON_TIMING.md](JETSON_TIMING.md).

All numbers below are on **Pokhran** (500 frames, 100-2017 m, Set A = even rows, Set B = odd rows, seed 7), which
is the same satellite product as the final map (CartoSat-3 PAN, 0.28 m, orthorectified; organisers, 29 Nov).
"H100" = our development GPU. "Jetson speed" = the H100 with the pipeline clock running 4.5x fast
(`--clock-scale 4.5`), which reproduces a real Jetson Orin Nano run (section 5.1). Every run uses the 30 s plan
unless it says "no time limit". 0 wrong answers in every Pokhran run listed here.

---

## 0. In short

| | v7.1 (28 Nov) | **v7.7 (current)** |
|---|---|---|
| Pokhran by day, H100 | 3813 / 5000 (76.3 %) | **3857 (77.1 %)** |
| Pokhran by day, **Jetson speed** | not measured | **3804 (76.1 %)** |
| Pokhran by day, H100, **held-out priors (seed 23)** | not measured | **3832 (76.6 %)**, 0 wrong |
| Pokhran at night (inverted thermal), Set A, Jetson speed | not measured | **1686 / 2500** (v7.6: 1611) |
| Ground 15 % above take-off (altitude x1.15), Set B, H100 | v7.3: 1701, **2 wrong** | v7.6: **1864, 0 wrong** |
| >= 2000 m band, H100 | 26.9 % | **35.6 %** |
| Frames over 30 s at Jetson speed | not measured | only the first frame of a run (GPU warm-up; the container warms up before `READY`) |
| Container (serve protocol, kit `score.py`) | midterm pipeline | **v7.7 packaged and tested: 1934 on Set B = benchmark** |

What changed, in one line each (details in section 3):
1. **v7.2** - the 1 px render blur is scaled by how much the satellite is shrunk into the render (no blur for low
   frames, where it only removed detail).
2. **v7.3** - v2 may answer alone only below 200 m (both of its wrong answers were at 350 m).
3. **Time limit switch** - the branch default is "no time limit" (for experiments); our benchmarks and the
   container keep the 30 s plan.
4. **v7.5** - the coarse search also tries the altitude x0.87 and x1.15 (terrain); v2's last step respects its
   deadline; answers resting on v2 need >= 12 satwarp inliers.
5. **v7.6** - the second look first tries the thermal frame with local contrast normalisation (`lcn`).
6. **v7.7** - per-image polarity check: the frame is matched as received and inverted on the top 2 candidates,
   and the whole pass uses whichever matches clearly better (only when >= 8 s are left).

---

## 1. The problem in the pipeline's terms

- **Input**: one 320 x 256 16-bit thermal frame, its metadata row (altitude above take-off, yaw / pitch / roll,
  camera intrinsics and distortion, ground height of the take-off point, a position prior up to 5 km off), and a
  satellite map prepared in advance.
- **Output**: latitude / longitude of the drone (the ground point below it), or `no_match`.
- **Score**: sigma = sqrt(8^2 + (3 x max(altitude, 100) / focal length)^2), about 8 m at 100 m, 17 m at 1000 m,
  45 m at 3000 m. +10 / +6 / +3 / 0 within 1 / 2 / 4 / 8 sigma, **-20 beyond 8 sigma**, 0 for `no_match`.
  One wrong answer cancels two perfect ones, so every answer is verified and declining is normal.
- **Time**: 30 s per image on a Jetson Orin NX 16 GB at 15 W (later than 30 s = `no_match`). Our plan uses 25 s.
- **Final data**: 100-3000 m, day and night, about 100 x 100 km of CartoSat-3 PAN (1 band, 0.28 m, 11-bit,
  orthorectified with CartoDEM 10 m, UTM 43N). Unseen region and flights.

---

## 2. One frame, step by step (v7.7)

```
frame + metadata
 |- 2.1 Prepare           16 -> 8 bit, undistort, camera model from the metadata
 |- 2.2 Coarse search     CFOG + FFT over the whole 5 km disc, 3 altitude scales     (v7.5)  -> up to 300 peaks
 |- 2.3 Candidate list    re-rank with Swin + DINOv2 window similarity                       -> up to 100 candidates
 |- 2.4 satwarp           polarity check (v7.7), render + SuperPoint + LightGlue, RANSAC    -.
 |- 2.5 LightGlue tiles   kit tile matcher (low altitude only)                               | first branch
 |- 2.6 satwarp rescue    shifted re-checks + second look: lcn (v7.6), other polarity, 1.5x  | that accepts
 |- 2.7 v2                fine CFOG correlation, last fallback (time-checked, v7.5)        -' answers
 |- 2.8 Decide            first confident branch, or two branches agreeing (v2 needs satwarp >= 12 inliers)
 '- 2.9 Position          camera-pose fit of the winning matches
```

Time per frame at Jetson speed (v7.7, day, 30 s plan): 0-300 m 18.7 s, 300-1000 m 13.5 s, 1000-2000 m 13.5 s,
>= 2000 m 19.3 s; mean 15.0 s, p95 24.9 s.

### 2.1 Prepare
The 16-bit frame is stretched to 8 bit (1-99 % percentiles, bilateral filter, CLAHE), undistorted with the camera
coefficients, and mapped to the ground with the altitude and attitude (body-to-NED rotation, camera pointing
down). A fixed calibration file (`weights/camera_calibration.json`, fitted on the first dataset) is applied; it is
not right for Pokhran's camera, and the per-frame pose fit (2.9) absorbs that.

### 2.2 Coarse search (v7.5: three altitude scales)
The frame projected to the ground is described with CFOG (edge strength in 9 directions; it ignores whether an
edge is hot or cold, so it survives day / night contrast flips) and correlated by FFT against the whole 5 km disc
at 2 m (4 / 8 / 16 m at altitude). Below 200 m the yaw is also tried at -4 / +4 deg.
**v7.5**: the template is also made at altitude x0.87 and x1.15 (yaw 0 only), because the altitude is measured
above the take-off point, not above the ground: over a hill the image scale is wrong and the single-scale search
missed the truth (section 4.2). The extra-scale peaks feed satwarp's candidate list only; the tile ranking, v2 and
the confidence gates keep the single-scale list they were fitted on.

### 2.3 Candidate list
A small logistic re-ranker orders the peaks by CFOG score, Swin-Tiny and DINOv2 window similarity (both pretrained,
not trained on our data; window sizes follow the camera footprint up to 4.65 km).

### 2.4 satwarp, the main checker (v7.7: polarity check)
For each candidate in order: render the 0.5 m satellite map as the drone camera would see it from there; detect
SuperPoint keypoints on both images (2x upscale, 1024 each); pair them with MINIMA-LightGlue (trained for
cross-modal matching); fit a similarity (shift, scale, rotation) with RANSAC in ground metres.
- **Render blur (v7.2)**: the render is blurred by up to 1 px, scaled by how much the satellite is shrunk into it
  (r = frame ground pixel / satellite pixel; 0 at r <= 1, full at r >= 2). Low frames see the map at about its own
  resolution, where the blur only removed real detail.
- **Polarity check (v7.7)**: before the main loop, the top 2 candidates are verified with the frame as received and
  with the frame inverted. If the inverted frame gives >= 15 inliers and >= 1.5x the other, the whole pass uses it.
  It runs only when >= 8 s of satwarp's budget are left (on slow hardware it would otherwise push frames past the
  deadline). The two checked fits are reused, so the cost is about 2 extra matches. Day frames practically never
  switch (0 of 249 on Set A); 61 of 242 night frames did.
- **Accept rule**: the best geometry-OK fit needs **>= 25 inliers and >= 1.5x the best fit at any other place**
  (farther than max(3 sigma, 25 m)). A "dominant" fit may have up to 20 deg rotation if it has >= 60 inliers and
  >= 4x every rival. Early stop when a fit is clearly strong; at most 40 candidates (100 below 600 m footprint).

### 2.5 LightGlue tile branch
The kit's tile matcher on 800 m map tiles with its own gate (>= 9 inliers + a logistic review). On Pokhran it
never answers (0 of 452 answers in v7.6); above about 700 m its ground image would exceed 4 Mpx and a size guard
stops it at once ("BEV exceeds 4M pixels" in the logs - harmless, also on the H100). It costs ~1.7 s per frame
below 300 m on the H100 (~8 s on the Jetson): a candidate for removal once a second final-type dataset can confirm
it is useless there too.

### 2.6 satwarp rescue (second look; v7.6 + v7.7)
Only when nothing was accepted: (1) the 3 strongest fits re-checked at 4 m shifts; (2) the first 5 candidates
re-checked with other inputs, in this order:
1. **`lcn` (v7.6)**: the thermal frame with local contrast normalisation before the 8-bit step (each pixel against
   its neighbourhood's mean and spread, in floating point). The normal 8-bit step squashes the soft detail of
   wide-range frames (hot spots) before any local contrast is applied.
2. **the other polarity** (inverted relative to what the main pass used - v7.7 makes this relative),
3. **1.5x upscale**.
All fits are pooled and the accept rule is applied again. Budget: 2.5 s + 3 s (v7.6: +1 s for lcn).

### 2.7 v2 (fallback)
Fine CFOG correlation at the coarse peaks with its own confidence gate. **v7.3**: may answer alone only below
200 m. **v7.5**: its final refinement stops 1 s after its budget (`refine_grace_s`), so it can no longer run past
the frame's deadline (it did at 1500-2000 m on slow hardware).

### 2.8 Decide
The first branch (in order satwarp, LightGlue tiles, v2) whose gate accepts answers. Else two branches within
max(3 sigma, 25 m) of each other answer together. **v7.5**: any answer resting on v2 (alone or agreeing) needs
satwarp's best fit to have **>= 12 inliers** - under altitude errors v2's gate was fooled, always with 5-11
satwarp inliers. Else `no_match`.

### 2.9 Position (camera-pose fit, v7)
satwarp's similarity fit trusts the metadata pitch and roll, which are off by about 1 deg per frame (22 m at
1250 m). The camera model (nadir, height scale, yaw, pitch, roll) is fitted to the winning inlier matches by
robust least squares with a 0.5 deg prior on tilt; if it moves the answer by more than max(3 sigma, 25 m), the
similarity answer is kept. ~3 ms.

### Configuration keys added since v7.1 (all off when missing)

| Key | Where | Value in v7.7 | Version |
|---|---|---|---|
| `satwarp.render_blur_ramp` | hybrid | [1.0, 2.0] | v7.2 |
| `v2_alone_max_alt_m` | hybrid | 200 (was 370) | v7.3 |
| `time_limit` | online | `false` in the config; the container forces `true`; our HPC benchmarks pass `--time-limit` | 29 Nov |
| `coarse_alt_scales` | localizer | [0.87, 1.0, 1.15] (was [1.0]) | v7.5 |
| `coarse_scales_yaw0_only` | localizer | true | v7.5 |
| `refine_grace_s` | localizer | 1.0 | v7.5 |
| `v2_min_sw_inliers` | hybrid | 12 | v7.5 |
| `satwarp.rescue.variants[].prep` | hybrid | `lcn` first | v7.6 |
| `satwarp.rescue.variant_max_time_s` | hybrid | 3.0 (was 2.0) | v7.6 |
| `satwarp.polarity_check` | hybrid | {top: 2, ratio: 1.5, min_inliers: 15, min_time_s: 8} | v7.7 |

---

## 3. Every change after the 30 s limit was switched back on (29 Nov)

**Time limit.** On Nikhil's request the branch default became "no time limit" (`online.time_limit`, flag
`--time-limit`), so teammates can see what each stage could do with unlimited time. To keep our numbers comparable,
every HPC benchmark passes `--time-limit` unless `TIME_LIMIT=0` (`slurm/workers/bench_body.sh`), and the container
forces the 30 s plan (`deploy/runtime_config.py`). Every result in this document has the limit on unless stated.
v7.2 and v7.3 were made just before; they are listed in section 0 and the key table.

### 3.1 Two stress tests for risks Pokhran cannot show (round 9)
Pokhran is flat and our GPU is fast. Two options were added to `scripts/dev_benchmark.py`:
- `--clock-scale K`: the pipeline's clock runs K x fast, so every budget behaves as on hardware K x slower.
- `--alt-scale F`: the pipeline sees altitude x F (ground (1 - F) x altitude above or below take-off); scoring
  uses the true altitude.

v7.3 results (Set A + B): normal 3804; **6x slow clock 3705 (-2.6 %)**; **12x slow clock 3128 (-18 %)**, low frames
85 -> 42 %; **altitude x0.85 3433 (-10 %, 1 wrong)**, **x1.15 3334 (-12 %, 2 wrong)**. Under altitude errors the
coarse search missed the truth (lost points from "truth never found": 60 -> 670-700) while satwarp measured the
scale error correctly (fitted scale 1.14 / 0.85) - the coarse search was the weak stage.

### 3.2 Multi-scale coarse search, v2 time check, v2 safety rule -> v7.5 (rounds 11-12)
- **Three altitude scales on the full yaw grid** (round 11): normal +35, altitude x0.85 **+336**, x1.15 **+290**,
  but the coarse search took twice as long and a 6x slow clock lost 407 points (37 frames past 30 s).
- **Scales on the nominal yaw only** (5 templates below 200 m instead of 9) kept the gain at about half the cost:
  normal Set A 1918 (= full grid), x0.85 1880, 6x clock 1807 (full grid 1646).
- **v2 refinement time check**: v2's last step refined 6 places x 9 templates without looking at the clock.
- **v2 safety rule**: every wrong answer under altitude errors rested on v2 with 5-11 satwarp inliers. Requiring
  >= 12 removed all of them and cost 0-10 points per normal set (scored offline on every run, then confirmed).
- **v7.5 result**: normal 3823 (v7.3 3804); x1.15 Set B **1845, 0 wrong** (v7.3 1701, 2 wrong); 6x clock 1807 + 1871
  (v7.3 1832 + 1873) with fewer frames past 30 s.

### 3.3 Teammate's MIND pass (round 10)
The `pipeline-v3` branch (teammate's v8: a separate MIND-descriptor search below 200 m) was merged cleanly and the
map build learned to make its cache. On v7.3 it changed **nothing** (Pokhran 3804 = 3804, old Dahisar 4758 = 4758):
v7.x already answers the low frames it was designed for. It stays available behind `hybrid.mind_pass`, off.

### 3.4 Local-contrast thermal input as a second look -> v7.6 (round 13)
The frames missed above 1000 m are wide-range thermal frames (16-bit range ~1500 vs ~720 counts, lower sharpness):
the kit's 8-bit step leaves ~6 counts per grey level, so their soft detail is gone before CLAHE. Probe of two
per-image alternatives (all 191 frames >= 1000 m, at the truth and at the strongest wrong places):
- as a **replacement** for the 8-bit step: no gain (lcn +13 / -9 frames, CLAHE-on-16-bit +7 / -6);
- as a **second look**: lcn is accepted at the truth on **8 of the 45 frames v7.5 left unanswered** (current: 1),
  fooled 0 times.

v7.6 (lcn first in the second look): **3857** (+34; only 6 frames changed, all recovered at 1859-2017 m; >= 2000 m
28.1 -> 35.6 %); 6x clock 1852 + 1871, 0 frames > 30 s; altitude x1.15 Set B **1864**, 0 wrong.

### 3.5 Per-image polarity check -> v7.7 (rounds 15-16)
Night probe (all 500 frames inverted; accept >= 25 inliers and >= 1.5x): frame as received 354 accepted, **flipped
back 421**, 0 fooled. The main pass used the frame as received; the flip was only a second look on 5 candidates.
Also 60 of 249 **day** frames match better inverted (up to 14x): polarity is a property of the image, not of the
time of day, so the check decides per image.
- First version (top 3, always on): night +52 (3577 vs 3525), day unchanged, but **6x clock -153** (extra query and
  verifies pushed frames past the deadline). Not adopted.
- **v7.7 (top 2, only with >= 8 s left)**: at Jetson speed day Set A **1891** (v7.6 1875), Set B **1913**; night Set A
  **1686** (v7.6 **1611**); H100 night Set B **1809** (v7.6 1772); 0 wrong. Adopted.

What the polarity check cannot fix: the rest of the night gap is the same hard frames as by day - 26 night frames
at 774-2016 m have **0 inliers at the truth with every input** (as received, inverted, lcn, lcn + inverted).

### 3.6 Container packaging (deploy/)
- **Bug found and fixed**: the container's config writer still used the midterm model file names; a v7 container
  would not have found `confidence_model_v3.json`, `rerank_model_v4_cheap.json`, `dinov2_vits14.pth` and others.
  `deploy/runtime_config.py` now maps every `weights/...` path to `/data/models` and every map path to
  `/data/preprocess`, and forces the 30 s plan.
- `deploy/build_team_folder.sh <config> <out>` builds the whole team folder (code + models, ~290 MB).
- `scripts/serve_test.py` runs `code/run serve` exactly through the serve protocol (one image in the folder at a
  time, no truth columns, 30 s / 60 s rules) and scores with the kit's `score.py`; it resumes after a node kill.
- Results, each equal to its benchmark: v7.3 Set A **1884**, v7.5 Set B **1915**, v7.6 Set A **1923**, v7.7 Set B
  **1934**; start-up 23-30 s (limit ~10 min); no frame over 30 s.

### 3.7 Tools and operations
| Tool | What it does |
|---|---|
| `--clock-scale`, `--alt-scale` (`scripts/dev_benchmark.py`) | slow-hardware and terrain stress tests |
| `scripts/matcher_probe_alt.py` (+ `--frames`, variants `blur1_ramp`, `clahe16_blur1`, `lcn_blur1`, `inv_blur1`, `lcn_inv_blur1`) | matches at the truth / near it / at the strongest wrong places, per input variant |
| `scripts/jetson_timing.sh` + `docs/JETSON_TIMING.md` | one-command Jetson run (no limit, or `TIME_LIMIT=1`), tegrastats memory / power, summary |
| `slurm/resume_killed.sh <prefix>` (`DRY=1` to list) | resubmits runs the cluster killed (when one of our jobs ends on a node, our others there die) |
| `slurm/workers/serve_test.sbatch`, `build_mind_cache.sbatch` | container test, MIND cache for old maps |
| band passing fix in the map-build jobs | `sbatch --export` split `BANDS=1,2,3` on commas (only band 1 reached the job) |

---

## 4. Results in detail

### 4.1 Versions, H100, Pokhran by day (Set A + B, 500 frames)

| Version | Points | Score | /60 | 0-300 m | 300-1000 | 1000-2000 | >= 2000 | Answered | Wrong |
|---|---|---|---|---|---|---|---|---|---|
| v6b (team baseline) | 3296 | 65.9 % | 39.6 | 81.5 | 72.0 | 55.0 | 29.1 | 432 | 0 |
| v7.1 | 3813 | 76.3 % | 45.8 | 85.9 | 83.5 | 70.5 | 26.9 | 445 | 0 |
| v7.3 | 3804 | 76.1 % | 45.6 | 85.1 | 83.5 | 70.5 | 26.9 | 445 | 0 |
| v7.5 | 3823 | 76.5 % | 45.9 | 85.0 | 85.0 | 69.6 | 28.1 | 446 | 0 |
| v7.6 | 3857 | 77.1 % | 46.3 | 85.0 | 85.0 | 70.2 | 35.6 | 452 | 0 |
| **v7.7** | **= v7.6 by day** (Set A 1923 = 1923; 0 of 249 frames switch polarity; v7.7 Set B container test 1934 = v7.6) | | | | | | | | 0 |

### 4.2 At Jetson speed (clock x4.5 = real Orin Nano, 30 s plan)

| | Points | 0-300 m | 300-1000 | 1000-2000 | >= 2000 | Mean / p95 time | Wrong |
|---|---|---|---|---|---|---|---|
| v7.6, day, Set A | 1875 / 2500 (75.0 %) | 80.7 | 85.7 | 65.8 | 36.4 | 14.6 / 24.9 s | 0 |
| **v7.7, day, Set A + B** | **3804 / 5000 (76.1 %)** | 83.9 | 84.2 | 68.9 | 34.4 | 15.0 / 24.9 s | 0 |
| v7.6, night, Set A | 1611 / 2500 (64.4 %) | 75.5 | 77.6 | 49.7 | 22.9 | 15.7 / 24.9 s | 0 |
| **v7.7, night, Set A** | **1686 / 2500 (67.4 %)** | 81.2 | 78.6 | 53.5 | 22.9 | 15.5 / 24.9 s | 0 |

The only frames over 30 s in these runs are the first frame of each run (GPU warm-up, 43-56 s); the container runs
a warm-up frame before `READY`, so in the final there are none. Day at Jetson speed is 1.4 % below the H100.

### 4.3 Stress tests (H100)

| Test | v7.3 | v7.5 | v7.6 | v7.7 |
|---|---|---|---|---|
| Altitude x0.85 (ground 15 % above take-off), Set A | 1701, 1 wrong | **1880, 0 wrong** | | |
| Altitude x1.15, Set B | 1701, **2 wrong** | 1845, 0 wrong | **1864, 0 wrong** | |
| 6x slow clock, Set A / Set B | 1832 / 1873 | 1807 / 1871 | **1852 / 1871** | 1829 (Set A) |
| 12x slow clock, Set A + B (v7.3) | 3128 (-18 %) | | | |

### 4.4 Night proxy (every thermal frame brightness-inverted)

| | Set A | Set B | Total | Wrong |
|---|---|---|---|---|
| v7.1, H100 | 1784 | 1777 | 3561 (71.2 %) | 0 |
| v7.5 / v7.6, H100 | 1753 | 1772 | 3525 (70.5 %) | 0 |
| v7.7, H100 | (first version 1768) | **1809** | | 0 |
| v7.6, Jetson speed | 1611 | | | 0 |
| **v7.7, Jetson speed** | **1686** | | | 0 |

### 4.5 The Jetson itself (team run, Orin Nano 8 GB, 15 W, v7.6, no time limit, 50 frames)

| | Real Orin Nano | H100, clock x4.5 | H100 |
|---|---|---|---|
| Score (no limit) | 363 / 500 | 364 / 500 | 364 / 500 |
| Mean / median / p95 time | 17.1 / 12.5 / 36.5 s | 17.0 / 13.0 / 36.4 s | 4.1 / 3.3 / 8.1 s |
| Frames > 30 s (no limit) | 9 | 8 | 0 |
| Mean time 0-300 m / >= 2000 m | 20.1 / 27.8 s | 20.9 / 28.1 s | 5.2 / 6.1 s |
| Peak RAM (whole device) | **4.2 / 7.6 GB** | | |
| Power (VDD_IN) | mean 8.0 W, max 10.8 W | | |

So the Nano is ~4.5x slower than the H100, our emulator reproduces it, memory is not a concern (the final NX has
16 GB), and the final Orin NX 16 GB should be faster than the Nano.

### 4.6 Second region (old Dahisar upload, Airbus Pleiades Neo, 100-351 m)
Not the final product, so a generalisation check only. RGB-mean map, Set A + B: v7.1 4686 (2 wrong) -> v7.2 4758
(0 wrong); RGB+NIR v7.2 4730 (1 wrong, v2 alone at 350 m) -> 4750 (0 wrong) with the v7.3 rule. The teammate's
MIND pass: no change. A new Dahisar upload (CartoSat, final product) is pending.

---

## 5. What was tried and rejected (with the data)

| Idea | Result | Why rejected |
|---|---|---|
| MINIMA-RoMa dense matcher (second look) | fooled by wrong places 124 times vs 9 (13-46 even with geometry checks) | dense matches everywhere |
| No render blur | Pokhran -177 | the blur helps at altitude |
| NIR band alone (Airbus) | 3 wrong | moot now (final map is 1-band PAN) |
| Precision round on Pokhran | offsets change per flight leg (+10-12 m East on some legs, +1-3 m on others); Dahisar 99 % within 1 sigma | Pokhran ground-truth / GPS noise, not ours |
| Answering from coarse-search agreement | top peak right on only 51 % of unanswered frames | unsafe |
| Full yaw x scale coarse grid | 6x clock -407 | too slow; nominal-yaw version kept |
| MIND pass (teammate's v8) | no change | nothing left for it below 200 m |
| lcn / CLAHE-16 as the main 8-bit step | +13 / -9, +7 / -6 frames | only useful as a second look |
| Polarity check without a time guard | 6x clock -153 | guarded version adopted |
| Looser polarity switch (1.2x) | would flip 84 night / 2 day frames | the remaining night failures have 0 inliers with every input |

---

## 6. Where points are still lost (v7.6 = v7.7 by day, H100, 1143 of 5000)

| Cause | Points | Where | Can we fix it? |
|---|---|---|---|
| Answers at 2-8 sigma (precision: 2 sigma 548, 4 sigma 105, 8 sigma 10) | 663 | all altitudes | mostly Pokhran's own truth / GPS offsets (per flight leg) |
| Matcher fails or is too weak on soft wide-range frames (230 + 40) | 270 | mostly 1000-2017 m | only a matcher trained on thermal-satellite pairs (stretch) |
| Declined although a branch was right | 130 | | rules tuned for 0 wrong; loosening risks -20s |
| Truth never a candidate (coarse search 50, re-ranking 30) | 80 | | |
| Wrong answers | 0 | | |

At night the matcher-failure loss is ~170 points larger (same soft frames, more of them).

---

## 7. Open risks and what is pending

| Item | Status |
|---|---|
| Jetson run with the 30 s plan on (`TIME_LIMIT=1`, v7.7) | team (the emulator predicts 3804 by day) |
| Docker arm64 image + official harness on the Jetson / x86 twin | team; the main remaining submission risk |
| Second final-type dataset (new Dahisar, CartoSat) | upload pending; also decides whether the LightGlue tile branch can be dropped (~8 s per low frame on the Jetson) |
| Held-out priors | **done: seed 23 = 3832 / 5000 (76.6 %), 0 wrong** (seed 7: 3857) |
| 100 x 100 km map preparation (~6.5 h on the HPC, ~65 GB) | to time once before the release |
| 2000-3000 m (Pokhran stops at 2017 m), real night, hilly terrain | covered by stress tests only |

---

## 8. How to run

```bash
# map (offline)
python scripts/geolocate.py prepare --reference-dir <satellite folder> --work-dir maps/<name> --config configs/pipeline_config_v7_7.yaml
# benchmark with the 30 s plan (add --clock-scale 4.5 for Jetson speed, --invert-thermal for the night proxy)
python scripts/dev_benchmark.py --config configs/pipeline_config_v7_7.yaml --reference-dir maps/<name> \
    --images-dir <images> --metadata <images>/metadata.csv --seed 7 --time-limit --out dump/run.csv
# submission folder and serve-protocol test
bash deploy/build_team_folder.sh configs/pipeline_config_v7_7.yaml out/team
python scripts/serve_test.py --team out/team --preprocess maps/<name> --images <images> \
    --metadata <images>/metadata.csv --priors-from dump/run.csv --out out/serve
```

HPC jobs: `docs/HPC_RUNBOOK.md` (`slurm/submit_round*.sh`, `slurm/workers/*.sbatch`, `slurm/resume_killed.sh`).
