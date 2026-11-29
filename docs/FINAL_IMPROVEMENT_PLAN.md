# Final improvement plan: analysis of v7.7 and everything worth trying (for the team merge)

30 Nov 2026, branch `nikhil`. Written for whoever merges the team pipelines (people or Claude): what v7.7 still
loses and why, what we measured, and a ranked list of what to try next, each with the expected gain, the cost, the
risk, how to test it and where it lives in the code.
Background: [PIPELINE_v7_7.md](PIPELINE_v7_7.md) (how v7.7 works, every change and result),
[MERGE_NOTES_nikhil.md](MERGE_NOTES_nikhil.md) (keys and files), [CHANGES_AND_RESULTS.md](CHANGES_AND_RESULTS.md) (log).

All numbers: Pokhran (same satellite product as the final), 500 frames, 30 s plan on, 0 wrong answers in every run.
"Jetson speed" = H100 with `--clock-scale 4.5`, validated against a real Orin Nano run (same answers, times within ~1 s).

---

## 1. Where v7.7 loses points (analysis of the existing runs)

### 1.1 By cause and altitude

| Cause (points lost) | Day, H100, seed 7 | Day, H100, seed 23 | Day, Jetson speed | Night, Jetson speed (Set A only) |
|---|---|---|---|---|
| Answer at 1-2 sigma (`OK_2SIG`) | 548 | 544 | 524 | 268 |
| Answer at 2-8 sigma (`OK_4SIG`, `IMPRECISE`) | 115 | 154 | 112 | 56 |
| Matcher fails at the right place (`MATCH_FAIL`, `MATCH_WEAK`) | 270 | 330 | 310 | 310 |
| Right fit found but declined (`DECLINED_*`) | 130 | 70 | 70 | 100 |
| Right place never a candidate (`MISS_COARSE`, `MISS_RERANK`) | 80 | 70 | 140 | 60 |
| Right candidate not reached in time (`MISS_NOT_REACHED`) | 0 | 0 | **40** | 20 |
| **Total lost / points** | 1143 / **3857** | 1168 / **3832** | 1196 / **3804** | 814 / **1686** (of 2500) |

By altitude (day, H100): almost everything below 1000 m is precision; matcher failures and declines are at 1000-2017 m.
Matcher failures at night are 290 on 250 frames, about twice the day rate, all at 774-2016 m.

### 1.2 Precision (the biggest bucket) - small, mostly not ours

| Band | Answers | Median error | Median sigma | Median error / sigma | Within 1 sigma | 1-2 sigma |
|---|---|---|---|---|---|---|
| 0-300 m | 109 | 6.7 m | 8.5 m | 0.78 | 68 % | 28 % |
| 300-1000 m | 192 | 8.6 m | 12.2 m | 0.78 | 70 % | 30 % |
| 1000-2000 m | 135 | 18.9 m | 21.9 m | 0.86 | 62 % | 31 % |
| >= 2000 m | 16 | 39.7 m | 30.8 m | 1.28 | 38 % | 50 % |

The errors sit just under 1 sigma, and on Pokhran they shift with the flight leg (+10-12 m East on some legs, +1-3 m
on others, same area, no common ground, drone or time-lag pattern), while the same code puts 99 % of answers within
1 sigma on the other dataset. Most of the 548 points are Pokhran's truth / GPS noise; tuning on them would overfit.
**Only worth it at >= 2000 m**, where the median is 1.28 sigma.

### 1.3 Time at Jetson speed (mean seconds per stage, day)

| Band | Total | Coarse search (read / FFT / peaks) | satwarp | Second look | v2 | LightGlue tiles |
|---|---|---|---|---|---|---|
| 0-300 m | 18.7 | **14.0** (2.2 / 7.0 / 4.5) | 4.2 | - | 0.0 | 0.0 |
| 300-1000 m | 13.5 | 5.8 (1.2 / 2.7 / 1.6) | 7.4 | 5.7 (4 % of frames) | 3.9 | 0.0 |
| 1000-2000 m | 13.5 | 1.0 | 11.1 | 5.6 (19 %) | 5.0 | 0.0 |
| >= 2000 m | 19.3 | 0.4 | **15.2** | 5.7 (62 %) | 5.5 | 0.0 |

- Answered frames take 13.7 s on average (p90 20.5 s); unanswered frames use the whole 25 s plan.
- Low frames: the coarse search is 75 % of the time (FFT on the GPU, peak finding on the CPU), but they are answered
  anyway (their loss is precision). High frames: satwarp + second look + v2 use the budget.
- **Correction to earlier notes**: the LightGlue tile branch costs ~0 s at Jetson speed (satwarp accepts first and the
  branch is skipped), so removing it would not save time.

### 1.4 Decision rules - already at the right place

- Declined satwarp fits over 12 runs: 29 at the truth, 293 at wrong places, overlapping in inliers / rival ratio.
  Any looser rule gains at most 2 right answers per 12 runs for each wrong one it admits (-20). Keep 25 / 1.5x.
- v2 on declined frames is right only 14 of 48 times (7 of 16 even at confidence >= 0.9). Keep v2 restricted.
- v2 above 1000 m (agreement answers only) earns ~48 points per 500 frames at Jetson speed and costs ~5 s on those
  frames.

---

## 2. Ranked plan: what to try next

Ranked by (expected gain on the final) x (confidence) / (cost x risk). "Gain" is per 5000 points (500 frames) on
Pokhran-like data unless stated. Every item: test on Set A first, Set B to confirm, at Jetson speed (`--clock-scale
4.5 --time-limit`), and accept only with no new wrong answer.

### Tier 1 - do in the merged pipeline (cheap, safe, measurable)

| # | Idea | Why (evidence) | Expected gain | Cost | How to test | Where |
|---|---|---|---|---|---|---|
| 1 | **Measure both pipelines the same way** before merging decisions: Pokhran, `--time-limit`, seed 7 and 23, H100 and `--clock-scale 4.5` | a run without the time limit on an H100 is optimistic (v7.7: 3857 H100 vs 3804 Jetson speed) | avoids choosing on the wrong number | 4-6 jobs | `slurm/workers/bench.sbatch` with `--clock-scale 4.5` | `scripts/dev_benchmark.py` |
| 2 | **Keep v7.7's robustness keys in the merged config** (`coarse_alt_scales`, `v2_min_sw_inliers`, `polarity_check`, lcn second look, render blur ramp) | terrain 15 % off: 1701 / 2 wrong -> 1864 / 0 wrong; night at Jetson speed +75; >= 2000 m 28 -> 36 % | protects the unseen final | none | same tests as `MERGE_NOTES_nikhil.md` section 4 | configs |
| 3 | **GPU peak finding in the coarse search** (torch max-pool NMS instead of OpenCV dilate + Python loop on the CPU) | 4.5 s of 18.7 s at 0-300 m on the Jetson, CPU-bound | ~4 s per low frame on the Jetson; points only where time is short (MISS_NOT_REACHED 40) | 0.5 day | identical peaks on 20 frames, then Set A at Jetson speed | `src/geoloc/matcher.py::find_peaks`, `localizer.py::_search` |
| 4 | **v2 off above 1000 m, its time to satwarp** | v2 earns ~48 points there at Jetson speed but takes ~5 s; satwarp misses 40 points by not reaching candidates | -48 to +40: an experiment, not a sure gain | 2 jobs | key `hybrid.order_high` without `v2` above 1000 m (new key needed: `v2_max_alt_m`) | `lg_localizer.py::_hybrid` |
| 5 | **Window index sizes up to ~6.6 km** for 2000-3000 m | the final goes to 3000 m (footprint ~7 km); our largest window is 4.65 km; Pokhran stops at 2017 m | protects the 2000-3000 m band (untestable on Pokhran) | map prep only | 1 extra index; check no change on Pokhran | `window_sides`, `swin_coarse.py` |

### Tier 2 - worth it if time allows (bigger, measurable)

| # | Idea | Why | Expected gain | Cost / risk | How to test |
|---|---|---|---|---|---|
| 6 | **Height above ground per candidate**: `alt + alt_takeoff_pt_dem - DEM(candidate)` with a public DEM (Copernicus GLO-30, declare it) | the metadata gives the take-off ground height and we ignore it; v7.7's 3 coarse scales cover +-15 %, a hilly final may exceed it (500 m hill at 1000 m = 50 %) | large on a hilly final, ~0 on flat Pokhran | 1-2 days; DEM must be fetched in the prep window | `--alt-scale 1.3 / 0.7` stress test (v7.7 is only proven at +-15 %) |
| 7 | **SuperPoint + LightGlue in fp16 / TensorRT** (engines built at start-up under /tmp, SPEC allows it) | satwarp is 11-15 s of the high-altitude time on the Jetson | more candidates in time at 1000-3000 m; maybe +20-60 | 1-2 days; engine build must fit the 10-min start-up; must give the same matches | same answers on Set A, then Jetson speed; real Jetson run |
| 8 | **Hot-spot masking for wide-range thermal frames** (clip saturated / outlier pixels before the 8-bit step, per image) | the misses above 1000 m are wide-range frames (16-bit range ~1500 vs ~720); lcn helped as a second look | a few frames at >= 1000 m | 0.5 day | `scripts/matcher_probe_alt.py` variant first (inliers at truth vs decoys), then a run |
| 9 | **Precision at >= 2000 m only**: pool the matches of agreeing fits, or the pose fit on the wider match set (`p05_w`) | >= 2000 m median 1.28 sigma (the only band clearly above 1 sigma) | small (32 frames) | record-only run (`pose_record`) | `scripts/pose_report.py` |

### Tier 3 - the big one, only after a safe merged version is frozen and submitted

| # | Idea | Why | Expected gain | Cost / risk |
|---|---|---|---|---|
| 10 | **Fine-tune MINIMA-LightGlue on thermal <-> satellite render pairs** from our own data (render at the true pose = exact correspondences); inverted copies for night; held-out map blocks for validation | the remaining misses (~270 day, ~310 per 250 night frames, 774-2017 m) have **0 inliers at the truth with every input we tried** (as received, inverted, lcn, CLAHE-16, 3x upscale, RoMa): only a matcher that has seen these soft thermal frames can change that | the largest remaining pool (~300-600 points incl. night) but uncertain | 2-4 days of GPU and work; overfitting to Pokhran (validate on held-out map halves and Dahisar); must be declared; must not slow the Jetson |

### Things NOT to try again (measured, with the data in PIPELINE_v7_7.md section 5)
Dense matchers (RoMa: fooled 124 vs 9), no render blur (-177), loosening the accept rule (section 1.4), answering from
coarse-search agreement (51 % right), a precision round on Pokhran's offsets, the full yaw x scale coarse grid (-407 at
6x slow speed), lcn / CLAHE-16 as the main 8-bit step, a polarity check without a time guard (-153 at 6x slow speed),
the MIND pass on v7.x (no change), dropping the LightGlue tile branch for speed (it costs ~0 s on the Jetson).

---

## 3. Risks for the final, and what covers them

| Risk | Status | Next step |
|---|---|---|
| Jetson Orin NX speed | measured on an Orin Nano (4.5x H100); the 30 s plan costs ~1.4 % vs the H100; the NX is faster | real run with `TIME_LIMIT=1` (team) |
| Memory | peak 4.2 GB on the Nano (8 GB); the NX has 16 GB | - |
| Night | inverted proxy at Jetson speed: 67.4 % vs 76.1 % by day, 0 wrong | item 10 is the only big lever |
| Terrain | +-15 % altitude error: covered (0 wrong) | item 6 for larger hills; `--alt-scale 1.3` test |
| 2000-3000 m | not in any dev set; >= 2000 m band 35.6 % on Pokhran | item 5 |
| Unseen region / camera | per-image methods throughout; held-out priors 76.6 %; second dataset upload pending | run v7.7 / the merged pipeline on the new CartoSat Dahisar |
| Submission container | v7.3 / v7.5 / v7.6 / v7.7 serve tests equal their benchmarks | Docker arm64 build + official harness on the Jetson (team) |
| 100 x 100 km map | prep ~6.5 h on the HPC, ~65 GB, caches memory-mapped | time one full prep before the release |

---

## 4. Suggested order for the last days

1. Merge, keeping both pipelines' changes behind config keys; measure both and the merged one as in item 1.
2. Freeze the best merged config; Docker arm64 build; official harness on the Jetson; held-out priors run.
3. Items 3 and 4 (half a day each), then 5 and 8 if time remains; each one only with Set A + B and Jetson-speed
   checks.
4. Only then, and only with a frozen fallback submitted: item 10 (or item 6 if the final region turns out hilly).
