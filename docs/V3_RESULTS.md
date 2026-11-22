# Pipeline v3: Results on the Development Set

Runs of 14–15 Nov 2026 on the development laptop (RTX 3050 4 GB). Protocol as in `docs/MIDTERM_RESULTS.md` §1: 500 dev frames at 100–351 m, the approximate fix moved to a uniformly random point within 5 km of the truth (seeded), points +10 / +6 / +3 / 0 / −20 (decline 0), reported as points out of 10 × frames. The pipeline is described in `docs/PIPELINE_V3.md`; the midterm pipeline it is compared with is `docs/PIPELINE.md`.

## Summary

| Run | Frames | Midterm | v3 |
|---|---|---|---|
| Set A (even rows, seed 7; used to choose the v3 settings) | 250 | 1624 / 2500 (65.0 %), 164 answered, 0 wrong | 1802 / 2500 (72.1 %), 181 answered, 0 wrong |
| Set B (odd rows, seed 7; held out) | 250 | 1568 / 2500 (62.7 %), 158 answered, 0 wrong | 1768 / 2500 (70.7 %), 178 answered, 0 wrong |
| **Full 500, seeds 23–26 (held out; the midterm headline run)** | 500 | **2990 / 5000 (59.8 %)**, 316 answered, 5 wrong | **3502 / 5000 (70.0 %)**, 360 answered, 3 wrong |

Set A figures are from all-branches recording runs (every branch runs with its own budget, so they measure the decision rules without the time budget). Set B and the full 500 are ordinary runs under the 25 s budget. On the 500 frames, 49 frames changed for the better and none for the worse; the mean time per image is 9.9 s (midterm 9.7 s) and the maximum 26.9 s. In the organisers' scale (60 × accuracy) the held-out result moves from 35.9 to 42.0 of 60. The same 500 frames run with the pyramid reference artefacts (§5.1) give 3532 / 5000 (70.6 %) with 2 wrong answers and otherwise identical decisions.

The midterm configuration is unaffected by the code changes: run with `configs/pipeline_config.yaml` and the new code, it reproduces its original per-frame outputs (checked on the first frames of the seed-23 chunk).

## 1. Set A: where the gain comes from

Same 250 frames and offsets as the midterm's Set A record (`dump/hyb_A.csv` vs `dump/v3_A.csv`).

| Band | Frames | Midterm points (answered) | v3 points (answered) |
|---|---|---|---|
| ≤ 120 m | 71 | 250 / 710 (35.2 %), 25 | 376 / 710 (53.0 %), 38 |
| 120–160 m | 85 | 446 / 850 (52.5 %), 45 | 500 / 850 (58.8 %), 50 |
| 160–200 m | 5 | 50 / 50, 5 | 50 / 50, 5 |
| 200–250 m | 11 | 106 / 110 (96.4 %), 11 | 110 / 110 (100 %), 11 |
| 250–400 m | 78 | 772 / 780 (99.0 %), 78 | 766 / 780 (98.2 %), 77 |

- 18 frames that the midterm declined are answered correctly by v3; 1 frame answered by the midterm (v2 alone at 350 m) was declined by v3 because the altitude limit for v2 alone was set at the raw dev maximum instead of the calibrated one. The limit was corrected to 370 m (calibrated) before the Set B run; the frozen decision file records this.
- v3 answered 172 frames with satwarp (170 ≤ 1σ, 2 between 1 and 2σ), 6 with LightGlue, 2 by satwarp + v2 agreement and 1 with v2 alone. No wrong answer in either run.
- Localisation ceiling (best estimate ≤ 1σ, answered or not): 65.6 % → 74.8 %.

### 1.1 Candidate recall below 200 m (161 frames)

Truth within 30 m of a candidate, by position in the satwarp list (`scripts/analyze_candidates.py`):

| Ordering of the dense peaks | K = 10 | K = 20 | K = 40 | K = 60 | K = 80 | K = 120 |
|---|---|---|---|---|---|---|
| Coarse (CFOG) score | 36.0 % | 45.3 % | 55.9 % | 67.1 % | 73.9 % | 78.9 % |
| Swin similarity | 39.8 % | 49.7 % | 59.6 % | 69.6 % | 75.2 % | 78.9 % |
| Fused, weight 1 (used) | 46.0 % | 55.3 % | 67.1 % | 73.9 % | 78.9 % | 78.9 % |
| Fused, weight 2 | 46.6 % | 55.3 % | 68.9 % | 72.7 % | 76.4 % | 78.9 % |

The midterm list (40 candidates in coarse order plus 10 Swin windows) contained the truth for 47 % of the frames where satwarp ran. With 120 candidates the truth is present for 79 %; nothing is found beyond rank 80, so the cap is 100.

### 1.2 Early stopping of the verifier

Rule: after at least n candidates, stop once the best geometry-valid fit has at least I inliers and 1.5 × the best rival. Decisions compared with verifying the whole list:

| Altitude | Rule | Answered | ≤ 1σ | Wrong | Points | Candidates verified |
|---|---|---|---|---|---|---|
| < 200 m (161) | verify all | 86 | 85 | 0 | 856 | 100 % |
| < 200 m | n ≥ 10, I ≥ 40 (used) | 86 | 85 | 0 | 856 | 59.8 % |
| ≥ 200 m (89) | verify all | 86 | 85 | 0 | 856 | 100 % |
| ≥ 200 m | n ≥ 10, I ≥ 40 (used) | 86 | 85 | 0 | 856 | 28.7 % |

### 1.3 Decision rules

`scripts/fit_hybrid.py` on the Set A record: every configuration in the top group scores 1698–1704 / 2500 with 0 wrong answers (budget simulation at 25 s, with recorded times that are inflated for 158 frames by a duplicate process, see §4). The pre-registered order satwarp → LightGlue → v2 at both altitudes is on that plateau (1698). The satwarp inlier rule (1712 points) again beats a cross-validated logistic gate (1682). The v2 altitude limit and the contradiction veto change nothing on Set A, as intended: they only act outside the dev range or when satwarp has found a conflicting fit.

## 2. Set B: held-out confirmation

Ordinary run (25 s budget) with the frozen v3 configuration on the odd rows with offset seed 7, the same frames and offsets as the midterm's Set B (`dump/hyb_B.csv` vs `dump/v3_B.csv`). Nothing was changed after this run.

| | Midterm | v3 |
|---|---|---|
| Points | 1568 / 2500 (62.7 %) | 1728 / 2500 (69.1 %) |
| Answered | 158 | 174 |
| ≤ 1σ | 155 | 171 |
| 1–8σ | 3 | 3 |
| Wrong (> 8σ) | 0 | 0 |
| Best estimate ≤ 1σ (ceiling) | 62.8 % | 73.2 % |
| Time mean / median / p95 / max | 16.3 / – / 24.8 / 31.2 s | 11.5 / 6.1 / 21.6 / 117.1 s |

| Band | Frames | Midterm points (answered) | v3 points (answered) |
|---|---|---|---|
| ≤ 120 m | 76 | 266 / 760 (35.0 %), 27 | 406 / 760 (53.4 %), 41 |
| 120–160 m | 80 | 362 / 800 (45.2 %), 37 | 422 / 800 (52.8 %), 43 |
| 160–200 m | 5 | 50 / 50, 5 | 50 / 50, 5 |
| 200–250 m | 10 | 100 / 100, 10 | 100 / 100, 10 |
| 250–400 m | 79 | 790 / 790 (100 %), 79 | 750 / 790 (94.9 %), 75 |

Per-image transitions: 20 frames declined by the midterm are correct in v3; 4 frames correct in the midterm are declined in v3; 151 correct in both; 72 declined in both; the 3 answers between 1 and 8σ are the same frames in both runs. Net +160 points.

Answered by, v3: satwarp 155 (154 ≤ 1σ), v2 alone 8 (all ≤ 1σ), LightGlue 7 (all ≤ 1σ), satwarp + v2 agreement 4 (2 ≤ 1σ, 2 between 1 and 2σ).

**The 4 lost frames at 250–400 m were time-outs of the coarse search, not decisions, caused by a defect that is now fixed.** On those frames (and 3 more that were still answered) the coarse stage took 27–117 s instead of its usual 2–4 s, so every verifier was skipped for lack of time. The 500-frame run below recorded where the coarse time went: the FFT correlation itself took 1.5–2 s, the peak picking afterwards 10–105 s. The greedy non-maximum suppression in `find_peaks` compared each candidate against every peak kept so far in Python. With 60 peaks this never mattered; with 300 peaks at 250–350 m the genuine local maxima run out before 300 are found and the loop walks through the flat zero-score regions where the disc leaves the map (every pixel of a plateau counts as a local maximum), costing up to 300 × 10⁵ comparisons. The suppression is now done with a boolean raster (identical selection, O(1) per candidate; `tests/test_v3.py` checks the equivalence against the old implementation). Replaying the stalled frames with their exact priors after the fix gives coarse times of 3.7–5.8 s and all of them are answered correctly. Set B and the 500 frames were then re-run with the fixed code and the unchanged configuration; the pre-fix runs are kept as `dump/v3_B_prefix.csv` and `dump/v3_final_prefix_c*.csv`.

Pre-fix Set B (above): 1728 / 2500. **Set B after the fix: 1768 / 2500 (70.7 %), 178 answered, 175 ≤ 1σ, 0 wrong**, 20 frames gained and none lost against the midterm, 250–400 m back to 790 / 790; time mean 10.3 s, p95 21.4 s, max 26.8 s, coarse stage max 4.3 s.

## 3. Full 500 frames, seeds 23–26: held out

Same frames, offsets and chunking as the midterm headline run (`dump/final_hybrid_c*.csv`). Two v3 runs exist: the first with the peak-picking defect (`dump/v3_final_prefix_c*.csv`), the second after the fix (`dump/v3_final_c*.csv`). Nothing else changed between them; the defect only cost time, so the second run is the reported one.

### 3.1 Pre-fix run (for the record)

| Run | Points (% of max) | Answered | ≤ 1σ | Wrong (> 8σ) | Ceiling ≤ 1σ | Time mean / p95 / max |
|---|---|---|---|---|---|---|
| Midterm | 2990 / 5000 (59.8 %) | 316 | 306 | 5 | 62.8 % | 9.7 / 15.2 / 23.4 s |
| v3, pre-fix | 3412 / 5000 (68.2 %) | 351 | 346 | 3 | 72.6 % | 11.2 / 22.2 / 107.3 s |

17 frames at 206–351 m had a coarse stage above 10 s (peak picking 10–105 s); 10 of them were declined for lack of time, 8 exceeded 29 s. Transitions against the midterm: 43 frames declined → correct, 2 wrong → correct, 3 between 1 and 8σ → correct, 8 correct → declined (all stalls), 3 wrong in both or newly wrong (see §3.3). Net +422 points.

### 3.2 Run after the fix (reported)

| Run | Points (% of max) | Answered | ≤ 1σ | 1–8σ | Wrong (> 8σ) | Declined | Ceiling ≤ 1σ | Answered / reachable | Median error of ≤ 1σ answers |
|---|---|---|---|---|---|---|---|---|---|
| Midterm | 2990 / 5000 (59.8 %) | 316 | 306 | 5 | 5 | 184 | 62.8 % | 97.5 % | 3.6 m |
| **v3** | **3502 / 5000 (70.0 %)** | **360** | **355** | 2 | **3** | 140 | **74.4 %** | 95.4 % | 3.6 m |

| Band | Frames | Midterm points (answered, wrong) | v3 points (answered, wrong) |
|---|---|---|---|
| ≤ 120 m | 147 | 496 / 1470 (33.7 %), 50, 0 | 746 / 1470 (50.7 %), 75, 0 |
| 120–160 m | 165 | 776 / 1650 (47.0 %), 81, 1 | 936 / 1650 (56.7 %), 97, 1 |
| 160–200 m | 10 | 100 / 100, 10, 0 | 100 / 100, 10, 0 |
| 200–250 m | 21 | 206 / 210 (98.1 %), 21, 0 | 210 / 210 (100 %), 21, 0 |
| 250–400 m | 157 | 1412 / 1570 (89.9 %), 154, 4 | 1510 / 1570 (96.2 %), 157, 2 |

Per-image transitions against the midterm: 44 declined → correct, 2 wrong → correct, 3 between 1 and 8σ → correct, 306 correct in both, 140 declined in both, 2 between 1 and 8σ in both, 3 wrong in both. No frame got worse. Net +512 points.

Answered by: satwarp 336 (334 ≤ 1σ, 1 wrong), v2 alone 11 (9 ≤ 1σ, 2 wrong), LightGlue 9 (all ≤ 1σ), agreement satwarp + v2 3 and satwarp + LightGlue 1.

The gain is where the plan said it would be: below 160 m the points rise from 1272 to 1682 of 3120 (40.8 % → 53.9 %) because the deeper, re-ranked candidate list puts the truth in front of the verifier more often; at 250–400 m satwarp answers the frames where LightGlue found no fit, which the midterm left to v2 alone (154 → 157 answered, 4 → 2 wrong). The localisation ceiling rises from 62.8 % to 74.4 %, and the remaining headroom is again mostly below 160 m, where 37 % of the frames still have no candidate near the truth.

### 3.3 The wrong answers

| Altitude | Answered by | Error / σ | What happened |
|---|---|---|---|
| 349.8 m | v2 alone (gate 0.93) | 816 | LightGlue: no valid fit. satwarp: a geometry-valid fit elsewhere with 14 inliers, one below the contradiction veto (15). |
| 350.1 m | v2 alone (gate 0.99) | 919 | satwarp used its 14 s cap without a fit (best 6 inliers), LightGlue was skipped for lack of time, v2 answered. |
| 150.1 m | satwarp | 861 | Look-alike area with exactly 25 inliers against a rival of 7: the same frame was wrong in the midterm run. |

Two of the midterm's four v2 mistakes are gone because satwarp answered first and correctly. The two that remain are the known v2 weakness on repetitive terrain at about 350 m. A lower contradiction threshold or a time reserve for LightGlue would address them, but choosing either after seeing this run would be tuning on the held-out set, so the result is reported as measured and the options are left for validation on fresh offsets.

## 4. Timing (500-frame run, development laptop, RTX 3050)

| Stage | Ran on | Mean | p95 | Max |
|---|---|---|---|---|
| Coarse search (read 0.5 s, FFT 1.3 s, peaks 0.5 s medians) | 500 | 2.5 s | 3.2 s | 4.1 s |
| satwarp (61 candidates verified on average below 200 m, 11 above) | 500 | 5.3 s | 11.8 s | 14.2 s |
| LightGlue | 160 | 4.0 s | 4.3 s | 4.6 s |
| v2 | 155 | 2.6 s | 3.8 s | 9.2 s |
| **Whole image** | 500 | **9.9 s** (median 5.6 s) | 21.3 s | 26.9 s |

By altitude band the mean time is 12.2 s at ≤ 120 m, 12.3 s at 120–160 m, 4.1 s at 160–200 m, 4.5 s at 200–250 m and 6.3 s at 250–400 m. Frames that satwarp answers stop after about 10 candidates (4–6 s in total); the slow frames are the low-altitude ones where no candidate fits and the whole list is verified before LightGlue and v2 run. No frame exceeded 29 s; 4 exceeded the 25 s internal budget by less than 2 s.

Compared with the midterm (9.7 s mean, 23.4 s max) the mean is unchanged while 44 more frames are answered: the deeper list costs time only on frames that would otherwise be declined, and early stopping pays for satwarp running first at high altitude. The Jetson Orin NX has not been measured; the stage budgets will have to be set from its profile (`docs/IMPLEMENTATION_PLAN.md`, WP1).

## 5. Robustness and other altitudes

`scripts/robustness_check.py` (13 edge cases: a real 350 m frame with altitude faked to 500–3000 m, 40° tilt, 80° roll, altitude 0, NaN yaw, no distortion coefficients, corrupt and missing files, a fix far outside the map). Both v3 configurations pass: no exception, every case within 29 s. The faked-altitude cases cannot be matched (the frame is a 350 m frame), so they test only the code path and the time.

| Case | v3 with `dataset/reference` (2 m cache only) | v3 with the pyramid artefacts (`dataset/reference_v3`) |
|---|---|---|
| 500 m | coarse computed on the fly at 2.97 m, 20.7 s | 4 m cache, 15.9 s |
| 700 m | on the fly at 4.16 m, 19.9 s | 4 m cache, 13.9 s |
| 1000 m | on the fly at 5.95 m, 22.0 s; satwarp 38 candidates in 14.1 s | 8 m cache, 10.4 s; satwarp 40 candidates in 6.9 s |
| 1500 m | on the fly at 8.92 m, 25.8 s; satwarp 21 candidates in 14.6 s | 8 m cache, 14.4 s; satwarp 40 candidates in 11.2 s |
| 3000 m | on the fly at 17.8 m, 26.4 s; satwarp 7 candidates in 14.4 s | 16 m cache, 9.7 s; satwarp 25 candidates in 7.7 s |
| tilt 40°, roll 80°, altitude 0, corrupt file, missing file, far outside the map | no_match in < 0.1 s | same |
| NaN yaw | no_match, 16 s | same |
| no distortion coefficients | match by satwarp, 3.3 s | same |

With the pyramid, the coarse search snaps to the 4 / 8 / 16 m cache instead of recomputing descriptors of the whole disc, and satwarp renders from the overview level nearest the frame's GSD instead of decimating the 0.5 m mosaic per candidate: at 3000 m it verifies 25 candidates in 7.7 s where the flat artefacts allowed 7 in the 14 s cap. These are timing results only; whether the verifiers localise real high-altitude thermal frames remains unmeasured until such frames exist.

### 5.1 Consistency of the pyramid artefacts on the dev set

The 500 frames (seeds 23–26) were run once more with `configs/pipeline_config_v3_pyramid.yaml`, which differs from the reported configuration only in reading `dataset/reference_v3/` (overviews, 4 / 8 / 16 m caches). Result: 3532 / 5000 (70.6 %), 360 answered, 356 ≤ 1σ, 2 wrong, mean 10.3 s, max 28.7 s. The status (match / no_match) is identical on all 500 frames and 359 of the 360 answers are identical to the metre; one frame at 350 m that v2 answered wrongly in the reported run is answered correctly by satwarp + v2 agreement, because v2's fine-resolution reads at 1.75 m/px now come from the 2 m overview rather than from decimating the 1 m mosaic, which moved its estimate slightly. The pyramid artefacts therefore change nothing of substance on the dev set and are the ones the deployment would build (`deploy/preprocess` calls the same `prepare`). The headline figure above stays the run with the flat artefacts, since that is the configuration that was frozen before the held-out runs.

## 6. Honest caveats

- All figures are on the dev area (1.5 × 1.75 km of flights, 100–351 m, day, one season). The altitude-dependent additions (cache snapping, pyramid-level renders, v2 altitude limit) are exercised only by the robustness check with faked altitudes; their effect on accuracy above 351 m is unmeasured.
- Set A was used to choose the re-ranking weight, the candidate cap and the early-stop rule; the cascade order and the v2 rules were fixed beforehand. Set B and the 500-frame run were not used for any choice.
- Timings are laptop timings. The Jetson Orin NX has not been measured.

## Reproducing

```bash
bash scripts/run_bench_resume.sh dump/v3_A.csv dump/v3_A.log --config configs/pipeline_config_v3.yaml --start 0 --every 2 --seed 7 --resume --set hybrid.record_all=true
python scripts/fit_hybrid.py --bench dump/v3_A.csv --out weights/hybrid_decision_v3.json
python scripts/analyze_candidates.py --bench dump/v3_A.csv --max-alt 200
bash scripts/run_bench_resume.sh dump/v3_B.csv dump/v3_B.log --config configs/pipeline_config_v3.yaml --start 1 --every 2 --seed 7 --resume
bash scripts/run_v3_final.sh
python scripts/compare_runs.py --old dump/hyb_B.csv --new dump/v3_B.csv --labels midterm v3
python scripts/compare_runs.py --old dump/final_hybrid_c0.csv dump/final_hybrid_c1.csv dump/final_hybrid_c2.csv dump/final_hybrid_c3.csv --new dump/v3_final_c0.csv dump/v3_final_c1.csv dump/v3_final_c2.csv dump/v3_final_c3.csv --labels midterm v3
python scripts/robustness_check.py --config configs/pipeline_config_v3.yaml
```
