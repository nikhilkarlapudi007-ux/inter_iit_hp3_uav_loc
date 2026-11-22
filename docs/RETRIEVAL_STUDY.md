# Coarse Retrieval Study (19 Nov 2026)

Question: how to improve the coarse retrieval (dense CFOG search, Swin window index, candidate ordering) of the v3 pipeline, leaving the fine matching alone. Method: record the complete coarse output of every dev frame once, then evaluate retrieval variants offline against those records, so that a variant costs minutes instead of a pipeline run. Tools: `scripts/record_coarse.py`, `scripts/retrieval_bench.py`, `scripts/build_desc_index.py`, `scripts/score_peaks_with_index.py`, driver `scripts/retrieval_study.sh` (resumable). Records: `dump/coarse_A.full.jsonl`, `dump/coarse_B.full.jsonl` (Set A / Set B, offset seed 7, 300 peaks per frame with CFOG score, Swin, DINOv2 and ConvNeXt similarities, 1 m re-score of the top 150, score at the truth).

A candidate counts as a hit when it lies within 30 m of the true nadir. All fits use Set A; all numbers below are on Set B.

## 1. Where the low-altitude frames are lost (Set B, 161 frames below 200 m)

| | Frames | Share |
|---|---|---|
| Truth among the 300 dense peaks | 129 | 80 % |
| of which within the first 40 of the current v3 ordering | 84 | 52 % |
| Truth in none of the 300 peaks | 32 | 20 % |
| of which the truth scores below every kept peak (descriptor cannot see the match) | 29 | 18 % |
| of which merely out-scored by look-alikes with the truth close in score | 3 | 2 % |

In the out-of-list frames the correlation score at the truth is 0.03 against a best peak of 0.086 (ratio 0.36); in the frames where the truth is found the ratio is 0.74. These frames are therefore not a list-depth problem: no re-ranking can reach them, only a different dense descriptor or resolution (§4). Above 200 m the truth is the top candidate in 100 % of the frames and nothing in this study applies.

They are not featureless thermal frames either. Over both sets (322 frames below 200 m, 65 out of list), the thermal ortho crops of the two groups have the same texture statistics (median gradient 42.5 vs 42.2, edge fraction 0.75 vs 0.74, intensity spread 36.9 vs 38.6), the same altitude distribution, and the best look-alike peak scores the same (0.089 vs 0.091). What differs is only the correlation at the truth: 92 % of the out-of-list frames have a truth score below the 10 % quantile of the in-list frames. The optical image at the true position has structure too (median gradient 27.4 vs 29.1 for in-list frames, edge fraction 0.65 vs 0.66; only 38 % of the out-of-list truths fall below the in-list lower quartile of optical texture). The thermal frame and the satellite both have structure at the true place; the CFOG descriptor at 2 m does not find the one in the other. The two explanations left are a geometric misalignment of the template at low altitude (attitude or altitude error larger than the correlation tolerates; tested by the yaw-hypothesis variant) and a genuine modality gap at those places (thermal structure the optical image does not show), which only a learned cross-modal descriptor could bridge.

## 2. Re-ranking the candidates (Set B, below 200 m)

| Ordering of the dense peaks | R@10 | R@20 | R@40 | R@60 | R@100 | Any rank |
|---|---|---|---|---|---|---|
| Coarse CFOG score (midterm) | 34.8 % | 41.0 % | 52.2 % | 59.6 % | 71.4 % | 80.1 % |
| CFOG + Swin fused, weight 1 (v3) | 52.2 % | 59.6 % | 70.2 % | 73.9 % | 78.9 % | 80.1 % |
| Swin similarity alone | 31.7 % | 47.2 % | 57.8 % | 65.2 % | 74.5 % | 80.1 % |
| DINOv2-small similarity alone | 29.2 % | 46.0 % | 61.5 % | 70.2 % | 77.6 % | 80.1 % |
| ConvNeXt-tiny similarity alone | 25.5 % | 39.1 % | 55.3 % | 63.4 % | 72.0 % | 80.1 % |
| 1 m local CFOG re-score alone | 57.1 % | 63.4 % | 70.2 % | 74.5 % | 75.8 % | 80.1 % |
| CFOG + Swin + DINOv2, equal weights, no fitting | 58.4 % | 70.2 % | 77.0 % | 79.5 % | 80.1 % | 80.1 % |
| Logistic: CFOG, Swin, DINOv2 (`rerank_model_v4_cheap.json`) | 57.8 % | 70.2 % | 75.8 % | 78.9 % | 80.1 % | 80.1 % |
| Logistic: + 1 m re-score of the top 100 (`rerank_model_v4.json`) | 68.3 % | 73.3 % | 77.0 % | 78.9 % | 80.1 % | 80.1 % |
| Logistic: + 1 m re-score of the top 150, + ConvNeXt | 71.4 % | 75.2 % | 78.3 % | 78.9 % | 80.1 % | 80.1 % |

Reading:
- The learned ordering lifts recall by 14 to 16 points at K = 10 and 11 to 14 at K = 20 over the current v3 ordering. At K = 100 nothing changes: the laptop pipeline, which verifies up to 100 candidates, already reaches these frames. The gain is therefore time on the laptop (the early stop triggers sooner) and recall on the Jetson, where 20 to 30 verifications will be the budget.
- DINOv2 is the useful second descriptor; ConvNeXt adds about one frame and is not worth an index. Both descriptors cost one 30 ms forward pass per frame online; their window indexes are built offline (DINOv2: 21 min for the 24 × 37 km dev mosaic, 160 MB).
- The 1 m local re-score is the strongest single feature but costs about 40 ms per peak online (4 s for the top 100 on the laptop), which is too slow for the Jetson. The cheap model without it is the one to deploy there.
- Swin windows as a second candidate stream: one window per 8 slots keeps their small any-rank benefit (+1 frame) without displacing re-ranked peaks; the current one-per-two interleave costs 5 points at K = 10.

## 3. Integration (measured in the pipeline: section 5)

`configs/pipeline_config_v4.yaml` = v3 + the cheap logistic re-ranker (`rerank_model_v4_cheap.json`: CFOG, Swin, DINOv2, rank), `window_every: 8`, DINOv2 as `extra_desc`, and yaw hypotheses −2° / 0 / +2° below the 600 m footprint (`coarse_yaw_offsets_low`, §4). The pipeline code (`src/geoloc/lg_localizer.py`) and the preprocessing (`scripts/geolocate.py prepare`, which builds the extra index) support it; defaults reproduce v3. A 3-frame smoke run (before the yaw key) gives the same answers as v3.

Why the cheap model and not the one with the 1 m re-score: on the laptop the re-score of 100 peaks costs about 5 s per low-altitude frame (measured in the smoke run: 4.7 s → 13 to 14 s per frame), more than the early stop saves, and the laptop verifies 100 candidates anyway, so any-rank recall is unchanged. The cheap model costs about 0.1 s, brings the truth into the first 20 candidates for 70 % of frames instead of 60 %, and is the version that fits the Jetson budget. The full model stays available (`weights/rerank_model_v4.json`, `local_top: 100`) for a hardware where the 1 m re-score is affordable.

## 5. Pipeline re-measurement (19 Nov 2026)

**Draft 1** (`dump/v4draft1_B.csv`: cheap re-ranker, DINOv2, `window_every` 8, yaw −4 / 0 / +4 below the 600 m footprint, satwarp cap 14 s) on Set B: 1812 / 2500 against 1768 for v3 (+44), 11 frames gained, 6 lost, 0 wrong. Per stage (`scripts/stage_report.py`, `dump/stage_report_B_draft1.md`): below 200 m the truth reached the verifier list in 87.6 % of the frames instead of 78.3 %, recall@10 / 20 / 40 of the verifier order 63 / 71 / 80 % instead of 43 / 53 / 66 %, and the points lost to retrieval fell from 340 to 200; the points lost to pinpointing rose from 392 to 478. The six lost frames had three causes, all defects of the draft rather than noise:

1. The dev camera has a footprint of 1.6 × altitude, so the 600 m threshold applied the yaw hypotheses at every dev altitude: +2.5 s per frame above 200 m for nothing (the truth is already the top candidate there) and one frame lost at 350 m.
2. The v2 and LightGlue gates were fitted on the coarse-score statistics of a single template (best score, margin, ratio, z). The merged three-template list shifts them (the maximum over three noisy maps is higher), so the gates rejected three frames they had accepted in v3 (v2 confidence 0.83 → 0.21 on one of them).
3. With 2 s more coarse time, the 14 s satwarp cap no longer left LightGlue its 8 s: two frames LightGlue had answered in v3 ended with `no_time`.

**Corrections** (code in `src/geoloc/localizer.py` and `lg_localizer.py`, config `configs/pipeline_config_v4.yaml`): the yaw hypotheses apply below `coarse_yaw_footprint_m` = 320 m (200 m altitude with the dev camera); the dense search returns the merged list for the candidate verifier and, next to it, the list the nominal template alone gives (`nominal_peaks`, same NMS), which the tile ranking, v2 and the gates use together with the z statistic of the nominal template, so their inputs are exactly those of v3; the satwarp cap is 12 s. A 10-frame smoke shows v3-identical v2 features and high-altitude timing, and the gained frame is kept. The Set B / 500-frame measurement of the corrected v4 follows below.

### 5.1 Corrected v4: headline (19 Nov 2026, `scripts/run_v4_measure.sh`)

| Run | Set B (250 frames, odd rows, seed 7) | Held-out 500 (seeds 23–26) |
|---|---|---|
| midterm | 1568 / 2500 (62.7 %), 158 answered, 0 wrong, mean 16.3 s | 2990 / 5000 (59.8 %), 316 answered, 5 wrong, mean 9.7 s |
| v3 | 1768 / 2500 (70.7 %), 178 answered, 0 wrong, mean 10.3 s, max 26.8 s | 3502 / 5000 (70.0 %), 360 answered, 3 wrong, mean 9.9 s, max 26.9 s |
| **v4** | **1852 / 2500 (74.1 %)**, 186 answered, 184 within 1 σ, 0 wrong, mean 11.4 s, max 23.8 s | **3592 / 5000 (71.8 %)**, 366 answered, 362 within 1 σ, 2 wrong, mean 11.1 s, max 28.0 s |

Frame transitions: Set B v3 → v4 10 gained / 1 lost; midterm → v4 29 improved / 0 worsened. Held-out 500 v3 → v4 12 improved / 5 worsened (one of v3's three wrong answers, a satwarp fit at 150 m, is now answered correctly by LightGlue; the two remaining wrong answers are v2 alone at 350 m, identical in both); midterm → v4 57 improved / 1 worsened (10 → 6 points). By altitude band on the 500: 0–120 m 746 → 756, 120–160 m 936 → 1016, 160 m and above unchanged (1820 / 1880). Files: `dump/v4_B.csv`, `dump/v4_final_c0..3.csv`, comparisons `dump/compare_500_v3_v4.md`, `dump/compare_500_midterm_v4.md`, per-stage tables `dump/stage_report_B.md`, `dump/stage_report_500.md` (`scripts/stage_report.py`), all of it collected in `docs/V4_RESULTS.md`.

### 5.2 Coarse retrieval, separately (frames below 200 m; above 200 m both runs have the truth among the dense peaks in 100 % of frames and verified in 100 %)

Hit = a candidate within 30 m of the truth. "Dense order" is the raw CFOG order of the 300 peaks; "verifier order" is the order in which the satwarp verifier sees the candidates (v3: fused CFOG + Swin score with one Swin window per two slots; v4: logistic re-ranker on CFOG, Swin, DINOv2 and rank with one window per eight slots).

| Coarse retrieval, < 200 m | Set B v3 (161) | Set B v4 (161) | 500 v3 (322) | 500 v4 (322) |
|---|---|---|---|---|
| truth among the dense peaks (any rank of 300) | 80.1 % | 88.2 % | 79.5 % | 87.3 % |
| dense order recall@1 / 5 / 10 | 9.3 / 26.1 / 34.8 % | 11.8 / 29.8 / 38.5 % | 10.2 / 28.3 / 35.1 % | 10.9 / 29.2 / 38.8 % |
| dense order recall@20 / 40 / 60 / 100 | 41.0 / 52.2 / 59.6 / 71.4 % | 46.0 / 54.7 / 60.2 / 70.2 % | 42.5 / 54.0 / 62.4 / 69.6 % | 47.2 / 54.7 / 61.5 / 71.7 % |
| truth in the verifier list (any rank) | 78.3 % | 87.6 % | 78.0 % | 85.4 % |
| verifier order recall@1 / 5 / 10 | 21.1 / 36.6 / 42.9 % | 34.2 / 54.0 / 63.4 % | 22.4 / 38.8 / 45.3 % | 37.6 / 55.3 / 63.0 % |
| verifier order recall@20 / 40 / 60 / 100 | 52.8 / 65.8 / 73.9 / 78.3 % | 71.4 / 79.5 / 82.0 / 87.6 % | 51.9 / 64.9 / 72.4 / 78.0 % | 71.1 / 77.6 / 82.3 / 85.4 % |
| truth actually verified by satwarp (within the time cap) | 78.3 % | 87.6 % | 77.3 % | 85.1 % |
| retrieval misses: nearest peak to the truth, median | 264 m | 497 m | 267 m | 310 m |
| mean coarse time | 2.3 s | 4.6 s | 2.3 s | 4.6 s |
| **points lost to retrieval** (10 − points over frames whose truth was never verified) | 340 | 200 | 690 | 480 |

Reading: the yaw hypotheses bring 8 points more of the frames into the list (the offline study predicted 80.1 → 88.2 % on Set B; the pipeline reproduces 88.2 % on Set B and 87.3 % on the 500), and the re-ranker moves the truth up: at K = 10 the verifier sees it in 63 % of the frames instead of 43–45 %, at K = 20 in 71 % instead of 52 %. The dense (CFOG) order itself barely changes: the gain at K = 10 in verifier order is the re-ranker, the gain at any rank is the yaw templates. Coarse time doubles below 200 m (FFT 1.2 → 2.4 s, peak picking 0.5 → 1.4 s for the three templates); above 200 m it is 2.7 → 3.0 s. One frame of the 500 (52b8e632, 104 m, dense rank 211 under the nominal template in v3) drops out of the merged 300-peak list: the only retrieval loss of the yaw hypotheses on 483 low-altitude frames.

### 5.3 Fine matching / pinpointing, separately (frames whose truth the verifier did see)

| Fine stage, < 200 m | Set B v3 | Set B v4 | 500 v3 | 500 v4 |
|---|---|---|---|---|
| frames with the truth verified | 126 | 141 | 249 | 274 |
| answered correctly (≤ 4 σ) | 69.8 % | 68.8 % | 71.1 % | 68.6 % |
| answered within 1 σ (+10) / 2 σ (+6) | 67.5 / 2.4 % | 67.4 / 1.4 % | 70.3 / 0.8 % | 67.9 / 0.7 % |
| answered wrong (−20) despite the truth verified | 0 | 0 | 1 | 0 |
| not answered despite the truth verified | 38 | 44 | 71 | 86 |
| error of the correct answers: median / 90th percentile | 3.6 / 5.5 m | 3.6 / 6.2 m | 3.6 / 5.6 m | 3.5 / 5.8 m |
| error in σ units, median | 0.43 | 0.43 | 0.44 | 0.43 |
| **points lost to pinpointing** (truth verified, < 10 points) | 392 | 448 | 748 | 868 |
| retrieval-failure frames answered anyway (wrong) | 0 | 0 | 0 | 0 |
| answers by branch, correct / wrong: satwarp | 74 / 0 | 84 / 0 | 165 / 1 | 175 / 0 |
| lg · satwarp+v2 · v2 · satwarp+lg | 7 · 4 · 4 · 0 | 6 · 3 · 4 · 0 | 9 · 3 · 3 · 1 | 7 · 3 · 2 · 1 |

Above 200 m: all frames answered in both runs; errors 3.7 / 6.1 m median / 90th; the only losses are the two v2-alone wrong answers at 350 m on the 500 (60 points, identical in v3). The pinpointing accuracy itself is unchanged (0.43 σ median); what the fine stage loses is frames it *declines* although the truth candidate was rendered and matched: 86 of 274 on the 500 (31 %). The share declined is the same as in v3 (29 %); the absolute number grows because retrieval now delivers 25 more truth candidates, and those extra frames are the harder ones (their truth candidates scored low in v3).

**Why the fine stage declines, and the five lost frames.** Four of the five frames lost on the 500 (135d80fb 137 m, also lost on Set B; ae78a2e0 130 m; 9d78fb01 150 m; 33708e0d 150 m, 10 → 6 points) had the truth in the verifier list in both runs and at a *better* rank in v4 (13 / 9, 3, 2 against 33 / 29, 46, 70), yet the satwarp fit at the v4 candidate gave 0 to 15 inliers where the v3 candidate, 4 to 8 m away, gave 32 to 53. Re-running the verifier offline (`scripts/satwarp_probe.py`) shows the fit is deterministic (identical on repeats) but, on hard frames, bimodal in the render centre: on a 5 × 5 grid of centres 4 m apart around the truth, ae78a2e0 passes the 25-inlier threshold in 11 of 25 cells (67 / 207 inliers / matches next to 3 / 11), 9d78fb01 in 8 of 25, while a robust frame (52b8e632) passes in 25 of 25 with 46–70 inliers. The cause is LightGlue's adaptive early exit (`depth_confidence` 0.95, the library default; the kit's `Engine` builds the matcher with defaults): with it disabled the passing cells rise to 22 / 25 and 19 / 25 at the same 120–150 ms per verification, and the point-pruning setting (`width_confidence`) has no effect. Over the 89 distinct frames of Set B + the 500 where v4 verified the truth but declined (`scripts/satwarp_declined_probe.py`, `dump/jitter_upside_v4.jsonl`, `dump/noexit_upside_v4.jsonl`): re-verifying the truth candidate at its own position with early exit off raises its inliers in 71 % of the frames (mean +4.9), leaves the strongest wrong candidates where they were (mean +0.3, maximum 17 inliers, so nothing new crosses 25), and turns 12 frames (13 %) into acceptances against 4 for the on-setting re-run; the best of 9 centres jittered by ±4 m would accept 27 (30 %) at eight extra verifications per candidate. 62 of the 89 (70 %) pass in none of the 9 cells: those pairs do not match at all with the current features, and only a better cross-modal matcher reaches them. Note also that the verifier does not reproduce a run's inlier count exactly from a different grid origin (29 % identical): with the early exit on, a slightly different warp (the grid convergence of the offset start point) flips the hard frames as the centre shift does.

**Yaw bias in the metadata.** The rotation of the fitted similarity (thermal frame placed with the metadata yaw against the satellite) is positive on 100 % of the accepted satwarp fits in both runs: +1.26° mean at 250–400 m, +1.75° at 0–120 m and +3.3° (median 3.2°, 68 % above 2°) at 120–160 m, after the calibration's yaw bias of −1.0°. The dev flights carry a residual yaw bias that differs between flights; this is why the +4° template recovered most in the 120–160 m band (+80 of the +90 points on the 500) and why the yaw scan of §4, which steps the CFOG score in 2° increments at the coarse resolution, saw only a symmetric spread. On the test flights the bias is unknown, so symmetric hypotheses stay the right design; estimating the per-flight yaw offset online from the fitted rotation of the first accepted frames, and re-centring the hypotheses on it, is a cheap follow-up.

**Time.** No Set B frame exceeds 25 s (v3: one). On the 500 three frames at 350 m end at 27.3–28.0 s (v3: four at 26.2–26.9 s): satwarp fails within its 12 s cap, LightGlue then runs 1.7–3.5 s without a fit (the 12 s cap now leaves it time, where the 14 s cap did not), and v2 takes 9 s and answers correctly. Above 200 m LightGlue answered no frame in either run, so running v2 before LightGlue above 200 m (`order_high`) or giving v2 a deadline would bring these under 25 s; both are config decisions to take through Set A / Set B.

### 5.4 What to do next

1. **Satwarp matcher without early exit** (`depth_confidence = -1` for the satwarp engine): zero time cost, +12 frames expected on the declined set, no new rival above the threshold. The engine is shared with the kit LightGlue branch, whose gate was fitted with the early exit on, so: refit the satwarp (and LightGlue) gates on Set A, confirm on Set B, then the 500. Optionally re-verify the top 3 re-ranked candidates at two jittered centres when nothing was accepted (≈ 0.8 s): another ≈ 15 frames of the 89 by the probe.
2. **Order above 200 m / v2 deadline** to remove the three 27–28 s frames.
3. **Per-flight yaw offset** from accepted fits (see above); on the dev set it is the dominant reason the 120–160 m band needs the +4° template.
4. The remaining 48 retrieval failures of the 500 (15 %) and the 62 unmatched pairs need a learned cross-modal descriptor / matcher; nothing in the current feature set reaches them (§4).

## 4. Dense-search variants for the out-of-list frames (Set B, 161 frames below 200 m)

Each variant re-runs the dense search with another configuration on the same 161 Set B frames below 200 m, with the same prior offsets (`scripts/record_coarse.py` with `configs/dev_coarse_{yaw,yaw4,scale,1m}.yaml`; comparison by `scripts/compare_variants.py`, output `dump/variants_B.txt`). Ordering here is the raw CFOG score, without re-ranking.

| Dense search | R@10 | R@20 | R@40 | R@100 | Any rank (300) | Recovers lost frames | Loses found frames | Coarse time |
|---|---|---|---|---|---|---|---|---|
| 2 m, yaw 0 (v3) | 34.8 % | 41.0 % | 52.2 % | 71.4 % | 80.1 % | | | 2.6 s |
| 2 m, yaw −2° / 0 / +2° | 39.1 % | 44.1 % | 54.0 % | 72.7 % | 83.9 % | 6 of 32 | 0 | 4.6 s (max 9.5 s) |
| 2 m, yaw −4° … +4° in 2° steps (5 templates) | 39.8 % | 46.0 % | 55.3 % | 72.7 % | 88.2 % | 13 of 32 | 0 | 6.4 s (max 9.8 s) |
| 2 m, yaw −4° / 0 / +4° (3 templates) | 38.5 % | 46.0 % | 54.7 % | 70.2 % | 88.2 % | 13 of 32 | 0 | 4.3 s |
| 2 m, yaw −6° / −3° / 0 / +3° / +6° (5 templates) | 37.3 % | 45.3 % | 55.9 % | 71.4 % | 90.1 % | 17 of 32 | 1 | 6.4 s (max 9.6 s) |
| 2 m, altitude scale 0.95 / 1 / 1.05 | 32.9 % | 38.5 % | 45.3 % | 63.4 % | 78.3 % | 1 of 32 | 4 | 4.3 s |
| 1 m, yaw 0 | 48.4 % | 55.3 % | 62.1 % | 70.8 % | 81.4 % | 7 of 32 | 5 | 26.1 s |

**Yaw hypotheses recover a real misalignment.** With ±2° each of the six recovered frames has its truth peak scoring 15 to 25 % higher than under the nominal yaw (for example 0.044 against 0.038), while the 300th peak of the list rose only 5 % (0.041 → 0.043) and the best peak 3 %. With ±4° the 13 recovered frames gain 18 to 135 % at the truth (seven of them need the 4° templates), the median rank of the truth among the frames found by both searches moves from 17 to 10, and no frame is lost. Altitude-scale hypotheses (±5 %) do the opposite: they lose four frames and recover one, so the altitude from the metadata is right and the scale search only adds look-alikes. Two fifths of the lost low-altitude frames are therefore a yaw error of 2° to 4° that the 2 m correlation does not tolerate (metadata heading, or a roll/pitch error the yaw search partly absorbs), not a modality gap. `scripts/yaw_scan.py` measures the score at the truth for every yaw offset from −8° to +8° (below) to settle whether the error is a bias or a spread and how wide the range has to be.

**Yaw scan at the truth (`scripts/yaw_scan.py`, `dump/yaw_scan_B.jsonl`).** For each of the 161 frames the coarse score at the true position was computed with the template rotated by every offset from −8° to +8° in 1° steps (0.2 s per frame). The best offset is symmetric about zero (lost frames: 16 positive, 16 negative; all frames: mean +0.3°), so the error is a spread, not a mount or heading bias that a calibration constant could remove, and hypotheses have to run online. Among the frames the v3 search finds (reliable measurement, sharp curves) the metadata yaw is within 2° for 63 %, within 4° for 81 % and within 6° for 94 %; the score there falls by about 10 % per 2° of misalignment (0.90 at 4°, 0.70 at 8°). Among the lost frames only 19 % peak within 2° and 50 % within 4°; their score at the best offset is 1.34 times the nominal one in the median (above 1.2 in 78 %), and it would beat the 300th peak of the v3 list in 9, 17, 21 and 21 frames for ranges of ±2°, ±4°, ±6° and ±8° (an upper bound, since the look-alikes gain under more templates as well; the measured recoveries are 6 and 13 for ±2° and ±4°). Nothing is gained beyond ±6°. Because the score falls slowly with misalignment, a 4° step loses little: with the grid −4° / 0 / +4° the found frames keep a median 98 % of their best score (only 2 % of them lose more than 10 %), so three templates may buy most of the ±4° recall for the cost of the ±2° variant; the grids −4/0/+4 and −6/−3/0/+3/+6 are being recorded to check this.

**Coarser grids.** The grid −4° / 0 / +4° (3 templates) recovers exactly the same 13 frames as −4° … +4° in 2° steps (5 templates), loses none, and costs 4.3 s instead of 6.4 s; among the frames both grids find, the median rank of the truth is 19 against 17, which the re-ranker levels out. The wider grid −6° / −3° / 0 / +3° / +6° (5 templates, 6.4 s) recovers 17 of the 32 lost frames (12 of the 13 above plus 5 more) but loses one frame the v3 search finds, a net +3 frames (+1.9 points of recall) over the 3-template grid for another 2.1 s per low-altitude frame. The v4 draft uses `coarse_yaw_offsets_low: [-4, 0, 4]`: no frame lost, the cheapest grid, and the one that has a chance on the Jetson. The ±6° grid is the alternative to try in the pipeline re-measurement if the time budget shows headroom on the hard frames (they end at 22 to 23 s with 3 templates).

**Yaw list + cheap re-ranker.** Scoring the yaw lists with the DINOv2 index and ordering them with the cheap logistic of §2 (fitted on Set A, no refit):

| List | R@10 | R@20 | R@40 | R@100 | Any rank |
|---|---|---|---|---|---|
| v3 list, v3 ordering | 52.2 % | 59.6 % | 70.2 % | 78.9 % | 80.1 % |
| v3 list, cheap re-ranker | 57.8 % | 70.2 % | 75.8 % | 80.1 % | 80.1 % |
| yaw ±2° list, cheap re-ranker | 61.5 % | 72.0 % | 78.9 % | 83.2 % | 83.9 % |
| yaw ±4° list, cheap re-ranker | 63.4 % | 72.0 % | 82.0 % | 88.2 % | 88.2 % |
| yaw −4 / 0 / +4 list (3 templates), cheap re-ranker | 62.7 % | 71.4 % | 80.7 % | 87.0 % | 88.2 % |
| yaw ±6° in 3° steps list (5 templates), cheap re-ranker | 64.0 % | 72.7 % | 82.0 % | 88.8 % | 90.1 % |

The two changes add up: against v3, 11 points more at K = 10, 12 at K = 40 and 9 at K = 100, the depth the laptop pipeline verifies.

**Cost.** Each template adds one correlation and one peak-picking pass per tile: +2.0 s per low-altitude frame for 3 templates and +3.8 s for 5 in the recordings (2.6 → 4.6 → 6.4 s, worst 9.8 s; the 3-template grid −4 / 0 / +4 costs the same +1.7 s as ±2°), and +2.3 s for 3 templates in the pipeline (8-frame smoke of the v4 draft against the v3 Set B run on the same frames: FFT +1.3 s, peak picking +0.9 s; the DINOv2 query and the re-ranker add another 0.3 s). That stays inside the 25 s budget (v3 mean 9.9 s), but frames that verify all 100 candidates now end at 22 to 23 s instead of 18 to 20 s, so the LightGlue and v2 branches get less time on exactly the hard frames. The new `coarse_yaw_offsets_low` key applies the hypotheses only below the 600 m footprint, so frames above 200 m, where the truth is already the top candidate, keep the v3 timing. On the Jetson the coarse FFT scales the same way; whether 3 templates fit there is a question for the Jetson timing.

**1 m resolution is not worth it.** It ranks the truth better in coarse order (R@10 48 %), the same effect the 1 m local re-score of §2 obtains for 4 s instead of 26, but over the 5 km disc the 1 m descriptor is also noisier: it misses 5 frames the 2 m search finds, nets +2 frames, and at 26 s per frame it is over the budget. Not pursued.

**What remains.** 15 frames (9 % of the low-altitude set; 32 before this study) have a flat correlation at the truth under every yaw hypothesis up to ±8°, at 1 m as at 2 m, with normal thermal and optical texture (§1). Only a descriptor trained on thermal–optical pairs (a cross-modal dense descriptor in place of CFOG, or a window embedding fine-tuned on the dev pairs) could reach them. That is a training project with a small dev set (322 low-altitude frames), not a configuration change, and it is outside this study.
