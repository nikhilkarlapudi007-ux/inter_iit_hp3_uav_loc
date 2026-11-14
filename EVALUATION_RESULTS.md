# Evaluation Results: Dense Localiser v2

> Dev set: **all 500 thermal frames** (dev flight area ≈ 1.5 km × 1.5 km, altitudes 100–351 m). Reference: **both**
> Cartosat-3 PAN scenes (268234931 + 268234921) merged into one 1 m/px UTM mosaic. Date: 2026-11-08.
> Hardware: development laptop CPU (scipy FFT backend). **Not yet measured on the Jetson Orin NX.**

## 1. Protocol

The dev metadata has `lat_sc == lat_gtruth` for every row. The blind test offsets the approximate fix by up
to 5 km (uniform), so every number below uses a **simulated uniform offset within a 5 km disc** (seeded).
Without it the search would be trivial and the numbers meaningless.

The pipeline was **frozen** before the final run: camera calibration, confidence gate and all parameters as in
`configs/pipeline_config.yaml`, `weights/camera_calibration.json` and `weights/confidence_model.json`.

| run | images | offset seeds | role |
|---|---|---|---|
| **Full run (§2)** | **all 500** | **23–26 (fresh, never used for tuning)** | **headline result** |
| Set A | even rows, 250 | 7 | fitting the confidence gate |
| Set B | odd rows, 250 | 11 | first held-out check |

Caveats: the gate was fitted on Set A *images* (with different offsets), and the 4-parameter camera calibration
used every 5th frame. Both are global properties of the camera, not of image positions, but the images themselves
are not unseen. The blind region will be harder than this (see §6).

Reproduce (4 chunks of 125, as run here):
```
for i in 0 1 2 3: python scripts/dev_benchmark.py --start $((i*125)) --limit 125 --seed $((23+i)) --out dump/bench_full_$i.csv
```
Merged output: `dump/bench_full_500.csv` (per-image error, σ-ratio, confidence and all gate features).
The same pipeline is also available as `scripts/run_evaluation.py ... --simulate-offset-m 5000`.

## 2. Full dev set: 500 images, both satellite scenes

| | v1 (retrieval + ORB) | **v2 (dense)** |
|---|---|---|
| Answered | 0 | **222 (44.4 %)** |
| ≤ 1σ (+10) | 0 | **212** |
| 1–2σ (+6) | 0 | 4 |
| 2–4σ (+3) / 4–8σ (0) | 0 | 0 / 0 |
| > 8σ (−20) | 0 | **6** |
| Declined (no_match) | 500 | 278 |
| Total points | 0 | **2024 / 5000** |
| **Final PS score** | **0.00 / 60** | **24.29 / 60** |
| Error of correct answers: median / p90 / max | n/a | 3.5 m / 6.3 m / 10.5 m (σ ≈ 8.1–9.6 m) |
| Accuracy if every image were answered (≤ 1σ) | 0 % | 53.4 % |
| Time per image: mean / median / p95 / max | 1.5 s / n/a / n/a / 6.0 s | 9.5 s / 8.3 s / 15.6 s / 22.0 s (laptop CPU) |
| Images over 29 s | n/a | 0 |
| Crashes / exceptions | n/a | 0 |

Consistency across halves and offset draws:

| subset | offsets | answered | −20s | score / 60 |
|---|---|---|---|---|
| even rows (Set A images) | full run | 112 | 3 | 24.53 |
| odd rows (Set B images) | full run | 110 | 3 | 24.05 |
| odd rows (Set B images) | earlier held-out run, seed 11 | 109 | 1 | 25.15 |
| even rows (Set A images) | gate fit, cross-validated | n/a | n/a | 25.5 |

The score is stable at **24–25 / 60**. Variation comes mainly from the offset draw: a different hint changes which
look-alikes fall inside the 5 km disc.

## 3. By altitude (full run, 500 images)

| altitude | n | correct if always answered (≤1σ) | answered | +10 / +6 | −20 | points | score / 60 | mean / max time |
|---|---|---|---|---|---|---|---|---|
| 100–115 m | 134 | 29.9 % | 11.2 % | 13 / 0 | 2 | 90 | 4.0 | 7.4 / 10.4 s |
| 115–160 m | 178 | 27.5 % | 12.4 % | 22 / 0 | 0 | 220 | 7.4 | 8.1 / 15.0 s |
| 160–230 m | 23 | 95.7 % | 95.7 % | 21 / 1 | 0 | 216 | 56.4 | 10.8 / 13.0 s |
| 230–351 m | 165 | 94.5 % | 98.8 % | 156 / 3 | 4 | 1498 | 54.5 | 12.7 / 22.0 s |

* **Above 160 m the problem is essentially solved** (≈ 55 / 60 on those frames).
* **At ≤ 160 m** (62 % of the dev set) the footprint is ≤ 250 × 200 m inside an ~80 km² search disc. The truth is in
  the 60 coarse peaks for only 61 % of these frames (76 % overall). When it is, look-alikes often score within a few
  percent. The gate declines ~88 % of these frames, which costs points but avoids −20s.

## 4. Failure analysis: the 6 wrong answers

| image | alt | error | confidence | verify ratio (best / 2nd peak) | GT coarse rank |
|---|---|---|---|---|---|
| c2709578… | 350 m | 7.81 km | 0.94 | 1.007 | 6 |
| e743b9ae… | 350 m | 7.80 km | 0.95 | 1.036 | 10 |
| 9f1fc84c… | 350 m | 8.91 km | 0.98 | 1.183 | 13 |
| 10be0d62… | 350 m | 8.81 km | 0.93 | 1.021 | 8 |
| e457c08e… | 107 m | 2.37 km | 0.91 | 1.520 | 14 |
| 06476643… | 107 m | 2.37 km | 0.88 | 1.337 | 6 |

* These are not small misses. Each lands on a specific look-alike: two pairs share the same wrong spot. All 6
  frames come from one corner of the flight (lat 19.1245–19.1266).
* The truth *was* among the coarse candidates in every case, so verification picked the wrong one. Four of them
  have a best/second ratio ≤ 1.04, i.e. a near-tie.
* **Gate weakness:** the logistic model leans heavily on altitude, because 350 m frames are ~95 % correct, so it
  accepts near-ties at high altitude. No simple ratio threshold separates these cleanly: 37 correct answers also
  have verify ratio ≤ 1.2. The gate was **not** re-tuned on this run, to keep the number honest.

## 5. Ablation trail (20-image subset, same offsets)

| change | ≤1σ |
|---|---|
| v1 pipeline | 0 % |
| correct geometry + nadir + CFOG/FFT, coarse res up to 6 m, 3 peaks | 15 % |
| coarse fixed at 2 m, 10 peaks, precomputed map descriptors | 40 % |
| + camera calibration (scale ×1.05, yaw −1°, roll −0.95°) | 60 % |
| + 60 coarse peaks, two-tier verification (low-alt subset: 42 % → 75 %) | see §2 |

## 6. Open items
1. **Jetson timing.** Run `scripts/geolocate.py run` inside the L4T container on the Orin NX. The torch-CUDA FFT
   path is implemented and numerically checked on CPU, but not yet on a GPU. The laptop max is 22 s, the internal
   budget 18 s and the hard watchdog 29 s.
2. **Low altitude** is the largest remaining gain: 312 of 500 frames, only 37 answered. Candidate: a learned
   cross-modal verifier (XoFTR / MINIMA, licence permitting) re-ranking the top ~10 verified peaks.
   *Update §7:* MINIMA-LightGlue on the dense coarse tiles (`dense_lg`) raises this to 63 answered with 0 wrong.
3. **Near-tie acceptance** (§4). Add a pairwise feature to the gate, e.g. the fine-stage score gap at the
   2nd-best *distinct* location, and re-fit on a fresh offset draw. Do not re-fit on this run.
4. **Generalisation.** All calibration comes from one ~1.5 km² dev area. Expect the blind region to score lower;
   re-run `calibrate_camera.py` and `calibrate_confidence.py` when more dev flights are released.

## 7. Swin-Tiny / SuperPoint + MINIMA-LightGlue integration (2026-11-09)

Same protocol as §1: 500 frames, uniform 5 km offsets with seeds 23–26 (4 × 125), so every image gets the
same offset in all three pipelines. The confidence gates of the new modes were fitted on Set A (even rows,
seed 7) exactly as in §2.5. Hardware: RTX 3050 laptop GPU (4 GB, Windows/WDDM) for LightGlue and Swin; the
dense coarse FFT runs on the CPU (scipy) in all modes. Per-image CSVs: `dump/bench_full_{swin_lg,dense_lg}_{0..3}.csv`;
tables: `python scripts/summarize_lg_eval.py`.

| pipeline | answered | ≤1σ | 1–2σ | wrong (>8σ) | points | **score /60** | median / p90 err | mean / max time |
|---|---|---|---|---|---|---|---|---|
| dense (v2 baseline) | 222 | 212 | 4 | 6 | 2024 | **24.29** | 3.6 / 6.7 m | 9.5 / 22.0 s |
| `swin_lg` | 115 | 113 | 1 | 1 | 1116 | **13.39** | 3.3 / 6.0 m | 4.0 / 6.3 s |
| `dense_lg` | 222 | 219 | 3 | 0 | 2208 | **26.50** | 3.6 / 5.7 m | 12.9 / 18.8 s |

By altitude (score /60):

| pipeline | ≤160 m (312) | 160–250 m (31) | >250 m (157) |
|---|---|---|---|
| dense (v2 baseline) | 5.96 (37 answered, 2 wrong) | 57.29 | 54.19 (4 wrong) |
| `swin_lg` | 8.27 (43, 0 wrong) | 28.26 (1 wrong) | 20.64 |
| `dense_lg` | **12.12** (63, 0 wrong) | **59.23** | 48.61 (0 wrong) |

Coarse recall: the true nadir lies inside the k-th ranked usable 800 m tile. The fine stage only sees the top 10.

| coarse stage | R@1 | R@5 | R@10 | R@50 | R@10 ≤160 / 160–250 / >250 m |
|---|---|---|---|---|---|
| Swin-Tiny windows | 10.0 % | 30.4 % | 44.4 % | 84.6 % | 41 / 51 / 50 % |
| dense CFOG/FFT peaks | 37.4 % | 52.6 % | 59.2 % | 80.6 % | 35 / 100 / 99 % |

Fine stage (kit A profile). Given the true tile in the top 10, it ends within 1σ for **56 %** (swin) and
**76 %** (dense). That is 86 % when the true tile is ranked first and 59 % when it is ranked 2–10 (dense_lg).
The kit's own review gate, evaluated post hoc only (not used), would score 13.51 (swin) and 26.76 (dense, 1 wrong).

Mean time per stage (s): coarse 0.06 (swin) / 8.85 (dense, max 15.8) · rectification 0.15 · query features
0.1–0.36 · reference tile load 1.5 · learned proposals 0.28 · FFT proposals 0.34 · verification 1.48 ·
rescue 0.06 · fine total 3.9–4.0 (max 5.5). No image exceeded 19 s; no watchdog hits.

Findings:
* **`dense_lg` is the best pipeline measured so far** (+2.2 points over v2, 0 wrong answers). Its gain is at
  low altitude, where LightGlue verifies peaks that CFOG cannot separate. Above 250 m it is *worse* than v2
  (128 vs 155 answered) although the true tile is in its top 10 for 99 % of frames: LightGlue returns
  `no_valid_fit` on 26 of 157 such frames, where CFOG refinement succeeds.
* **`swin_lg` regresses because of coarse recall**, not the fine stage or the gate. ImageNet Swin-Tiny
  descriptors do not separate thermal-vs-optical places across an ~80 km² disc (R@1 10 %). The "100 % R@5
  above 250 m" figure from the retriever's design note used a 600 m search radius. This is a model
  mismatch: the descriptor was never trained cross-modally.
* A bug in the first Swin run (0/255 mask read as 0/1, so every query was sized 16× too large) gave 10.56/60.
  It was fixed and re-run; those results are archived in `dump/swin_lg_v0/`.

## 8. Hybrid cascade: satwarp + LightGlue + v2 (2026-11-09)

Dense coarse search (60 peaks), then per altitude a cascade of branches that stops at the first accepted answer:
- below 200 m: satwarp → LightGlue → v2;
- 200 m and above: LightGlue → v2.

Satwarp renders the 0.5 m satellite into the camera view at each candidate (dense peaks plus 10 Swin windows), then matches with SuperPoint + MINIMA-LightGlue. It accepts using the teammate rule: ≥ 25 inliers and ≥ 1.5× the best rival.

If no branch accepts, two branches whose positions agree within max(3σ, 25 m) answer. Budget: 25 s per image.

**Set A** (even rows, seed 7, every branch recorded, cascade simulated with recorded per-branch times): fitting data, not an independent estimate.

| Configuration | Score /60 | Answered | Wrong |
|---|---|---|---|
| LightGlue only | 26.83 | 113 | 0 |
| LightGlue + v2 fallback | 32.59 | 137 | 0 |
| **Hybrid, frozen config (25 s budget)** | **39.46** | 166 | 0 |
| Hybrid, 15 s budget | 38.98 | 164 | 0 |
| Hybrid, 12 s budget | 38.50 | 162 | 0 |

By altitude (frozen config):

| Altitude (m) | Frames | Answered | Score /60 |
|---|---|---|---|
| ≤ 120 | 72 | 26 | 21.7 |
| 120–160 | 84 | 46 | 32.6 |
| 160–200 | 5 | 5 | 60.0 |
| 200–250 | 13 | 13 | 58.2 |
| 250–400 | 76 | 76 | 59.4 |

Answered by: LightGlue 80, satwarp 71, v2 15.

Mean branch times: coarse 3.0 s, satwarp 6.5 s (max 17), LightGlue 4.0 s, v2 3.6 s. These are laptop RTX 3050 times; Jetson timing is unverified.

**Mosaic.** On the 79 frames both runs share, the 0.5 m mosaic scored 350 points with 0 wrong; the 1 m mosaic scored 336 with 1 wrong. The 0.5 m mosaic is kept.

**Choices made.**
- Split 200 m was the pre-registered default and sits on the Set A plateau (best found: 250 m, 39.55, one frame apart).
- The logistic satwarp gate did worse than the rule on held-out folds (1492 vs 1542 points, both with 0 wrong), so the rule is kept.

**Set B confirmation** (odd rows, seed 7, frozen config, no refit; `dump/hyb_B.csv`):

| Budget | Score /60 | Answered | Wrong |
|---|---|---|---|
| 25 s | **37.63** | 158 | 0 |
| 15 s | 37.15 | 156 | 0 |
| 12 s | 36.67 | 154 | 0 |

Answered by: LightGlue 83, satwarp 58, v2 17.

The truth was reachable (any branch within 1σ) for 62.8% of frames; the cascade answered 158 of 250, so almost every reachable frame was answered.

**Robustness** (`scripts/robustness_check.py`, hybrid mode): **PASS**. All 13 cases ran with no exception and each in ≤ 13.6 s:
- altitudes 500–3000 m;
- tilt 40°, roll 80°, altitude 0, yaw NaN;
- no distortion;
- corrupt, missing and far-off-map inputs.

The high-altitude cases reuse a real 350 m frame with a faked altitude: they test runtime and stability only, not accuracy.

**Final evaluation: full 500, online cascade, seeds 23–26 in 4 × 125 chunks** (`dump/final_hybrid_c*.csv`). This is the same protocol as the dense and dense_lg runs.

| Pipeline | Score /60 | Answered | Within 1σ | Wrong | Mean / max time |
|---|---|---|---|---|---|
| dense v2 | 24.29 | 222 | – | 6 | 9.5 / 22.0 s |
| dense_lg | 26.50 | 222 | – | 0 | 12.9 / 18.8 s |
| **hybrid** | **35.88** | **316** | 306 | 5 | **9.7 / 23.4 s** (p95 15.2, none > 29 s) |

By altitude:

| Altitude (m) | Frames | Answered | Score /60 | Wrong |
|---|---|---|---|---|
| ≤ 120 | 148 | 50 | 20.1 | 0 |
| 120–160 | 164 | 81 | 28.4 | 1 |
| 160–200 | 10 | 10 | 60.0 | 0 |
| 200–250 | 25 | 25 | 59.0 | 0 |
| 250–400 | 153 | 150 | 53.8 | 4 |

- **Answered by:** LightGlue 160, satwarp 124, v2 29, agreement rule 3; 184 declined.
- **Mean branch times** (when run): coarse 2.6 s, LightGlue 3.9 s, satwarp 4.5 s, v2 2.9 s.
- **Wrong answers:** 4 come from v2 at about 350 m, after LightGlue failed to fit (3) or its gate rejected (1). The v2 gate gave them confidence 0.93–0.99, with no time-budget hit. The fifth is satwarp at 150 m.
- **No retuning:** v2 had no wrong answers on Set A or Set B (seed 7), and changing the cascade after seeing these results would tune on the test set, so the config is left as it is. Without the 5 wrong answers the score would be 37.9, in line with Set B's 37.63.
- **Interruptions:** one crash (host memory) and one interruption, both resumed from per-image checkpoints with the same seeds and search centres.

`online.mode` default: **hybrid**.
