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
