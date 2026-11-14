# Thermal-to-Satellite UAV Geo-localisation: Midterm Results

**Team Ideaforge · Inter IIT Tech Meet 15 · results as of 10 Nov 2026**

## Summary

The task is to locate a UAV from a single downward-looking thermal frame. Each frame comes with altitude, attitude, camera calibration and an approximate fix that may be up to 5 km off. The pipeline must place the drone's nadir on a satellite map, or decline.

The final pipeline is a **hybrid cascade**. A dense coarse search over the whole 5 km disc is followed, depending on altitude, by up to three verifiers:
- **satwarp**: the satellite is rendered into the camera view, then matched with LightGlue;
- **SuperPoint + MINIMA-LightGlue** tile matching;
- **v2 CFOG refinement**.

The first branch that is confident gives the answer.

| | Points / 5000 (%) | Answered | Correct (≤ 1σ) | Wrong (> 8σ) | Mean / max time per image |
|---|---|---|---|---|---|
| First submission (v1) | 0 / 5000 (0.0 %) | 0 | 0 | 0 | 1.5 / 6.0 s |
| Dense v2 baseline | 2024 / 5000 (40.5 %) | 222 (44.4 %) | 212 | 6 | 9.5 / 22.0 s |
| dense_lg | 2208 / 5000 (44.2 %) | 222 (44.4 %) | 219 | 0 | 12.9 / 18.8 s |
| **Hybrid (final)** | **2990 / 5000 (59.8 %)** | **316 (63.2 %)** | **306** | 5 | **9.7 / 23.4 s** |

All figures are on the full 500-frame dev set under the protocol in §1. The final configuration was frozen before the final run, and nothing was tuned on it.

---

## 1. Evaluation protocol

### Scoring (problem statement rule)

- **Tolerance:** σ = √(8² + (3·GSD)²) m, where GSD = max(altitude, 100 m) / f<sub>x</sub>. In practice σ ≈ 8–14 m.
- **Points per answer**, by error e:

  | Error | Points |
  |---|---|
  | e ≤ 1σ | +10 |
  | 1σ < e ≤ 2σ | +6 |
  | 2σ < e ≤ 4σ | +3 |
  | 4σ < e ≤ 8σ | 0 |
  | e > 8σ | −20 |
  | no_match (declined) | 0 |

- **Reported here as points out of the maximum** 10 × N (5000 for the 500-image dev set, 2500 for each 250-image half), with the percentage of the maximum. (The official final score is 60 × points / (10 × N); the percentage × 0.6 gives it.)
- **Time limit:** 30 s per image. Our pipeline enforces a 25 s internal budget and a 29 s watchdog.

### Simulated blind-test conditions

- **Offset fix:** the dev metadata gives the true position as the approximate fix. To mimic the blind test, every run moves the fix to a uniformly random point within 5 km of the truth (seeded).
- **Same centres in every run:** each image has the same search centre in every pipeline, so the comparison is like for like.

### Data splits

| Run | Images | Offset seed(s) | Role |
|---|---|---|---|
| Set A | even rows, 250 | 7 | fitting confidence gates and cascade order |
| Set B | odd rows, 250 | 7 | held-out confirmation of the frozen configuration |
| **Final** | **all 500**, 4 × 125 chunks | **23, 24, 25, 26** | **headline numbers; never used for tuning** |

- **Data:** 500 dev thermal frames at 100–351 m altitude.
- **Reference:** two Cartosat-3 PAN scenes merged into one mosaic (0.28 m native; resampled to 2 m, 1 m and 0.5 m).
- **Hardware:**
  - development laptop: RTX 3050 4 GB GPU, 7.5 GB RAM, Windows;
  - **not yet measured on the target Jetson Orin NX**.

---

## 2. Final pipeline (hybrid cascade)

### Offline preparation (once per map)

- **Satellite mosaics** at 2 m (coarse), 1 m (Swin index) and 0.5 m (satwarp).
- **Precomputed features:**
  - CFOG descriptors for the 2 m map;
  - Swin-Tiny descriptors of map windows at five sizes (150–590 m);
  - an 800 m tile grid for LightGlue.

### Online, per image (25 s budget)

1. **Preprocessing.**
   - The 16-bit thermal frame is normalised and undistorted.
   - It is orthorectified north-up using altitude, yaw, pitch, roll, the −90° camera mount and the intrinsics.
   - Scale and rotation are then known; only translation is unknown.
2. **Dense coarse search** (~2.6 s, GPU FFT).
   - CFOG gradient-orientation descriptors are computed for the query and the map. They are polarity-invariant, so thermal ↔ optical contrast flips do not matter.
   - One masked FFT cross-correlation scores every position in the 5 km disc.
   - The 60 best-separated peaks are kept, and the 800 m tiles under them are ranked.
3. **Altitude-dependent cascade.** It stops at the first branch whose own confidence gate accepts.
   - Below 200 m: **satwarp → LightGlue → v2**
   - 200 m and above: **LightGlue → v2**
   - A branch is skipped if the remaining budget cannot fit it.
4. **satwarp** (low altitude; idea from the team's XoFTR work, `HYBRID_SATWARP.md`).
   - **Candidates:** the dense peaks interleaved with the top 10 Swin-Tiny windows, de-duplicated and capped at 40.
   - **Render:** for each candidate, the 0.5 m satellite is rendered *into the camera's own view* (a 1.5× padded virtual camera at that position).
   - **Match:** SuperPoint + MINIMA-LightGlue on 2× upscaled images.
   - **Fit:** a similarity transform, fitted ground-to-ground with RANSAC.
   - **Geometry check:** scale 0.8–1.25 and |rotation| ≤ 10°. The fitted offset corrects the candidate.
   - **Accept** if there are ≥ 25 inliers and ≥ 1.5× the best rival candidate's inliers.
5. **LightGlue** (`dense_lg` branch).
   - SuperPoint + MINIMA-LightGlue against the top-10 coarse tiles, with homography verification.
   - A logistic confidence gate decides acceptance.
6. **v2.**
   - CFOG refinement of the coarse peaks with small rotation and scale hypotheses, and a sub-pixel peak.
   - A logistic gate on peak-distinctiveness features decides acceptance.
7. **Agreement rule.**
   - If no gate accepts, but two branches independently land within max(3σ, 25 m) of each other, the higher-priority one answers.
   - Otherwise the pipeline returns `no_match`.
8. **Output:** the nadir point (not the image centre), in WGS-84.

The decision settings were chosen on Set A only (`scripts/fit_hybrid.py`) and frozen in `weights/hybrid_decision.json` and `configs/pipeline_config.yaml`:
- split altitude;
- branch orders;
- satwarp rule vs logistic gate;
- agreement rule.

---

## 3. Headline results (full 500, seeds 23–26)

| Pipeline | Points / 5000 | % of max | Answered | ≤ 1σ (+10) | 1–2σ (+6) | 2–4σ (+3) | 4–8σ (0) | > 8σ (−20) | Declined | Precision (≤ 1σ / answered) | Median / p90 error of ≤ 1σ answers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense v2 | 2024 | 40.5 % | 222 (44.4 %) | 212 | 4 | 0 | 0 | 6 | 278 | 95.5 % | 3.4 / 5.9 m |
| swin_lg | 1116 | 22.3 % | 115 (23.0 %) | 113 | 1 | 0 | 0 | 1 | 385 | 98.3 % | 3.2 / 5.9 m |
| dense_lg | 2208 | 44.2 % | 222 (44.4 %) | 219 | 3 | 0 | 0 | 0 | 278 | 98.6 % | 3.5 / 5.4 m |
| **Hybrid (final)** | **2990** | **59.8 %** | **316 (63.2 %)** | **306** | 5 | 0 | 0 | 5 | 184 | 96.8 % | 3.6 / 5.6 m |

### 3.1 Answers within kσ (cumulative)

| Pipeline | ≤ 1σ | ≤ 2σ | ≤ 4σ | ≤ 8σ | ≤ 1σ | ≤ 2σ | ≤ 4σ | ≤ 8σ |
|---|---|---|---|---|---|---|---|---|
| | *% of all 500 images* | | | | *% of answered images* | | | |
| Dense v2 | 42.4 % | 43.2 % | 43.2 % | 43.2 % | 95.5 % | 97.3 % | 97.3 % | 97.3 % |
| swin_lg | 22.6 % | 22.8 % | 22.8 % | 22.8 % | 98.3 % | 99.1 % | 99.1 % | 99.1 % |
| dense_lg | 43.8 % | 44.4 % | 44.4 % | 44.4 % | 98.6 % | 100.0 % | 100.0 % | 100.0 % |
| **Hybrid** | **61.2 %** | **62.2 %** | **62.2 %** | **62.2 %** | 96.8 % | 98.4 % | 98.4 % | 98.4 % |

Errors are bimodal. An answer is either correct (median 3.6 m, below σ) or a look-alike place hundreds of metres away. There are almost no 2–8σ answers.

### 3.2 Localisation ceiling: best estimate within kσ, answered or not

| Pipeline | ≤ 1σ | ≤ 2σ | ≤ 4σ | ≤ 8σ | Answered / reachable (≤ 1σ) |
|---|---|---|---|---|---|
| Dense v2 | 53.4 % | 55.6 % | 55.6 % | 55.6 % | 79.4 % |
| swin_lg | 25.0 % | 25.6 % | 25.8 % | 25.8 % | 90.4 % |
| dense_lg | 45.0 % | 46.2 % | 46.2 % | 46.2 % | 97.3 % |
| **Hybrid** | **62.8 %** | **63.8 %** | **63.8 %** | **63.8 %** | **97.5 %** |

The hybrid answers 97.5 % of the frames it localises correctly. The remaining headroom is therefore in localisation (mostly below 160 m), not in the accept/decline decision.

### 3.3 Time per image (whole pipeline)

| Pipeline | Mean | Median | p95 | Max | > 29 s |
|---|---|---|---|---|---|
| Dense v2 | 9.5 s | 8.3 s | 15.6 s | 22.0 s | 0 |
| swin_lg | 4.0 s | 4.2 s | 4.6 s | 6.3 s | 0 |
| dense_lg | 12.9 s | 12.3 s | 16.7 s | 18.8 s | 0 |
| **Hybrid** | **9.7 s** | **7.9 s** | **15.2 s** | **23.4 s** | **0** |

The dense v2 and dense_lg runs computed the coarse FFT on the CPU (~8.9 s); the hybrid run used the GPU FFT (~2.6 s). The results are identical (verified), but those timings are not directly comparable.

---

## 4. Results by altitude

### 4.1 Points per altitude band (points / max, % of max)

| Pipeline | ≤ 120 m (148) | 120–160 m (164) | 160–200 m (10) | 200–250 m (25) | 250–400 m (153) |
|---|---|---|---|---|---|
| Dense v2 | 100 / 1480 (6.8 %) | 210 / 1640 (12.8 %) | 90 / 100 (90.0 %) | 246 / 250 (98.4 %) | 1378 / 1530 (90.1 %) |
| swin_lg | 220 / 1480 (14.9 %) | 210 / 1640 (12.8 %) | 60 / 100 (60.0 %) | 86 / 250 (34.4 %) | 540 / 1530 (35.3 %) |
| dense_lg | 270 / 1480 (18.2 %) | 360 / 1640 (22.0 %) | 100 / 100 (100.0 %) | 246 / 250 (98.4 %) | 1232 / 1530 (80.5 %) |
| **Hybrid** | **496 / 1480 (33.5 %)** | **776 / 1640 (47.3 %)** | **100 / 100 (100.0 %)** | **246 / 250 (98.4 %)** | 1372 / 1530 (89.7 %) |

### 4.2 Hybrid in detail

| Altitude | Images | Answered | ≤ 1σ | Wrong | Best estimate ≤ 1σ | Points (% of max) |
|---|---|---|---|---|---|---|
| ≤ 120 m | 148 | 50 (33.8 %) | 49 | 0 | 36.5 % | 496 / 1480 (33.5 %) |
| 120–160 m | 164 | 81 (49.4 %) | 79 | 1 | 50.0 % | 776 / 1640 (47.3 %) |
| 160–200 m | 10 | 10 (100 %) | 10 | 0 | 100 % | 100 / 100 (100.0 %) |
| 200–250 m | 25 | 25 (100 %) | 24 | 0 | 96.0 % | 246 / 250 (98.4 %) |
| 250–400 m | 153 | 150 (98.0 %) | 144 | 4 | 94.1 % | 1372 / 1530 (89.7 %) |

- **Low altitude (≤ 160 m)**: the score roughly doubles over dense_lg, from 12.1 to 24.5 on the 312 frames. This is the satwarp branch.
- **High altitude (250–400 m)**: 150 of 153 frames are answered, against 124 for dense_lg. Here v2 recovers the frames where LightGlue returns no fit.

---

## 5. Hybrid internals

### 5.1 Which branch answered

| Answered by | Images | ≤ 1σ | Wrong | Mean altitude |
|---|---|---|---|---|
| LightGlue | 160 | 157 | 0 | 281 m |
| satwarp | 124 | 122 | 1 | 129 m |
| v2 | 29 | 25 | 4 | 328 m |
| Agreement rule (satwarp+v2, satwarp+lg) | 3 | 2 | 0 | 135 m |
| Declined | 184 | – | – | 125 m |

### 5.2 Per-stage time (only when the stage ran)

| Stage | Ran on | Mean | p95 | Max |
|---|---|---|---|---|
| Dense coarse search | 500 | 2.6 s | 3.5 s | 7.7 s |
| satwarp | 320 | 4.5 s | 5.6 s | 7.5 s |
| LightGlue | 376 | 3.9 s | 4.8 s | 5.6 s |
| v2 | 216 | 2.9 s | 5.4 s | 8.6 s |

Model loading is done once per process and is not included.

### 5.3 Coarse recall

A candidate counts as a hit if it lies within 30 m of the true nadir; a tile counts if it contains the true nadir.

| Candidate list | R@1 | R@5 | R@10 | R@40 | Any |
|---|---|---|---|---|---|
| Dense peaks (60), all frames (n = 500) | 37.6 % | 52.4 % | 57.6 % | 70.4 % | 75.8 % |
| Dense peaks, frames where satwarp ran (n = 320) | 9.7 % | 27.8 % | 34.7 % | 53.8 % | 62.2 % |
| satwarp candidates (≤ 40, peaks + Swin), same 320 | 9.7 % | 21.6 % | 27.8 % | 47.2 % | 47.2 % |
| LightGlue 800 m tiles, all frames (n = 500) | 37.6 % | 52.6 % | 59.2 % | 78.6 % | 80.6 % |

- **Why the 30 m test understates satwarp:** satwarp corrects candidates that are up to roughly a third of the footprint away (25–36 m offsets were recovered to 1–8 m in tests), so a strict 30 m hit test undercounts what it can use.
- **Where low-altitude frames are lost:** for most failed low-altitude frames, no candidate lies near the truth at all. Coarse recall is the main remaining bottleneck.

### 5.4 Coarse retrieval comparison: Swin-Tiny vs dense (tile recall, 500 frames)

| Coarse stage | R@1 | R@5 | R@10 | R@50 | R@10 by altitude (≤ 160 / 160–250 / > 250 m) |
|---|---|---|---|---|---|
| Swin-Tiny windows | 10.0 % | 30.4 % | 44.4 % | 84.6 % | 41 / 51 / 50 % |
| Dense CFOG/FFT peaks | 37.4 % | 52.6 % | 59.2 % | 80.6 % | 35 / 100 / 99 % |

- **Swin-Tiny on its own:** ImageNet-pretrained, not trained cross-modally, it does not separate thermal-vs-optical places over the ~80 km² disc. The "100 % R@5" figure from the retriever's design note used a 600 m search radius, not 5 km.
- **Swin as a complement:** it is useful at low altitude. The union of the Swin and dense top-10 lists contains the truth for 188 of 312 low-altitude frames, against 110 for dense alone. This is why Swin windows are interleaved into the satwarp candidates.

### 5.5 Why dense_lg failed at low altitude (≤ 160 m, 312 frames), the motivation for satwarp

| Outcome | Frames |
|---|---|
| Correct | 63 |
| Truth not among the 60 dense peaks | 97 |
| Truth among the peaks but outside the top-10 tiles | 105 |
| Truth in the top 10, but LightGlue found no valid fit (perspective/tilt at low altitude) | 36 |

---

## 6. Development halves and robustness

### 6.1 Set A / Set B

Each half was run once with all branches recorded. The frozen cascade was then simulated with the recorded per-branch times and three time budgets.

| Set | Budget | Points / 2500 (%) | Answered | ≤ 1σ | Wrong |
|---|---|---|---|---|---|
| Set A (even rows, used for tuning) | 25 s | 1644 / 2500 (65.8 %) | 166 (66.4 %) | 162 | 0 |
| Set A | 15 s | 1624 / 2500 (65.0 %) | 164 (65.6 %) | 160 | 0 |
| Set A | 12 s | 1604 / 2500 (64.2 %) | 162 (64.8 %) | 158 | 0 |
| **Set B (odd rows, held out)** | **25 s** | **1568 / 2500 (62.7 %)** | **158 (63.2 %)** | **155** | **0** |
| Set B | 15 s | 1548 / 2500 (61.9 %) | 156 (62.4 %) | 153 | 0 |
| Set B | 12 s | 1528 / 2500 (61.1 %) | 154 (61.6 %) | 151 | 0 |

- **Shorter budgets:** halving the budget costs only 40 of 2500 points (1.6 % of the maximum), which leaves margin for slower hardware (Jetson).
- **Reference scores on Set A:**

  | Configuration | Points / 2500 (%) |
  |---|---|
  | LightGlue only | 1118 / 2500 (44.7 %) |
  | LightGlue + v2 fallback | 1358 / 2500 (54.3 %) |
  | + satwarp and agreement (final) | 1644 / 2500 (65.8 %) |

### 6.2 Design choices tested on Set A

| Choice | Result | Decision |
|---|---|---|
| Split altitude 0 / 150 / 200 / 250 / 1000 m | Plateau 1642–1648 / 2500 points (65.7–65.9 %) | **200 m** (pre-set default, on the plateau) |
| satwarp gate: teammate rule vs fitted logistic (5-fold CV) | Rule 1542 points vs logistic 1492 points, both 0 wrong | **Rule** (≥ 25 inliers, ≥ 1.5× rival) |
| satwarp mosaic: 0.5 m vs 1 m (79 shared frames) | 0.5 m: 350 points, 0 wrong; 1 m: 336 points, 1 wrong | **0.5 m** |
| Agreement rule | Included in every top configuration | **On** |

### 6.3 Robustness checks (`scripts/robustness_check.py`): PASS

All 13 cases ran with no exception, each within 13.6 s:
- altitude 500 / 700 / 1000 / 1500 / 3000 m;
- tilt 40°, roll 80°, altitude 0, yaw NaN;
- no distortion coefficients;
- corrupt image file, missing image file, approximate fix far outside the map.

The high-altitude cases reuse a real 350 m frame with a faked altitude. They test stability and runtime, not accuracy.

---

## 7. Error analysis of the final run

The 5 wrong answers cost 100 points.

| # | Altitude | Answered by | Error / σ | Notes |
|---|---|---|---|---|
| 1–4 | ≈ 350 m | v2 | 816–932 | LightGlue had no valid fit (3) or was rejected by its gate (1). The v2 gate reported confidence 0.93–0.99. No time-budget hit. |
| 5 | 150 m | satwarp | 861 | Look-alike area passed the inlier rule |

- **Score without the wrong answers:** about 3090 / 5000 (61.8 %), in line with Set B (1568 / 2500 (62.7 %)).
- **Not caused by time pressure:** none of these hit the time budget.
- **Same weakness as before:** the standalone v2 baseline had 6 wrong answers under the same protocol.
- **Kept as measured:** dropping v2 above 200 m was a possible fix, but choosing it after seeing the final run would be tuning on the test set. The result is therefore reported as measured.

---

## 8. Progress history

| Stage | Points / 5000 (%) | Main change |
|---|---|---|
| v1: global retrieval + ORB | 0 / 5000 (0.0 %) | Retrieval never found the right area within 5 km; nothing verified |
| v2: dense CFOG/FFT search + CFOG refinement | 2024 / 5000 (40.5 %) | Geometry-aware orthorectification; exhaustive correlation over the whole disc; confidence gate |
| swin_lg: Swin-Tiny retrieval + LightGlue | 1116 / 5000 (22.3 %) | Learned retrieval; recall too low across 5 km (an earlier mask bug gave 880 / 5000, 17.6 %) |
| dense_lg: dense peaks + LightGlue | 2208 / 5000 (44.2 %) | Learned matching on dense candidates; 0 wrong answers |
| **Hybrid cascade** | **2990 / 5000 (59.8 %)** | satwarp at low altitude, v2 fallback at high altitude, agreement rule, GPU coarse search |

---

## 9. Limitations and next steps

- **Jetson Orin NX timing is unmeasured.** Laptop times are 9.7 s mean and 23.4 s max. Budget sweeps show under 1 point lost at a 12–15 s budget.
- **Below 120 m is still weak** (496 / 1480 (33.5 %) of the points available below 120 m). Usually no candidate lies near the truth, so the next gain must come from coarse recall, for example a cross-modally trained retriever or a denser low-altitude coarse search.
- **The v2 gate is over-confident at about 350 m** on repetitive terrain. A stricter v2 gate, or requiring LightGlue/v2 agreement above 200 m, should be validated on fresh offsets.
- **Wall-clock budget:** the v2 branch stops on elapsed time, so its results can vary slightly with system load.
- **Dev area only:** all results are on the dev flight area (≈ 1.5 × 1.5 km, 100–351 m). The blind region may differ in terrain and altitude.

---

## Reproducing

```bash
# offline (mosaics, Swin index)
python scripts/geolocate.py prepare ...
# final evaluation (4 x 125, seeds 23-26), then tables
bash scripts/run_hybrid_final.sh
python scripts/summarize_final.py > dump/final_tables.md
# development halves
bash scripts/run_bench_resume.sh dump/hyb_B.csv dump/hyb_B.log --mode hybrid --start 1 --every 2 --seed 7 --resume --set hybrid.record_all=true
python scripts/fit_hybrid.py --bench dump/hyb_B.csv --eval weights/hybrid_decision.json
python scripts/robustness_check.py --config <config with online.mode: hybrid>
```

Per-image results:
- `dump/final_hybrid_c{0..3}.csv` (final);
- `dump/hyb_A.csv` and `dump/hyb_B.csv` (halves);
- `dump/bench_full_*.csv` (baselines).

Further detail: `EVALUATION_RESULTS.md` §7–8, `PIPELINE_DESCRIPTION.md`, `docs/LG_INTEGRATION_REPORT.md`.
