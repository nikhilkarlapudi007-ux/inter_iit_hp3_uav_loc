# Suggestions log (all open ideas in one place)

Started 23 Nov 2026. From now on, every suggestion from an experiment is added here, not only in the experiment log. Review this file after a few experiments and decide what to do next.

**Current pipeline:** v6b (`configs/pipeline_config_v6b.yaml`, commit f4ede60).
- Set A + Set B (500 frames, seed 7): **4150 / 5000 (83.0 %)**, 0 wrong. v5b scored 4080 (81.6 %).
- Time per image: mean 11.1 s, median 6.1 s, 90th percentile 24.2 s, max 25.6 s.
- Held-out 500 (seeds 23–26): **4024 / 5000 (80.5 %)** (v5b 3984), the same 2 wrong answers as v5b, mean 11.1 s, max 24.8 s. Frame by frame: 8 better, 4 worse (V6_EXPERIMENTS.md, step 5).

**Columns:**
- **Status:** open / testing / adopted / rejected / parked (blocked on hardware, data or another item).
- **Cost:** what it takes to test. "A/B run" is about 1 h 30 min of GPU time (Set A, then Set B).
- **Source:** where the evidence is.

Rules that apply to every item:
- fit on Set A, confirm on Set B;
- never decide anything on the held-out seeds 23–26;
- mean time must stay within 12–15 s per image;
- commit only what improves the score.

---

## 1. Open: no training needed

| # | Suggestion | Why | Expected effect | Cost | Status | Source |
|---|---|---|---|---|---|---|
| 1.1 | Run the v6 variant pass only below 200 m | The variant pass takes the 350 m frame f29a841f to 25.6 s. Above 200 m it changed only one frame, and v2 answers that frame correctly anyway | Removes the over-25 s frame at 350 m; score unchanged | Config key and an A/B run | open | V6_EXPERIMENTS.md, decision |
| 1.2 | Reseed the RANSAC random generator before the LightGlue branch (`cv2.setRNGSeed(7)`; today it is seeded only before satwarp) | LightGlue answers change between runs because the generator state depends on how many satwarp fits ran. That noise was ±10–20 points per set in v6, and −20 on the held-out run (57ae66a8, 1dbf5118) | Runs become repeatable, so small changes can be measured. Changes some LightGlue answers, so it needs a new baseline run | One line and an A/B run | open | V6 step 4, the LightGlue flips |
| 1.3 | Fix the stale unit test `test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint` (the stub takes the wrong number of arguments) | Fails at HEAD and before v6 | Clean test suite | 10 min, CPU | open | V6_EXPERIMENTS.md |
| 1.4 | Package v6b for the container. `deploy/runtime_config.py` still uses the midterm model names; `geolocate.py` forces `mosaic_0.5m.tif` | Needed before any final submission | Submission-ready v6b | About half a day, plus a Docker test | open | RUN_PIPELINE_V5.md |
| 1.6 | Skip v2 only when less than 1.5 s is left, while the rescue still stops 2.5 s before the deadline. Today the skip check and the reserve are both 2.5 s, so a rescue that runs a little long makes v2 skip | v6b skips v2 on 9 held-out frames (v5b 0) and 9 on Set A + B; v2 hits its budget on 27 held-out frames. On the held-out run this cost 2 frames (dd5fa34d, 10c35294) | Gets back about 1–2 frames per 500; keeps max time under 25 s | Config / code change and an A/B run (fit on A/B, not on the held-out frames) | open, high priority | V6 step 5 |
| 1.5 | A coarse-search watchdog: cap coarse search at about 8 s, then go straight to v2 | 1cb2481a stalled 16 s in coarse search (normally 4 s) and lost 10 points | Protects against environment stalls; rare | Small code change and an A/B run | open, low priority | V6 step 4 |

## 2. Fine-tuning and training (the next phase)

The largest remaining loss below 200 m is **pinpointing**:
- In v5b, the true candidate was checked but had 0–4 inliers in 14 (Set A) and 16 (Set B) frames.
- 62 of v4's 89 declined frames had no match within ±4 m.

A better thermal-to-satellite matcher helps here more than a better search.

| # | Suggestion | Why | Expected effect | Cost | Status |
|---|---|---|---|---|---|
| 2.1 | Fine-tune the matcher (SuperPoint + MINIMA-LightGlue) on thermal frames paired with satellite renders | The truth candidate is checked but matches too few points | Largest expected gain: up to about 30 declined frames per set | Days of work. Training pairs come from the ground truth (render at the true pose) | open, next phase |
| 2.2 | Fine-tune or replace the coarse descriptor (CFOG / Swin / DINOv2) for thermal | Retrieval loss: the truth is not among the 300 coarse peaks in 20 (A) and 18 (B) frames | Recovers part of about 20 frames per set | Days of work | open |
| 2.3 | After 2.1, revisit MIND as a second coarse search | MIND is the better descriptor, but its extra candidates are useless until the verifier can confirm them | Retrieval gain once 2.1 works | A/B run | parked (waits for 2.1) |
| 2.4 | Re-fit the LightGlue and satwarp confidence gates after any matcher change | Gates were fitted on today's matcher's inlier counts | Keeps 0 wrong answers | CPU, fitted on Set A | parked (waits for 2.1) |

**Data-split warning for fine-tuning.** Set A, Set B and the held-out run use the **same 500 images**; only the prior offsets (seeds) differ. Training on any of these 500 images would make every later score, the held-out one included, look better than it is. Options:
- train on images outside the 500 (other flights or synthetic renders);
- split by image: train on Set A images, evaluate on Set B images only. The held-out figure would then no longer be clean.

Decide this before fine-tuning starts.

## 3. Final-phase coverage (from docs/FINAL_PLAN.md; need hardware or data)

| # | Suggestion | Status |
|---|---|---|
| 3.1 | Robustness tests at high altitude (351–3000 m) and at night. The pipeline is untested there, and gates fitted at 100–351 m may be unsafe | open (postponed by the user) |
| 3.2 | Jetson Orin NX timing and TensorRT. The 12–15 s mean is measured on an RTX 3050 | parked (hardware) |
| 3.3 | Height above ground from a DEM | parked (data) |
| 3.4 | Preprocessing for the 100 × 100 km region (estimated about 75 GB and about 16 h on the RTX 3050) | parked (map released 24–48 h before the final) |

## 4. Tested and rejected (do not re-propose without new evidence)

| Idea | Result | Source |
|---|---|---|
| Contradiction veto for LightGlue and rescue answers (≥ 15 inliers elsewhere) | No wrong answers on A/B to fix, and it costs points | V6 step 1 |
| 2048 keypoints in satwarp (v6a) | Gain within noise; caused the only wrong answer (f063e434, Set B) | V6 step 3 |
| v2 before LightGlue above 200 m | LightGlue and the rescue answer 350 m frames that v2 gets wrong | V5_RESULTS §10.1 |
| MIND, used 4 ways: head-start coarse search, rank-1 peak as an answer, as agreement evidence, merged lists | Each one either loses points, adds wrong answers, or gains 1–2 frames for 2 s per frame | V5_RESULTS §10 |
| Probe variants: yaw ±3°, altitude ±5 %, upscale 3 | No gain on the declined frames over base + inverted + upscale 1.5 | V6 step 1 probe |

## 5. Adopted (for the record)

| Version | Change | Set A / B effect |
|---|---|---|
| v6b | Variant pass (inverted thermal and upscale 1.5 on the top 5 list candidates) | +50 / 0 |
| v6b | Dominant-fit rule (rotation up to 20° with ≥ 60 inliers and ≥ 4 × any other geometry-OK fit) | +10 / +20 |
| v6b | v2 time reserve (`v2_min_time_s` 2.5, `v2_end_margin_s` 1.5) | −10 / 0; fixed the over-budget frames |

---

## Change log of this file

- 23 Nov 2026 (later): held-out v6b result added; new item 1.6 (v2 skip threshold); 1.2 gets the held-out evidence.
- 23 Nov 2026: created from the open items in V5_RESULTS.md, PIPELINE_V5.md §6, V6_EXPERIMENTS.md and FINAL_PLAN.md. New items: 1.2, 1.5 and the data-split warning in section 2.
