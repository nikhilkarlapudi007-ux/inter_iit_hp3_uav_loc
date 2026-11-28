# Suggestions log (all open ideas in one place)

Started 23 Nov 2026. From now on, every suggestion from an experiment is added here, not only in the experiment log. Review this file after a few experiments and decide what to do next.

**Current pipeline:** v8 (`configs/pipeline_config_v8.yaml`, adopted 28 Nov 2026) = v6b + the separate MIND pass (item 1.9, V8_EXPERIMENTS.md).
- Set A + Set B (500 frames, seed 7): **4214 / 5000 (84.3 %)**, 0 wrong. v6b scored 4150 (83.0 %).
- Time per image: mean 10.6 / 11.4 s (Set A / B, unchanged from v6b), max 25.4 s (the known 350 m v2 overrun, item 1.8).
- **Held-out 500: not run for v8** (user's decision, 28 Nov). The last held-out figure is v6b's: 4024 / 5000 (80.5 %), 2 wrong.

Previous: v6b (`configs/pipeline_config_v6b.yaml`, commit f4ede60): Set A + B 4150, held-out 4024 / 5000.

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
| 1.1 | (**not adopted**, v6c: score-neutral; the 350 m overrun is v2's post-processing, see 1.8) Run the v6 variant pass only below 200 m | The variant pass takes the 350 m frame f29a841f to 25.6 s. Above 200 m it changed only one frame, and v2 answers that frame correctly anyway | Removes the over-25 s frame at 350 m; score unchanged | Config key and an A/B run | open | V6_EXPERIMENTS.md, decision |
| 1.2 | Find why LightGlue is not repeatable. (First idea, reseeding before LightGlue, was wrong: `_branch_lg` already reseeds numpy, cv2 and torch, and LightGlue is not time-limited on the flipped frames.) Suspects: GPU non-determinism, cv2 RANSAC running in worker threads (`cv2.setRNGSeed` seeds only the calling thread), timers inside the kit | Between the v5b and v6b held-out runs, LightGlue found the same inlier count on only 38 of 123 frames where it ran in both. Flips cost or gain ±10–20 points per set and blur every comparison | Repeatable runs; on average score-neutral | Diagnostic: the same 25 frames twice (about 30 min GPU), then a fix if cheap | **closed** (V7 B1): matchers are deterministic in record mode. The flips come from timing: LightGlue's proposal stage gets only about 1.7 s, because the kit keeps a 6 s verification reserve and LightGlue starts with about 8.7 s. More LightGlue time gives the same 11 correct Set A answers, so there is no score reason to change it | V6 step 4, step 5, V7 B1 |
| 1.3 | Fix the stale unit test `test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint` (the stub takes the wrong number of arguments) | Fails at HEAD and before v6 | Clean test suite | 10 min, CPU | **adopted** (27 / 27 pass; the stubs lacked v5's `desc` argument) | V6_EXPERIMENTS.md |
| 1.4 | Package v6b for the container. `deploy/runtime_config.py` still uses the midterm model names; `geolocate.py` forces `mosaic_0.5m.tif` | Needed before any final submission | Submission-ready v6b | About half a day, plus a Docker test | open | RUN_PIPELINE_V5.md |
| 1.6 | (**not adopted**, v6c: removed all v2 skips but changed no Set A / B score; key `hybrid.v2_skip_time_s` kept, default off) Skip v2 only when less than 1.5 s is left, while the rescue still stops 2.5 s before the deadline. Today the skip check and the reserve are both 2.5 s, so a rescue that runs a little long makes v2 skip | v6b skips v2 on 9 held-out frames (v5b 0) and 9 on Set A + B; v2 hits its budget on 27 held-out frames. On the held-out run this cost 2 frames (dd5fa34d, 10c35294) | Gets back about 1–2 frames per 500; keeps max time under 25 s | Config / code change and an A/B run (fit on A/B, not on the held-out frames) | open, high priority | V6 step 5 |
| 1.7 | **Low-noise evaluation mode for fine-tuning comparisons:** compare matcher versions with record-mode runs (every branch on every frame with fixed budgets), or replace time caps with candidate-count caps in a benchmark-only mode | Two runs of the same pipeline differ by ±10–20 points per set from timing jitter (LightGlue 8 s minimum, satwarp 12 s cap at deep ranks) plus LightGlue non-determinism (B1) | Fine-tuning gains of 1–3 frames become measurable | Record mode already exists and is deterministic (V7 B1). `scripts/sim_budget_v5.py` needs the v6 rescue added. About half a day | open, **first step of the fine-tuning phase** | V7 A, B1 |
| 1.8 | v2's post-processing overruns at 350 m (f29a841f: 25.6–26.0 s with a 1.5 s end margin). Measure v2's post-loop time by altitude and set the margin from it, or cap the post-processing | Only frame over 25 s in v6c | Max time under 25 s | Small, CPU analysis from the logged times | open, low priority (28.5 s guard and 30 s limit hold) | V7 A |
| 1.9 | **Separate MIND pass** (`hybrid.mind_pass`, new key, off by default). Below 200 m, after the rescue, only on frames still declined, and in place of v2 there: one MIND FFT search, then satwarp on the top K = 1–3 MIND peaks (base input with ±4 m shifts, inverted, upscale 1.5). MIND-only fits must reach ≥ 30 inliers and ≥ 2× the best fit elsewhere. MIND never enters satwarp's ranked list (that is what v5m did wrong) | Simulated on the frames v6b declines: Set A +40 (4 correct / 0 wrong), Set B +40 to +60 (4–6 / 0). With the v6b 25 / 1.5× rule it gives 1 wrong on Set A (`ec109144`, 28 inliers). v2 accepted 0 of 83 declined low-altitude frames, so its time is free | About +40 per set | Code (reuses the `mind_coarse` parts), then record mode + simulator for K and the reserve (about 3.5 s), then an A/B run | **implemented and tested (v8, `configs/pipeline_config_v8.yaml`): Set A 2132 (v6b 2102), Set B 2082 (v6b 2048), 0 wrong, mean time unchanged.** 5 correct `mindpass` answers (+50) and 1 lost v2 agreement (−6), so **+44 per 500 attributable**. **Adopted 28 Nov 2026** (held-out not run, by the user's decision). Follow-ups: K = 3, fitted on Set A only | V8_EXPERIMENTS.md |
| 1.5 | A coarse-search watchdog: cap coarse search at about 8 s, then go straight to v2 | 1cb2481a stalled 16 s in coarse search (normally 4 s) and lost 10 points | Protects against environment stalls; rare | A stall inside a GPU FFT cannot be interrupted cleanly, and the later branches already shrink to the time left | rejected for now (1 stall in about 2000 frame runs) | V6 step 4 |

## 2. Fine-tuning and training (the next phase)

The largest remaining loss below 200 m is **pinpointing**:
- In v5b, the true candidate was checked but had 0–4 inliers in 14 (Set A) and 16 (Set B) frames.
- 62 of v4's 89 declined frames had no match within ±4 m.

A better thermal-to-satellite matcher helps here more than a better search.

| # | Suggestion | Why | Expected effect | Cost | Status |
|---|---|---|---|---|---|
| 2.1 | Fine-tune the matcher (SuperPoint + MINIMA-LightGlue) on thermal frames paired with satellite renders | The truth candidate is checked but matches too few points | Largest expected gain: up to about 30 declined frames per set | Days of work. Training pairs come from the ground truth (render at the true pose) | open, next phase |
| 2.2 | Fine-tune or replace the coarse descriptor (CFOG / Swin / DINOv2) for thermal | Retrieval loss: the truth is not among the 300 coarse peaks in 20 (A) and 18 (B) frames | Recovers part of about 20 frames per set | Days of work | open |
| 2.6 | Wider coarse yaw grid (±6° in 3° steps) | At most +3 frames in the list per set, +2.1 s per low-altitude frame (RETRIEVAL_STUDY §4) | 1–2 frames per set at best | A/B run | **dropped** for now (V7 log); revisit if satwarp gets faster |
| 2.7 | Variant pass on 10 candidates, satwarp cap 10 s | Rank 5–9 frames: 4 (A), 2 (B); satwarp answers 2 + 6 frames from ranks > 60 | Net about 0 | A/B run | **dropped** (V7 log) |
| 2.3 | After 2.1, revisit MIND as a second coarse search | MIND is the better descriptor, but its extra candidates are useless until the verifier can confirm them | Retrieval gain once 2.1 works | A/B run | **superseded by 1.9** (V8: the current verifier already confirms MIND's rank-0 peak on about 4 declined frames per set when the pass is kept separate) |
| 2.5 | Teammate's Swin-Tiny InfoNCE retriever (`swin_retriever_infonce_update/`): fine-tuned Swin with a 3-channel input (CLAHE, Sobel magnitude, inverted) and a 512-d head. Assessment in V7_EXPERIMENTS.md section 2. Its own benchmark (15 frames) shows no clear gain (recall@1 6.7 → 0 %, median rank 101 → 229). In our pipeline Swin only re-orders the 300 peaks and adds 1 window per 8 slots, so its upside is limited to about 5 frames per set of 250 | Needs to know which images it was trained on before any test on the dev set | Descriptor-level test on candidate crops (about 1 h), then index rebuild (about 20 min) and re-ranker refit | **parked** (user: leave it for now). Needs the training-image list before any test |
| 2.4 | Re-fit the LightGlue and satwarp confidence gates after any matcher change | Gates were fitted on today's matcher's inlier counts | Keeps 0 wrong answers | CPU, fitted on Set A | parked (waits for 2.1) |

**Data-split warning for fine-tuning.** Set A, Set B and the held-out run use the **same 500 images**; only the prior offsets (seeds) differ. Training on any of these 500 images would make every later score, the held-out one included, look better than it is. Options:
- train on images outside the 500 (other flights or synthetic renders);
- split by image: train on Set A images, evaluate on Set B images only. The held-out figure would then no longer be clean.
  - **V8: this split does not work.** 99 % of Set B frames overlap a Set A footprint by more than half (median 10 m
    apart), so it leaks almost completely.
  - Use a **spatial** split instead: 2 km cells with footprint-overlap exclusion, or cross-fitting, as in the
    teammate's bundle (`pipeline_handoff/src/benchmark/dataset/spatial_split.py`).
  - Expect small, unbalanced folds: the bundle's hold-out kept only 40 of 241 test queries
    (V8_MIND_DEM_FEASIBILITY.md §3.3).

Decide this before fine-tuning starts.

## 3. Final-phase coverage (from docs/FINAL_PLAN.md; need hardware or data)

| # | Suggestion | Status |
|---|---|---|
| 3.1 | Robustness tests at high altitude (351–3000 m) and at night. The pipeline is untested there, and gates fitted at 100–351 m may be unsafe | open (postponed by the user) |
| 3.2 | Jetson Orin NX timing and TensorRT. The 12–15 s mean is measured on an RTX 3050 | parked (hardware) |
| 3.3 | Height above ground from a DEM: AGL = `alt` + `alt_takeoff_pt_dem` − DEM, taken **per candidate** for satwarp, LightGlue and v2; the coarse search uses one template at the disc's DEM median, plus 2–3 scale templates only if the DEM spread is over about 8 % of the height; refit `alt_scale` on AGL. V8: score-neutral on the dev data (flat flights; the DEM explains part of the 2–3 % scale error but satwarp absorbs it). It protects low frames over hills, where a height error over 20 % breaks satwarp's scale check. **Ask the organisers which DEM and datum** `alt_takeoff_pt_dem` uses; get Copernicus GLO-30 or SRTM for the final map (the same DEM serves 3.6). The teammate's SRTM tile and DEM code are in `pipeline_handoff/dem/` | open (data in hand for dev; V8_MIND_DEM_FEASIBILITY.md §2) |
| 3.4 | Preprocessing for the 100 × 100 km region (estimated about 75 GB and about 16 h on the RTX 3050) | parked (map released 24–48 h before the final) |
| 3.5 | **Machine for the advance window.** The laptop cannot preprocess 100 × 100 km: about 250 GB raw + about 75 GB artefacts vs 46 GB free, 7.3 GB RAM, and about 16 h even with disk. Line up a workstation or cloud GPU with about 500 GB of disk (about 3–5 h estimated) | open, **high priority** (FINAL_SUBMISSION_TIMELINE.md) |
| 3.6 | **Map ingest for the real format** (the dev reference is CartoSat-3 PAN, single band, `ProcessingLevel=ORTHORECTIFIED` with CDEM10; we have never run on an unorthorectified or multi-band map; ask the organisers which Airbus product and processing level): RPC orthorectification (the PS says "not orthorectified"; `build_mosaic` has no RPC path) and 6-band input (today the mean of bands 1–3, possibly deep-blue / blue / green on Airbus 6-band). It must be frozen before the map is released | open, **high priority** |
| 3.7 | Full-scale preprocessing rehearsal: tile the dev mosaic to about 11× its area, then measure the time and disk use of the frozen `code/preprocess`; make it resumable | open |

## 4. Tested and rejected (do not re-propose without new evidence)

| Idea | Result | Source |
|---|---|---|
| Contradiction veto for LightGlue and rescue answers (≥ 15 inliers elsewhere) | No wrong answers on A/B to fix, and it costs points | V6 step 1 |
| 2048 keypoints in satwarp (v6a) | Gain within noise; caused the only wrong answer (f063e434, Set B) | V6 step 3 |
| v2 before LightGlue above 200 m | LightGlue and the rescue answer 350 m frames that v2 gets wrong | V5_RESULTS §10.1 |
| MIND, used 4 ways: head-start coarse search, rank-1 peak as an answer, as agreement evidence, merged lists | Each one either loses points, adds wrong answers, or gains 1–2 frames for 2 s per frame | V5_RESULTS §10 |
| Probe variants: yaw ±3°, altitude ±5 %, upscale 3 | No gain on the declined frames over base + inverted + upscale 1.5 | V6 step 1 probe |
| RoMa-family matcher (MatchAnything-RoMa, MINIMA-RoMa, from the teammate's bundle) as a replacement or second-opinion matcher | Frame by frame on 387 of our frames, with the crop centred on the truth: median error 6.5 m vs satwarp's 3.7 m. On v6b's 28 pinpointing losses: within 4 σ on 9, wrong accepts on 15–17. On the 33 retrieval losses: within 4 σ on 0. 0.5–0.6 s per pair on an A30, plus 1.6 GB of weights | V8 §3.2 |
| Cross-candidate consensus features (bundle) | Our candidates are at least 25 m apart; only 1 of 29 borderline declined frames had a supporting fit. The ±4 m shift rescue already covers overlapping renders | V8 §3.3 |
| Ray-based G1 position solver (bundle) | Less accurate than satwarp's similarity fit on the same frames | V8 §3.3 |

## 5. Adopted (for the record)

| Version | Change | Set A / B effect |
|---|---|---|
| v6b | Variant pass (inverted thermal and upscale 1.5 on the top 5 list candidates) | +50 / 0 |
| v6b | Dominant-fit rule (rotation up to 20° with ≥ 60 inliers and ≥ 4 × any other geometry-OK fit) | +10 / +20 |
| v6b | v2 time reserve (`v2_min_time_s` 2.5, `v2_end_margin_s` 1.5) | −10 / 0; fixed the over-budget frames |
| v8 | Separate MIND pass below 200 m (`hybrid.mind_pass`: top-1 MIND peak, 7 satwarp checks, ≥ 30 inliers and ≥ 2× rival, MIND cache prefetch) | +30 / +34, 0 wrong (+44 per 500 attributable to the pass) |

---

## Change log of this file

- 28 Nov 2026: v8 adopted as the current pipeline (held-out not run).
- 26 Nov 2026 (later): 1.9 implemented and tested as v8 (V8_EXPERIMENTS.md): +30 on Set A and +34 on Set B, 0 wrong.
- 26 Nov 2026: V8 feasibility study (V8_MIND_DEM_FEASIBILITY.md). New item 1.9 (separate MIND pass); 2.3 superseded; 3.3 DEM given a design; the data-split warning updated (the Set A / B image split leaks); RoMa, consensus features and the G1 solver from the teammate's bundle added to section 4.

- 25 Nov 2026: 3.5–3.7 added from the final-submission time estimate (FINAL_SUBMISSION_TIMELINE.md).
- 24 Nov 2026: v7 closed. v6c not adopted (1.1, 1.6); 1.2 closed (B1); 1.7 is the first fine-tuning step; 1.8 added; 2.6 and 2.7 dropped.
- 23 Nov 2026 (night): pre-fine-tuning experiment plan in V7_EXPERIMENTS.md; 1.1 and 1.6 in test (v6c); 1.2 corrected (the seed was not the cause); 1.5 rejected; 2.5 added (teammate's Swin).
- 23 Nov 2026 (later): held-out v6b result added; new item 1.6 (v2 skip threshold); 1.2 gets the held-out evidence.
- 23 Nov 2026: created from the open items in V5_RESULTS.md, PIPELINE_V5.md §6, V6_EXPERIMENTS.md and FINAL_PLAN.md. New items: 1.2, 1.5 and the data-split warning in section 2.
