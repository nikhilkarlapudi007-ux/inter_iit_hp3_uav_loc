# v7 experiments: last no-training improvements before fine-tuning (plan and log)

Start: 23 Nov 2026 (night), after the v6b held-out run (4024 / 5000).

Baseline: v6b (`configs/pipeline_config_v6b.yaml`).

| Baseline score | Points |
|---|---|
| Set A | 2102 |
| Set B | 2048 |
| Held-out | 4024 |

**Rules:**
- same as v6: fit on Set A, confirm on Set B;
- the held-out seeds 23–26 are run once, at the end, for an adopted version only;
- mean time must stay within 12–15 s per frame;
- commit only what improves the score;
- one GPU job at a time.

Every idea and its status is also in [SUGGESTIONS.md](SUGGESTIONS.md).

---

## 1. Plan

| ID | Experiment | Type | GPU time | Depends on | Status |
|---|---|---|---|---|---|
| **A** | **v6c timing fixes:** skip v2 only below 1.5 s (v6b skipped it on 9 held-out frames); variant pass only below 200 m (the 350 m frame at 25.6 s). No decision rule changes | A/B run | 1 h 30 min | — | **running** (started 23 Nov night) |
| D1 | Fix the stale unit test | code | — | — | **done**: the stubs lacked the `desc` argument added in v5; 27 / 27 pass |
| B1 | **LightGlue repeatability:** the same 25 low-altitude Set A frames, twice, with an identical config. Count differing LightGlue outputs and locate the source (GPU kernels, cv2 RANSAC in worker threads, kit timers). Fix it if cheap | diagnostic | 30 min | A done | **done**: deterministic; noise is timing; no change (log) |
| B2 | (**dropped**: already answered by RETRIEVAL_STUDY.md §4, see the log) **Retrieval misses:** for the about 38 Set A / B frames where the truth is not among the 300 coarse peaks, find where the truth ranks in the full CFOG surface. Repeat with yaw ±6° / ±8° and altitude ±5 %. This shows whether more peaks or a wider yaw grid can help | diagnostic | 30 min | A done | planned |
| B3 | **Teammate's Swin-InfoNCE retriever:** descriptor-level test (section 2) | diagnostic | 1 h | B1, and the list of images it was trained on | **parked** (user, 23 Nov night: leave the Swin part for now) |
| C1 | **Time rebalance for the variant pass:** satwarp cap 12 → 10–11 s, variant pass on the first 10 list candidates instead of 5, variant cap +2 → +4 s. On declined frames the truth is in the first 5 list candidates in 7/22 (A) and 9/25 (B), in the first 20 in about 70 % | A/B run | 1 h 30 min | A | **dropped** after sizing (log) |
| C2 | **Wider yaw grid in the coarse search,** only if B2 shows yaw is the cause: ±6° in 3° steps (v4 study: 17 recovered, 1 lost, +2 s coarse). The extra time comes out of the satwarp cap | A/B run | 1 h 30 min | B2 | **dropped** (log) |
| C3 | **Teammate's Swin in the pipeline,** only if B3 shows a retrieval gain: rebuild the window index with its preprocessing (about 20 min), refit the re-ranker on Set A, confirm on Set B | A/B run | 2 h | B3 | **parked** |
| F | **Held-out 500** for the final adopted version | final figure | 1 h 35 min | all above | at the end |

Order: A → B1 → B2 → C1 → (C2, B3 → C3 if justified) → F. The total is about 6–10 h of GPU time, depending on which conditional runs happen.

**Not planned** (see SUGGESTIONS.md section 4 for the evidence):
- contradiction veto (no Set A / B evidence; costs points);
- 2048 keypoints;
- MIND;
- coarse-search watchdog (a GPU FFT stall cannot be interrupted cleanly; it happened once in about 2000 frame runs).

---

## 2. Teammate's Swin-Tiny InfoNCE retriever (`swin_retriever_infonce_update/`): assessment

### What it is

A replacement for `src/geoloc/swin_retriever.py` with the same interface, plus a 114 MB checkpoint (`weights/swin_tiny_infonce.pth`). It changes three things.

1. **Input:** a 3-channel stack instead of grey replicated three times:
   - CLAHE grey;
   - Sobel gradient magnitude;
   - inverted CLAHE grey.
2. **Model:** Swin-Tiny fine-tuned with a symmetric InfoNCE (contrastive) loss on thermal–satellite pairs from "the Dahisar flight":
   - stages 0–1 frozen, stages 2–3 trained;
   - a new 768 → 512 projection head.
   - The checkpoint loads safely as plain weights (`weights_only=True`). It has 178 tensors, including the projection head and a learned `logit_scale`.
3. **Multi-scale query:** the query descriptor is averaged over a centre crop at 0.85×, the image at 1.0×, and a reflect-padded copy at 1.18× (weights 0.2 / 0.6 / 0.2). It is on by default, at 3 forward passes per query.

### Its own evidence

`final_5km_retrieval_benchmark.json`, 15 frames:

| Method | R@1 | R@10 | R@50 | Median rank |
|---|---|---|---|---|
| Baseline Swin (zero-shot, grey) | 6.7 % | 13.3 % | 40.0 % | 101 |
| Swin InfoNCE (fine-tuned) | 0 % | 26.7 % | 33.3 % | 229 |
| Swin InfoNCE + multi-scale | 6.7 % | 20.0 % | 33.3 % | 221 |

On 15 frames one frame is 6.7 %, so none of these differences is meaningful. Recall@1, recall@50 and the median rank all got *worse* with fine-tuning. The docstring claims "88.0 % Recall@10 on unseen Set B holdout" and "~85 ms on Jetson Orin NX", but nothing in the folder supports either number.

### Where Swin sits in our pipeline, and the most it could gain

Swin does **not** decide where the drone is. In v6b it does two things below 200 m:
1. one of four inputs to the logistic re-ranker that orders the 300 CFOG peaks (z(Swin), weight 0.71);
2. a source of extra candidates: one top-10 Swin window per 8 list slots.

The v5b loss table (frames per 250, below 200 m) bounds what any re-ranker can win:

| Loss | Set A | Set B | Can a better Swin fix it? |
|---|---|---|---|
| Truth not among the 300 CFOG peaks | 20 | 18 | only through the extra windows, if Swin ranks the true window in its top 10 over the whole disc. Zero-shot it rarely does |
| In the peaks but not reached by satwarp | 3 | 2 | yes: better order |
| Truth checked, matcher found too few points | 22 | 25 | no |

So the realistic upside is **about 0–5 frames per set (0–50 points)**, plus earlier early stops (a little time). The pinpointing loss, the largest one, is out of its reach.

### Integration problems (it is not a drop-in replacement)

1. **The window index must be rebuilt with the new model and the new preprocessing.** Our index (`dataset/reference/mosaic_1m_swin_*.npz`) holds 768-d ImageNet-Swin descriptors of grey windows, and the new query descriptor is 512-d. Dropping in the file without a rebuild fails on the dimension mismatch.
2. **The README's rebuild command builds the wrong index.** `scripts/build_desc_index.py` goes through our `DescriptorRetriever`: timm model, our grey preprocessing, no projection head. Pointed at `swin_tiny_infonce.pth`, it would not apply the 3-channel input or the 512-d head, so the index and the query would live in different spaces. The index has to be built with the teammate's `SwinRetriever.extract_batch_descriptors`.
3. **Our config passes the ImageNet weights explicitly** (`lg.swin_weights: weights/swin_tiny_patch4_window7_224.pth`). With the new file in place and the config unchanged, the class would load the ImageNet backbone with the new 3-channel preprocessing. That silently mixes inputs against the old index.
4. **The re-ranker must be refitted.** `weights/rerank_model_v4_cheap.json` was fitted on the old z(Swin). A new descriptor has a different score distribution and needs a new fit on Set A.
5. **Reflect padding** in the 1.18× query scale creates mirrored structure that is not in the map. This may hurt as much as it helps.

### The blocking question: which images was it trained on?

The dev frames lie at about 19.12° N, 73.08° E, the Dahisar area near Shilphata (Thane). "The Dahisar flight" is therefore very probably **our own dev set**. Set A, Set B and the held-out run all use the same 500 images, so:
- if it was trained on all 500 images, **no** test on our data can show its real value. Every score would be inflated;
- if it was trained on Set A images only (even rows), we can test on Set B images only (odd rows). The re-ranker is then refitted by cross-validation within Set B, because Set A's Swin scores would be inflated.

**Needed from the teammate:** the exact list of training and validation images (file names or row indices), and the training script.

### Planned test (B3), once the training images are known

1. For every Set B frame below 200 m (the images not used for training), take the candidates satwarp saw (`sw_cands` in `dump/v6/v6b_B.csv`). Cut the 1 m map at each candidate with the footprint the pipeline uses.
2. Score each candidate with:
   - the old Swin;
   - the new Swin, with and without the multi-scale query;
   - DINOv2.
3. Measure the truth's rank among the candidates for each descriptor alone, and for the re-ranker refitted by 5-fold cross-validation with each descriptor (recall@5/10/20/40).
4. Measure the extra-window recall: is the truth's window in the descriptor's top 10 over the whole disc?
5. Go to C3 (the full A/B run) only if recall@10 or the window recall improves clearly, by 3 frames or more on Set B.

### Verdict so far

**Not useful to add as it stands, and not yet testable fairly.** The idea is sound: a domain-adapted descriptor is exactly what retrieval needs. But:
- its own benchmark shows no gain;
- its likely training data overlaps our evaluation images;
- our pipeline uses Swin only as a re-ranking signal with a small ceiling (0–5 frames per set);
- it needs an index rebuild and a re-ranker refit to integrate at all.

If the teammate can show training on images outside our test split, B3 is cheap and settles the question.

---

## 3. Log

### Experiment A: v6c timing fixes (started 23 Nov 2026, night)

Code (`src/geoloc/lg_localizer.py`; both keys default to v6b behaviour):
- `hybrid.v2_skip_time_s`: v2 is skipped only below this (v6c 1.5 s). The rescue / variant pass still stops `v2_min_time_s` (2.5 s) before the deadline.
- `hybrid.satwarp.rescue.variant_max_alt_m`: the variant pass runs only below this altitude (v6c 200 m).

Config: `configs/pipeline_config_v6c.yaml`.

Runs: `dump/v7/v6c_A.csv`, then `dump/v7/v6c_B.csv`.

**Results (24 Nov 2026):**

| | Set A | Set B | v2 skipped (A / B) | Max time (A / B) | Over 25 s |
|---|---|---|---|---|---|
| v6b | 2102 | 2048 | 6 / 3 | 25.15 / 25.57 s | 1 / 1 |
| v6c | 2102 | 2038 | **0 / 0** | 24.95 / 25.97 s | 0 / 1 |

Mean time: A 10.85 s in both runs; B 11.31 → 11.50 s. Wrong answers: 0 in both runs.

| Frame | Change | Cause |
|---|---|---|
| A 1cb2481a | declined → correct, +10 | the v6b run had a 16 s coarse stall here; normal this time (environment) |
| A 60eee92e | LightGlue correct → declined, −10 | coarse search 0.46 s slower, so LightGlue had less than its 8 s minimum (`no_time`). Nothing in v6c acts before LightGlue |
| B 0cf3a261 | satwarp correct → declined, −10 | truth at list rank 82. In v6b satwarp verified 83 candidates inside its 12 s cap; this time 82 |

**No change is caused by v6c.** All three are machine-speed jitter at hard time limits.
- **v2 skip threshold:** it removed every v2 skip, but no Set A / B frame changed because of it. The 2 held-out frames that motivated it cannot be used for the decision.
- **Variant pass below 200 m:** it skipped the variant pass on the 350 m frame f29a841f, but that frame still ended at 25.97 s. v2 itself runs about 2.5 s past its loop end there, more than the 1.5 s margin. The over-25 s problem at 350 m is v2's post-processing, not the rescue.

**Decision: v6c is not adopted** (no measurable gain on Set A / B). The two keys stay in the code with defaults that reproduce v6b. The config is kept for the record, like v6a.

**Lesson for fine-tuning comparisons.** Besides LightGlue's own non-determinism (B1), timing jitter at the hard limits moves frames run to run: the LightGlue 8 s minimum, and the satwarp 12 s cap reaching deep list ranks. Two runs of the *same* pipeline can differ by ±10–20 points per set. A matcher change needs a comparison that removes this: same-frame record-mode runs (fixed budgets per branch), or a count-based budget mode. See B1 and SUGGESTIONS.md item 1.7.

### B2, C1, C2: sized from existing data and dropped (23 Nov 2026, night)

The user asked to add only what is required or important. These three were checked against data we already have before spending GPU time on them.

**B2 / C2 (retrieval misses, wider yaw grid).** This was already measured in v4 (`docs/RETRIEVAL_STUDY.md` §4, `scripts/yaw_scan.py`, 161 Set B frames below 200 m).
- The yaw error is a spread around 0, not a bias.
- Nothing is gained beyond ±6°.
- The ±6° grid in 3° steps lists 17 of the 32 frames the single template lost, against 13 for today's −4/0/+4. It loses one frame the single template finds. That is a net +3 frames *in the list* (an upper bound; not all of them would be answered), for +2.1 s per low-altitude frame.
- Altitude-scale hypotheses (±5 %) lose 4 frames and recover 1.

Hard frames already end at about 24.3 s, so the 2.1 s would have to come out of satwarp's 12 s. **Expected gain: 1–2 frames per set at best, with a time cost. Dropped.**

**C1 (more candidates in the variant pass, less satwarp time).** Truth list rank on the frames v6b declines below 200 m:

| v6b, below 200 m | Declined | Truth not in list | Rank 0–4 | Rank 5–9 | Rank 10–19 | Rank ≥ 20 |
|---|---|---|---|---|---|---|
| Set A | 39 | 21 | 1 | 4 | 9 | 4 |
| Set B | 44 | 20 | 8 | 2 | 7 | 7 |

- **Gain side:** extending the variant pass from 5 to 10 candidates reaches 4 + 2 more frames. The variant pass converted 5 of the Set A rank-0–4 frames and 0 of the Set B ones, so the expected gain is about 1–2 frames.
- **Cost side:** taking the time from satwarp (12 → 10 s) cuts its last ~17 verifications. satwarp answered 2 (A) and 6 (B) frames from list ranks above 60, up to rank 85.

**Expected net about 0. Dropped.**

**Reading.** The no-training levers below 200 m are close to used up:
- about 20 frames per set are not in the 300 peaks at all (descriptor gap);
- most of the rest fail at the matcher with the truth in hand.

Both need training: a cross-modal coarse descriptor and a fine-tuned matcher. After experiment A and the repeatability check B1, the next step is fine-tuning.

### B1: LightGlue repeatability (24 Nov 2026)

**Run.** v6b in record mode (`--set hybrid.record_all=true`: every branch on every frame, each with its own fixed budget), twice. The frames were the first Set A rows below 200 m: `--start 0 --every 2 --seed 7 --max-alt 200 --limit 25`, which gave 16 frames, because the limit counts rows before the altitude filter. Outputs: `dump/v7/b1_rec_r1.csv` and `b1_rec_r2.csv`.

**Result: fully repeatable.** Every compared field was identical on all 16 frames:
- satwarp: candidates verified, decision, error;
- all 622 per-candidate satwarp fits, to the inlier;
- LightGlue: inliers, tiles attempted, exit reason, decision;
- v2: decision and error.

The matchers are deterministic for a given input and budget.

**So the run-to-run differences come from timing.** In production LightGlue gets the time that is left, and its kit (`src/geoloc/lg_fine/fine_core.Budget`) opens the proposal stage only while `elapsed < budget − margin (1 s) − verification reserve (6 s)`:
- On Set A + B, LightGlue starts with a median of **8.7 s** left (range 8.2–10.7 s). The proposal stage therefore gets only about **1.7 s**, and it attempts a median of 13 proposals. With the full 20 s budget it always attempts 20–22.
- Where the 1.7 s window ends moves with machine speed, so the set of proposals, and sometimes the answer, changes. This was the case on 57ae66a8 (12 → 10 attempted) and 1dbf5118.
- LightGlue then finishes in about 3 s, leaving about 5 s of its reserve unused.

The other two jitter sources are the ones seen in experiment A: the LightGlue 8 s minimum and satwarp's 12 s cap at deep list ranks.

**Does giving LightGlue its full proposal stage gain points? No.** On the 63 Set A frames where LightGlue ran in v6b:
- production LightGlue (starved proposal stage): 11 correct answers;
- the record run with the full 20 s budget, scored with the production v5 gate: the same 11 frames, 0 wrong (`dump/v5/v5_A.csv`).

A smaller verification reserve would make runs less noisy, but it would not raise the score. It is not worth an A/B run.

**Decision:** no pipeline change.

**Consequence for fine-tuning:** compare versions with **record-mode runs**, which are deterministic, plus the budget simulator. Do not compare two production runs, because they differ by ±10–20 points per set from timing alone. `scripts/sim_budget_v5.py` needs updating for the v6 rescue (variant pass, dominant-fit rule) before it can stand in for a production run. That is SUGGESTIONS.md item 1.7, the first step of the fine-tuning phase.

---

## 4. Conclusion of v7 (24 Nov 2026)

| Experiment | Outcome |
|---|---|
| A: v6c timing fixes | not adopted: score-neutral on Set A / B (2102 / 2038 vs 2102 / 2048, all changes timing jitter); keys kept, default off |
| D1: stale unit test | fixed, 27 / 27 |
| B1: LightGlue repeatability | the matchers are deterministic; production noise is timing. More LightGlue time adds no correct answer on Set A. No change |
| B2, C1, C2 | dropped after sizing from existing data (expected 0–2 frames per set) |
| B3, C3: teammate's Swin | parked (user) |

**v6b stays the current pipeline:**

| v6b | Score |
|---|---|
| Set A | 2102 |
| Set B | 2048 |
| Held-out | 4024 / 5000 (80.5 %) |

No held-out run was needed, because nothing new was adopted.

**The no-training levers are used up.** What is left below 200 m needs learning:
- about 20 frames per set where CFOG never lists the truth (a cross-modal coarse descriptor);
- about 23 frames per set where the matcher finds too few points at the truth (a fine-tuned matcher).

**Before fine-tuning starts, two decisions are needed** (SUGGESTIONS.md section 2):
1. **which images to train on.** All three evaluation sets use the same 500 images;
2. **the evaluation protocol:** record mode plus the simulator (item 1.7).
