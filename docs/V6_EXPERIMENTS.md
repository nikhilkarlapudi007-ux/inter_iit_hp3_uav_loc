# v6 experiments: no-training fixes on top of v5b (log)

Start: 23 Nov 2026, after the v5b held-out run (3984 / 5000). Baseline: `configs/pipeline_config_v5.yaml` (v5b).

**Rules:**
- fit on Set A (even rows, seed 7) and confirm on Set B (odd rows, seed 7);
- the held-out seeds 23–26 are not used for any decision;
- mean time per frame must stay ≤ 12–15 s (v5b: 10.9 s on the held-out set);
- nothing is committed unless a Set A/B run shows it improves the score;
- high-altitude robustness tests are out of scope here (user request), and so is fine-tuning (next phase).

## Step 0: where v5b still loses points (Set A / B, below 200 m)

| Cause | Set A frames | Set B frames |
|---|---|---|
| Retrieval: truth not among the 300 coarse peaks | 20 | 18 |
| Retrieval: in the peaks, not in the list / not reached | 3 | 2 |
| Pinpointing: truth checked, 0–4 inliers there | 14 | 16 |
| Pinpointing: truth checked, 5–14 inliers | 7 | 6 |
| Pinpointing: truth checked, ≥ 15 inliers, declined | 1 | 3 |

- Every declined frame ran satwarp to its 12 s cap (about 96 candidates).
- On declined frames the truth candidate is high in the *list* order: top 5 in 7/22 (A) and 9/25 (B), top 20 in about 70 %. By inliers it is usually not among the strongest fits, so the current rescue (top 3 fits by inliers) does not reach it.

## Step 1: fix 1, contradiction veto for LightGlue and rescue answers (offline, CPU) — not adopted

**Rule:**
- decline a LightGlue answer if satwarp has a fit with ≥ N inliers more than max(3 σ, 25 m) away;
- decline a rescue answer if LightGlue has such a fit.

| N | Set A | Set B |
|---|---|---|
| 10 | 1 correct answer lost | 5 correct lost |
| 15 (existing v2 threshold) | no change | **2 correct LightGlue answers lost**, 0 wrong removed |
| 20 | no change | no change |

Set A and B contain no wrong answers, so there is no evidence on them that the veto helps, and at N = 15 it costs points. It would only be justified by the two held-out wrong answers, which we do not use for decisions. **Not adopted.**

## Step 2: fine-stage input probe (offline, GPU, `scripts/fine_probe_v6.py`)

Frames: Set A/B, below 200 m:
- 47 declined frames with the truth verified;
- 50 controls (answered correctly by satwarp).

Each variant is run at the truth candidate and at the three strongest wrong candidates:
- thermal inversion;
- upscale 1.5× / 3×;
- 2048 keypoints;
- render heading ±3°;
- render altitude ±5 %.

Output: `dump/v6/fine_probe.jsonl`; report `dump/v6/fine_probe_report.md`.

### Step 2 results (`dump/v6/fine_probe_report.md`)

**Declined frames.** "Accepted" means the probe applies the production rule to the truth fit: geometry OK, ≥ 25 inliers, and ≥ 1.5 × the best geometry-OK wrong fit among the three probed.

| Variant | Set A accepted / 22 | Set B accepted / 25 | Wrong would win (A / B) | ms per verification |
|---|---|---|---|---|
| base (v5b) | 0 | 1 | 0 / 0 | ~140 |
| inv | 4 | 1 | 0 / 0 | ~130 |
| up1.5 | 3 | 3 | 0 / 0 | ~110 |
| up3 | 0 | 2 | 0 / 0 | ~190 |
| kp2048 | 2 | 5 | 0 / 0 | ~150 |
| yaw −3 / +3 | 0 / 1 | 3 / 0 | 0 / 0 | ~130 |
| alt −5 % / +5 % | 2 / 0 | 3 / 2 | 0 / 0 | ~130 |
| best of all 9 | 8 | 10 | 0 / 0 | ~1250 (all 9) |

**Controls (frames satwarp answers correctly).**

| Variant | Set A accepted / 25 | Set B accepted / 25 | Median truth inliers |
|---|---|---|---|
| base | 25 | 22 | 70 / 62 |
| inv | 11 | 11 | |
| up3 | 6 | 7 | |
| kp2048 | 24 | 23 | 107 / 111 |

- inv and up3 are bad as main settings, so they can only serve as a second look. kp2048 is the only setting that strengthens the truth fits on controls, at about +10 % time.
- **No variant recovers most frames, and the frames each one recovers barely overlap.** On Set A, inv and up1.5 recover the frames whose truth is rank 0–3 in the list. kp2048 recovers deeper ones (rank 18, 41). Set B's recoveries come mostly from kp2048 (ranks 0, 3, 10, 16).
- **Wrong fits grow little.** The strongest wrong fit (max over the 3 probed per frame) has a median of 10 with base and 11 with kp2048, and stays ≤ 25 in every variant.
- **Fix 2 (geometry).** Only 2 truth fits with ≥ 25 inliers fail the geometry check, both on Set B (764e3a5e, 2e1fe9fd):
  - 106 and 98 inliers, scale 1.00, rotation −13.9° and −14.7° (limit 10°);
  - position error 3.9 m and 3.0 m;
  - best wrong fit ≤ 12.
  
  Earlier finding: no wrong fit with ≥ 40 inliers fails the geometry check in any v5 run, so a "dominant fit" exception is low risk. It has no evidence on Set A, which has no such frame.

## Step 3: v6a, one combined production cycle (Set A, then Set B)

`configs/pipeline_config_v6a.yaml` = v5b plus four changes, each behind a key that defaults to v5b:

1. **`hybrid.satwarp.max_keypoints: 2048`.** Main satwarp pass (step 2: kp2048).
2. **`hybrid.satwarp.dominant: {max_rot_deg: 20, min_inliers: 60, ratio: 4}`.** A fit that fails only the rotation limit counts as geometry-OK if it has ≥ 60 inliers and ≥ 4 × every geometry-OK fit farther than max(3σ, 25 m). This is fix 2.
3. **`hybrid.satwarp.rescue.variants`.** After the existing jitter re-check, the deferred rescue re-verifies the first 5 list candidates twice:
   - thermal inverted, 1024 keypoints;
   - upscale 1.5, 1024 keypoints.
   
   These fits join the decision pool. The variant pass gets +2 s (`variant_max_time_s`), never past the v2 minimum. Its effect is to recover the rank 0–4 frames of step 2.
4. **`hybrid.v2_end_margin_s: 0.5`.** v2's loop ends 0.5 s earlier (the 25 s overruns, fix 5).

**Time.** v5b declined frames spend about 23 s:
- coarse 4.5 s;
- satwarp 13.5 s;
- LightGlue 2.5 s;
- rescue 1.5 s;
- v2 2.4 s.

That leaves about 2 s for the variant pass. Accepted frames get about 10 % slower satwarp (2048 keypoints), partly offset by earlier early stops.

**Code.**
- `src/geoloc/satwarp.py`:
  - `SatWarp(max_keypoints, dominant)`;
  - `prepare_query(invert)`;
  - `rescue(variants, ...)`;
  - `_decide` (`rot_loose` fits).
- `src/geoloc/lg_localizer.py`:
  - `_rescue`;
  - the `v2_end_margin_s` key;
  - new columns `satwarp__sw_rescue_nvar`, `sw_best_var`, `sw_dominant`.

**Smoke test** (6 Set A frames). The variant pass answers 5d7d243d and cef4c088 (both declined in v5b) within 1σ, at 21.9 s and 20.7 s.

**Runs** (uncommitted until they show a gain):

```bash
scripts/run_bench_resume.sh dump/v6/v6a_A.csv dump/v6/v6a_A.log --config configs/pipeline_config_v6a.yaml --start 0 --every 2 --seed 7
scripts/run_bench_resume.sh dump/v6/v6a_B.csv dump/v6/v6a_B.log --config configs/pipeline_config_v6a.yaml --start 1 --every 2 --seed 7
```

Compare against v5b_A 2042 and v5b_B 2038.

**Adoption rule.**
- Set A must improve, with 0 new wrong answers and a mean of ≤ 12–15 s.
- Set B must confirm (points ≥ v5b_B, no new wrong answers).
- The per-change columns show which change answered each frame. A change that wins nothing on A is dropped.

### Step 3, Set A run 1 (`dump/v6/v6a_A_run1.csv`, v2 end margin 0.5 s)

**Result: 2119 / 2500 vs v5b 2042 (+77).**

| Measure | v5b | v6a |
|---|---|---|
| Wrong answers | 0 | 0 |
| Answered | 205 | 215 |
| Mean time | 10.7 s | 10.2 s |
| Max time | 24.2 s | **25.9 s** |

13 frames improved and 7 worsened.

| Change | Frames | Points |
|---|---|---|
| Variant pass | 5 frames answered alone, 1 more by agreement with LightGlue, all previously declined | +60 |
| Dominant-fit rule | 1 frame (da20c60e: 121 inliers vs 7, rank 24) | +10 |
| 2048 keypoints (the rest) | wins: f323e41b, b7c6ce25 (declined → correct, as the probe predicted), plus 2 frames 6 → 10 | |
| | losses: 4 frames 10 → 6, 673f3282 LightGlue 10 → satwarp 3, 82d3e1fc correct → declined (15 vs 11 inliers) | |

**Over budget.** 7 declined frames end at 25.2–25.9 s. v2 starts with its 1.5 s minimum and runs 0.7–1.4 s past the end of its loop. The cause is the longer rescue.

Timing fix:
- `hybrid.v2_min_time_s: 2.5`: the rescue now stops 2.5 s before the deadline (v5b 1.5);
- `v2_end_margin_s: 1.5`.

This changes no decision rule. v2 answered no frame below 200 m in this run.

Set B and a Set A re-run are run with the final config (`dump/v6/pipeline_config_v6a_run2.yaml`).

### Step 3, Set B (`dump/v6/v6a_B.csv`, final timing config)

**Result: 2076 / 2500 vs v5b 2038 (+38). 1 wrong answer (v5b: 0).** Mean 10.5 s, **max 24.7 s**: the timing fix works. 13 frames improved and 6 worsened.

| Change | Effect on Set B |
|---|---|
| Dominant-fit rule | +20 (764e3a5e, 2e1fe9fd, as the probe predicted) |
| Variant pass | 0 frames (Set B's probe recoveries were not in the top 5) |
| 2048 keypoints (the rest) | about +18 net |

The 2048-keypoint net includes:
- 1 new **wrong** answer: f063e434, 110 m, main-pass fit with 26 inliers vs rival 8, 10 → −20;
- 4 correct v5b answers now declined.

**Can a threshold fix the wrong answer?** No inlier threshold separates it. Both sets have correct answers at 25–26 inliers with rivals of 6–10. Raising `min_inliers` to 30 would cost about 25 points on Set A and about 36 on Set B.

**Attribution over both sets:**

| Change | Set A | Set B |
|---|---|---|
| Variant pass | +50 | 0 |
| Dominant-fit rule | +10 | +20 |
| 2048 keypoints | −3 to +17 (two LightGlue changes not attributable) | +18, including the wrong answer |

**Decision.** Drop 2048 keypoints: it is noise-level and brought the only wrong answer. The Set A re-run of v6a was stopped (partial files in `dump/v6/aborted/`).

## Step 4: v6b = v6a without the 2048 keypoints

`configs/pipeline_config_v6b.yaml`:
- dominant-fit rule;
- rescue variant pass;
- v2 end margin 1.5 s and v2 minimum 2.5 s.

```bash
scripts/run_bench_resume.sh dump/v6/v6b_A.csv dump/v6/v6b_A.log --config configs/pipeline_config_v6b.yaml --start 0 --every 2 --seed 7
scripts/run_bench_resume.sh dump/v6/v6b_B.csv dump/v6/v6b_B.log --config configs/pipeline_config_v6b.yaml --start 1 --every 2 --seed 7
```

**Paused 23 Nov, 14:05 (user request).** v6b Set A was at 47 / 250 frames (checkpoint `dump/v6/v6b_A.partial.jsonl`); Set B had not started. To resume (the `--resume` flag is needed: without it the checkpoint is deleted):

```bash
nohup bash -c 'bash scripts/run_bench_resume.sh dump/v6/v6b_A.csv dump/v6/v6b_A.log --config configs/pipeline_config_v6b.yaml --start 0 --every 2 --seed 7 --resume && bash scripts/run_bench_resume.sh dump/v6/v6b_B.csv dump/v6/v6b_B.log --config configs/pipeline_config_v6b.yaml --start 1 --every 2 --seed 7' > dump/v6/v6b.runner.log 2>&1 &
```

### Step 4 results: v6b (resumed after the pause at frame 47; frames after the restart ran at v5b speed)

| Run | Points | Wrong | Answered | Mean / p95 / max time |
|---|---|---|---|---|
| v5b Set A | 2042 / 2500 | 0 | 205 | 10.7 / 23.3 / 24.2 s |
| **v6b Set A** | **2102 / 2500 (+60)** | **0** | 213 | 10.8 / 24.4 / 25.2 s |
| v5b Set B | 2038 / 2500 | 0 | 205 | 11.2 / 23.7 / 25.1 s |
| **v6b Set B** | **2048 / 2500 (+10)** | **0** | 206 | 11.3 / 24.4 / 25.6 s |

**Set A, 10 frames changed:**

| Frame(s) | Change | Cause |
|---|---|---|
| 5d7d243d, cef4c088, 2af00a7e, f174ef67, 0b22ad84 | declined → correct, +50 | variant pass (the last one by agreement with LightGlue); all at list rank 0–3 |
| da20c60e | declined → correct, +10 | dominant-fit rule: 70 inliers vs 4, rank 24 |
| a15f911d, 60eee92e | declined → correct, +20 | LightGlue, in v6a as well |
| 6bf712cf | v2 correct → declined, −10 | v2 now has less time |
| 1cb2481a | correct → declined, −10 | coarse search took 16.1 s instead of the usual 4.2 s: an environment stall at the pause, last frame before it. It answered in 7.1 s in v6a |

**Set B, 3 frames changed:**

| Frame(s) | Change | Cause |
|---|---|---|
| 764e3a5e, 2e1fe9fd | declined → correct, +20 | dominant-fit rule: 109 / 108 inliers vs 0 / 4 |
| 1dbf5118 | LightGlue correct → declined, −10 | as in v6a |

f41da8aa (350 m) was answered by the variant pass instead of v2, correct both times.

**About the LightGlue changes (a15f911d, 60eee92e, 1dbf5118):** none of the v6b changes acts before LightGlue on these frames. They are run-to-run variation. (Correction, 23 Nov 2026 night: this line first blamed the cv2 RANSAC random state, but `_branch_lg` already reseeds numpy, cv2 and torch right before LightGlue, and LightGlue used only about 3 s of its 8 s budget on these frames. The source is still unknown; see `docs/V7_EXPERIMENTS.md`, experiment B1.) These changes are counted in the totals but not credited to v6.

**Changes credited to v6b:**

| Change | Set A | Set B |
|---|---|---|
| Variant pass | +50 | 0 |
| Dominant-fit rule | +10 | +20 |
| Timing fix (less time for v2) | −10 | 0 |

**Time.** The mean is unchanged (+0.1 s) and within the 12–15 s limit.

Two frames are over 25 s:
- 1cb2481a: the stall above.
- f29a841f, 350 m, 25.57 s. This is the frame that already overran in v5b (25.12 s). At 350 m the rescue with the variant pass takes 4.5 s, and v2 still runs about 2 s past its loop end.

Both are far inside the 30 s competition limit and the 28.5 s hard guard of the container entry point. A cleaner fix is to run the variant pass only below 200 m. Its only effect above 200 m was f41da8aa, which v2 answers correctly anyway. **Not tested yet.**

**Decision: v6b adopted as the current pipeline.** It improves both sets with 0 wrong answers at the same mean time.
- v6a (2048 keypoints) is kept as a config for the record only.
- The held-out 500 has **not** been run for v6b. Run it only as a final figure.

**Unit tests:** 26 pass. 1 fails (`test_v3.py::test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint`, a test stub with the wrong argument count). It also fails at commit 3237a04 without the v6 changes, so it is pre-existing and unrelated.

## Step 5: held-out 500 for v6b (final figure only, 23 Nov 2026)

`CFG=configs/pipeline_config_v6b.yaml OUT=v6b_final bash scripts/run_v3_final.sh` → `dump/v6b_final_c{0..3}.csv`. This is the fifth use of seeds 23–26. Nothing below was used to change any setting.

| Held-out 500 | Points | Answered | Wrong | Mean / median / max time | Over 25 s |
|---|---|---|---|---|---|
| v5b | 3984 (79.7 %) | 406 | 2 | 10.9 / 5.9 / 25.3 s | 2 |
| **v6b** | **4024 (80.5 %)** | 410 | 2 | 11.1 / 6.1 / 24.8 s | **0** |

By altitude band: 0–120 m 910 → 920; 120–160 m 1198 → 1228; 160–400 m unchanged (1876).

**Frame by frame against v5b: 8 better, 4 worse, net +40.**

| Frame(s) | Change | Cause |
|---|---|---|
| 764e3a5e, da20c60e, 2e1fe9fd | declined → correct, +30 | dominant-fit rule (answered at 7–8 s) |
| 5d7d243d, cef4c088, 882b1bfd, 2af00a7e, f174ef67 | declined → correct, +50 | variant pass (answered at 20–23 s) |
| 57ae66a8, 1dbf5118 | LightGlue correct → declined, −20 | LightGlue run-to-run flips (LightGlue runs before anything v6 adds; cause unknown, not the RANSAC seed, see V7 experiment B1). 1dbf5118 also flipped on Set B |
| dd5fa34d | v2 correct (conf 0.95) → declined, −10 | v2 had less time and its truncated search ended elsewhere (conf 0.06) |
| 10c35294 | satwarp + v2 agreement → declined, −10 | v2 skipped (`no_time`): the rescue ended just inside v2's 2.5 s reserve, and the skip check uses the same 2.5 s |

- **Wrong answers:** the same two frames as v5b (1f5143df, LightGlue at 109 m; b49af0de, satwarp at 150 m), with the same answers. v6 added none.
- **Gains are on the same images as on Set A / B.** All three sets use the same 500 images; only the prior offsets differ. The held-out run confirms that the gains survive new offsets; it is not evidence on unseen images.
- **v2 is squeezed.** v6b skips v2 on 9 held-out frames (v5b 0), and v2 hits its budget on 27 (v5b 0); Set A + B show the same (9 skips, 35 budget hits). That costs 2 frames here. Candidate fix: skip v2 only below 1.5 s, while the rescue still stops 2.5 s before the deadline (`docs/SUGGESTIONS.md` item 1.6). It must be fitted on Set A / B, not on these frames.
- **Timing:** no frame over 25 s (v5b had 2); mean +0.15 s.
