# v5 experiments: log

Started 23 Nov 2026, about 01:20. This file is the running record of what was done, in order, and why. Results go to `docs/V5_RESULTS.md`, raw outputs to `dump/v5/`.

## Ground rules

- **Backup point:** branch `pipeline-v3`, commit `7552188`, tag `v4-baseline`. Copies of every file that may change are in `backup/v4_baseline/`, with restore steps in its `README.md`.
- **Midterm pipeline untouched:** tag `midterm-hybrid`, `configs/pipeline_config.yaml`, `deploy/`, `dataset/reference/`.
- **Every v5 change is off by default.** v5 has its own config (`configs/pipeline_config_v5.yaml`) and its own gate files (`weights/*_v5.json`), so `configs/pipeline_config_v4.yaml` still runs v4.
- **Data use:** fit on Set A (even rows, offset seed 7) and confirm on Set B (odd rows, seed 7). Nothing is tuned on the 500 (seeds 23–26).
- **One GPU job at a time.**

## Why this order

From `docs/V4_STAGE_RESULTS.md`, below 200 m:
- the fine stage loses 1316 points: 130 frames are declined although satwarp checked the true candidate;
- coarse retrieval loses 680 points: 68 frames never reach satwarp.

The declined frames got candidates as close to the truth as the accepted ones (median 3.6 m). Re-checking them at the exact true position still gives a median of 4 inliers, against 25 needed. So the matcher (SuperPoint + LightGlue) fails on these thermal/satellite pairs, and the first test is of cross-modal matchers.

| Step | What | Planned time |
|---|---|---|
| 1–3 | Offline comparison of fine matchers inside satwarp | about 2 h |
| 4 | One set of code changes: LightGlue early exit off; LightGlue tiles ranked from the re-ranked list; the new matcher as a fallback if step 3 is positive | 1–1.5 h |
| 5 | Set A run with all branches recorded | 1.5–2 h |
| 6 | Gate refit on Set A | 20 min |
| 7 | Set B confirmation | about 1 h |
| 8 | Stage tables against v4 | 15 min |
| 9 | Coarse experiment: a second hand-made dense descriptor next to CFOG | 1.5–2 h |

## Log

### Setup
- Renamed branch `final-dev` to `pipeline-v3`. Committed v3 and v4 with the backup folder, tagged `v4-baseline`.
- Added `weights/convnext_tiny_timm.pth` to `.gitignore`: unused by v4 and over GitHub's 100 MB limit.
- Downloaded the MINIMA weights from https://github.com/LSXI7/storage/releases/tag/MINIMA into `weights/v5/` (gitignored):
  - `minima_loftr.ckpt`, 46 MB;
  - `minima_xoftr.ckpt`, 44 MB.
- Cloned https://github.com/OnderT/XoFTR (commit `e0fbea4`) into `third_party/XoFTR` (gitignored).
- Installed `einops` and `yacs` into the `hp3_gpu` environment.

### Step 1: fine-matcher comparison
- **New `src/geoloc/dense_match.py`:** `DenseMatcher` wraps LoFTR (kornia implementation) and XoFTR, both with MINIMA multimodal weights.
  - Images are upscaled 2×, like the SuperPoint path, and sized to a multiple of 8.
  - Matches are kept only inside the eroded valid masks.
  - For XoFTR, image0 is the visible render and image1 the thermal frame, as in its training.
- **`src/geoloc/satwarp.py`:** the RANSAC part of `verify` moved into `_fit`, so both matcher paths share it. `verify_dense` was added, and the query dict now also carries the undistorted thermal image. `verify` behaves exactly as before.
- **New `scripts/matcher_probe.py`:** for 159 frames it renders the satellite at the true candidate and at the three strongest wrong candidates of the v4 run, and runs four matchers (v4 SuperPoint + LightGlue with early exit on, the same with it off, MINIMA-LoFTR, MINIMA-XoFTR). The frames are:
  - 89 declined by v4;
  - 50 below 200 m that v4 answered correctly;
  - 20 at 200 m and above that v4 answered correctly.
- Output: `dump/v5/matcher_probe.jsonl`, log `dump/v5/matcher_probe.log`.
- The first pass crashed in `_fit`, which still used the candidate position from the old function body (`cx`/`cy`). Fixed by taking them from the result dict, then restarted.
- The first full pass gave almost no dense matches (median 0–2). Cause: the 2× upscale copied from the SuperPoint path. LoFTR and XoFTR expect images near their training resolution; on one frame the raw matches fell from 134/177 at 1× to 56/13 at 2×. The SuperPoint + LightGlue results of that pass are valid (`dump/v5/matcher_probe_up2.jsonl`).
- Dense matchers re-run at 1.0× and 1.5× (`dump/v5/matcher_probe_dense.jsonl`, log `dump/v5/matcher_probe_dense.log`).

### Step 3: result and decision (about 02:00)
Full table: `dump/v5/matcher_probe_report.md`. Summary: `docs/V5_RESULTS.md` §1.
- **MINIMA-LoFTR and MINIMA-XoFTR are much weaker than SuperPoint + LightGlue here.** At the true candidate below 200 m, on frames v4 answers, they find a median of 3–4 inliers against 64. On the declined frames the median is 0. They work only at 200 m and above, where v4 already answers every frame.
- **As a fallback after LightGlue declines, the best recovers 2 of 88 declined frames.** Not worth 0.12–0.25 s per check.
- **Turning off LightGlue's early exit helps:** 12 of 88 declined frames accepted at T = 25 (3 with it on), 16 at T = 20, and none of the 264 wrong candidates passes.
- **Decision:** no new matcher in v5. Step 4 keeps the early exit off and the tile-ranking fix, and adds an optional re-check at shifted centres when satwarp declines.
- **Not tried: MINIMA-RoMa.** It is a much larger model (DINOv2-L backbone), likely does not fit the 4 GB laptop GPU, and would take seconds per check on the Orin.

### Step 4: code changes (commit `1603af8`)
All three are config keys whose defaults keep v4 behaviour; `configs/pipeline_config_v5.yaml` turns them on.
1. **`hybrid.lightglue_depth_confidence: -1`:** LightGlue's early exit is turned off. The matcher is shared by satwarp and the LightGlue tile branch.
2. **`hybrid.lg_tile_source: verifier_order`:** LightGlue's 10 tiles are ranked from the satwarp candidate list (re-ranked, yaw-merged) instead of the nominal CFOG peaks (`LGLocalizer._retile_from_candidates`).
   - Tile score is the candidate's CFOG score; window candidates get the lowest dense score.
   - These scores feed the LightGlue gate features `coarse_tile_rank`, `coarse_tile_s1` and `coarse_tile_ratio`, so the gate must be refitted (step 6).
3. **`hybrid.satwarp.rescue: {top: 3, step_m: 4, max_time_s: 2.5}`:** when satwarp's decision fails the rule (at least 25 inliers and at least 1.5 × the rival), the 3 strongest fits are re-checked at 4 centres shifted by ±4 m, and the decision is taken again over all fits (`SatWarp.rescue`).
   - The pre-rescue decision is recorded (`satwarp__sw_pre_*`), so one run evaluates the rescue on and off.
   - The rescue gets its own 2.5 s cap, outside satwarp's 12 s cap.

`dev_benchmark.py` also records `gt_tile_rank_nominal`, the true tile's rank in the v4 order.

A 3-frame smoke test passed: on one frame the true tile moved from rank 3 to rank 0.

### Step 5: Set A record-all run (started 02:13)
`scripts/run_bench_resume.sh dump/v5/v5_A.csv dump/v5/v5_A.log --config configs/pipeline_config_v5.yaml --start 0 --every 2 --seed 7 --set hybrid.record_all=true`
- Every branch runs on every frame, without the satwarp cap.
- About 22 s per frame, so about 1.5 h.

### Steps 6–8 and 9: queued (`scripts/run_v5_queue.sh`, log `dump/v5/queue.log`)
The queue is resumable and runs one GPU job at a time.
1. Waits for Set A.
2. `scripts/fit_gates_v5.py --write`:
   - refits the LightGlue gate into `weights/confidence_model_dense_lg_v5.json`, with the calibrate_confidence protocol and feature ranges attached;
   - simulates the cascade on Set A with out-of-fold gate decisions (rescue on and off × gate v3 and v5);
   - writes `dump/v5/fit_gates_A.txt`;
   - points `configs/pipeline_config_v5.yaml` at the v5 gate.
3. Set B with the v5 config: production cascade, frozen gates, nothing tuned. Reports go to `dump/v5/stage_report_B.md`, `dump/v5/compare_B_v4_v5.md` and `dump/v5/fit_gates_B_eval.txt`.
4. Step 9, MIND coarse records for Set A and Set B below 200 m, nominal template only, same offsets as the CFOG records `dump/coarse_A/B.full.jsonl`. Then `scripts/compare_coarse_desc.py` writes `dump/v5/coarse_cfog_vs_mind.md`.

### Step 9: second dense descriptor, MIND (code ready)
- **`src/geoloc/features.py mind()`:** MIND (Heinrich et al. 2012), a self-similarity descriptor built for multimodal registration. It uses 6 offsets, the same local contrast normalisation as CFOG, per-pixel L2 normalisation, and the same output convention.
  - Sanity check on a map block: correlation 0.87 at a 1-pixel shift, 0.38 at a 20-pixel shift.
  - 4.2 s per 8 × 8 km block on the CPU.
- **`localizer.py`:** new key `coarse_descriptor` (default `"cfog"`), used only in the coarse search.
- **`refmap.py`:** `build_feature_cache(desc="mind")`; the cache loader also finds `*_mind_*` files. The channel count (CFOG 9, MIND 6) identifies the descriptor.
- **Cache:** `dataset/reference_v3/mosaic_1m_mind_2m_6.npy`, 1.3 GB, built from that folder's 1 m mosaic in 67 s on the CPU. That mosaic has the same grid as `dataset/reference/`.
  - A first build was written next to `dataset/reference/mosaic_1m.tif` and deleted again. `dataset/reference/` stays as the midterm left it.
  - `configs/dev_coarse_mind.yaml` points at `dataset/reference_v3/`.
- **Config:** `configs/dev_coarse_mind.yaml` is `pipeline_config_v3.yaml` with the MIND coarse descriptor, used for recording only.

### Housekeeping (02:20)
- The queue was restarted after its script was edited, because bash reads scripts while running them.
- A stray duplicate queue (PID 24080) and a stale wait loop from step 1 were stopped.
- Running: the Set A job (PIDs 21604, 12224, 20676) and the queue (PID 5912).

### Step 5 done, step 6 done (03:27)
- Set A finished at 03:27 (mean 17.6 s per frame, faster than the 22 s estimate).
- The queue refitted the LightGlue gate (threshold 0.92) and pointed `configs/pipeline_config_v5.yaml` at `weights/confidence_model_dense_lg_v5.json`.
- Results: `docs/V5_RESULTS.md` §2. Summary: tile recall below 200 m 37 → 70 %; gate refit neutral; rescue +73 points on Set A with 0 wrong; T = 25 kept.
- **Decision:** keep the rescue on and the v5 gate. Set B (step 7) started at 03:27 with exactly this config, so nothing needs re-running. Expected end about 04:40, then the MIND records (about 30 min).

### Step 7 done: Set B (04:11)
- v5 1958 / 2500 against v4 1852 on Set B, 0 wrong, faster on average. Details: `docs/V5_RESULTS.md` §3.
- Found: LightGlue skipped for lack of time on 52 frames (`no_time`), because the rescue runs right after satwarp's 12 s cap and leaves less than LightGlue's 8 s minimum. 2 frames LightGlue answered in v4 were lost.

### Step 7b: rescue after LightGlue (04:15)
- `scripts/sim_budget_v5.py`: budget-faithful simulation on Set A (the §2 simulator used uncapped record times). Rescue after LightGlue: 2072 against 2025 (as run) and 1972 (no rescue), 0 wrong. Output `dump/v5/sim_budget_A.md`.
- Code: `hybrid.satwarp.rescue.after: "lg"` (`LGLocalizer._branch_sw_rescue`, `_sw_finish`, `_sw_rule`; pending state reset each frame). Default `"satwarp"` keeps the behaviour of the first Set B run.
- Bug fix: `SatWarp.run` resets `_last` at the start (stale query after a failed warp; never triggered in the runs).
- Plan: smoke test, then a second Set B run with `after: "lg"` into `dump/v5/v5b_B.csv` once the MIND records finish (the GPU is in use).

### Step 9 done: MIND vs CFOG coarse (04:22)
- Queue finished at 04:22 (MIND records about 2 s per frame).
- MIND rank-1 recall below 200 m 45–50 % against 9–13 % for CFOG; any-rank 88 % against 80 %. Fairness checked (same priors, same disc, pixel-identical mosaics). `docs/V5_RESULTS.md` §4.

### Step 7b launched (04:26)
- Set B rerun with `rescue.after: "lg"` into `dump/v5/v5b_B.csv` (config `configs/pipeline_config_v5.yaml`). Smoke test (`dump/v5/smoke_7b.csv`, 3 frames) ran without errors; LightGlue was still skipped there because the first frames' coarse took about 6 s (warm-up).
- Check on the v5 Set B record: with the rescue deferred, LightGlue would have its 8 s on 50 of the 52 frames it lost (median 8.6 s left; the margin is thin, as in v4).

### Step 10: MIND peaks in the satwarp list (code 04:30, queued)
- Merge rule chosen on Set A from the real v5 verifier lists (`scripts/mind_merge_study.py`): interleave 1:1, MIND first. `docs/V5_RESULTS.md` §4b.
- Code: `hybrid.mind_coarse` in `lg_localizer.py` (`_sw_candidates`, cache registration in `__init__`, satwarp cap anchored before the candidate list, LightGlue tiles skip MIND candidates), `t_mind` recorded by `dev_benchmark.py`. Off unless the key is set.
- Config: `configs/pipeline_config_v5m.yaml` = v5 (with the rescue after LightGlue) + `mind_coarse`.
- Queue `scripts/run_v5m_queue.sh` (log `dump/v5/queue_v5m.log`): waits for v5b Set B and writes its reports, v5m smoke (4 frames), v5m Set A (production, fit-set check), v5m Set B (confirmation), reports `dump/v5/compare_B_v4_v5m.md`, `compare_B_v5b_v5m.md`, `stage_report_B_v5m.md`.

### Step 7b done (05:13)
- v5b Set B: 2038 / 2500, 0 wrong (v5 1958, v4 1852). 8 frames improved over v5, 0 worsened. `docs/V5_RESULTS.md` §5.
- One frame at 25.12 s (v2 overran after the deferred rescue); noted, not tuned.
- v5m smoke test ok (05:14, 3 frames, `dump/v5/smoke_v5m.log`); v5m Set A started 05:14.

### Step 10 result (06:51) and decision
- v5m Set A 2006 with 1 wrong (§6); v5m Set B 2008 against v5b 2038, 0 wrong (§7). MIND improves retrieval (lost to retrieval 200 -> 180 below 200 m) but pinpointing loses more (258 -> 308).
- Offline depth-preserving merge rules checked on Set A (`dump/v5/mind_merge_study_depth.md`): no rule is clearly better in recall, and recall no longer predicts points. MIND integration stopped here; v5b is the v5 candidate.

### Step 11: v5b production run on Set A (started 06:53)
- `scripts/run_bench_resume.sh dump/v5/v5b_A.csv dump/v5/v5b_A.log --config configs/pipeline_config_v5.yaml --start 0 --every 2 --seed 7`
- Purpose: production baseline on the fit set (the Set A run in §2 was record-all) and the wrong-answer count of v5b before the held-out 500. No fitting.

### Step 11 done (07:38): v5b Set A 2042, 0 wrong (max 24.2 s); v5m 2006, 1 wrong. Decision confirmed: v5b.
- GPU idle from 07:38. Held-out 500 for v5b not started (needs the user's go-ahead); command in `docs/V5_RESULTS.md` (end).

### Step 12: held-out 500 for v5b (started 07:42, user's go-ahead)
- `CFG=configs/pipeline_config_v5.yaml OUT=v5b_final bash scripts/run_v3_final.sh` -> `dump/v5b_final_c{0..3}.csv` (seeds 23-26, 4 x 125, same frames/offsets/chunks as `dump/v4_final_c*.csv`). Config at commit `bbc2e42`. Nothing tuned on it.

### Step 12 done (09:14): held-out 500 v5b = 3984 / 5000, 2 wrong (v4 3592, 2 wrong; midterm 2990, 5 wrong)
- All 4 chunks first attempt, no tracebacks. Reports `dump/v5/compare_final_v4_v5b.md`, `compare_final_midterm_v5b.md`, `stage_report_final_v5b.md`; write-up `docs/V5_RESULTS.md` §9.
- +392 vs v4 (43 improved, 5 worsened), all from pinpointing (lost to pinpointing 928 -> 536; retrieval identical).
- 2 new wrong answers below 200 m (LightGlue at 109 m, rescue at 150 m), both contradicted by a fit at the truth; v4's 2 wrong v2 answers at 350 m are fixed. Candidate rule (contradiction veto for LightGlue / rescue answers) for a next cycle on Set A/B only.
- Max 25.3 s (2 frames at 350 m, v2 overrun after the deferred rescue); v4 max 28.0 s.
- Seeds 23-26 now used 4 times as held-out (v3 pre-fix, v3, v4, v5b).

### Step 13: follow-up questions, offline (23 Nov 2026, after the held-out run)
- The user asked: (1) does v5b still use CFOG, and can MIND be used to improve it; (2) should v2 run before LightGlue above 200 m, as suggested in §9 and `PIPELINE_V5.md`.
- (2) The premise was wrong: LightGlue answered one 350 m frame per set in v4 and v5b, all correctly, and the rescue (after LightGlue) answered the two 350 m frames that v2 alone got wrong in v3 and v4. **Order kept.** The overrun fix is a v2 end margin, not implemented. Docs corrected (`V5_RESULTS.md` §9, `PIPELINE_V5.md` §6, `V5_EXPLAINER.md` §6).
- (1) Yes, CFOG everywhere. Three more MIND uses were checked offline: MIND instead of the yaw templates, MIND rank-1 alone, and MIND agreement. None pays with the current matcher (`V5_RESULTS.md` §10.2). `scripts/v5b_followup_study.py` -> `dump/v5/v5b_followup_study.md`.
