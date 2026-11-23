# v5 experiments: results

## Summary (23 Nov 2026, 07:40)

**Candidate: v5b = `configs/pipeline_config_v5.yaml`** (commit `011f99d` or later): v4 + LightGlue early exit off + LightGlue tiles from the verifier order + LightGlue gate refitted on Set A + satwarp rescue (re-check of the 3 strongest fits at ±4 m) run after the LightGlue branch.

| Run | Set A (fit set) | Set B (confirmation) | Wrong (A / B) |
|---|---|---|---|
| v4 | — (no production run) | 1852 / 2500 | — / 0 |
| v5 (rescue right after satwarp) | — | 1958 | — / 0 |
| **v5b** | **2042** | **2038 (+186 vs v4)** | **0 / 0** |
| v5m (v5b + MIND coarse peaks) | 2006 | 2008 | 1 / 0 |

- The gain is all in pinpointing below 200 m (points lost to pinpointing on Set B 448 → 258); coarse retrieval is unchanged in v5b.
- New cross-modal matchers (MINIMA-LoFTR, MINIMA-XoFTR) are much weaker than SuperPoint + LightGlue here (§1).
- **MIND is a much better coarse descriptor than CFOG** (rank-1 recall below 200 m 45–50 % vs 9–13 %, §4), but putting its peaks in the satwarp list loses points end to end (§6–7): the binding constraint below 200 m is now the matcher at the true candidate, not retrieval.
- Set B was used to spot the LightGlue time starvation (§3b, fix chosen on Set A), so it is partly in-sample for v5b; the held-out 500 is the clean figure and has **not** been run (end of file).
- Known edge: one Set B frame at 25.12 s (v2 after the deferred rescue at 350 m); v5b Set A max 24.2 s.


Log of what was done and why: `docs/V5_EXPERIMENTS.md`. Raw outputs: `dump/v5/`.

## 1. Fine matcher inside the satwarp verifier (offline test, 23 Nov 2026)

`scripts/matcher_probe.py`, `scripts/matcher_probe_report.py`. Full table: `dump/v5/matcher_probe_report.md`.

**Frames (158):**
- 88 frames where v4 checked the true candidate but declined. A 89th frame's query image could not be prepared.
- 50 frames below 200 m that v4 answered correctly.
- 20 frames at 200 m and above that v4 answered correctly.

**Method:** each frame is rendered at the true candidate and at the three strongest wrong candidates of its v4 run, then the same similarity RANSAC is applied. A frame is accepted if the true fit has at least T inliers, plausible geometry, and at least 1.5 × the best wrong candidate.

| Matcher | Time per check | Declined frames: true-fit inliers, median | Answered below 200 m: inliers, median | Answered at 200 m and above: inliers, median | Declined frames accepted at T = 25 (of 88) | Wrong candidates accepted |
|---|---|---|---|---|---|---|
| SuperPoint + LightGlue, early exit on (v4) | 130 ms | 4 | 64 | 162 | 3 | 0 |
| **SuperPoint + LightGlue, early exit off** | 136 ms | 8 | 66 | 158 | **12** (16 at T = 20) | 0 |
| MINIMA-LoFTR at 1.0× | 136 ms | 0 | 3 | 44 | 0 | 0 |
| MINIMA-XoFTR at 1.0× | 119 ms | 0 | 4 | 92 | 0 | 0 |
| MINIMA-LoFTR / XoFTR at 1.5× or 2× | 200–410 ms | 0 | 0 | 10–22 | 0 | 0 |
| Fallback: early exit off, then XoFTR at 1.0× | | | | | 14 | 0 |

**Reading:**
- The detector-free cross-modal matchers do not help on these 320 × 256 thermal frames against the satellite render. Below 200 m they find a fraction of LightGlue's inliers even on easy frames, and almost nothing on the declined ones.
- The declined pairs do not match with any of the tested matchers.
- Turning off LightGlue's early exit is the only change that recovers frames, as found on 19 Nov. Its accepted fits are as accurate (median error 3.8 m) and no wrong candidate is accepted.
- **Caveat:** the wrong candidates are the strongest ones for LightGlue in the v4 run, so a full pipeline run is the real test. That is step 5.

## 2. Set A record-all run and gate refit (fit set, 23 Nov 2026)

Run: `dump/v5/v5_A.csv` (250 frames, 161 below 200 m; every branch on every frame), 02:13–03:27, mean 17.6 s per frame.
Analysis: `scripts/fit_gates_v5.py`, full output `dump/v5/fit_gates_A.txt`. **These are fit-set numbers**; the confirmation is Set B (§3).

**LightGlue tile recall** (truth tile among the 10 tiles LightGlue matches):

| Frames | v4 order (nominal CFOG peaks) | v5 order (verifier list) |
|---|---|---|
| all (250) | 59.6 % | **80.8 %** |
| below 200 m (161) | 37.3 % | **70.2 %** |
| below 200 m, satwarp declined before the rescue (65) | 12.3 % | **50.8 %** |

**LightGlue gate refit** (`weights/confidence_model_dense_lg_v5.json`, threshold 0.92, 175 frames with a fit):

| Gate | LightGlue alone: answered | points | wrong |
|---|---|---|---|
| v3 gate (unchanged) | 140 | 1396 | 0 |
| v5 gate (out-of-fold) | 144 | 1402 | 1 |

**Cascade** satwarp → LightGlue → v2, agreement rule, 25 s budget simulation (`fit_hybrid.simulate`), Set A:

| Variant | Points / 2500 | Answered | Wrong | Below 200 m | 200 m and above |
|---|---|---|---|---|---|
| satwarp without rescue, LightGlue gate v3 | 1952 | 196 | 0 | 1062 | 890 |
| satwarp without rescue, LightGlue gate v5 | 1952 | 196 | 0 | 1062 | 890 |
| **satwarp with rescue**, LightGlue gate v3 | **2025** | 204 | 0 | 1135 | 890 |
| **satwarp with rescue**, LightGlue gate v5 | **2025** | 204 | 0 | 1135 | 890 |

**Rescue pass:** ran on 66 frames (mean 1.47 s), turned 14 into satwarp acceptances: 14 correct, 0 wrong (+73 points).

**satwarp acceptance threshold sweep** (inliers ≥ T and ≥ 1.5 × rival, satwarp alone):

| T | 15 | 18 | 20 | 22 | 25 | 30 |
|---|---|---|---|---|---|---|
| before rescue: points / wrong | 1880 / 3 | 1858 / 2 | 1828 / 1 | 1842 / 0 | 1832 / 0 | 1806 / 0 |
| after rescue: points / wrong | 1965 / 3 | 1942 / 3 | 1962 / 1 | 1972 / 0 | 1972 / 0 | 1926 / 0 |

**Reading:**
- The tile fix works as intended: below 200 m the truth tile is among LightGlue's 10 almost twice as often. It does not change the cascade total, because the frames LightGlue now reaches are mostly ones satwarp already answers.
- The refitted LightGlue gate is neutral in the cascade (same 2025). It is used in the Set B run (the queue switched the config to it); the v3 gate would give the same result on Set A.
- The rescue is the gain: +73 points on Set A, all correct. **Kept on.**
- T = 25 stays: T = 22 ties after the rescue, and lower thresholds add wrong answers.
- No earlier Set A run exists for v4 under the same simulator (v4 was confirmed on Set B and the 500 only), so the v4 → v5 comparison is Set B (§3).

## 3. Set B confirmation run, v4 vs v5 (frozen gates, production cascade, 23 Nov 2026)

Run: `dump/v5/v5_B.csv` (250 frames, odd rows, seed 7), 03:27–04:11, config `configs/pipeline_config_v5.yaml` at commit `8d4af75` (rescue right after satwarp, LightGlue gate v5).
Reports: `dump/v5/compare_B_v4_v5.md`, `dump/v5/stage_report_B.md`, `dump/v5/fit_gates_B_eval.txt`. v4 reference: `dump/v4_B.csv`.

| Run | Points / 2500 | Answered | ≤ 1 σ | Wrong | Mean / max time |
|---|---|---|---|---|---|
| v4 | 1852 (74.1 %) | 186 | 184 | 0 | 11.4 / 23.8 s |
| **v5** | **1958 (78.3 %)** | 197 | 194 | **0** | 10.5 / 22.9 s |

| Altitude band | n | v4 | v5 |
|---|---|---|---|
| 0–120 m | 76 | 446 (58.7 %) | 476 (62.6 %) |
| 120–160 m | 80 | 466 (58.2 %) | 546 (68.2 %) |
| 160–200 m | 5 | 50 | 50 |
| 200–250 m | 10 | 100 | 100 |
| 250–400 m | 79 | 790 | 786 |

**Stage view** (from `stage_report_B.md`): coarse retrieval is identical (truth verified by satwarp on 230 of 250 frames, 200 points lost to retrieval in both). All the gain is in pinpointing: frames with the truth verified but not answered 44 → 33, points lost to pinpointing 448 → 342.

**Per-frame transitions:** 14 frames improved (13 declined → correct), 4 worsened (net +106):
- 2 frames went from 1 σ to just over 1 σ (ratio 0.88 → 1.04 and 0.78 → 1.01): different but equally good fits, noise.
- **2 frames that LightGlue answered correctly in v4 were declined in v5, because LightGlue was skipped for lack of time** (`lg_reason = no_time` on 52 frames; LightGlue answered 7 frames in v4, 2 in v5).

**Truth tile among LightGlue's 10** (Set B): below 200 m 37.3 % → 72.7 %; below 200 m with satwarp declined 12.1 % → 56.1 %. Same picture as Set A.

**Rescue on Set B:** ran on 70 frames (mean 1.53 s), 11 new satwarp acceptances, all correct.
(The "satwarp without rescue" lines in `fit_gates_B_eval.txt` are not a valid counterfactual: this is a production run, so the later branches did not run on frames that satwarp answered after the rescue.)

### 3b. LightGlue starved by the rescue: diagnosis and fix (decided on Set A)

- LightGlue needs at least 8 s left (`_MIN_TIME["lg"]`). Coarse (about 4 s) plus satwarp's 12 s cap leaves about 9 s; the rescue (1.3–2.6 s, run right after satwarp) leaves less than 8. In the Set B run the rescue fired almost only after satwarp used its full 12 s (mean satwarp time on rescued frames 13.4 s), so LightGlue was skipped on nearly all of them.
- The Set A simulation in §2 missed this because the record-all run has uncapped satwarp times. New budget-faithful simulator `scripts/sim_budget_v5.py` (satwarp capped at 12 s, LightGlue minimum 8 s, rescue needs its recorded time + v2's 1.5 s), Set A only (`dump/v5/sim_budget_A.md`):

| Variant (Set A, 25 s budget) | Points / 2500 | Answered | Wrong | Below 200 m | LightGlue skipped | Rescue ran |
|---|---|---|---|---|---|---|
| v4: no rescue | 1972 | 198 | 0 | 1082 | 2 | 0 |
| v5 as run: rescue right after satwarp | 2025 | 204 | 0 | 1135 | 48 | 66 |
| **rescue after LightGlue** | **2072** | 208 | 0 | 1182 | 2 | 55 |
| rescue after satwarp only if LightGlue keeps 8 s | 1972 | 198 | 0 | 1082 | 2 | 0 |

- **Fix:** new key `hybrid.satwarp.rescue.after: "lg"` (default `"satwarp"` = the run above). Cascade satwarp → LightGlue → satwarp rescue → v2; the rescue gets min(2.5 s, time left − v2's 1.5 s). Record-all runs are unchanged.
- Also fixed: `SatWarp.run` now clears the kept query at the start, so a rescue can never re-verify the previous frame's query when the warp fails (it never happened in the Set A or B runs: every rescued fit had verified candidates).
- **Honesty note:** the problem was noticed on Set B; the fix was chosen on Set A. Set B is therefore partly in-sample for this decision (as for the v4 corrections); the held-out 500 stays the clean figure.

## 4. Coarse retrieval: MIND vs CFOG (step 9, 23 Nov 2026)

`scripts/record_coarse.py` with `configs/dev_coarse_mind.yaml` (MIND, 6 channels, 2 m cache `dataset/reference_v3/mosaic_1m_mind_2m_6.npy`) against the CFOG records `dump/coarse_{A,B}.full.jsonl` (v3, 9 channels): same frames, same seed-7 offsets, nominal template, 300 peaks, 5 km radius, hit = peak within 30 m of the truth. Outputs `dump/v5/coarse_cfog_vs_mind.md`, `dump/v5/coarse_cfog_vs_mind_split.md`.

**Fairness checks:** both records hold the same prior positions and footprints; the peaks span the same 5 km disc (median farthest peak 5.15 km from the prior in both); the two mosaics are pixel-identical (same grid, max difference 0 on 5 random 1024² blocks); the CFOG 2 m cache in `reference_v3` is a hard link of the one in `reference`.

| Set | Band | n | CFOG @1 | MIND @1 | CFOG @10 | MIND @10 | CFOG @40 | MIND @40 | CFOG any | MIND any |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0–120 m | 71 | 9.9 % | **59.2 %** | 29.6 % | **77.5 %** | 52.1 % | **90.1 %** | 81.7 % | **95.8 %** |
| A | 120–160 m | 85 | 11.8 % | **30.6 %** | 37.6 % | **54.1 %** | 54.1 % | **69.4 %** | 76.5 % | **82.4 %** |
| A | 0–200 m | 161 | 13.0 % | **45.3 %** | 36.0 % | **65.8 %** | 54.7 % | **79.5 %** | 79.5 % | **88.8 %** |
| B | 0–120 m | 76 | 5.3 % | **63.2 %** | 27.6 % | **77.6 %** | 46.1 % | **88.2 %** | 81.6 % | **96.1 %** |
| B | 120–160 m | 80 | 7.5 % | **33.8 %** | 37.5 % | **57.5 %** | 55.0 % | **68.8 %** | 77.5 % | **80.0 %** |
| B | 0–200 m | 161 | 9.3 % | **49.7 %** | 34.8 % | **68.3 %** | 52.2 % | **78.9 %** | 80.1 % | **88.2 %** |

Mean coarse time: CFOG 2.84 s, MIND 1.99 s (MIND has 6 channels, CFOG 9). Frames whose truth is only in the MIND list: 32; only in the CFOG list: 4.

**Reading:** the self-similarity descriptor is a much better coarse descriptor for thermal against satellite than CFOG below 200 m, especially below 120 m (rank-1 recall about 60 % against 5–10 %). This is the coarse-retrieval improvement; it is a descriptor change, not a tiling change.

### 4b. How to use the MIND peaks (offline, rule chosen on Set A)

`scripts/mind_merge_study.py`, output `dump/v5/mind_merge_study.md`. MIND peaks merged with the actual v5 verifier list (CFOG yaw templates + Swin windows, v4 re-ranker; column `sw_cands` of `dump/v5/v5_{A,B}.csv`), below 200 m:

| Merge rule | Set A @1 | @3 | @10 | @20 | @40 | @100 | Set B @1 | @10 | @40 | @100 |
|---|---|---|---|---|---|---|---|---|---|---|
| v5 list as run | 37.9 % | 50.9 % | 60.2 % | 73.3 % | 80.1 % | 86.3 % | 34.2 % | 63.4 % | 79.5 % | 87.6 % |
| MIND only | 45.3 % | 56.5 % | 65.8 % | 75.8 % | 79.5 % | 83.2 % | 49.7 % | 68.3 % | 78.9 % | 83.9 % |
| MIND top-5, then v5 list | 45.3 % | 56.5 % | 72.7 % | 77.6 % | 82.0 % | 88.2 % | 49.7 % | 73.9 % | 85.1 % | 89.4 % |
| **interleave MIND / v5 (1:1)** | **45.3 %** | **63.4 %** | **73.3 %** | 75.2 % | **84.5 %** | **89.4 %** | **49.7 %** | **73.9 %** | **84.5 %** | **89.4 %** |

**Chosen (Set A): interleave 1:1, MIND first**, same NMS, same 100-candidate cap. Implemented as `hybrid.mind_coarse` (config `configs/pipeline_config_v5m.yaml`):
- below `alt_split_m` and when the coarse resolution is the 2 m of the MIND cache: one MIND FFT search (nominal template, 300 peaks), interleaved into the satwarp list;
- the satwarp 12 s cap counts from the start of the candidate list, so the MIND search (about 2 s) is inside it and LightGlue keeps its time (as in v4, where the list was built inside the satwarp branch);
- LightGlue's tiles skip the MIND candidates (its gate was fitted without them);
- the MIND cache is registered on the map at start-up, with a grid check against the CFOG cache.

## 5. Set B with the rescue after LightGlue (v5b, step 7b, 23 Nov 2026)

Run: `dump/v5/v5b_B.csv`, 04:26–05:13, `configs/pipeline_config_v5.yaml` with `rescue.after: "lg"` (commit `f1d52b8`). Reports: `dump/v5/compare_B_v4_v5b.md`, `compare_B_v5_v5b.md`, `stage_report_B_v5b.md`.

| Run (Set B, 250 frames) | Points / 2500 | Answered | ≤ 1 σ | Wrong | Mean / p95 / max time |
|---|---|---|---|---|---|
| v4 | 1852 (74.1 %) | 186 | 184 | 0 | 11.4 / 22.4 / 23.8 s |
| v5 (rescue right after satwarp) | 1958 (78.3 %) | 197 | 194 | 0 | 10.5 / 21.0 / 22.9 s |
| **v5b (rescue after LightGlue)** | **2038 (81.5 %)** | 205 | 202 | **0** | 11.2 / 23.7 / 25.1 s |

Below 200 m (161 frames): v4 962, v5 1072, **v5b 1152** / 1610. Points lost to pinpointing 448 → 338 → 258; lost to retrieval 200 in all three (coarse unchanged). Frames with the truth verified but not answered: 44 → 33 → 25.

- v5 → v5b: 8 frames improved, 0 worsened (+80). LightGlue answers 9 frames alone + 2 with satwarp agreement (v5: 2; v4: 7).
- **Timing:** one frame (350 m) took 25.12 s: satwarp to its cap, then LightGlue, then the rescue, then v2 overran its remaining 5 s by 0.1 s. v4 and v5 had none over 25 s. Not tuned on Set B; noted for the final config (the rescue could leave v2 more than its 1.5 s minimum).

## 6. v5m (MIND peaks in the satwarp list) on Set A, production cascade (fit-set check, 23 Nov 2026)

Run: `dump/v5/v5m_A.csv`, 05:14–06:02, `configs/pipeline_config_v5m.yaml`.

| | Set A |
|---|---|
| points / 2500 | 2006 (< 200 m 1116, ≥ 200 m 890) |
| answered / wrong | 204 / **1** |
| time mean / p95 / max | 11.3 / 23.6 / 25.0 s (0 over 25 s) |
| MIND search time (mean, inside the satwarp cap) | 1.98 s |
| LightGlue skipped for lack of time | 2 |
| verifier-list recall below 200 m @1 / @10 / @40 / @100 | 45.3 / 73.3 / 84.5 / 89.4 % (v5 list: 37.9 / 60.2 / 80.1 / 86.3 %) — exactly the offline study |

No production v5b run exists on Set A; the budget simulation of v5b on the Set A record gives 2072 (approximate: it assumes satwarp reaches what it reached uncapped). Per frame against that simulation: v5m better on 6 frames (+54), worse on 11 (−120).

**What goes wrong:**
- **1 wrong answer:** satwarp accepted a MIND candidate at rank 0, about 1 km from the truth, with 27 inliers against a rival of 11 (passes the 25 / 1.5× rule). MIND brings structurally similar places to the top, which are harder negatives for the verifier; the satwarp rule was fitted without them.
- **The truth at the top is not enough:** on 13 frames below 200 m the truth is at rank 0–2 of the v5m list and satwarp still declines: the fit at the truth has 0–22 inliers. These are matcher failures (as in §1), not retrieval failures. MIND peaks are only slightly worse centred than the CFOG list (median 3.9 vs 3.4 m from the truth, 90th percentile 8.8 vs 6.1 m).
- **Deep candidates come later:** interleaving halves the depth of the v5 list in the same 100 slots, and the MIND search (2 s) now counts in the 12 s satwarp cap, so frames whose truth was at v5 rank 45–86 are no longer reached.

The fair comparison is v5m against v5b on Set B (both production runs): §7.

## 7. v5m vs v5b on Set B (production cascade, 23 Nov 2026) — decision

Run: `dump/v5/v5m_B.csv`, 06:02–06:51. Reports: `dump/v5/compare_B_v5b_v5m.md`, `compare_B_v4_v5m.md`, `stage_report_B_v5m.md`.

| Run (Set B) | Points / 2500 | Answered | Wrong | Mean / p95 / max time |
|---|---|---|---|---|
| v4 | 1852 | 186 | 0 | 11.4 / 22.4 / 23.8 s |
| **v5b** | **2038** | 205 | 0 | 11.2 / 23.7 / 25.1 s |
| v5m (v5b + MIND peaks) | 2008 | 202 | 0 | 11.7 / 23.9 / 25.0 s |

Below 200 m (161 frames):

| | v4 | v5b | v5m |
|---|---|---|---|
| verifier-order recall @1 / @10 / @40 | 34.2 / 63.4 / 79.5 % | same | **49.7 / 74.5 / 84.5 %** |
| truth verified by satwarp | 87.6 % | 87.6 % | 88.8 % |
| points lost to retrieval | 200 | 200 | **180** |
| points lost to pinpointing | 448 | **258** | 308 |
| points / 1610 | 962 | **1152** | 1122 |

v5b → v5m per frame: 7 improved, 10 worsened (−30).
- Gains (7): the MIND candidate brought the truth to rank 0 (or 24) and satwarp fitted it with 27–66 inliers: real retrieval wins.
- Losses (10): 4 frames LightGlue answered in v5b and not in v5m (no valid fit / gate rejected; its tiles skip MIND candidates, so this is mostly borderline behaviour); 3 frames with the truth deep in the v5 list (ranks 40–82), pushed past the 100 cap or past what satwarp reaches once the 2 s MIND search is inside its 12 s cap; 3 frames where the same or similar fit was accepted in one run and not in the other (rescue / borderline).
- Depth-preserving merge rules (MIND top-5/10/20 first, then the full v5 list; `dump/v5/mind_merge_study_depth.md`, Set A) differ from the 1:1 interleave by at most 2.5 points of recall at the depths satwarp reaches, and v5m already had better recall than v5b at every depth while scoring lower. **Retrieval recall no longer converts into points: the binding constraint below 200 m is the matcher at the true candidate** (13 Set A frames with the truth at rank 0–2 declined, §6).

**Decision:** v5b (`configs/pipeline_config_v5.yaml`) is the v5 candidate. v5m is not adopted; `hybrid.mind_coarse` stays in the code, off by default. MIND remains the best coarse descriptor measured so far and is worth using once the verifier can confirm the extra candidates (or with a time budget that does not squeeze the 12 s satwarp cap), e.g. on the Jetson budget study.

Check queued: v5b production run on **Set A** (`dump/v5/v5b_A.csv`, started 06:53) to have a production baseline on the fit set and its wrong-answer count before the held-out run (§8).

## 8. v5b on Set A, production cascade (fit-set check, 23 Nov 2026)

Run: `dump/v5/v5b_A.csv`, 06:53–07:38. Comparison: `dump/v5/compare_A_v5b_v5m.md`.

| Run (Set A) | Points / 2500 | Answered | ≤ 1 σ | Wrong | Mean / p95 / max time |
|---|---|---|---|---|---|
| **v5b** | **2042** | 205 | 203 | **0** | 10.7 / 23.3 / 24.2 s |
| v5m | 2006 | 204 | 202 | 1 | 11.3 / 23.6 / 25.0 s |

- v5b → v5m per frame on Set A: 7 improved, 9 worsened, 1 new wrong answer (−36), the same picture as Set B (−30). The v5m decision (§7) holds on both sets.
- The budget simulation had predicted 2072 for v5b on Set A (§3b); the production run gives 2042 (the simulation is optimistic for frames whose uncapped satwarp time exceeds the cap).

## Held-out 500 for v5b: NOT run (needs the user's go-ahead)

Same frames, offsets (seeds 23–26) and chunking as `dump/v4_final_c*.csv`; about 1 h 35 min at 11 s per frame:

    CFG=configs/pipeline_config_v5.yaml OUT=v5b_final bash scripts/run_v3_final.sh
    python scripts/compare_runs.py --old <v4 500 concatenated> --new <v5b 500 concatenated> --labels v4 v5b
