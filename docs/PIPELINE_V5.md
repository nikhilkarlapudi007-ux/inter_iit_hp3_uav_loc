# Hybrid Pipeline v5 (v5b, final-phase development, 23 Nov 2026)

Status: development version on branch `pipeline-v3`, configuration `configs/pipeline_config_v5.yaml` (called **v5b** in the logs; commit `bbc2e42` for the held-out run, docs up to `f7ae7b6`).

Every v5 change sits behind a configuration key whose default reproduces v4. The older pipelines remain runnable:
- v4: `docs/PIPELINE_V4.md`, `configs/pipeline_config_v4.yaml`, git tag `v4-baseline`, file backup `backup/v4_baseline/`;
- v3: `docs/PIPELINE_V3.md`;
- midterm: `docs/PIPELINE.md`, `configs/pipeline_config.yaml`, git tag `midterm-hybrid`.

Other documents:
- full results: `docs/V5_RESULTS.md`;
- time-stamped log of what was tried and why: `docs/V5_EXPERIMENTS.md`;
- raw outputs: `dump/v5/`.

## 1. What changed from v4 and why

**Where v4 lost points.** On the held-out 500, v4 lost 868 points below 200 m to *pinpointing* (the true candidate reached the verifier, but no answer was given) against 480 to *retrieval* (the true candidate never reached the verifier). Probing the declined frames (`docs/RETRIEVAL_STUDY.md` §5.3) showed two things:
- the satwarp fit flips between about 60 and about 3 inliers when the render centre moves 4 m, because of LightGlue's adaptive early exit;
- LightGlue's own tile branch looked at the wrong tiles: they were ranked from the nominal CFOG list, not the re-ranked list the verifier uses.

**What v5 changes.** Only the fine stage. Coarse retrieval (CFOG yaw templates, logistic re-ranker, Swin + DINOv2 windows) is identical to v4, peak for peak.

| | v4 | v5b | Reason / evidence |
|---|---|---|---|
| LightGlue early exit (`hybrid.lightglue_depth_confidence`) | library default `depth_confidence` 0.95: the matcher stops after fewer layers when it is "confident" | **−1 = off**: always all layers. One matcher is shared by satwarp and the LightGlue tile branch, so both change | Offline probe (`docs/V5_RESULTS.md` §1), 88 frames where v4 verified the truth but declined. The median true-fit inlier count went from 4 to 8, and 12 of the 88 became acceptances (3 with the exit on). No wrong candidate rose above the rule. The cost went from 130 to 136 ms per verification. |
| LightGlue tiles (`hybrid.lg_tile_source`) | the 10 × 800 m tiles of the nominal (yaw-0, CFOG-score) peak list | **`verifier_order`**: tiles taken in the order of the satwarp candidate list (yaw-merged, re-ranked); the first candidate's tile comes first, and MIND candidates are skipped | Truth tile among LightGlue's 10, below 200 m: 37 % → 70 % (Set A), 37 % → 73 % (Set B). On the frames satwarp declines: 12 % → 51–56 %. |
| LightGlue gate | `weights/confidence_model_dense_lg_v3.json` | **`weights/confidence_model_dense_lg_v5.json`** (threshold 0.92), refitted on the Set A record-all run for the two changes above (`scripts/fit_gates_v5.py`) | Neutral on Set A (cascade 2025 with either gate). It produced one of the two held-out wrong answers (§4). |
| satwarp rescue (`hybrid.satwarp.rescue: {top: 3, step_m: 4.0, max_time_s: 2.5}`) | — | When satwarp declines, the 3 fits with the most inliers are re-verified at four centres shifted by (±4 m, ±4 m), which adds 12 verifications. The decision is then taken again over all fits with the same rule. The rescue has its own cap of 2.5 s (`SatWarp.rescue`). | Targets the render-centre bimodality directly. On Set A it ran on 66 frames and produced 14 new acceptances, all correct (+73 points). |
| When the rescue runs (`rescue.after`) | — | **`"lg"`**: satwarp → LightGlue → satwarp rescue → v2. The rescue gets min(2.5 s, time left − v2's 1.5 s minimum) | Running the rescue right after satwarp (the first v5 run, Set B 1958) took LightGlue below its 8 s minimum on 52 frames. Moving it after LightGlue was chosen with the budget-faithful simulator `scripts/sim_budget_v5.py` on Set A (2025 → 2072 simulated). |
| Stale query guard | — | `SatWarp.run` clears the kept query first, so a rescue can never re-verify the previous frame's image | Defensive fix; never triggered in any run. |

**Tried and rejected** (code present, off by default):

- **Detector-free cross-modal matchers in satwarp.** These were MINIMA-LoFTR and MINIMA-XoFTR (`src/geoloc/dense_match.py`, key `hybrid.satwarp.dense_matcher`, weights in `weights/v5/`). On thermal frames against renders they produced median inliers of 0–4, against 64 for SuperPoint + LightGlue (`docs/V5_RESULTS.md` §1).
- **MIND self-similarity as the coarse descriptor** (`localizer.coarse_descriptor: "mind"`; `hybrid.mind_coarse` interleaves MIND peaks into the satwarp list; cache `dataset/reference_v3/mosaic_1m_mind_2m_6.npy`, config `configs/pipeline_config_v5m.yaml`).
  - **Retrieval:** much better than CFOG below 200 m (rank-1 recall 45–50 % vs 9–13 %).
  - **End to end:** it scored lower than v5b, 2006 vs 2042 on Set A (with 1 wrong answer) and 2008 vs 2038 on Set B.
  - **Why it does not convert:** the matcher at the true candidate is now the binding constraint below 200 m, not retrieval (`docs/V5_RESULTS.md` §4–7).

## 2. Pipeline

```
OFFLINE (scripts/geolocate.py prepare / deploy/preprocess)             -- unchanged from v4
  mosaic 1 m (+ overviews 2..32 m)      CFOG caches 2 / 4 / 8 / 16 m      mosaic 0.5 m (+ overviews)
  Swin-Tiny window index 150–590 m      DINOv2-small window index 150–590 m
  800 m tile grid (LightGlue)

ONLINE (per image, 25 s wall clock)
  1. preprocess       normalise, undistort, orthorectify north-up (altitude, attitude, mount, calibration)
  2. coarse search    CFOG FFT correlation over the 5 km disc on the cache nearest footprint/280
                      footprint < 320 m : templates at yaw -4 / 0 / +4 deg, merged by cross-hypothesis NMS
                                          (+ the yaw-0 list and its z for v2 and the gates)
                      footprint < 600 m : 300 peaks        otherwise : 60 peaks
  3. candidates       < 200 m: logistic re-ranker on z(CFOG), z(Swin), z(DINOv2), log rank; one Swin window
                      per 8 slots; NMS 0.2 x footprint; at most 100
                      >= 200 m: dense peaks + Swin windows in fused order, at most 40
     3b. tiles        LightGlue's 10 tiles = tiles of the candidate list, in list order          (v5)
  4. satwarp          render the pyramid level nearest GSD/2 into the camera view at each candidate,
                      SuperPoint + MINIMA-LightGlue (2x upscaled, early exit OFF (v5)), similarity RANSAC
                      (scale 0.8-1.25, |rot| <= 10 deg); early stop after >= 10 candidates once the best
                      fit has >= 40 inliers and >= 1.5 x rival; cap 12 s
                      ACCEPT: inliers >= 25 and >= 1.5 x rival
                      declined -> rescue queued                                                    (v5)
  5. LightGlue        kit fine search on the 10 tiles of 3b, gate v5 (0.92)       (needs >= 8 s left)
  5b. satwarp rescue  top-3 fits by inliers re-verified at (+-4 m, +-4 m); decide again with the same
                      rule; cap min(2.5 s, deadline - 1.5 s)                                       (v5)
  6. v2               CFOG refinement of the top-60 yaw-0 peaks, logistic gate (0.82)
                      alone only if calibrated altitude <= 370 m and no satwarp fit >= 15 inliers elsewhere
  7. agreement        no gate accepted: two branches within max(3 sigma, 25 m) -> higher-priority answers
  8. output           nadir -> WGS-84 + confidence, or no_match
```

**Cascade order at every altitude:** satwarp → LightGlue → satwarp rescue → v2. The cascade stops at the first accepted answer.
- A branch is skipped when the remaining time is below its minimum: LightGlue 8 s, satwarp 1.5 s, v2 1.5 s.
- The rescue runs only if satwarp declined and at least 0.3 s is left before v2's reserve.
- The record-all mode used for gate fitting (`hybrid.record`) runs every branch and does not defer the rescue.

**Typical time per frame below 200 m** (laptop, RTX 3050 4 GB):

| Step | Time |
|---|---|
| coarse search | 4.3 s |
| satwarp | up to 12 s |
| LightGlue | 2.5–4 s |
| rescue | about 1.5 s |
| v2 | 2–3.5 s |

Mean 10.9 s over the held-out 500.

## 3. Results

| Run | Set A (fit set, 250) | Set B (confirmation, 250) | Held-out 500 (seeds 23–26) |
|---|---|---|---|
| midterm | — | 1568 / 2500 | 2990 / 5000 (59.8 %), 5 wrong |
| v4 | — | 1852 / 2500, 0 wrong | 3592 / 5000 (71.8 %), 2 wrong, max 28.0 s |
| **v5b** | **2042 / 2500, 0 wrong** | **2038 / 2500, 0 wrong** | **3984 / 5000 (79.7 %), 2 wrong, mean 10.9 s, max 25.3 s** |

**Held-out 500, v5b against v4** (`docs/V5_RESULTS.md` §9):

| Measure | v4 | v5b |
|---|---|---|
| frames improved / worsened | — | 43 / 5 (net +392) |
| answered | 366 | 406 |
| points lost to pinpointing, all altitudes | 928 | 536 |
| points lost to pinpointing, below 200 m | 868 | 532 |
| points lost to pinpointing, 200 m and above | 60 | 4 |
| points lost to retrieval | 480 | 480 |

- **Below 200 m:** the share of truth-verified frames that are answered rose from 68.6 % to 83.2 %.
- **From 200 m up:** v5b scores 1776 / 1780, and v4's two wrong v2-alone answers at 350 m are now correct.
- **Against the midterm:** 97 frames improved and 2 worsened (+994).

## 4. How the settings were chosen, and what was in-sample

**Set A (even rows, seed 7) was used for:**
- the matcher probe;
- the LightGlue gate refit;
- the rescue parameters (top 3, 4 m, 2.5 s);
- the satwarp threshold check (T = 25 stays; T = 22 ties after the rescue, and lower thresholds add wrong answers);
- the `rescue.after: "lg"` choice;
- the MIND merge rule.

**Set B (odd rows, seed 7)** was the confirmation. The LightGlue starvation was *noticed* on Set B, though the fix was chosen on Set A. Set B is therefore partly in-sample for v5b, as it was for the v4 corrections.

**Seeds 23–26 (the held-out 500)** were run once for v5b, after every choice was frozen, and nothing was fitted on them. They have now been used four times as held-out (v3 before its fix, v3, v4, v5b), so do not use them for selection.

## 5. Files

| Change | Files |
|---|---|
| Early-exit switch, verifier-order tiles, deferred rescue, cascade order with `sw_rescue` | `src/geoloc/lg_localizer.py` (`__init__`, `_hybrid`, `_retile_from_candidates`, `_branch_sw`, `_branch_sw_rescue`, `_sw_rule`, `_sw_finish`) |
| Rescue pass, stale-query guard | `src/geoloc/satwarp.py` (`SatWarp.rescue`, `SatWarp.run`) |
| MIND descriptor and cache (off) | `src/geoloc/features.py` (`dense_descriptor`, MIND), `src/geoloc/localizer.py` (`coarse_descriptor`), `src/geoloc/refmap.py` (`*_mind_*` caches), `lg_localizer.py` (`mind_coarse`) |
| Detector-free matchers (off) | `src/geoloc/dense_match.py`, `third_party/XoFTR`, `weights/v5/` |
| Configuration and models | `configs/pipeline_config_v5.yaml` (v5b), `configs/pipeline_config_v5m.yaml` (MIND variant, not adopted), `configs/dev_coarse_mind.yaml`; `weights/confidence_model_dense_lg_v5.json` |
| Study and measurement tools | `scripts/matcher_probe.py`, `scripts/matcher_probe_report.py`, `scripts/fit_gates_v5.py`, `scripts/sim_budget_v5.py`, `scripts/compare_coarse_desc.py`, `scripts/mind_merge_study.py`, queues `scripts/run_v5_queue.sh`, `scripts/run_v5m_queue.sh`; held-out driver `scripts/run_v3_final.sh` (`CFG=… OUT=…`); reports `scripts/compare_runs.py`, `scripts/stage_report.py` |
| Benchmark columns | `scripts/dev_benchmark.py` (`t_mind`, `satwarp__sw_rescue_*`, `satwarp__sw_pre_*`) |
| Tests | `tests/test_v3.py` is unchanged. There are no unit tests yet for the rescue or the deferred order: they were checked by the Set A / B / held-out runs only. |

**Reproduce the held-out figure:**

```
CFG=configs/pipeline_config_v5.yaml OUT=v5b_final bash scripts/run_v3_final.sh       # ~1 h 35 min on the RTX 3050
python scripts/compare_runs.py --old dump/v5/v4_final_all.csv --new dump/v5/v5b_final_all.csv --labels v4 v5b
python scripts/stage_report.py --runs v4=dump/v5/v4_final_all.csv v5b=dump/v5/v5b_final_all.csv
```

## 6. Known limits and the next step

**Two wrong answers on the held-out 500,** both below 200 m and both new. In each, a fit at the truth contradicted the accepted answer:
- **LightGlue at 109 m** was accepted 6.3 km off (13 inliers, gate 0.956), while satwarp had 20 inliers at the truth.
- **The rescue at 150 m** accepted a fit 7.2 km off at exactly 25 inliers, while LightGlue's rejected fit was 2 m from the truth.

The `contradiction_min_inliers` veto (15) guards only v2-alone answers. Extending it to LightGlue and rescue answers is the candidate rule. It must be fitted on Set A and confirmed on Set B, never on these frames.

**Over-budget frames.** At 350 m, v2 after satwarp + LightGlue + rescue can overrun 25 s by up to 0.3 s: 2 frames on the held-out set and 1 on Set B. Two candidate fixes:
- give v2 an earlier deadline. This is the candidate fix; it is untested.
- Moving v2 before LightGlue above 200 m is **not** a fix. LightGlue does answer there (1 frame per set at 350 m, all correct), and the rescue, which runs after LightGlue, answered the two 350 m frames where v2 alone was wrong in v3 and v4. Putting v2 first would bring those wrong answers back (`docs/V5_RESULTS.md` §10.1).

**Pinpointing is still the larger loss below 200 m** (532 points against 480 for retrieval).
- 46 frames with the truth verified are still declined.
- 62 of v4's 89 declined frames match nowhere within ±4 m, so they need a better thermal-vs-render matcher, not a better search.
- MIND would cut the retrieval loss once the verifier can confirm its extra candidates.

**Unchanged since v3, because it needs hardware or data:**
- Jetson Orin NX timing and TensorRT;
- height above ground from a DEM;
- frames above 351 m and at night;
- preprocessing for 100 × 100 km (`docs/PIPELINE_V3.md` §5; estimated about 75 GB and about 16 h on the RTX 3050).
