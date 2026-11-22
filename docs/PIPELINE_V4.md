# Hybrid Pipeline v4 (final-phase development, 19 Nov 2026)

Status: development version on branch `final-dev`, configuration `configs/pipeline_config_v4.yaml`. v3 (`docs/PIPELINE_V3.md`, `configs/pipeline_config_v3.yaml`) and the midterm pipeline (`docs/PIPELINE.md`, `configs/pipeline_config.yaml`, git tag `midterm-hybrid`) are unchanged and remain runnable; every v4 change sits behind a configuration key whose default reproduces v3. Results: `docs/V4_RESULTS.md`. The study that led to v4 and the per-stage reading of its results: `docs/RETRIEVAL_STUDY.md`.

## 1. What changed from v3 and why

v3 lost most of its points below 200 m, and the per-stage accounting on Set B showed where: in 20 % of the low-altitude frames the truth was in none of the 300 coarse peaks, and when it was in the list it sat deep (recall@10 of the verifier order 43 %), so the verifier spent its time on wrong candidates. v4 changes only the coarse retrieval: which peaks reach the verifier and in which order. The verifiers (satwarp render-and-match, the LightGlue tile kit, the v2 CFOG refinement), their gates, the agreement rule and the budgets are those of v3.

| | v3 | v4 | Reason |
|---|---|---|---|
| Dense search below 200 m | one CFOG template, orthorectified with the metadata yaw | three templates, orthorectified at yaw −4° / 0 / +4° (`coarse_yaw_offsets_low`), correlated against the same map tiles; the peaks of all three are merged with a cross-hypothesis NMS (`nms_peaks`, separation max(4 × resolution, 0.25 × template extent)) | The frames the list missed were not low-texture: their CFOG score at the truth was simply low. A yaw scan at the truth (`scripts/yaw_scan.py`) showed the metadata yaw off by more than 2° in 37 % of the found frames and the score falling about 10 % per 2°. Templates at ±4° recover 13 of the 32 Set B frames the list missed and lose none; any-rank recall 80 → 88 % (Set B), 79.5 → 87.3 % (held-out 500). Cost: coarse time 2.3 → 4.6 s below 200 m. |
| Where the yaw hypotheses apply | — | below a footprint of 320 m (`coarse_yaw_footprint_m`), which is 200 m altitude with the dev camera (footprint = 1.6 × altitude) | Above 200 m the truth is the top candidate already (recall@1 87 %, recall@20 100 %); the extra templates there cost 2.5 s per frame and lost one frame in the first draft. |
| What the gates and the tile ranking see | the single peak list and its z statistic | the dense search returns two lists: the merged list for the candidate verifier and `nominal_peaks`, the list the yaw-0 template alone gives (same NMS), with the z statistic of that template; the LightGlue tile ranking, v2 and the gates use the nominal list | The v2 and LightGlue gates were fitted on single-template coarse statistics (best score, margin, ratio, z). The maximum over three noisy correlation maps is higher and shifted those features (v2 confidence 0.83 → 0.21 on one frame): the first draft lost three frames to its own gates. With the split, the gate inputs are identical to v3 to three decimals. |
| Candidate order below 200 m | fused score z(CFOG) + z(Swin window similarity), weight 1 | logistic re-ranker `weights/rerank_model_v4_cheap.json` on z(CFOG), z(Swin), z(DINOv2) and log(rank): weights 0.49, 0.71, 0.74, −0.32 after standardisation; fitted on the Set A coarse records (161 low-altitude frames, 128 with the truth in the list) | Verifier-order recall@10 of the truth 45 → 63 %, recall@20 52 → 71 % on the 500 (Set B 43 → 63 %, 53 → 71 %). The truth is reached sooner, so the early stop fires sooner, and on the Jetson, where 20–30 verifications will be the budget, it is reached at all. The dense (CFOG) order itself is unchanged: the rank gain is the re-ranker, the any-rank gain is the yaw templates. |
| Second descriptor stream | Swin-Tiny window index only | plus a DINOv2-small (ViT-S/14, 224 px input, `weights/dinov2_vits14.pth`) window index at the same five window sizes (150–590 m), declared as `extra_desc` and built by `scripts/geolocate.py prepare` (`src/geoloc/desc_retriever.py`, same preprocessing as the Swin index); 302 MB for the dev mosaic, 21 min to build, one 30 ms forward pass per frame online | DINOv2 similarity on its own reaches recall@40 61.5 % against 70 % for the CFOG order and 52 % for Swin, and it is complementary: adding it to the logistic lifts recall@10 by 14–16 points over the v3 order. ConvNeXt-tiny was tried the same way and added about one frame, so it has no index. |
| Swin windows as extra candidates | one window per two candidate slots | one per eight (`window_every: 8`) | Interleaved windows displaced re-ranked peaks and cost 5 points of recall@10; one in eight keeps the windows' own small any-rank benefit (+1 frame). |
| satwarp time cap | 14 s | 12 s (`max_time_s`) | The yaw templates add about 2 s of coarse time below 200 m; 12 s keeps LightGlue its 8 s minimum and v2 its reserve (the first draft lost two Set B frames to LightGlue `no_time`). |

Tried and rejected during the study (`docs/RETRIEVAL_STUDY.md` §4): a 1 m dense search (+2 frames, 26 s per frame); altitude-scale templates ±5 % (−4 frames); the five-template grid −4…+4 in 2° steps (same 13 frames as the three templates, +3.8 s instead of +1.7 s); the ±6° grid in 3° steps (17 recovered but 1 lost, +3.8 s: the alternative if the hard frames leave time); the re-ranker with a 1 m CFOG re-score of the top 100 peaks (`weights/rerank_model_v4.json`, recall@10 68 % but about 5 s per frame on the laptop and impossible on the Jetson); ConvNeXt as a third descriptor.

## 2. Pipeline

```
OFFLINE (scripts/geolocate.py prepare / deploy/preprocess)
  mosaic 1 m (+ overviews 2..32 m)      CFOG caches 2 / 4 / 8 / 16 m      mosaic 0.5 m (+ overviews)
  Swin-Tiny window index 150–590 m      DINOv2-small window index 150–590 m  (v4)
  800 m tile grid (LightGlue)

ONLINE (per image, 25 s)
  1. preprocess       normalise, undistort, orthorectify north-up (altitude, attitude, mount, calibration)
  2. coarse search    CFOG FFT correlation over the 5 km disc on the cache nearest footprint/280
                      footprint < 320 m : templates at yaw -4 / 0 / +4 deg, 300 peaks per template per tile,
                                          merged by cross-hypothesis NMS -> 300 candidates (v4)
                                          + the yaw-0 list and its z for the tile ranking, v2 and the gates (v4)
                      footprint < 600 m : 300 peaks        otherwise : 60 peaks
  3. candidates       < 200 m: merged peaks ordered by the logistic re-ranker on z(CFOG), z(Swin), z(DINOv2),
                      log rank (v4), one top-10 Swin window per 8 slots (v4), NMS at 0.2 x footprint, at most 100
                      >= 200 m: dense peaks + Swin windows in fused order, at most 40
  4. satwarp          render the pyramid level nearest GSD/2 into the camera view at each candidate,
                      SuperPoint + MINIMA-LightGlue (2x upscaled), ground-to-ground similarity RANSAC
                      (scale 0.8–1.25, |rot| <= 10 deg); stop early after >= 10 candidates once the best
                      fit has >= 40 inliers and >= 1.5 x the best rival; cap 12 s (v4; v3 14 s)
                      ACCEPT: inliers >= 25 and >= 1.5 x rival
  5. LightGlue        kit fine search on the top-10 800 m tiles ranked from the yaw-0 list, gate 0.93
  6. v2               CFOG refinement of the top-60 yaw-0 peaks, logistic gate (threshold 0.82)
                      alone only if calibrated altitude <= 370 m and satwarp has no valid fit (>= 15
                      inliers) elsewhere
  7. agreement        no gate accepted: two branches within max(3 sigma, 25 m) -> higher-priority answers
  8. output           nadir -> WGS-84 + confidence, or no_match
```

The cascade order is satwarp → LightGlue → v2 at every altitude; a branch is skipped when the remaining budget is below its minimum (LightGlue 8 s, satwarp 1.5 s, v2 1.5 s). Above 200 m the online path is v3's except for the 12 s cap.

## 3. Results

| Run | Set B (250 frames, odd rows, offset seed 7) | Held-out 500 (seeds 23–26, never used for fitting) |
|---|---|---|
| midterm | 1568 / 2500 (62.7 %), 0 wrong | 2990 / 5000 (59.8 %), 5 wrong |
| v3 | 1768 / 2500 (70.7 %), 0 wrong, mean 10.3 s | 3502 / 5000 (70.0 %), 3 wrong, mean 9.9 s |
| **v4** | **1852 / 2500 (74.1 %)**, 186 answered, 0 wrong, mean 11.4 s, max 23.8 s | **3592 / 5000 (71.8 %)**, 366 answered, 2 wrong, mean 11.1 s, max 28.0 s |

Against v3: Set B 10 frames gained / 1 lost; the 500 12 gained / 5 lost, and one of v3's three wrong answers is now answered correctly (the two remaining are v2 alone at 350 m, identical in both runs). Against the midterm: 29 improved / 0 worsened on Set B, 57 / 1 on the 500. The gain is entirely below 200 m (0–120 m 746 → 756 points, 120–160 m 936 → 1016 on the 500); above 200 m both runs answer every frame.

Per stage, below 200 m on the 500 (`scripts/stage_report.py`, full tables in `docs/V4_RESULTS.md`): the truth reaches the verifier in 85 % of the frames instead of 78 %, and the verifier sees it within its first 10 candidates in 63 % instead of 45 %; the points lost to retrieval fall from 690 to 480. The fine stage keeps its accuracy (median error 3.5 m, 0.43 σ) but declines 31 % of the frames whose truth it rendered and matched (86 of 274; v3 29 %, 71 of 249), so the points lost to pinpointing rise from 748 to 868: retrieval now delivers 25 more truth candidates, and they are the harder ones.

## 4. How the settings were chosen, and what was in-sample

- The re-ranker was fitted on the Set A coarse records (`dump/coarse_A.full.jsonl`, `scripts/retrieval_bench.py`) and evaluated on the Set B records before anything ran in the pipeline.
- The yaw grid (−4 / 0 / +4) was chosen by comparing variants on the Set B recordings (`scripts/compare_variants.py`, `dump/variants_B.txt`): the only variant selection not made on Set A. The three corrections after the first pipeline draft (the 320 m footprint threshold, the nominal / merged list split, the 12 s cap) were also decided from the Set B result. The Set B figure above is therefore partly in-sample for those choices; the held-out 500 is the clean figure.
- Nothing was fitted or chosen on seeds 23–26.

## 5. Files

| Change | Files |
|---|---|
| Yaw-offset templates, cross-hypothesis NMS, nominal list and z, footprint threshold | `src/geoloc/localizer.py` (`LocalizerConfig.coarse_yaw_offsets_low`, `coarse_yaw_footprint_m`, `nms_peaks`, `_templates`, `_search`, `coarse_search`) |
| Merged list to the verifier, nominal list to the tile ranking / v2 / gates; re-ranker and DINOv2 stream; window interleave | `src/geoloc/lg_localizer.py` (`_coarse`, `_sw_candidates`, `extra_desc` loading in `__init__`) |
| Generic timm descriptor retriever (DINOv2, ConvNeXt) with the Swin index interface | `src/geoloc/desc_retriever.py`; index build in `scripts/geolocate.py prepare` and `scripts/build_desc_index.py` |
| Configuration and models | `configs/pipeline_config_v4.yaml`; `weights/rerank_model_v4_cheap.json` (deployed), `weights/rerank_model_v4.json` (with the 1 m re-score, not deployed), `weights/dinov2_vits14.pth` |
| Study tools | `scripts/record_coarse.py`, `scripts/retrieval_bench.py`, `scripts/score_peaks_with_index.py`, `scripts/compare_variants.py`, `scripts/yaw_scan.py`, driver `scripts/retrieval_study.sh`; variant configs `configs/dev_coarse_*.yaml` |
| Measurement and reporting | `scripts/run_v4_measure.sh` (Set B then the 500, resumable), `scripts/compare_runs.py`, `scripts/stage_report.py` (coarse retrieval and fine matching accounted separately), `scripts/satwarp_probe.py`, `scripts/satwarp_declined_probe.py` |
| Tests | `tests/test_v3.py` (11 tests; v4 adds `test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint`, `test_nms_peaks_and_nominal_subset`) |

## 6. Known limits and the next step

- **The verifier, not retrieval, is now the larger loss below 200 m** (868 against 480 points on the 500). Probing the declined frames (`docs/RETRIEVAL_STUDY.md` §5.3) shows the satwarp fit is deterministic but flips between about 60 and about 3 inliers when the render centre moves 4 m, because of LightGlue's adaptive early exit (`depth_confidence` 0.95, the library default used by the kit engine). With the early exit off the fit is stable at the same cost per verification, and 12 of the 89 declined frames become acceptances with no new rival above the threshold. Proposed next cycle: disable it for the satwarp matcher, refit the satwarp and LightGlue gates on Set A, confirm on Set B, then the 500.
- **Metadata yaw bias.** The fitted rotation of every accepted satwarp fit is positive (+1.3° at 250–400 m, +3.3° at 120–160 m after the −1° calibration): the dev flights carry a per-flight yaw offset, which is why the +4° template earns most in the 120–160 m band. Test flights are unknown, so the hypotheses stay symmetric; an online per-flight estimate from the accepted fits is a cheap follow-up.
- **Time.** No Set B frame exceeds 25 s. Three frames of the 500 at 350 m end at 27–28 s (v3: four at 26–27 s) because satwarp fails within its cap, LightGlue runs 2–3.5 s without a fit, and v2 then takes 9 s; LightGlue answered no frame above 200 m in either run, so swapping it behind v2 above 200 m or giving v2 a deadline would fix this.
- Everything v3 could not test still holds: Jetson timing and TensorRT, height above ground from a DEM, frames above 351 m and at night, preprocessing of a 100 × 100 km region (`docs/PIPELINE_V3.md` §5). The DINOv2 index scales like the Swin index (about 0.3 MB per km² of mosaic across the five window sizes).
