# Implementation Plan for the Final Pipeline

## Status (15 Nov 2026)

Implemented and measured on the dev set (branch `final-dev`, `configs/pipeline_config_v3.yaml`; results in `docs/V3_RESULTS.md`, description in `docs/PIPELINE_V3.md`):

| Step | Status |
|---|---|
| A1 benchmark instrumentation | Done: truth rank in the candidate list, per-candidate fits and scores, coarse-stage timing; `scripts/analyze_candidates.py`, `scripts/compare_runs.py`. The west/east spatial split was not needed (no learned component was trained). |
| A2 reference pyramid and multi-resolution CFOG | Done (`build_overviews`, caches at 2/4/8/16 m, cache snapping, pyramid-level renders). Built for the dev mosaic in `dataset/reference_v3/` (the midterm's `dataset/reference/` is untouched); `configs/pipeline_config_v3_pyramid.yaml` uses it. Dev scores were produced with the 2 m cache only; the robustness check and a consistency run exercise the pyramid. |
| A3 gate hygiene | Done differently: instead of dropping `log_alt`, every gate feature is clamped to its fitted range and to ±5 standard deviations (`weights/*_v3.json`), and v2 alone is limited to the dev altitude range. Identical output on the dev set, no extrapolation outside it. |
| A4 Jetson baseline | Not done: no Jetson available. |
| B1 deep candidate list with re-ranking | Done: 300 peaks below a 600 m footprint, fused CFOG + Swin ordering (weight 1), cap 100. Recall@40 of the truth 56 % → 67 %, any-rank 47 % → 79 %. |
| B2 verifier throughput | Done by early stopping (≥ 10 candidates, best ≥ 40 inliers): identical decisions on Set A, 40–70 % fewer verifications; correct frames now take about 4 s. Batching and FP16 not done. |
| B3 verifier at all altitudes | Done: satwarp first at every altitude, reading the pyramid level nearest GSD/2. |
| B4 decision policy | Done: v2 alone only ≤ 370 m calibrated altitude, vetoed by a conflicting satwarp fit (≥ 15 inliers), agreement rule kept, disc check. |
| C1 DEM / height above ground | Not done (needs the organisers' answer on downloading public data; no measurable effect on the flat dev area). |
| C2 synthetic stress sets | Not done; `scripts/robustness_check.py` with faked altitudes is the only high-altitude exercise. |
| C3 learned re-ranker | Not needed: B1 reached the recall target without training. |
| C4 TensorRT and Orin budgets | Not done: no Jetson. |
| D1 report run | Set A / Set B done; the held-out 500-frame run (seeds 23–26) is reported in `docs/V3_RESULTS.md`. |
| D2 preprocessing rehearsal at scale | Not done. |

Written 14 Nov 2026. Companion to `docs/FINAL_PLAN.md` (gap analysis between the dev conditions and the final evaluation). This document says what to build, in what order, in which files, and how each step is tested on the only data we have: the 500 dev frames (100–351 m) and the 24 × 37 km Cartosat-3 mosaic.

## 0. Decision

**Improve the current pipeline; do not replace it.** The exhaustive metadata-aware search plus independent verifiers is the only approach that has scored on the dev set, and its weaknesses are now measured precisely enough to fix. Every step below obeys two rules:

1. It is measured on the dev set: fitted on Set A (even rows) with new offset seeds, confirmed on Set B (odd rows) with other new seeds. The final-500 run with seeds 23–26 is never used for tuning.
2. It removes a dev-only assumption rather than adding one: no fixed 800 m tiles, no altitude features in the gates, no single-resolution cache, no flat-ground assumption, no component that only works below 351 m.

## 1. What the dev data says

From `dump/hyb_A.csv`, `dump/hyb_B.csv` (all branches recorded, 500 frames) and `dump/diag_coarse.csv`:

**Low altitude (≤ 160 m, 312 frames, 1272 / 3120 points today)**

- Verification is solved. When the truth is among satwarp's candidates it wins with a median of 80 inliers against a rival of 5. Only 11 of 198 unanswered low-altitude frames had the truth found but not accepted.
- Candidate recall is the problem. satwarp verifies at most 40 candidates. Of its 112 correct answers, 23 % came from ranks 20–40, so the list is cut off where it still delivers.
- The truth is reachable with a longer list. On the 20-frame coarse diagnostic at 2 m, the truth lay within the top 200 correlation positions in all 13 low-altitude frames, and within the top 60 in 87–100 %. At 4 m the truth-to-best score ratio falls from 0.93 to 0.54, so resolution must not be coarsened at low altitude.
- satwarp costs 0.11 s per candidate on the laptop (4.4 s for 40). Throughput, not the method, limits how deep the list can go.

**High altitude (250–351 m, 153 frames)**

- The coarse search is reliable: the truth is the top tile in about 90 % of frames.
- LightGlue returned `no_valid_fit` on 26 of 153 frames. v2 answered those alone and produced 4 of the 5 wrong answers.
- The v2 gate's `log_alt` term adds +1.6 to the logit at 350 m and +4.1 at 1000 m, against a threshold at logit ≈ 1.5. It over-accepts at any altitude above the dev range.

**Timing on the laptop:** coarse 2.5 s, satwarp 4.4 s, LightGlue 4.1 s, v2 2.9 s medians. The Orin NX at 15 W is expected to be 3–5× slower; this must be measured.

## 2. Target pipeline

```
OFFLINE  code/preprocess
  pyramid      one Cloud-Optimised GeoTIFF, 0.5 m base, overviews 1 / 2 / 4 / 8 / 16 / 32 m
  CFOG caches  2, 4, 8, 16 m (uint8, memory-mapped), built from the matching overview
  DEM          Copernicus GLO-30 for the region, resampled to the mosaic grid (declared public data)
  Swin index   windows 150–590 m as today (descriptor replaced by the fine-tuned model if C3 succeeds)

ONLINE  per image
  0  sanity, AGL = alt + alt_takeoff_pt_dem - DEM(prior), GSD = AGL / f, working resolution from GSD
  1  orthorectify at the working resolution (calibration as today)
  2  coarse FFT search on the CFOG cache at that resolution
       footprint < 600 m : 300 peaks, re-ranked by fused score (CFOG z + local 1 m re-score + Swin cosine)
       footprint >= 600 m: 60 peaks as today
  3  verifier A  "render and match" at every altitude: render the pyramid level nearest GSD/2 into the
                 camera view at each candidate, SuperPoint + MINIMA-LightGlue in batches, ground-to-ground
                 similarity RANSAC, rule gate (inliers >= 25 and >= 1.5 x rival)
  4  verifier B  v2 CFOG refinement at the working resolution
  5  decision    A alone accepts at any altitude
                 B alone accepts only <= 350 m, with a gate without altitude features, and only if A has
                 not found a geometry-valid fit elsewhere
                 above 350 m, B needs agreement with A (within max(3 sigma, 25 m))
                 every answer must lie inside the 5.15 km disc
  6  output      nadir -> WGS-84, confidence
```

Compared with today: the 800 m tile branch is replaced by verifier A at all altitudes (the kit LightGlue stays in the code for A/B until A is shown to match it at 160–350 m); the candidate list at low altitude is 300 re-ranked instead of 40; the gates lose `log_alt`; the reference is a pyramid with multi-resolution caches; height above ground comes from a DEM.

## 3. Steps

Effort is in person-days for one person who knows the code. Each step names its test.

### Phase A, week 1 (14–20 Nov): foundations and diagnostics

**A1. Benchmark instrumentation** (1 day). `scripts/dev_benchmark.py`: record the rank of the truth in the full coarse peak list (recall@K curve for K up to 500), the rank of the accepted candidate, and per-candidate verifier time. Add a `--split west|east` option that splits frames by the longitude of the truth, for the learned components in C3. Fix new seed sets: fit 31, confirm 32, final report 41–44.
*Test:* a 30-frame run produces the new columns; recall@K at ≤ 160 m is plotted once as the baseline for B1.

**A2. Reference pyramid and multi-resolution CFOG** (3 days). `src/geoloc/refmap.py` `build_mosaic`: write a tiled GeoTIFF with overviews (1 to 32 m, average resampling) instead of two flat mosaics; `ReferenceMap.read` reads from the overview nearest the requested resolution. `build_feature_cache` is called for 2, 4, 8 and 16 m; `has_features` and `read_features` already key on resolution. `scripts/geolocate.py prepare` and `deploy/preprocess` build the new set; `configs/pipeline_config.yaml` points satwarp at the pyramid.
*Test:* unit test comparing `read()` at 4 m from the overview with on-the-fly resampling (tolerance on the CFOG correlation score); the dev benchmark on 50 frames gives identical answers to today, since 100–351 m frames still snap to the 2 m cache.

**A3. Gate hygiene** (1 day). Remove `log_alt` from the feature lists of `weights/confidence_model.json` and `weights/confidence_model_dense_lg.json` (keep `tilt_deg`), refit on Set A with seed 31 using the existing fitting scripts, confirm on Set B with seed 32. Add the disc-membership check on every answer in `src/geoloc/lg_localizer.py`.
*Test:* Set B shows 0 wrong answers and at most 2 % fewer answers than today.

**A4. Jetson baseline** (2 days, in parallel). Obtain a Jetson Orin NX 16 GB; set 15 W mode; run `team_kit/harness/evaluate.py` with the current frozen solution on the dev set; keep `runtime_profile.csv`. If no Jetson is available by 20 Nov, use the rule "Orin time = 4 × laptop time" for all budgets and say so in the report.
*Test:* per-stage times on the Orin exist in a table.

### Phase B, week 2 (21–27 Nov): candidate recall and the unified verifier

**B1. Deep candidate list with re-ranking at low altitude** (3 days). In `src/geoloc/localizer.py` `coarse_search`: when the footprint is below 600 m, keep 300 peaks with NMS separation 0.25 × footprint. Re-rank them with a fused score: the CFOG z-score, a local 1 m CFOG re-score around each peak (the verify tier of `refine` already does this for 60 peaks at fine resolution; reuse it), and the cosine similarity of the ortho's Swin descriptor to the nearest precomputed window (`src/geoloc/swin_coarse.py`, free at run time). Fit the three weights by logistic regression on Set A (truth within 30 m as the label). Pass the top N to verifier A, where N is set by the remaining budget.
*Test:* recall@40 of the verified list at ≤ 160 m (baseline 47.2 %) and points on Set A and Set B. Target: recall@40 ≥ 65 %.

**B2. Verifier throughput** (2 days). `src/geoloc/satwarp.py`: render all candidates first (CPU warps are cheap), then run SuperPoint on the batch of renders in one forward pass and LightGlue on batched pairs; cap keypoints at 1024; FP16 autocast on CUDA.
*Test:* per-candidate time on the laptop from 0.11 s to ≤ 0.05 s with identical accept decisions on 50 frames.

**B3. Verifier A at all altitudes** (3 days). `src/geoloc/satwarp.py`: choose the pyramid level with resolution nearest GSD/2 (so the render has about two satellite pixels per thermal pixel), read the candidate window from that level, keep pad 1.5 and the ground-to-ground RANSAC. `src/geoloc/lg_localizer.py`: make `order_high = ["satwarp", "lg", "v2"]`; keep `lg` available for the A/B.
*Test:* on Set A/B frames at 200–351 m, verifier A must answer at least as many frames correctly as the kit LightGlue does today and recover a share of the 26 `no_valid_fit` frames; 0 wrong answers. Decision: drop the kit branch from the cascade if A matches it, otherwise keep both.

**B4. Decision policy** (1 day). `src/geoloc/lg_localizer.py` and `scripts/fit_hybrid.py`: implement the rules of §2 step 5 as config keys (`v2_alone_max_alt_m: 350`, `v2_needs_agreement_above: true`, `contradiction_min_inliers: 15`). Refit the cascade on Set A with the recorded branches; confirm on Set B.
*Test:* Set B points ≥ today's Set B (1568 / 2500) with 0 wrong answers.

### Phase C, week 3 (28 Nov – 4 Dec): generalisation and learning

**C1. Height above ground** (2 days). `deploy/preprocess`: read DEM tiles for the map bounds (Copernicus GLO-30; downloaded during preprocessing if the organisers allow network access in the advance window, otherwise a flat fallback) and resample them to the mosaic grid as `dem_30m.tif`. `src/geoloc/geometry.py` `CameraFrame`: add `alt_agl`, computed from `alt + alt_takeoff_pt_dem − DEM(x, y)`; the ortho scale and the renders use it. `localizer.py`: when the DEM relief inside the disc exceeds 5 % of the altitude, add coarse scale hypotheses 0.95 and 1.05.
*Test:* dev results unchanged (take-off DEM 4 m, flat area); the synthetic relief test in C2 localises frames whose AGL differs from the take-off altitude by 10 %.

**C2. Synthetic stress sets** (2 days). `scripts/make_synthetic_set.py`: pseudo-thermal frames rendered from the mosaic at 400–3000 m, with dev-like attitudes, random polarity inversion, blur, noise and contrast compression, at truth positions outside the flight area; and night-like augmentations of the real frames (polarity inversion, contrast compression, noise). Extend `scripts/robustness_check.py` to run them.
*Test:* the pyramid path (A2, B3) runs within budget at every altitude; the false-accept rate of each gate under augmentation is reported. These numbers are functional evidence, never accuracy claims.

**C3. Learned cross-modal re-ranker, only if B1 leaves recall@40 below 65 %** (4 days). `scripts/train_reranker.py`: fine-tune Swin-Tiny (or a smaller ConvNeXt) with an InfoNCE loss on pairs of thermal ortho crops and satellite windows. Training frames come from the west half of the flight area; the east half is the test; synthetic pseudo-thermal pairs over the rest of the mosaic are added so the model sees ground it will not be tested on. The resulting descriptor replaces the ImageNet Swin in the window index.
*Test:* recall@40 on east-half frames against the ImageNet Swin baseline. Adopt only if it wins on ground the model never saw.

**C4. TensorRT and budgets** (3 days, needs a Jetson). Export SuperPoint and MINIMA-LightGlue (fixed 1024 keypoints, FP16) to ONNX and build engines at `serve` start-up under `/tmp`, before `READY`; Swin through TensorRT or `torch.compile`. `deploy/run`: stage budgets from the Orin profile, for example coarse ≤ 6 s, verifier A ≤ 12 s, v2 ≤ 4 s, total 25 s, with a 28.5 s guard.
*Test:* dev set on the Orin: p95 < 22 s, at most 1 % of the points lost against the laptop.

### Phase D, week 4 (5–8 Dec): freeze and rehearsal

**D1. Report run.** Full 500 frames with seeds 41–44 on the Orin; tables by altitude band from `team_kit/harness/score.py`.
**D2. Preprocessing rehearsal at scale.** Build a virtual 11× area by tiling the dev mosaic, run `deploy/preprocess` on the machine chosen for the advance window, and record the time; the target is under 12 h. Make the build resumable per tile.
**D3. Freeze.** Clean `code/`, `models/`, `preprocess/`; `tools/freeze.py`; declarations (DEM, models, synthetic data); ablation CSV (verifier A vs today's branches, deep list on/off, DEM on/off, re-ranker on/off); failure analysis.

## 4. Validation rules

- Fit on Set A (seed 31), confirm on Set B (seed 32), report on seeds 41–44. Seeds 23–26 stay untouched.
- Learned components use the west/east spatial split so the test ground is unseen.
- Anything above 351 m is validated functionally on the synthetic set and reported as such.
- Timing is quoted only from the Orin at 15 W through the kit harness.
- `scripts/robustness_check.py` runs after every change to gates, budgets or the reference format.

## 5. Targets

Targets, not forecasts; each is checked at the step named.

| Where | Today | Target | Step |
|---|---|---|---|
| Points at ≤ 160 m (312 frames) | 1272 / 3120 | ≥ 1900 / 3120 | B1, B2 |
| Wrong answers, full dev set | 5 | 0–1 | A3, B3, B4 |
| Frames lost to `no_valid_fit` at > 250 m | 26 | ≤ 10 | B3 |
| Dev total (fresh seeds) | 2990 / 5000 | ≥ 3500 / 5000 | D1 |
| p95 time on the Orin | unmeasured | < 22 s | A4, C4 |
| Preprocessing, 100 × 100 km equivalent | ~10 h extrapolated, untested | < 12 h, resumable | D2 |

For the final region the pipeline is altitude-agnostic by construction (pyramid, verifier A at all altitudes, gates without altitude), terrain-aware through the DEM, and format-tolerant in preprocessing. None of that can be scored before the map arrives; the synthetic set and the Orin profile are the evidence we can give.

## 6. Risks and fallbacks

- **Orin slower than 4× the laptop:** reduce the deep list to 150 and the verified candidates to 40; keep the 2 m coarse search; drop C3.
- **No Jetson access:** budgets from the 4× rule; state it in the report; prefer the lower budget in every trade-off.
- **DEM download not allowed in the advance window:** flat fallback with the scale hypotheses of C1; declare the limitation.
- **Learned re-ranker overfits the dev area:** the east/west split will show it; keep the ImageNet Swin.
- **Final map in another format (6 bands, RPC only):** `build_mosaic` takes a band index or a luminance combination and calls GDAL with `-rpc` when no geotransform is present; add this in A2 and test on a synthetic 6-band copy of one dev scene.
