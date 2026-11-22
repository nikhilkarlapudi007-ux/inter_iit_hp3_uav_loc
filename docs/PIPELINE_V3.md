# Hybrid Pipeline v3 (final-phase development)

Status: development version on branch `final-dev`, configuration `configs/pipeline_config_v3.yaml`. The midterm pipeline (`docs/PIPELINE.md`, `configs/pipeline_config.yaml`, git tag `midterm-hybrid`) is unchanged and remains runnable. Results: `docs/V3_RESULTS.md`. Plan and rationale: `docs/FINAL_PLAN.md`, `docs/IMPLEMENTATION_PLAN.md`.

## 1. What changed and why

The midterm cascade was measured only on day frames at 100–351 m over a flat 24 × 37 km mosaic. The final evaluation covers 100–3000 m, day and night, a region of about 100 × 100 km, and runs on a Jetson Orin NX. v3 keeps the architecture (orthorectify with the metadata, search the whole 5 km disc, verify with independent methods, decline when unsure) and changes the parts that were either tied to the dev range or left points on the table:

| | Midterm | v3 | Reason |
|---|---|---|---|
| Coarse peaks below a 600 m footprint | 60 | 300, re-ranked by a fused score (CFOG score + Swin window similarity) | At ≤ 160 m the truth was often outside the 40 verified candidates, while the verifier separated it decisively whenever it was present |
| satwarp candidates below 200 m | 40 | up to 100, in fused order, stopped early once a fit has ≥ 40 inliers after ≥ 10 candidates | Recall rises from 47 % to 67 % at 40 candidates and 79 % at 80; early stopping changed no decision on Set A |
| Verifier order at ≥ 200 m | LightGlue → v2 | satwarp → LightGlue → v2 | satwarp answers where LightGlue has no fit (26 frames above 250 m in the midterm), so v2 alone is reached far less often (4 of the 5 midterm wrong answers were v2 alone) |
| satwarp source imagery | 0.5 m mosaic at native resolution | mosaic pyramid level nearest GSD/2 (0.5 m up to ~400 m, 2 m at ~1000 m, 4 m at ~3000 m) | Keeps the render cost bounded and the detail matched to the frame at any altitude |
| Coarse CFOG cache | 2 m only (other resolutions recomputed per image) | 2, 4, 8, 16 m caches; the search snaps to the nearest cache within ×1.25 finer / ×1.6 coarser | High-altitude frames (footprint 1–5 km) search a cache at 4–16 m instead of recomputing descriptors of the whole disc |
| v2 alone | accepted by its gate at any altitude | only up to the calibrated altitude 370 m (the dev range); vetoed when satwarp has a valid fit with ≥ 15 inliers elsewhere; otherwise v2 needs another branch to agree | The v2 gate has a +1.06 altitude coefficient and would accept almost everything above ~700 m |
| Gates | raw logistic models | the same models with their features clamped to the fitted range and to ±5 standard deviations (`weights/*_v3.json`) | No extrapolation on frames unlike the fitting data; identical output on the dev set |
| Budget | 25 s wall clock, satwarp runs to the global deadline | 25 s wall clock, satwarp capped at 14 s so LightGlue (≥ 8 s) and v2 keep their minimum time | Frames where satwarp fails still get the other two verifiers |
| Peak picking | pairwise greedy NMS (fine for 60 peaks) | raster-based greedy NMS, same selection | With 300 peaks the pairwise loop could take minutes on flat score regions (found in the first v3 runs) |

Everything is behind configuration keys whose defaults reproduce the midterm behaviour.

## 2. Pipeline

```
OFFLINE (scripts/geolocate.py prepare / deploy/preprocess)
  mosaic 1 m (+ overviews 2..32 m)      CFOG caches 2 / 4 / 8 / 16 m      mosaic 0.5 m (+ overviews)
  Swin-Tiny window index 150–590 m      800 m tile grid (LightGlue)

ONLINE (per image, 25 s)
  1. preprocess       normalise, undistort, orthorectify north-up (altitude, attitude, mount, calibration)
  2. coarse search    CFOG FFT correlation over the 5 km disc on the cache nearest footprint/280
                      footprint < 600 m : 300 peaks        otherwise : 60 peaks
  3. candidates       < 200 m: dense peaks re-ranked by z(CFOG) + z(Swin similarity), interleaved with the
                      top-10 Swin windows, NMS at 0.2 x footprint, at most 100
                      >= 200 m: dense peaks + Swin windows as before, at most 40
  4. satwarp          render the pyramid level nearest GSD/2 into the camera view at each candidate,
                      SuperPoint + MINIMA-LightGlue (2x upscaled), ground-to-ground similarity RANSAC
                      (scale 0.8–1.25, |rot| <= 10 deg); stop early after >= 10 candidates once the best
                      fit has >= 40 inliers and >= 1.5 x the best rival; cap 14 s
                      ACCEPT: inliers >= 25 and >= 1.5 x rival
  5. LightGlue        kit fine search on the top-10 800 m tiles, logistic gate (threshold 0.93)
  6. v2               CFOG refinement of the top-60 peaks, logistic gate (threshold 0.82)
                      alone only if calibrated altitude <= 370 m and satwarp has no valid fit (>= 15
                      inliers) elsewhere
  7. agreement        no gate accepted: two branches within max(3 sigma, 25 m) -> higher-priority answers
  8. output           nadir -> WGS-84 + confidence, or no_match
```

The cascade order is satwarp → LightGlue → v2 at every altitude; a branch is skipped when the remaining budget is below its minimum (LightGlue 8 s, satwarp 1.5 s, v2 1.5 s).

## 3. How the settings were chosen

All settings were fitted on Set A (even rows, offset seed 7) with every branch recorded (`dump/v3_A.csv`), then confirmed on Set B (odd rows, seed 7) and on the held-out 500 frames (seeds 23–26). The order satwarp → LightGlue → v2 at every altitude and the v2 rules were pre-registered in `docs/IMPLEMENTATION_PLAN.md` before the Set A run; Set A was used for:

- the re-ranking weight (`scripts/analyze_candidates.py`): recall@40 of the truth among the candidates at ≤ 192 m is 56 % in coarse-score order, 60 % in Swin order and 67 % with the fused score (weight 1); weights 1 and 2 are equivalent;
- the candidate cap: no truth was found beyond rank 80 of 120 in 161 low-altitude frames, so the cap is 100;
- early stopping: at both altitudes the rule "≥ 10 candidates and best ≥ 40 inliers" reproduces every decision of full verification while verifying 60 % (low altitude) and 29 % (high altitude) of the candidates;
- the satwarp gate: the inlier rule (1712 points on Set A) beats a cross-validated logistic gate (1682), as at the midterm;
- the decision grid (`scripts/fit_hybrid.py`): all top configurations score 1698–1704 of 2500 with 0 wrong answers; the pre-registered order is on that plateau.

## 4. Files

| Change | Files |
|---|---|
| Deep peak list, cache snapping, gate clamping | `src/geoloc/localizer.py` (`n_coarse_peaks_low`, `low_footprint_m`, `pick_cache_resolution`, `load_confidence_model`) |
| Cache resolutions, overviews | `src/geoloc/refmap.py` (`cache_resolutions`, `build_overviews`), `scripts/geolocate.py` (`prepare`) |
| Swin re-ranking helpers | `src/geoloc/swin_coarse.py` (`query_sims`, `rank_windows_from`, `point_sims`) |
| Pyramid-level renders, early stop, per-candidate record | `src/geoloc/satwarp.py` (`pyramid_factor`, `early_stop`, `_decide`) |
| Candidate ordering, decision rules, satwarp time cap | `src/geoloc/lg_localizer.py` (`_sw_candidates`, `_hybrid`, `HYBRID_DEFAULTS`) |
| Configuration | `configs/pipeline_config_v3.yaml`; gates `weights/confidence_model_v3.json`, `weights/confidence_model_dense_lg_v3.json`; decision record `weights/hybrid_decision_v3.json` |
| Development tools | `scripts/analyze_candidates.py`, `scripts/compare_runs.py`, `scripts/add_feature_ranges.py`, `scripts/run_v3_final.sh`, `scripts/fit_hybrid.py` (v2 rules in the simulation), `scripts/dev_benchmark.py` (candidate and fit records) |
| Tests | `tests/test_v3.py` (8 tests) |

## 5. Not yet done (needs hardware or data we do not have)

- Jetson Orin NX timing and TensorRT engines; the budgets above are laptop values.
- Height above ground from a DEM (`alt_takeoff_pt_dem` is available; the public DEM download needs the organisers' answer).
- Real frames above 351 m, night frames and other seasons: the altitude-dependent parts are exercised only by the robustness check with faked altitudes (`docs/V3_RESULTS.md` §5: cache snapping to 4 / 8 / 16 m and pyramid-level renders work and keep 500–3000 m frames at 10–16 s on the laptop, but nothing can be said about accuracy there).
- Preprocessing of a 100 × 100 km region: the pyramid and cache builders are in place and were run on the 24 × 37 km dev mosaic (`dataset/reference_v3/`: overviews on both mosaics and CFOG caches at 4 / 8 / 16 m in 120 s on top of the existing artefacts; 5.6 GB in total with the hard-linked 2 m cache and Swin index), but not on anything larger.
