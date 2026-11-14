# Plan for the Final Evaluation

Written 14 Nov 2026, after the midterm (hybrid cascade, 2990 / 5000 on the dev set under 5 km offsets). This plan compares the problem statement (`PS_guidelines/ideaforge HP3.pdf`, `team_kit/interface/SPEC.md`) with what the pipeline in `docs/PIPELINE.md` has actually been tested on, and sets out the work for the final. The final evaluation is at the end of week 8 (about 8 Dec 2026); the map is released 24–48 h before.

## 0. Verdict

Keep the architecture: metadata-aware orthorectification, exhaustive search of the 5 km disc, independent verifiers, decline when unsure. It is correct for this problem and it is the only approach that scored on the dev set (learned retrieval over 5 km reached 44 % R@10; v1 scored 0). A new end-to-end method would have no training data for the blind region and no way to validate it before the deadline.

What must change is not the idea but its coverage. The pipeline has only been measured on day frames at 100–351 m, over flat coastal terrain, inside a 24 × 37 km mosaic, on an RTX 3050. The final is 100–3000 m, day and night, a ~100 × 100 km region, on a Jetson Orin NX at 15 W. Three of the five online stages do not cover that range today, and one of the four gates is unsafe outside it. The plan therefore rebuilds the reference representation, generalises the verifier to all altitudes, makes the reject policy altitude-safe, ports to the Jetson, and only then spends effort on the known low-altitude recall gap.

## 1. Dev conditions versus the final

| | Measured on the dev set | Final (problem statement / SPEC) | Current pipeline |
|---|---|---|---|
| Altitude | 100–351 m | 100–3000 m; score reported per band 0–300 / 300–1000 / 1000–2000 / >2000 m | satwarp only below 200 m; LightGlue tiles are 800 m, smaller than the footprint above ~500 m; v2 gate extrapolates |
| Region | mosaic 24 × 37 km (890 km²), flights inside 1.5 × 1.75 km | about 100 × 100 km (10 000 km²) | artefacts 4.6 GB → ~50 GB; preprocessing 1 h → 10 h+ on the laptop; raw input ~23 GB → ~260 GB |
| Time of day, season | day, November | day and night, seasonal change | gates fitted on day frames only |
| Terrain | flat (take-off DEM 4 m) | unknown; a 100 km region normally has relief | flat ground at take-off height; no DEM |
| Sensor | Cartosat-3 PAN 0.28 m, georeferenced | SPEC: Cartosat-3 PAN (tentative); PS: Airbus 6-band, not orthorectified | mosaic code assumes one georeferenced band |
| Hardware | RTX 3050 laptop: 9.7 s mean, 23.4 s max | Orin NX 16 GB, 15 W, 30 s limit | unmeasured; the Orin is roughly 3–5× slower |

Footprint and tolerance with the dev camera (f = 200 px):

| Altitude | GSD | Footprint | σ |
|---|---|---|---|
| 100 m | 0.5 m | 160 × 128 m | 8.1 m |
| 350 m | 1.75 m | 560 × 450 m | 9.6 m |
| 1000 m | 5 m | 1.6 × 1.3 km | 17 m |
| 2000 m | 10 m | 3.2 × 2.6 km | 31 m |
| 3000 m | 15 m | 4.8 × 3.8 km | 46 m |

Above about 1000 m the frame covers a large part of the search disc and σ is 2–5× larger. These should be the easiest frames to localise, provided the pipeline is built for them.

## 2. Risks in the current pipeline

1. **Latency on the Orin.** Nothing has been measured. If the Orin is 4× slower than the laptop, the 9.7 s mean becomes ~40 s and most images time out (counted as no_match). The budget sweeps in `docs/MIDTERM_RESULTS.md` §6.1 only show that 12–15 s of *laptop* time costs little.
2. **The v2 gate is unsafe above the dev altitudes.** `weights/confidence_model.json` has `log_alt` as a feature with a standardised coefficient of +1.06. At 1000 m that term alone adds +4.1 to the logit, at 3000 m +6.7, against an acceptance threshold of logit ≈ 1.5 (p = 0.82). The gate will accept almost every v2 answer above ~700 m, including look-alikes, at −20 each. It already produced 4 of the 5 wrong answers at 350 m.
3. **No verifier covers 600–3000 m.** satwarp is off above 200 m, and the LightGlue branch matches the frame against fixed 800 m tiles, which are smaller than the footprint above ~500 m. The cascade then falls through to v2 with the gate from point 2.
4. **Height above ground is not height above take-off.** The ortho scale uses altitude above take-off and flat ground. A 10 % terrain-induced scale error moves the template edges by ~28 px at the coarse resolution and kills the correlation. The dev area is flat, so this has never shown up. The metadata provides `alt_takeoff_pt_dem`, so absolute altitude is known; a public DEM gives the ground height at any candidate.
5. **Preprocessing does not scale as written.** Linear extrapolation of the dev build gives 10 h or more on the laptop, with ~260 GB of raw input. The script writes full 0.5 m and 1 m mosaics without overviews, so every stage that needs a coarser resolution recomputes it online. The input format may also change (6 bands, RPC-only georeferencing).
6. **Domain shift for the gates.** All thresholds were fitted on day frames from one area and one season. Night frames flip thermal polarity (CFOG and MINIMA-LightGlue tolerate that) but also change contrast statistics the gates have never seen.
7. **Low-altitude recall** (known): below 160 m the truth is often not among the coarse candidates; the verifiers already answer 97.5 % of what they are given.

## 3. The updated pipeline

```
OFFLINE  code/preprocess  (any hardware, target < 12 h for 100 x 100 km, resumable)
  ingest      any band count, geotransform or RPC  ->  one 8-bit structure band on a UTM grid
  pyramid     Cloud-Optimised GeoTIFF with overviews 0.5 / 1 / 2 / 4 / 8 / 16 m
  DEM         Copernicus GLO-30 (declared public dataset) resampled onto the same grid
  CFOG        caches at 2, 4, 8 and 16 m (uint8, memory-mapped)      [+ learned descriptor at 2 m, WP5]
  keypoints   SuperPoint keypoints + descriptors of map tiles at every pyramid level
              (tile 512 px at 1/2/4/8/16 m = 0.5 ... 8 km on the ground, half-tile stride)
  Swin index  kept only for 150-590 m windows if WP5 does not supersede it

ONLINE  per image, 25 s budget (stage budgets measured on the Orin)
  0. sanity + AGL        abs alt = alt + alt_takeoff_pt_dem;  AGL = abs alt - DEM(prior);  GSD = AGL / f
                         pick the pyramid level with res ~ footprint / 280  (2, 4, 8 or 16 m)
  1. orthorectify        at that resolution, with the camera calibration
  2. coarse FFT search   CFOG cache at that resolution over the 5.15 km disc -> 60 peaks (as today)
                         top peaks re-scaled with the DEM height at the peak and re-scored
  3. verifier A          "render and match", any altitude: render the satellite from the pyramid level
                         nearest the frame GSD into the camera view at each candidate (satwarp geometry),
                         SuperPoint + MINIMA-LightGlue (TensorRT FP16), ground-to-ground similarity RANSAC
                         -> replaces both satwarp (< 200 m) and the fixed 800 m tile branch
  4. verifier B          v2 CFOG refinement at the working resolution, per-candidate AGL
  5. decision            A accepts alone by its rule gate (thresholds per altitude band);
                         B accepts alone only <= 350 m with a gate without altitude features;
                         above 350 m B needs agreement with A (within max(3 sigma, 25 m));
                         answer must lie inside the 5.15 km disc, otherwise no_match
  6. output              nadir -> WGS-84, confidence
```

Differences from today, stage by stage:

- **Reference (offline).** One pyramid instead of two flat mosaics; CFOG at four resolutions instead of one, so no resolution is recomputed online; SuperPoint features of the map precomputed, so the online matcher only extracts features from the thermal frame. Storage for 100 × 100 km: about 20 GB for the pyramid, 30 GB for the CFOG caches, a few GB for keypoints. The 512 GB SSD is not a constraint; the storage tie-breaker is minor compared with accuracy.
- **Height above ground.** New. Uses the given take-off DEM height plus a public DEM. Affects the ortho scale and the render scale only; σ stays as defined by the organisers.
- **Coarse search.** Same algorithm, now reading the cache at the right resolution. At 2000–3000 m the disc is only ~700 px wide at 16 m, so the search is cheap and the few peaks can all be verified.
- **Verifier A.** The satwarp code already renders the satellite into the camera view and fits ground-to-ground with RANSAC; the change is to read from the pyramid level matching the frame GSD instead of the 0.5 m mosaic, and to run it at every altitude. The kit LightGlue branch stays available for an A/B in the 160–600 m range where it was strong, and is dropped if A matches it.
- **Verifier B.** v2 as today, with multi-resolution caches and the DEM scale.
- **Decision.** The agreement rule stays. v2-alone acceptance is confined to the altitude range where it was validated, and its gate loses `log_alt`.

## 4. Work packages

Priorities: P0 = without it the final can score near zero or negative; P1 = largest expected gain after P0; P2 = robustness.

| # | Work package | Priority | Main steps | Done when |
|---|---|---|---|---|
| WP1 | Jetson port and profiling | P0 | Get a Jetson Orin NX (lab or borrowed); run `harness/evaluate.py` on the dev set at 15 W; TensorRT FP16 engines for SuperPoint, LightGlue and Swin built at start-up under `/tmp`; precomputed map keypoints (WP2); torch FFT on the Orin; set stage budgets from the measured times | p95 < 22 s on the Orin on the dev set with at most 1 % of the points lost against the laptop; `runtime_profile.csv` recorded |
| WP2 | Multi-resolution reference and altitude-agnostic verifier | P0 | COG pyramid with overviews; CFOG caches at 2/4/8/16 m; map keypoints per level; generalise `satwarp.py` to read the pyramid level nearest the frame GSD and run at all altitudes; cache lookups by resolution | Dev frames (100–351 m) do not regress on Set A/B with new seeds; synthetic frames at 500–3000 m (WP7) are localised and timed |
| WP3 | Height above ground from a DEM | P0 for correctness, P1 for measurable gain | Copernicus GLO-30 for the released region, fetched or bundled by `code/preprocess`; AGL at the prior and per candidate; scale hypotheses ±5 % as a fallback when no DEM is available | Flat dev results unchanged; synthetic frames over relief localised |
| WP4 | Gates and reject policy | P0 | Drop `log_alt` from the v2 and LightGlue gates (or clamp altitude to the training range); refit on Set A with new offset seeds, confirm on Set B; v2-alone acceptance only ≤ 350 m; agreement required above; disc-membership check on every answer; stress the gates on polarity-inverted, low-contrast, blurred and noisy frames to estimate night false-accept rates | 0 wrong answers on Set B with fresh seeds; false-accept rate under augmentation reported |
| WP5 | Low-altitude coarse recall: learned dense descriptor | P1 | Small CNN (few layers, 8 output channels, 2 m stride) trained with a correlation / InfoNCE loss so the FFT peak lands on the truth; training data: orthos of Set A frames with random crops and yaw jitter, plus synthetic thermal rendered from the satellite (EO-to-thermal is explicitly allowed; declare it); CFOG kept as a second channel, peak lists merged; optional yaw ±2° / scale ±5 % hypotheses below 160 m if the Orin budget allows | R@40 of the coarse candidates on Set B frames ≤ 160 m rises from 53.8 % (any-hit 62.2 %) by at least 10 points, with 0 extra wrong answers |
| WP6 | Scalable, format-tolerant preprocessing | P0 | Streaming, tiled, resumable build; multi-band input (one band or a luminance-like combination); RPC orthorectification through GDAL when no geotransform is present; dry run at 11× the dev area; run on the best available machine in the advance window | Build of a 100 × 100 km equivalent finishes in < 12 h and `serve` reads the result |
| WP7 | Synthetic high-altitude test set | P1 (supports WP2, WP4) | Render pseudo-thermal views from the dev mosaic at 400–3000 m with dev-like attitudes, polarity and contrast augmentation, and known truth; used for functionality, timing and relative comparisons only | Set exists with a script; never quoted as an accuracy claim |
| WP8 | Evidence and report | P2 | Ablations (verifier A vs satwarp + LightGlue, DEM on/off, learned descriptor on/off), failure analysis, declarations (DEM, models, synthetic data), runtime profile from the Orin | Report sections drafted from measured runs |

Expected effect, stated honestly:

- 100–350 m: no regression is the target. WP5 is the only item with upside here. The ceiling analysis shows the verifiers answer 97.5 % of correctly localised frames, so every 10 points of coarse recall below 160 m is worth about +300 points per 500 frames (about +6 % of the maximum).
- 350–3000 m: currently undefined behaviour, most likely many −20 answers or wholesale declines. If the final altitudes are spread over the full range, these bands hold half or more of the points. WP2 + WP4 turn this from a liability into the strongest part of the pipeline, since the footprint is large and σ is generous. No number is claimed until WP7 and, ideally, real high-altitude frames exist.
- Jetson: WP1 decides whether any of the above counts.

## 5. Validation protocol

- The 500-frame final run with seeds 23–26 remains a held-out test. Nothing is fitted on it.
- Fitting uses Set A (even rows) with new offset seeds; confirmation uses Set B (odd rows) with other new seeds. A fresh full-500 run with unused seeds is made once, at the end, for the report.
- Above 351 m only the synthetic set (WP7) exists. Results on it are reported as functional and relative, not as accuracy.
- Timing is only quoted from the Orin at 15 W via the kit harness.
- The robustness cases (`scripts/robustness_check.py`) are rerun after every change to the gates or budgets.

## 6. Schedule (final at about 8 Dec 2026)

| Week | Dates | Work |
|---|---|---|
| 1 | 14–20 Nov | WP1 start (Jetson access, baseline harness run); WP6 and WP2 offline rebuild; WP4 gate fixes and refit |
| 2 | 21–27 Nov | WP2 verifier A at all altitudes; WP7 synthetic set; WP1 TensorRT engines and precomputed keypoints |
| 3 | 28 Nov – 4 Dec | WP5 learned descriptor; WP3 DEM; full dev re-validation on the Orin; WP8 ablations |
| 4 | 5–8 Dec | Code freeze before the map release; preprocess rehearsal at scale; buffer; report |

Two people can run WP1/WP6 and WP2/WP4 in parallel in week 1. WP5 is the first item to cut if the Orin timings are worse than expected.

## 7. Questions for the organisers (Discord)

1. Final map: Cartosat-3 PAN (SPEC) or Airbus 6-band, not orthorectified (problem statement)? Geotransform or RPC only? Approximate total size?
2. May `code/preprocess` download a declared public DEM during the advance window, or must all public data be bundled before the region is released?
3. Will `alt_takeoff_pt_dem` be present in the final metadata with the same meaning?
4. Is the region really ~100 × 100 km, and are flights expected to spread across it or to cluster?

## 8. Files this plan touches

- `deploy/preprocess`, `scripts/geolocate.py` (prepare), `src/geoloc/refmap.py`: pyramid, multi-resolution CFOG, keypoint cache, DEM, multi-band / RPC ingest (WP2, WP3, WP6).
- `src/geoloc/satwarp.py`, `src/geoloc/lg_localizer.py`: verifier A at all altitudes, decision rules (WP2, WP4).
- `src/geoloc/localizer.py`, `src/geoloc/geometry.py`: AGL-based scale, cache lookup by resolution (WP2, WP3).
- `weights/confidence_model*.json`, `scripts/fit_hybrid.py`: refitted gates without altitude features (WP4).
- `src/geoloc/features.py` plus a new training script: learned descriptor (WP5).
- `deploy/run`, `deploy/Dockerfile`: TensorRT engines, Orin budgets (WP1).
