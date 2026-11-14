# Report: Swin-Tiny + SuperPoint/MINIMA-LightGlue integration

Date: 2026-11-09. Branch `pipeline`. Full numbers: `docs/EVALUATION_RESULTS.md` §7.

## 1. What was replaced and why

| Stage | Before (v2 `dense`) | Now (`swin_lg`, as specified) | Also built for comparison (`dense_lg`) |
|---|---|---|---|
| Coarse retrieval | CFOG/FFT over the 5 km disc, top-60 peaks | **Swin-Tiny** global descriptors of footprint-sized windows (150–590 m) → top-10 800 m tiles | CFOG/FFT peaks → top-10 800 m tiles |
| Fine retrieval | CFOG verification + yaw/scale/shift refinement | **SuperPoint + MINIMA-LightGlue**, the team's frozen "A" profile (800 m tiles, 400 m stride, 1 m/px, learned + FFT proposals, similarity fit, rescue, budget) | same |
| Gate | logistic on CFOG peak features | logistic on LightGlue fit features, fitted on Set A with the same protocol | same |

The IR simulation was not ported. Why the change was requested: the spec. Whether it pays off is answered by §3.

## 2. Interface changes

* `online.mode` in `configs/pipeline_config.yaml` now accepts `dense | swin_lg | dense_lg`. The default is
  `swin_lg`, as requested. The `legacy_retrieval` mode and the v1 code moved to `archive/legacy_v1/`.
* New `online.lg` config block: device, MINIMA weights, Swin weights, tiles (10), total budget (25 s), gate path.
* `scripts/geolocate.py prepare` also builds the Swin window index in `swin_lg` mode (~27 min, 316 MB on dev).
* Output CSV format, the per-image watchdog and the `OnlinePipeline.run()` signature are unchanged.
* New code:
  * `src/geoloc/lg_localizer.py`, `src/geoloc/swin_coarse.py`.
  * `src/geoloc/swin_retriever.py`: a copy of the root file plus an optional local-weights path.
  * `src/geoloc/lg_fine/`: kit modules, byte-identical except one split function and 3 marked lines.
  * `third_party/lightglue/`.
  * `weights/minima_lightglue.pth`, `weights/swin_tiny_*.pth`, `weights/torch_cache/`.
  * `weights/confidence_model_{swin,dense}_lg.json`.
* Dependencies: `kornia`, `affine`, `timm` (env `hp3_gpu`; torch 2.6 + CUDA 12.4). `faiss` was dropped.
* Dev tools:
  * `dev_benchmark.py --mode/--resume` with per-frame checkpoints.
  * `scripts/run_lg_eval_chain.sh`, `scripts/summarize_lg_eval.py`, `scripts/diag_lg_parity.py`.
  * `tests/test_lg_integration.py` (8 tests).

## 3. Full-dataset results (500 images, offsets seeded 23–26, same as the baseline)

| pipeline | answered | ≤1σ | wrong | **score /60** | recall@10 (coarse) | mean / max time |
|---|---|---|---|---|---|---|
| dense (v2 baseline) | 222 | 212 | 6 | **24.29** | – (truth in 60 peaks: 76 %) | 9.5 / 22.0 s |
| `swin_lg` | 115 | 113 | 1 | **13.39** | 44 % | 4.0 / 6.3 s |
| `dense_lg` | 222 | 219 | 0 | **26.50** | 59 % | 12.9 / 18.8 s |

Stage times (mean):
* Swin coarse: 0.06 s. Dense coarse: 8.8 s (CPU FFT).
* LightGlue fine: 3.9–4.0 s, made up of 1.5 s tile load, 1.5 s verification and about 1 s for the rest.

**Regression diagnosis (`swin_lg`).** The fine stage and the gate are not the cause:
* Given the true tile in the list, the fine stage is 56–76 % within 1σ.
* The kit's review gate, evaluated post hoc, gives the same score (13.51).

The cause is coarse recall:
* Swin ranks the true tile first for only 10 % of frames, against 37 % for dense.
* The fine stage succeeds far more often when the true tile is ranked first: 86 %, against 59 % when it is ranked 2–10.

This is a **model mismatch**. ImageNet Swin-Tiny descriptors are not trained thermal-to-optical. The
retriever's "100 % R@5 above 250 m" figure used a 600 m search radius, not the 5 km disc.

Preprocessing was checked and one bug was found: the 0/255 mask was read as 0/1, so query crops were 16× too large. It is fixed (13.39 from 10.56). Metrics and protocol were not changed.

## 4. Crashes, edge cases, anomalies

1. **Overnight CUDA "illegal memory access"** in the first `dense_lg` Set A run, at frame 58. It followed a 10-minute
   stall while the laptop was on battery (14 %); nothing was saved. The benchmark now checkpoints every frame and the
   runner auto-resumes. No crash occurred in any later run (1,750 frames).
2. **Windows WDDM out-of-memory.** The torch-CUDA dense FFT (9-channel 3072² spectra) spills past the 4 GB of VRAM into
   shared host RAM (8.6 GB on a 7.3 GB machine). For now the dense coarse runs on the scipy CPU backend
   (`GEOLOC_FFT_BACKEND=scipy`). Not an issue on the Jetson's unified 16 GB, but untested there.
3. **3 of 87 kit demo tiles** (scene 268234921) correlate only 0.51–0.82 with our mosaic tiles (median 0.998).
   Likely cause: mosaic overlap blending or normalisation. On the kit demo our fine stage still matched 7/16 against
   the kit's 6/16, with 0 wrong.
4. **`swin_lg`'s single wrong answer:** `148855c2…png`, 250 m altitude, 6.1 km off. It came from 19 inliers on a wrong
   tile with confidence 0.91 (true tile ranked 12th).
5. `calibrate_confidence.py` prints its score with n = rows that have a prediction, not all images. Example: dense_lg
   prints 49.34; the true Set A figure is 1102/2500 = 26.4/60.
6. The kit design note's 62.7 % was measured with ground-truth-assisted tile lists, so it is not comparable to these results.
7. The Swin query-size rule (5 discrete sizes, nearest to the footprint) is our choice; the original altitude rule was not available.

## 5. Open issues / recommendations

* **Default mode:** the config default is `swin_lg` as specified, but `dense_lg` scores higher (26.50 vs 13.39).
  Recommend switching the default to `dense_lg`; this has not been done without your sign-off.
* **High altitude:** `dense_lg` loses 26 frames at >250 m to `no_valid_fit`, even though the true tile is in its top 10 for 99 % of them.
  A CFOG-refinement fallback for that case would likely recover v2's 54/60 there.
* **Swin:** needs cross-modal fine-tuning, or use as a cheap pre-filter only.
* **Jetson Orin NX timing** is not yet measured. Laptop max is 18.8 s (`dense_lg`) against the 30 s limit.
* The root `swin_retriever.py` and `test_retriever_for_pipeline.py` are unused and can be deleted.
