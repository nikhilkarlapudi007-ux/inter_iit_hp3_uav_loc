# Changes, results and findings (branch `nikhil`)

Running log, newest first in section 1. Every change: what, why, the evidence, the result. Pipeline
description: [PIPELINE_v7.md](PIPELINE_v7.md). Detailed analysis of each round: [POKHRAN_ANALYSIS.md](POKHRAN_ANALYSIS.md).
Team summary of v7: [TEAM_RESULT_v7.md](TEAM_RESULT_v7.md).

## 1. Findings log

| Date | Finding / update |
|---|---|
| 29 Nov | **Time limit removed by default** (Nikhil's request): `online.time_limit` (config) / `--time-limit` (`scripts/geolocate.py run`, `scripts/dev_benchmark.py`). Off (default, also when the key is missing) = no deadline anywhere: total budget, satwarp `max_time_s`, rescue and variant caps, v2 loop, LightGlue fine budget, and no per-frame kill in `geolocate.py`. On = the 30 s plan exactly as before. **Results with the limit off are not comparable with earlier runs** (more candidates verified, later branches never skipped). The final submission must run with `--time-limit` (PS: 30 s per frame on the Jetson). |
| 28 Nov | **Local blur probe** (laptop CPU, Airbus RGB map, 43 Dahisar frames: the 27 where v6b and v7.1 disagree + 16 others, inliers at the truth and at decoys): at shrink 1.2-1.7 (120-150 m) median inliers at the truth: no blur 22, 1 px blur **10**, ramp **26**; above 2x (270-300 m) ramp = blur. Accept rule (>= 25 and >= 1.5x best decoy) passes: disagreeing frames 6 / 6 / **8**, others 16 / 14 / 15. Per frame the effect is noisy (blur helps some low frames, hurts others), so the HPC run decides. |
| 28 Nov | **Round 7 prepared** (`slurm/submit_round7.sh`): v7.1 without blur, and the v7.2 candidate (`configs/pipeline_config_v7_2_candidate.yaml`, `render_blur_ramp: [1, 2]`: the 1 px blur scaled by how much the satellite is shrunk into the render, r = frame GSD / map level res; 0 for an enlarged render, full from 2x). Per image and follows the map resolution, no dataset constant. Dahisar (red-band map) + Pokhran, Set A + B. |
| 28 Nov | **Round 5, Dahisar + Airbus RGB: v7.1 loses to v6b** (all frames 100-351 m): v6b 2260 + 2298 = **4558**, v7.1 2242 + 2250 = **4492 (-66)**, 0 wrong in both. The changed frames are almost all < 150 m; at the true place satwarp finds far fewer inliers under the 1 px render blur (e.g. 36 -> 13, 51 -> 11, 54 -> 12) with the same candidate list. Cause: a frame at 100-150 m has GSD ~0.5-0.8 m, (Dahisar fx = 200: 0.52 m at 100 m, 0.79 m at 150 m), so the render is about the map's own resolution or enlarged and the blur only removes real detail. Pokhran gained from the blur at altitude, where the render is shrunk 2-4x. -> round 7. |
| 28 Nov | **Round 5 band test was broken; redo = round 5b** (`slurm/submit_round5b.sh`): `sbatch --export=ALL,BANDS=1,2,3` splits on the commas, so the "RGB" and "RGB+NIR" Dahisar maps were both **band 1 (red) only** (log: `bands [1] of 6`; the two files are identical). NIR (band 4) was right. Measured: red **4492**, NIR **4358 with 3 wrong answers** (v7.1, Set A + B). So NIR alone is out. All "RGB" Dahisar numbers above are red-band maps (v6b vs v7.1 is still a fair comparison: same map). Fix: bands go as a 3rd argument to the prepare jobs; round 5b builds a real RGB-mean map and an RGB+NIR map. |
| 28 Nov | **Night proxy, both sets** (Pokhran, inverted thermal, v7.1): **3561 / 5000 (71.2 %) vs 3813 (76.3 %)**, 0 wrong. 0-300 m 83.0 vs 85.9, 300-1000 m 79.5 vs 83.5, 1000-2000 m 61.2 vs 70.5, >= 2000 m 29.1 vs 26.9. Most of the loss is precision (1 sigma answers 261 vs 297) and 8 more matcher failures. A full polarity flip costs ~5 points of score: robust enough, no urgent fix. |
| 28 Nov | **HPC note**: when one of our jobs ends on a node, our other jobs on the same node are killed (signal 9; seen on gpu01 twice, and for another user). A rerun with the same RUN_ID resumes from `bench.partial.jsonl`. RoMa probe failed because `romatch` uses a compiled CUDA add-on on Linux; fixed (`use_custom_corr=False`, the pure-torch path the laptop test used). |
| 28 Nov | **Dense matcher (MINIMA-RoMa) works locally** (real Dahisar frames, Airbus map): 267 / 165 inliers at the true place vs 191 / 143 for SuperPoint + LightGlue, but 31-38 at a wrong place 900 m away (SuperPoint: 0). Needs its own, stricter accept rule. Round 6 probes it on all 367 Pokhran frames >= 600 m against decoys. |
| 28 Nov | **Round 5 submitted**: v7.1 on Dahisar frames with the Airbus Pleiades Neo 6-band image (unseen region, camera and satellite type; all 500 Dahisar frames lie inside it), three band choices, and a night proxy (Pokhran with brightness-inverted thermal frames). |
| 28 Nov | **Spec check**: `team_kit/interface/SPEC.md` (which overrides the PS PDF) says the final map is Cartosat-3 panchromatic 0.28 m, like Pokhran (tentative). The PS PDF says Airbus 6-band. We hedge for both. |
| 28 Nov | **Band handling risk**: for multi-band rasters the map builder averages bands 1-3 (R, G, B for Airbus). The files carry no band names; RGB and NIR correlate only 0.57. Added `--bands`. |
| 28 Nov | **v7.1 adopted**: + window indices up to 4.65 km (round 4): 3813 / 5000 (76.3 %), +32 over v7, never loses on a map half. |
| 28 Nov | **Round 4**: second-look settings (3x upscale, sharper read) give +10 / +16, mixed on map halves: not adopted. Removing the second look costs -20: kept. Matcher settings have reached their limit; the 42 hard frames need a different matcher (section 4). |
| 27 Nov | **v7 adopted**: pose-fit position + 1 px render blur: 3781 / 5000 (75.6 %), 0 wrong. Gains on all four unseen map halves. |
| 27 Nov | **Round 2**: the drone's pitch / roll readings are off by ~1 deg per frame; the pose fit from the matches gains +338 (record-only), confirmed +342 in a real run. |
| 27 Nov | **v6b on Pokhran**: 3296 / 5000 (65.9 %), 0 wrong; 60 % of lost points precision, 40 % matcher failures above 700 m. |
| 26-27 Nov | HPC set up (offline env, CPU / GPU map build, job chains, pre-flight checks, analysis tools). |

## 2. Versions on Pokhran (500 frames, Set A + Set B, seed 7, H100)

| Version | Points | Score | /60 | 0-300 m | 300-1000 | 1000-2000 | >= 2000 | Answered | Wrong | Mean s |
|---|---|---|---|---|---|---|---|---|---|---|
| v6b | 3296 | 65.9 % | 39.6 | 81.5 | 72.0 | 55.0 | 29.1 | 432 | 0 | 3.6 |
| v7p (pose fit) | 3638 | 72.8 % | 43.7 | 83.2 | 82.0 | 63.1 | 27.5 | 432 | 0 | 3.6 |
| v7 (+ blur 1 px) | 3781 | 75.6 % | 45.4 | 85.9 | 83.5 | 68.9 | 24.7 | 442 | 0 | 3.1 |
| **v7.1 (+ windows)** | **3813** | **76.3 %** | **45.8** | 85.9 | 83.5 | 70.5 | 26.9 | 445 | 0 | 3.2 |

## 3. Every change, why, and its result

### 3.1 Pipeline changes (all behind config keys; missing key = v6b)

| Change | Why | Evidence | Result |
|---|---|---|---|
| Position from a camera-pose fit (`pose_answer: p05_in`, `src/geoloc/pose_refine.py`) | satwarp's similarity fit trusts the metadata tilt, which is off by ~1 deg per frame | record-only run predicted +338; choose on A, confirm on B; all 4 unseen map halves +83 to +179 | **+342**, 0 wrong, within 1 sigma 47 -> 64 % |
| 1 px blur of the satellite render (`render_blur_px: 1.0`) | the render is sharper than the thermal frame; probe: most accepted, fewest decoys | round 3, map halves +20 to +123 | **+143**, 10 more answers, faster |
| Window indices up to 4.65 km (`window_sides`) | windows stopped at 590 m while a 3 km frame sees 4.8 km | round 4, map halves 0 / +32, never negative | **+32**, 3 more answers |
| Second-look variants configurable (`rescue.variants` take `blur`, `src`) | the existing inputs measured poorly in the probe | round 4: alternatives mixed | infrastructure only |
| `--bands` for the map builder | multi-band order is not in the files | round 5: NIR alone 4358 with 3 wrong vs red band 4492, 0 wrong; RGB mean / RGB+NIR in round 5b (round 5 maps were red only, job bug) | NIR alone rejected; default pending |
| Render blur scaled by the shrink factor (`render_blur_ramp`) | fixed 1 px blur loses Dahisar frames < 150 m (round 5: v7.1 -66 vs v6b) | round 7 | pending |
| 3x SuperPoint upscale as the main setting | probe recovered 12 hard frames | round 3: +75 total but **-42 / -36 on two unseen map halves** | **rejected** |

### 3.2 Tools and infrastructure

| Item | What it does |
|---|---|
| `scripts/analyze_run.py` | per-frame failure label (search / matcher / rules / precision / wrong), points lost per cause and altitude band, calibration check, failure predictors, case panels (thermal vs satellite at truth and answer) |
| `scripts/dev_benchmark.py` | `--reference-dir` (any map), `--trace-dir` (full per-frame diagnostics), pre-flight file check, crash guard, `--invert-thermal` (night proxy), truth columns removed from what the pipeline sees |
| `scripts/pose_report.py`, `scripts/matcher_probe_alt.py`, `scripts/compare_runs_table.py` | score recorded variants; probe matcher settings at the truth and at decoys; side-by-side tables |
| `scripts/config_paths.py` | switches every map path in a config; lists every file a config needs |
| `slurm/` | offline Python env from a laptop-made wheelhouse; CPU / GPU map build; benchmark, probe, compare jobs; one-command rounds; `laptop.sh` push / pull / status |
| `geolocate.py prepare --no-index` | CPU-only map build (the GPU part runs separately) |

### 3.3 How every result was checked

1. Measure first (failure labels per frame), change second.
2. Record-only runs where possible: the pipeline answers as before and records the alternative; the
   baseline is reproduced in the same run.
3. Choose on Set A, confirm on Set B, no new wrong answers.
4. **Map-half check**: choose on one half of the map, score on the other (A / B are alternate rows of the
   same flights and share ground; midterm feedback). A change that loses on an unseen half is rejected.
5. Prefer per-image estimation over constants fitted to one dataset.

## 4. Methodology review: is each stage the best we can do?

Verdicts from the data, and what we would change, from biggest expected gain to smallest.

| Stage | Verdict | Evidence | Best next step |
|---|---|---|---|
| **Matcher on hard frames** (no answer, 420 pts) | **wrong tool for these frames**: keypoints need corners; soft, low-detail thermal frames above 1000 m have few. Settings are exhausted (rounds 2-4 move 3-8 of 42 frames). | 42 frames have < 15 inliers *at the true place*; the coarse search found them | **A dense, detector-free matcher** (RoMa / MINIMA-RoMa) on the top 1-3 candidates, only when nothing is accepted. The truth is the first candidate in most of these frames, so 1-3 dense matches fit the time budget. v5 rejected LoFTR / XoFTR at low altitude; RoMa is much stronger on cross-modal and low-texture pairs and must be measured on *these* frames first (probe, then a run). Alternative: fine-tune the matcher on thermal-render pairs from Dahisar + Pokhran, validated on held-out map blocks. |
| **Position** (precision, 639 pts) | improved (v7), not finished | 67 % within 1 sigma; constant along / cross-track offset ~ +5 / -7 m remains | record-only: pose fit on the wider match set (`p05_w` was best on Set B), pooled matches of all agreeing fits, and a dense sub-pixel alignment of render vs thermal at the final pose |
| **Decision rules** | right as is | 0 wrong in every Pokhran run (v6b, v7, v7.1); v6b on Dahisar: 0 on the tuning sets, 2 on its held-out run | keep; only 110 points are declined-but-right |
| **Coarse search** (CFOG + FFT) | right as is | truth is a candidate in 495 / 500 | keep; for hilly final terrain, use altitude above ground (public DEM, declared) instead of above take-off |
| **Candidate re-ranking** | fine | v7.1 windows | keep |
| **LightGlue tile branch** | dead weight on Pokhran | 0 answers; guard trips above ~700 m | check its value on Dahisar (round 5); drop if it never pays (saves Jetson time) |
| **v2** | fallback only | unsafe alone at altitude (32 right / 36 wrong) | keep restricted |
| **Camera calibration file** | **wrong for a new camera** | Dahisar constants vs Pokhran fits differ by ~3 deg yaw, 2.5 % scale | the pose fit absorbs it; consider removing the constants once round 5 shows the effect on Dahisar |

**Final-data risks Pokhran cannot show** (ranked by how much they could cost):

1. **Jetson time.** H100 mean 3.2 s; the Orin NX is many times slower. If frames pass 30 s, gains vanish.
   Needs: the Orin Nano run (team) and the official harness on the x86 twin (midterm feedback 1). Then
   profile: SuperPoint at 2x upscale and LightGlue per candidate are the likely costs (TensorRT, fewer
   candidates at high altitude).
2. **Night.** Matchers are trained on day polarity; CFOG is polarity-blind. Round 5 proxy (all frames
   inverted): 71.2 % vs 76.3 %, 0 wrong: a moderate loss, mostly precision.
3. **Reference type and bands** (Cartosat PAN per SPEC, Airbus 6-band per PS): round 5 tests Airbus bands.
4. **Hilly terrain / not-orthorectified imagery**: altitude is above take-off; Pokhran is flat. A public DEM
   (declared) would give height above ground and could orthorectify RPC imagery during preparation.
5. **2000-3000 m**: Pokhran stops at 2017 m; the >= 2000 m band is our weakest (27 %).
6. **100 x 100 km map**: ~65 GB, ~6.5 h preparation on the HPC; caches are memory-mapped, so RAM is not the
   limit, but the 10-minute start-up and the dropped page cache need a check.

## 5. Measured dead ends (do not retry blindly)

v2 answering alone at altitude; thermal inversion as a main input; plain normalisation; render blur 2-3 px;
3x upscale + 2 px blur; 3x upscale as the main setting (fails the map-half check); LightGlue tile branch on
Pokhran; Dahisar calibration constants on Pokhran.

## 6. Pending

| Item | Status |
|---|---|
| Round 5: Dahisar + Airbus bands, night proxy | done; band test redone as round 5b (`slurm/submit_round5b.sh`) |
| Round 6: MINIMA-RoMa probe | resubmitted after the `local_corr` fix |
| Round 7: blur by shrink factor (v7.2 candidate) | prepared (`slurm/submit_round7.sh`) |
| Pose on wider matches / pooled fits / dense refinement | record-only round, to build |
| Jetson timing (Orin Nano), official harness on the x86 twin | team |
| Package v7.1 into the container | open |

## 7. Plan for the final week (28 Nov - ~5 Dec)

Order chosen by expected gain on the *unseen* final, not on Pokhran.

| Day | Work | Why |
|---|---|---|
| 1 | Round 5 results: Dahisar + Airbus (unseen region / camera / satellite), band choice, night proxy. Dense matcher (MINIMA-RoMa, tiny RoMa) probe on the 42 hard frames. | generalisation check; biggest remaining loss |
| 2 | If the probe is good: dense matcher as the second look (top 1-3 candidates, only when nothing is accepted), run on Pokhran + Dahisar, map-half check. Record-only precision round (wider matches, pooled fits). | 420 + part of 639 points |
| 3 | Jetson timing and memory (Orin Nano run, official harness on the x86 twin). Speed fixes where needed (fewer candidates at altitude, lighter matcher, TensorRT). | a frame past 30 s scores 0 |
| 4 | Robustness fixes from round 5 (night: inverted second look or polarity-aware matching; bands; calibration constants off if the pose fit covers them on Dahisar). | night and new cameras in the final |
| 5 | Package the final model into the container; test with the harness and on the Orin Nano; 100 x 100 km preparation timing. | the submission must run |
| 6 | Freeze. One held-out run (new seeds) for the final figure; final report. | an honest number |
