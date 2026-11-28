# Repo guide and AI-agent context (IIT_6621, ideaForge HP3)

Last updated 28 Nov 2026, branch `pipeline-v3` (v8 adopted).

**What this file is.** A single, self-contained reference with three parts:

| Part | Sections | Contents |
|---|---|---|
| **A. How to use the pipeline** | 1–5 | setup, running, evaluating, reading results |
| **B. What each part of the repo does** | 6 | folders, source files, scripts, configs, weights, docs |
| **C. Context for AI agents** | 7–11 | project facts, rules, full history with numbers, pitfalls, open items, working preferences |

**Using it as AI-agent context.** Give this file to the agent first. For *what the pipeline does and why*, also give [CURRENT_PIPELINE.md](CURRENT_PIPELINE.md). For *open ideas and decisions*, give [SUGGESTIONS.md](SUGGESTIONS.md). Those three files are enough to work on the project without reading the rest of `docs/`.

---

# Part A. How to use the pipeline

## 1. Current pipeline at a glance

| | |
|---|---|
| Task | Locate a UAV from one 320 × 256 16-bit thermal frame plus metadata (altitude, yaw / pitch / roll, intrinsics, distortion, a prior up to 5 km off), or answer `no_match`. Full explanation: [CURRENT_PIPELINE.md](CURRENT_PIPELINE.md) |
| Current version | **v8**, `configs/pipeline_config_v8.yaml`, `online.mode: "hybrid"`. v8 = v6b + `hybrid.mind_pass` (the separate MIND pass below 200 m) |
| Cascade | prepare → CFOG coarse search → re-ranked candidate list → satwarp (≤ 12 s) → LightGlue tiles (needs 8 s) → satwarp rescue (shift pass and variant pass) → MIND pass (below 200 m, v8) → v2 → agreement rule → answer / `no_match`; 25 s budget |
| Score, held-out 500 (seeds 23–26) | **not run for v8** (user's decision, 28 Nov). v6b: 4024 / 5000 (80.5 %), 2 wrong, mean 11.1 s, max 24.8 s, i.e. 48.3 / 60 on the organisers' scale (midterm: 35.88) |
| Score, Set A / Set B (seed 7) | **v8: 2132 / 2500 and 2082 / 2500 (4214 / 5000, 84.3 %), 0 wrong, mean 10.6 / 11.4 s.** v6b: 2102 and 2048 |
| Hardware used | Windows 11 laptop, RTX 3050 Laptop 4 GB, 7.3 GB RAM |
| Container status | `deploy/` packages the **midterm** pipeline (`configs/pipeline_config.yaml`), not v8 |

## 2. Setup

### 2.1 Environment (Windows laptop; Git Bash from the repo root)

```bash
cd /d/projects/InterIIT-15-Ideaforge
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
PY=/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe      # Python 3.11, conda env "hp3_gpu"
```

| Library | Version |
|---|---|
| torch | 2.6.0+cu124 |
| opencv | 4.14.0 |
| numpy | 2.2.6 |
| timm | 1.0.31 |

The rest is in `requirements.txt`.

What the three variables do:
- `KMP_DUPLICATE_LIB_OK=TRUE` avoids the Windows OpenMP crash;
- `PYTHONIOENCODING=utf-8` keeps the logs printable;
- `GEOLOC_FFT_BACKEND=torch` runs the coarse FFT on the GPU. Without it the coarse search is several seconds slower.

**Before any GPU run, check that nothing else is running** (PowerShell). The card has only 4 GB.

```powershell
Get-CimInstance Win32_Process -Filter "name='python.exe'" | Select-Object ProcessId, CommandLine
```

### 2.2 Data and weights: what git has and what it does not

| Item | In git? | Notes |
|---|---|---|
| `dataset/` (images, metadata, reference artefacts) | **no** (gitignored) | `dataset/images/`: 500 PNGs + `metadata.csv`, 51 MB. `dataset/reference/`: 4.9 GB of mosaics, caches and indices. `dataset/reference_v3/`: 4.4 GB, pyramid version. Raw satellite rasters are in `dataset/268234921`, `dataset/268234931`. Copy from a teammate's machine, or rebuild with `scripts/geolocate.py prepare` (about 45–60 min, about 20 GB of temporary space) |
| `weights/*.json` (gates, re-ranker, calibration) | yes | small logistic models |
| `weights/minima_lightglue.pth`, `dinov2_vits14.pth`, `torch_cache/.../superpoint_*.pth` | yes | |
| `weights/swin_tiny_patch4_window7_224.pth` | **no** (gitignored, large) | timm ImageNet Swin-Tiny; copy it from a teammate |
| `weights/v5/*.ckpt` (LoFTR / XoFTR) | no | only for rejected v5 experiments |
| `third_party/lightglue/` | yes (force-added) | the LightGlue code used by both matchers |
| `third_party/XoFTR/` | no | only for rejected v5 experiments |
| `dump/` (all run outputs) | **no** | CSVs and logs of every run, local only |

Check that every file named in the config exists:

```bash
grep -oE '"(weights|dataset)/[^"]+"' configs/pipeline_config_v8.yaml | tr -d '"' | sed 's/{coarse}/dense/' |
  while read f; do [ -e "$f" ] && echo "ok      $f" || echo "MISSING $f"; done
```

The only expected `MISSING` line is `weights/confidence_model_satwarp.json`. It is intentionally absent: without it, satwarp uses its fixed rule.

## 3. Running

### 3.1 One image from Python

```python
import pandas as pd
from src.pipeline import OnlinePipeline

pipe = OnlinePipeline("configs/pipeline_config_v8.yaml")     # loads all models once (run from the repo root)
md = pd.read_csv("dataset/images/metadata.csv")
row = md.iloc[0].to_dict()
meta = {k: v for k, v in row.items() if "gtruth" not in k}    # never pass the ground truth
meta.update(lat=row["lat_sc"], lon=row["lon_sc"])             # the prior
res = pipe.run(f"dataset/images/{row['filename']}", meta)     # return_diag=True adds diagnostics
print(res)   # {'status': 'match', 'lat': ..., 'lon': ..., 'confidence': ...} or {'status': 'no_match', ...}
```

- **Metadata keys:**
  - `lat`, `lon` (the prior);
  - `alt`, `yaw`, `pitch`, `roll`;
  - `cam_fx`, `cam_fy`, `cam_cx`, `cam_cy`;
  - `cam_k1`, `cam_k2`, `cam_k3`, `cam_p1`, `cam_p2`. **All five distortion keys are required**; use 0 if there is no distortion.
- **The dev prior is exact.** In the dev CSV `lat_sc == lat_gtruth`, so passing `lat_sc` unchanged gives an optimistic result. To simulate the 5 km error, use the benchmark (3.2).

### 3.2 The benchmark (how every number in the docs was produced)

`scripts/dev_benchmark.py` moves the prior uniformly within 5 km using `--seed`, runs the pipeline, and writes one CSV row per image plus a summary. `scripts/run_bench_resume.sh` wraps it:
- it restarts with `--resume` after a crash;
- it **skips the run if the output CSV already exists**.

```bash
# smoke test, 5 images (about 2 min)
$PY scripts/dev_benchmark.py --config configs/pipeline_config_v8.yaml --limit 5 --seed 7 --out dump/smoke.csv

# Set A (fit set: even rows, seed 7), 250 images, about 45 min
bash scripts/run_bench_resume.sh dump/v8/v8_A.csv dump/v8/v8_A.log \
     --config configs/pipeline_config_v8.yaml --start 0 --every 2 --seed 7
# Set B (confirmation set: odd rows, seed 7), about 45 min
bash scripts/run_bench_resume.sh dump/v8/v8_B.csv dump/v8/v8_B.log \
     --config configs/pipeline_config_v8.yaml --start 1 --every 2 --seed 7

# the same two sets as a detached queue that can be paused and resumed (v8): start | pause | resume | status
bash scripts/v8_ctl.sh start

# held-out 500 (4 x 125, seeds 23-26), about 1 h 35 min. Final figure only, never for choosing
CFG=configs/pipeline_config_v8.yaml OUT=v8_final bash scripts/run_v3_final.sh   # -> dump/v8_final_c{0..3}.csv (not run for v8)
```

**Useful options:**
- `--limit N`;
- `--max-alt A` (the limit counts rows *before* this filter);
- `--set key=value`. A key with a `hybrid.` or `lg.` prefix overrides that section; any other key goes under `online.localizer`.

**Pausing and resuming.** `run_bench_resume.sh` restarts after a crash, but its first attempt runs without `--resume`, which deletes a paused run's checkpoint. For runs that may be paused, use the v8 queue (`scripts/run_v8_queue.sh` via `scripts/v8_ctl.sh`): it always passes `--resume` and is launched detached, so it survives the session.

**Record mode** (`--set hybrid.record_all=true`):
- every branch runs on every frame with its own fixed budget (satwarp uncapped, LightGlue 20 s);
- it is **fully deterministic**. Use it to compare matcher or model versions and to fit gates;
- it takes about 22 s per frame;
- the v8 MIND pass does not run in record mode.

Normal runs are *not* repeatable to the frame: they vary by ±10–20 points per 250 frames from timing.

### 3.3 Comparing runs and finding where points are lost

```bash
# image-by-image comparison of two runs (same frames and seeds)
$PY scripts/compare_runs.py --old dump/v5/v5b_B.csv --new dump/v6/v6b_B.csv --labels v5b v6b
# points lost to retrieval (truth never verified) vs pinpointing (truth verified, < 10 points)
$PY scripts/stage_report.py --runs v5b=dump/v5/v5b_B.csv v6b=dump/v6/v6b_B.csv --max-alt 200
# unit tests (CPU), 34 pass
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q tests
```

Scoring inline (the PS rule): `src/scoring.py` (`points_for`).

### 3.4 Competition-style CLI and container

- **`scripts/geolocate.py`** is the single entry point.
  - `prepare --reference-dir <map> --work-dir <dir>` builds the artefacts.
  - `run --reference-dir … --input-dir <images + metadata.csv> --output predictions.csv --work-dir …` writes `filename, status, latitude, longitude, confidence`. It uses a worker process with a 29 s hard limit.
  - **Caveat:** the worker forces the satwarp mosaic to `<work-dir>/mosaic_0.5m.tif`, but `dataset/reference/` has `mosaic_0p5m.tif`. Use a work dir built by `prepare`, or the benchmark.
- **`deploy/`** holds the frozen midterm container entry points: `run` (serve protocol, 25 s budget, 28.5 s hard guard), `preprocess`, `runtime_config.py`, the Dockerfile for the Jetson arm64 base image. **Do not edit.**
  - To ship v8, a copy of `runtime_config.py` must point to:
    - the v3 v2 gate;
    - the v5 LightGlue gate;
    - the re-ranker;
    - the DINOv2 weights and index.
  - The steps are in `deploy/README.md` and in [RUN_PIPELINE_V5.md](RUN_PIPELINE_V5.md) §4.4.

## 4. Reading results

The benchmark summary at the end of the log looks like:

```
points with current gate: 2102 / 2500 ...
time: mean 10.8s max 25.2s
```

Useful CSV columns:

| Column | Meaning |
|---|---|
| `status`, `err`, `sigma`, `ratio` (= err / σ), `pts_if_answer` | the result. Points = +10 / +6 / +3 / 0 / −20 at ≤ 1 / 2 / 4 / 8 / > 8 σ; `no_match` = 0 |
| `answered_by` | `satwarp`, `lg`, `v2`, or `a+b` (agreement rule); empty if declined |
| `time`, `t_coarse`, `t_satwarp` (includes the rescue), `satwarp__sw_rescue_t`, `t_fine` (LightGlue) | timings, s |
| `satwarp_n_verified`, `satwarp_accept`, `satwarp_err`, `satwarp__sw_dominant`, `satwarp__sw_rescue_nvar`, `satwarp__sw_best_var` | the satwarp decision; v6 columns for the dominant-fit rule and the variant pass |
| `lg_reason` (`accepted`, `gate_rejected`, `no_valid_fit`, `no_time`), `lg_inliers`, `kit_attempted` | LightGlue |
| `v2_reason`, `v2_accept`, `v2_conf`, `v2_budget_hit` | v2 |
| `gt_swcand_rank` | rank of the truth (within 30 m) in satwarp's list. NaN means not in the list (a retrieval loss) |
| `sw_cands`, `sw_fits` | JSON: the candidate list and every satwarp fit (rank, inliers, geometry OK, x, y, …) |

## 5. Settings that matter (`online.hybrid` in the v8 config)

| Key | Value | What it does |
|---|---|---|
| `total_budget_s` | 25 | per-frame budget |
| `alt_split_m` | 200 | below: 3 yaw templates (−4 / 0 / +4°), 300 peaks, list of 100; above: 1 template, list of 40 |
| `order_low`, `order_high` | satwarp, lg, v2 | cascade order; the rescue is inserted after `lg` (`rescue.after: "lg"`) |
| `satwarp.max_time_s` | 12 | satwarp cap |
| `satwarp.min_inliers`, `min_ratio` | 25, 1.5 | accept rule; geometry check: scale 0.8–1.25, rotation ≤ 10° |
| `satwarp.dominant` | rotation ≤ 20°, ≥ 60 inliers, ≥ 4 × others | v6 dominant-fit rule |
| `satwarp.early_stop` | after ≥ 10 candidates: ≥ 40 inliers and ≥ 1.5 × rival | |
| `satwarp.rescue` | top 3 fits at ±4 m, 2.5 s; variant pass: first 5 candidates, inverted and upscale 1.5, +2 s | v5 / v6 |
| `lightglue_depth_confidence` | −1 | LightGlue early exit off |
| `lg_tile_source` | `verifier_order` | LightGlue tiles from satwarp's ranked list |
| `v2_min_time_s`, `v2_end_margin_s` | 2.5, 1.5 | v2 reserve; its loop ends 1.5 s before the deadline |
| `v2_alone_max_alt_m`, `contradiction_min_inliers` | 370, 15 | limits on v2 answering alone |
| `agree` | true | agreement rule: two branches within max(3σ, 25 m) |
| `v2_skip_time_s`, `rescue.variant_max_alt_m` | absent | v7 keys, **not adopted**; absent means v6b behaviour |
| `mind_pass` | cache `dataset/reference_v3/mosaic_1m_mind_2m_6.json`; `max_alt_m` 200, `top_k` 1, `min_inliers` 30, `min_ratio` 2.0, `reserve_s` 3.5, `end_margin_s` 0.3, `prefetch` true, variants up15 then inv | **v8.** Below 200 m, after the rescue, on frames still declined: one MIND search, then 7 satwarp checks at the top peak. The rescue stops 3.5 s before the deadline. Absent = v6b |

Every key added since v3 defaults to the previous version when it is missing, so older configs still reproduce older versions.

---

# Part B. What each part of the repo does

## 6. Repo map

### 6.1 Top level

| Path | What it is |
|---|---|
| `src/` | **the pipeline** (6.2) |
| `scripts/` | entry points, benchmark, fitting, studies (6.3) |
| `configs/` | pipeline configs, one per version (6.4) |
| `weights/` | model weights and fitted JSON models (6.5) |
| `docs/` | all documentation (6.6) |
| `tests/` | unit tests (`test_geoloc.py`, `test_lg_integration.py`, `test_v3.py`, `test_v8_mind_pass.py`); 34 pass on the CPU |
| `dataset/` | images, metadata, reference artefacts (gitignored) |
| `dump/` | outputs of every run (gitignored). `dump/v5/`, `dump/v6/` and `dump/v7/` hold the v5–v7 runs. Held-out runs are `dump/<name>_final_c{0..3}.csv` |
| `deploy/` | frozen **midterm** container entry points (do not edit) |
| `third_party/` | `lightglue/` (used); `XoFTR/` (rejected v5 experiment, untracked) |
| `team_kit/` | organisers' kit: `interface/SPEC.md` (container serve protocol, metadata schema), `harness/` (`evaluate.py`, `score.py`), `starter/`, `docs/` |
| `PS_guidelines/` | problem statement (`ideaforge HP3.pdf`) and midterm guidelines |
| `midterm_results/` | the midterm evidence package (`RESULTS.md`, per-image CSV, submission docs) |
| `runs/` | the native midterm harness run (`iit_6621_midterm_native`) |
| `backup/v4_baseline/` | file copy of v4 (also the git tag `v4-baseline`) |
| `archive/legacy_v1/`, `hp3_midterm_team/`, `data_gen_utils/`, `store/` | older material, not used by the current pipeline: the first Swin/FAISS prototype, the midterm team bundle, data-generation utilities, an old tile store |
| `swin_retriever_infonce_update/` (+ `README_FOR_TEAMMATE.md`, `final_5km_retrieval_benchmark.json`, `weights/swin_tiny_infonce.pth` at the root) | a teammate's fine-tuned Swin retriever, **untracked and parked**. Not wired into the pipeline (`docs/V7_EXPERIMENTS.md` §2) |
| root `*.md` (`RUNNING.md`, `HYBRID_SATWARP.md`, `PIPELINE_DESCRIPTION.md`, `EVALUATION_RESULTS.md`, `LG_INTEGRATION_REPORT.md`) | pre-midterm and midterm notes. Superseded by `docs/` |
| root `swin_retriever.py`, `test_retriever_for_pipeline.py`, `make_tile_mapping.py`, `predictions*.csv` | early prototypes and outputs, not used |

### 6.2 `src/`: the pipeline

| File | Role |
|---|---|
| `src/pipeline.py` | `OnlinePipeline(config).run(image_path, meta)`: the entry used by every script. `online.mode` selects the localiser (`hybrid` = current) |
| `src/scoring.py` | the PS scoring rule: `points_for(err / σ)`, `sigma_for(alt, fx)`, `geodesic_m` |
| `src/geoloc/lg_localizer.py` | **the hybrid cascade** (v8: the MIND pass `_branch_mind`, its rule `mind_decide`, the cache prefetch `_mind_prefetch`): branch order, 25 s budget, minimum times (LightGlue 8 s, satwarp 1.5 s, v2 1.5 s / `v2_min_time_s`), the deferred rescue, the agreement rule, the v2-alone limits, the gates, the candidate-list building (re-ranker, Swin / DINOv2 windows), and the diagnostics columns |
| `src/geoloc/satwarp.py` | **satwarp**: render the 0.5 m mosaic into the camera at a candidate; SuperPoint + MINIMA-LightGlue; similarity RANSAC in ground metres; accept rule, early stop, dominant-fit rule; `rescue()` (shift pass + v6 variant pass); `check_points()` (v8: the MIND pass's extra checks); `prepare_query(…, invert=)` |
| `src/geoloc/localizer.py` | `DenseLocalizer`: CFOG coarse search (templates, yaw hypotheses, FFT search, NMS peaks, nominal list); **v2** fine refinement and its gate; `pick_cache_resolution` |
| `src/geoloc/matcher.py` | masked FFT normalised cross-correlation (torch or scipy backend) |
| `src/geoloc/features.py` | CFOG (and MIND) descriptors |
| `src/geoloc/geometry.py` | undistortion, robust 16 → 8-bit normalisation, pixel-to-ground homography, orthorectification, calibration |
| `src/geoloc/refmap.py` | reference mosaic access, CFOG caches, pyramids, UTM ↔ WGS-84, grid convergence |
| `src/geoloc/swin_coarse.py`, `swin_retriever.py`, `desc_retriever.py` | window-descriptor indices (Swin-Tiny, DINOv2) and query descriptors for the candidate list |
| `src/geoloc/lg_fine/` | the team's LightGlue fine-search kit (`query.run_query`, `fine_core.Budget`: proposals stop at budget − 1 s − 6 s reserve; `fine_engine`, `tiles`, `local_rescue`, `windowed_fft`; `checked_lightglue_loader` checks the upstream SHA256) |
| `src/geoloc/dense_match.py` | LoFTR / XoFTR matchers (rejected in v5; off) |

### 6.3 `scripts/`

**Entry points:**

| Script | Role |
|---|---|
| `geolocate.py` | `prepare` (artefacts) / `run` (predictions CSV) |
| `build_reference.py` | mosaics from the raw rasters |
| `build_desc_index.py` | DINOv2 or other window index |
| `run_online.py`, `run_evaluation.py` | older single-image and batch entry points |
| `run_v8_queue.sh`, `v8_ctl.sh` | v8: Set A then Set B as a detached queue that can be paused and resumed |
| `v8_report.py`, `v8_smoke.py` | v8: compare against v6b frame by frame; run named frames with the benchmark's offsets |

**Benchmark and evaluation:**

| Script | Role |
|---|---|
| `dev_benchmark.py` | the benchmark |
| `run_bench_resume.sh` | crash-safe wrapper |
| `run_v3_final.sh` | held-out 4 × 125 |
| `compare_runs.py`, `stage_report.py` | run comparison; retrieval vs pinpointing losses |
| `summarize_final.py`, `summarize_lg_eval.py` | full-500 tables |

**Fitting:**

| Script | Role |
|---|---|
| `calibrate_camera.py` | `camera_calibration.json` |
| `calibrate_confidence.py` | v2 gate |
| `fit_hybrid.py` | cascade rules, from record-all runs |
| `fit_gates_v5.py` | LightGlue gate v5 + cascade simulation |
| `add_feature_ranges.py` | clamped v3 gates |
| `sim_budget_v5.py` | budget-faithful cascade simulator; needs the v6 rescue added |

**Studies and probes** (each docstring names its doc section):
- retrieval: `record_coarse.py`, `retrieval_bench.py`, `retrieval_study.sh`, `score_peaks_with_index.py`, `compare_variants.py`, `compare_coarse_desc.py`, `diag_coarse.py`, `yaw_scan.py`, `analyze_candidates.py`;
- matchers: `matcher_probe.py`, `matcher_probe_report.py`, `satwarp_probe.py`, `satwarp_declined_probe.py`, `fine_probe_v6.py`;
- MIND: `mind_merge_study.py`, `v5b_followup_study.py`;
- the LightGlue kit: `diag_lg_parity.py`;
- the edge-case run: `robustness_check.py`;
- MIND pass and DEM feasibility (v8): `mind_dem_probe.py`, `mind_pass_probe.py`;
- the GPU job queues: `run_v4_measure.sh`, `run_v5_queue.sh`, `run_v5m_queue.sh`, `run_hybrid_final.sh`, `run_lg_eval_chain.sh`.

**Midterm packaging:** `make_midterm_zip.py`, `native_harness.py`, `report_native_results.py`.

### 6.4 `configs/`

| Config | Status |
|---|---|
| `pipeline_config_v8.yaml` | **current** (adopted 28 Nov): v6b + `hybrid.mind_pass` |
| `pipeline_config_v6b.yaml` | previous (adopted 23 Nov) |
| `pipeline_config_v6a.yaml` | v6b + 2048 keypoints: rejected |
| `pipeline_config_v6c.yaml` | v6b + v7 timing keys: not adopted |
| `pipeline_config_v5.yaml` | v5b |
| `pipeline_config_v5m.yaml` | v5b + MIND peaks: rejected |
| `pipeline_config_v4.yaml`, `pipeline_config_v3.yaml`, `pipeline_config_v3_pyramid.yaml` | older versions |
| `pipeline_config.yaml` | **frozen midterm** (do not edit) |
| `dev_coarse_*.yaml` | coarse-search study variants (v4 retrieval study) |

### 6.5 `weights/`

| File | Used by |
|---|---|
| `minima_lightglue.pth`, `torch_cache/hub/checkpoints/superpoint_v1.pth`, `superpoint_lightglue_v0-1_arxiv.pth` | satwarp and the LightGlue branch |
| `swin_tiny_patch4_window7_224.pth` (untracked), `dinov2_vits14.pth` | window descriptors |
| `rerank_model_v4_cheap.json` | candidate re-ranker (`rerank_model_v4.json` = the slow 1 m variant, unused) |
| `confidence_model_dense_lg_v5.json` | LightGlue gate, threshold 0.92 (`..._v3`, `dense_lg`, `swin_lg`: older) |
| `confidence_model_v3.json` | v2 gate with feature ranges (`confidence_model.json`: midterm) |
| `camera_calibration.json` | altitude ×1.05, yaw −1°, pitch +0.31°, roll −0.95° |
| `hybrid_decision*.json` | midterm / v3 cascade rules |
| `weights/README.md` | provenance |

### 6.6 `docs/`

| Doc | Content |
|---|---|
| **[CURRENT_PIPELINE.md](CURRENT_PIPELINE.md)** | the current pipeline explained for teammates (start here) |
| **[SUGGESTIONS.md](SUGGESTIONS.md)** | every open, adopted and rejected idea, with evidence |
| [RUN_PIPELINE_V5.md](RUN_PIPELINE_V5.md) | detailed runbook (v5b / v6b) |
| [V8_EXPERIMENTS.md](V8_EXPERIMENTS.md), [V8_MIND_DEM_FEASIBILITY.md](V8_MIND_DEM_FEASIBILITY.md), [V7_EXPERIMENTS.md](V7_EXPERIMENTS.md), [V6_EXPERIMENTS.md](V6_EXPERIMENTS.md), [V5_EXPERIMENTS.md](V5_EXPERIMENTS.md), [V5_RESULTS.md](V5_RESULTS.md), [V4_RESULTS.md](V4_RESULTS.md), [V4_STAGE_RESULTS.md](V4_STAGE_RESULTS.md), [V3_RESULTS.md](V3_RESULTS.md) | experiment logs and results per version |
| [PIPELINE_V5.md](PIPELINE_V5.md), [PIPELINE_V4.md](PIPELINE_V4.md), [PIPELINE_V3.md](PIPELINE_V3.md), [PIPELINE.md](PIPELINE.md) | technical reference per version (PIPELINE.md = midterm) |
| [V5_EXPLAINER.md](V5_EXPLAINER.md) | team brief for v5b (superseded by CURRENT_PIPELINE.md) |
| [RETRIEVAL_STUDY.md](RETRIEVAL_STUDY.md) | v4 coarse-retrieval study: yaw scan, grids, re-ranker, misses |
| [FINAL_PLAN.md](FINAL_PLAN.md), [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | final-phase plan (14 Nov): coverage gaps for 100–3000 m, night, 100 × 100 km, Jetson |
| [MIDTERM_RESULTS.md](MIDTERM_RESULTS.md), `IIT_6621_midterm_design_note.pdf` | midterm results and design note |
| `EVALUATION_RESULTS*.md`, `LG_INTEGRATION_REPORT.md`, `PIPELINE_DESCRIPTION.md` | pre-midterm material |

---

# Part C. Context for AI agents

## 7. Project facts

- **Competition:** Inter-IIT Tech Meet 15.0, ideaForge problem HP3: GPS-denied UAV geo-localisation from thermal imagery. Team code **IIT_6621**.
- **Problem statement:** `PS_guidelines/ideaforge HP3.pdf`. Container interface: `team_kit/interface/SPEC.md`.
- **Scoring:**
  - +10 / +6 / +3 / 0 / −20 at ≤ 1 / 2 / 4 / 8 / > 8 σ; `no_match` = 0;
  - σ grows with altitude (about 8.1 m at 100 m, 9.6 m at 350 m);
  - 30 s per image limit; we budget 25 s;
  - the organisers' scale is 60 × points / max.
- **Timeline:**
  - midterm submitted 10 Nov 2026: 2990 / 5000 on our held-out run, 35.88 / 60;
  - final evaluation at the end of week 8 (about 8 Dec 2026). The map is released 24–48 h before.
- **The final is wider than our data:**
  - altitude 100–3000 m (dev: 100–351 m);
  - day and night (dev: day);
  - a map of about 100 × 100 km (dev: about 24 × 37 km);
  - Jetson Orin NX at 15 W (dev: RTX 3050 laptop).
- **Dev data:** 500 frames near 19.12° N, 73.08° E (Dahisar / Shilphata, Thane).
  - In `metadata.csv`, `lat_sc == lat_gtruth`. The 5 km prior error is simulated by the benchmark with a seed.
  - Raw rasters are CartoSat-3 (panchromatic / multispectral).
- **Git:**
  - work branch `pipeline-v3`; `main` is the default branch;
  - tags `midterm-hybrid` (frozen midterm) and `v4-baseline`;
  - teammates' remote branches: `akshat`, `praneeth`, `tanishq`, `pipeline`.

## 8. Rules (must follow)

1. **Never tune or choose anything on the held-out seeds 23–26.**
   - Fit on **Set A** (even rows, seed 7), confirm on **Set B** (odd rows, seed 7).
   - The held-out 500 is run once per adopted version, for the final figure only. It has been used 5 times: midterm, v3, v4, v5b, v6b. It was not run for v8 (user's decision).
2. **All three sets use the same 500 images** (only prior offsets differ). Any training on dev images needs an agreed split by image, or external data.
3. **Adopt a change only if** it improves Set A and holds on Set B with no new wrong answers. Mean time must stay ≤ 12–15 s per frame.
4. **Commit only changes that improve the score.** Put every change behind a config key whose default reproduces the previous version. Record negative results in `docs/`.
5. **One GPU job at a time** (4 GB card, 7.3 GB RAM). Check for stray `python.exe` processes before starting.
6. **Leave the midterm untouched:** tag `midterm-hybrid`, `configs/pipeline_config.yaml`, `deploy/`, `dataset/reference/`.
7. **Document everything in Markdown under `docs/`.**
   - Every new suggestion or decision goes into **`docs/SUGGESTIONS.md`**, the single consolidated list.
   - Experiment logs go in `docs/V<n>_EXPERIMENTS.md`.
8. **No Claude Artifacts, Claude Docs or cowork**, by user preference. Write Markdown files in `docs/` instead.
9. **Privacy:** never send the user's or team's details to external services.

## 9. History (what was done, with numbers)

All scores are points out of 2500 (Set A / B) or 5000 (held-out); "wrong" is the number of −20 answers.

| Version (when) | What changed | Set A | Set B | Held-out | Wrong (held-out) |
|---|---|---|---|---|---|
| Midterm (10 Nov) | orthorectify → CFOG FFT coarse search (60 peaks) → below 200 m: satwarp → LightGlue → v2; above: LightGlue → v2; agreement rule | — | 1568 | 2990 (59.8 %) | 5 |
| v3 (14–15 Nov) | 300 peaks below a 600 m footprint, fused CFOG + Swin order, up to 100 satwarp candidates with early stop; satwarp at every altitude; v2 alone limited (≤ 370 m, contradiction veto at 15 inliers); clamped gates; satwarp cap 14 s | — | — | 3502 (70.0 %) | 3 |
| v4 (19 Nov) | yaw templates −4 / 0 / +4° below 200 m; logistic re-ranker on z(CFOG), z(Swin), z(DINOv2), log rank; DINOv2 window index; satwarp cap 12 s | — | 1852 | 3592 (71.8 %) | 2 |
| v5b (23 Nov) | LightGlue early exit off; LightGlue tiles in satwarp's order; LightGlue gate refit (v5); satwarp rescue (3 strongest fits at ±4 m) run **after** LightGlue | 2042 | 2038 | 3984 (79.7 %) | 2 |
| **v6b (23 Nov)** | rescue variant pass (first 5 candidates, inverted thermal and upscale 1.5, +2 s); dominant-fit rule; v2 reserve 2.5 s, loop ends 1.5 s early | **2102** | **2048** | **4024 (80.5 %)** | 2 (same as v5b) |
| v7 (23–24 Nov) | timing keys (v6c) score-neutral, not adopted; record mode shown deterministic; three ideas sized and dropped; stale unit test fixed | 2102 (v6c) | 2038 (v6c) | not run | — |
| **v8 (26–28 Nov)** | separate MIND pass below 200 m: top-1 MIND peak, 7 satwarp checks, ≥ 30 inliers and ≥ 2× rival, MIND cache prefetch; takes v2's slot there | **2132** | **2082** | not run (user) | 0 on A + B |

**Rejected along the way** (details in SUGGESTIONS.md §4 and the version logs):

| Idea | Version | Result |
|---|---|---|
| LoFTR / XoFTR (MINIMA) in satwarp | v5 | median 0–4 inliers vs 64 for SuperPoint + LightGlue |
| MIND as the coarse descriptor or merged peaks | v5 / v5m | better retrieval (rank-1 45–50 % vs 9–13 %), but lower scores: 2006 vs 2042 on A (with 1 wrong), 2008 vs 2038 on B. Three more MIND uses were also rejected |
| v2 before LightGlue above 200 m | v5 | wrong: LightGlue and the rescue answer 350 m frames that v2 gets wrong |
| Contradiction veto on LightGlue / rescue answers | v6 | no Set A / B evidence; costs points |
| 2048 keypoints (v6a) | v6 | noise-level gain; the only wrong answer on Set B |
| 1 m dense search, altitude-scale templates ±5 %, 5-template yaw grid, the slow 1 m re-ranker, ConvNeXt | v4 | too slow or no gain |
| Wider yaw grid ±6° | v7 | ≤ 3 frames per set more in the list, for +2.1 s per frame |
| Variant pass on 10 candidates with a 10 s satwarp cap | v7 | net about 0 |
| Coarse-search watchdog | v7 | a GPU FFT stall cannot be interrupted; it happened once in about 2000 runs |

**Loss accounting (v5b, frames per 250 below 200 m, A / B):**

| Loss | Set A | Set B |
|---|---|---|
| Truth not in the 300 peaks | 20 | 18 |
| In the peaks, not reached | 3 | 2 |
| Truth checked, 0–4 inliers | 14 | 16 |
| Truth checked, 5–14 inliers | 7 | 6 |
| Truth checked, ≥ 15 inliers, declined | 1 | 3 |

Above 200 m the pipeline is nearly perfect on the dev data.

**Teammate's Swin-InfoNCE retriever** (24 Nov): parked.
- Its own 15-frame benchmark shows no gain.
- It was probably trained on our dev images.
- In our pipeline Swin only re-orders candidates, so the most it could gain is about 0–5 frames per set.
- It needs an index rebuild with its own preprocessing and a re-ranker refit (`docs/V7_EXPERIMENTS.md` §2).

## 10. Pitfalls and non-obvious facts

- **Run-to-run noise.** Normal runs differ by ±10–20 points per set from timing:
  - LightGlue starts with about 8.7 s left. Its kit opens proposals only until budget − 1 s − 6 s, so proposal finding gets only about 1.7 s;
  - LightGlue's 8 s minimum;
  - satwarp's 12 s cap at deep list ranks.

  The matchers are deterministic: two record-mode runs matched on every field and all 622 satwarp fits. **Compare model versions with record-mode runs plus the simulator, not with two normal runs.**
- **More LightGlue time does not add answers.** Record mode (20 s) and production gave the same 11 correct LightGlue answers on Set A.
- **The 350 m frame `f29a841f`** finishes at 25.6–26.0 s: v2's post-processing runs about 2.5 s past its loop. This is within the 28.5 s guard and the 30 s limit (SUGGESTIONS 1.8).
- **The held-out wrong answers** (same in v5b and v6b):
  - 1f5143df: LightGlue at 109 m, 6.3 km off;
  - b49af0de: satwarp rescue at 150 m, 7.2 km off.

  Do not fit rules to them.
- **The dev prior is exact** (`lat_sc == lat_gtruth`). Always use the benchmark's seeded offset. Never pass `*_gtruth` keys to the pipeline.
- **`run_bench_resume.sh` skips existing outputs.** Without `--resume`, `dev_benchmark.py` deletes its `.partial.jsonl` checkpoint.
- **`--limit` counts rows before `--max-alt` filtering.**
- **`geolocate.py prepare` names the 0.5 m mosaic `mosaic_0.5m.tif`**, while the configs use `dataset/reference/mosaic_0p5m.tif`.
- **Tracked `__pycache__/*.pyc` files** show up as modified and can block `git stash pop`. Fix with `git checkout -- src/geoloc/__pycache__ scripts/__pycache__`. Never commit them. `git stash@{…}` entries named "GitHub_Desktop<main>" belong to the user.
- **The hybrid mode needs all five distortion keys** (`cam_k1`, `cam_k2`, `cam_k3`, `cam_p1`, `cam_p2`).
- **`weights/confidence_model_satwarp.json` is intentionally missing.** satwarp uses its fixed rule.
- **Gates were fitted on dev-range features** (100–351 m, day). Their inputs are clamped to the fitted range, but they are unvalidated beyond it.

## 11. Open items and the next phase

The full list, with status and evidence, is in [SUGGESTIONS.md](SUGGESTIONS.md). The main points:

1. **Fine-tuning (next phase).**
   - Matcher (SuperPoint + MINIMA-LightGlue) on thermal ↔ satellite-render pairs: up to about 20–25 declined frames per set.
   - Possibly a cross-modal coarse descriptor: about 20 frames per set not in the list.
   - **First decide the training images** (rule 2) and **set up the comparison**: record mode plus `sim_budget_v5.py` extended with the v6 rescue (item 1.7).
2. **Packaging v8 into the container.** Copy `deploy/` and update `runtime_config.py` for the v8 weights, re-ranker, DINOv2 index and the MIND 2 m cache (`geolocate.py prepare` does not build the MIND cache yet); then test with the team_kit harness.
3. **Final-phase coverage** (`docs/FINAL_PLAN.md`):
   - high-altitude and night robustness (postponed by the user);
   - Jetson timing and TensorRT;
   - DEM height above ground;
   - 100 × 100 km preprocessing (estimated about 75 GB and about 16 h on the RTX 3050).
4. **Low priority:** v2's post-processing overrun at 350 m (item 1.8).

**User's working preferences:**
- plain, direct reports with tables;
- every result recorded in `docs/`;
- a consolidated suggestions file;
- ask before running the held-out set;
- keep the mean time ≤ 12–15 s.
