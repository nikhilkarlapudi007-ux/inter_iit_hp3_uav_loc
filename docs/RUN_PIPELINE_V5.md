# How to run the current pipeline (v5b / v6b)

> **Start with:** [CURRENT_PIPELINE.md](CURRENT_PIPELINE.md) (what the pipeline does) and [REPO_GUIDE_AND_AGENT_CONTEXT.md](REPO_GUIDE_AND_AGENT_CONTEXT.md) (how to use it, the repo map, the project history). This file is the detailed runbook.

> **Update 23 Nov 2026 (evening): the current best config is v6b, `configs/pipeline_config_v6b.yaml`.** It is v5b plus three no-training changes:
> - the satwarp rescue also re-checks the first 5 candidates with the thermal image inverted and at 1.5× upscale;
> - a very strong fit with up to 20° rotation is accepted;
> - v2 keeps 2.5 s and ends 1.5 s before the deadline.
>
> Scores: Set A 2102 (v5b 2042) and Set B 2048 (v5b 2038), 0 wrong, same mean time. **Held-out 500: 4024 / 5000 (80.5 %; v5b 3984)**, the same 2 wrong answers as v5b, mean 11.1 s, max 24.8 s (`dump/v6b_final_c{0..3}.csv`). Results and attribution: [V6_EXPERIMENTS.md](V6_EXPERIMENTS.md), step 5.
>
> **Everything below applies to v6b unchanged.** Use `configs/pipeline_config_v6b.yaml` wherever `configs/pipeline_config_v5.yaml` appears. Both configs need the same files.

Runbook for the current development pipeline, **v5b**. Last updated 23 Nov 2026, branch `pipeline-v3`, commit `4aca205`.

**Which document to read:**
- this file: how to set up, run and evaluate v5b;
- [PIPELINE_V5.md](PIPELINE_V5.md): how v5b works;
- [V5_EXPLAINER.md](V5_EXPLAINER.md): the team brief;
- [V5_RESULTS.md](V5_RESULTS.md): all numbers;
- [../RUNNING.md](../RUNNING.md): the **midterm** pipeline and the Docker/harness steps of the midterm submission. Do not use it for v5b.

---

## 0. What "the current pipeline" is

| | |
|---|---|
| Config | `configs/pipeline_config_v5.yaml` (`online.mode: "hybrid"`) |
| Code | `src/pipeline.py` → `src/geoloc/lg_localizer.py` (cascade), `src/geoloc/satwarp.py` (render-and-match verifier), `src/geoloc/localizer.py` (CFOG coarse search, v2) |
| Score, held-out 500 (seeds 23–26) | **3984 / 5000 (79.7 %)**, 2 wrong answers, mean 10.9 s, max 25.3 s per image |
| Score, Set A / Set B (250 each, seed 7) | 2042 / 2500 and 2038 / 2500, 0 wrong |
| Earlier baselines | v4 3592, midterm 2990 (held-out 500) |

**One frame, in order** (details in [PIPELINE_V5.md](PIPELINE_V5.md) §2):
1. Coarse search: the CFOG + FFT search over the 5 km disc around the prior gives the candidate list. Below 200 m this uses 3 yaw templates and 300 peaks, then a learned re-ranker.
2. **satwarp:** renders the 0.5 m satellite mosaic into the camera view at each candidate and matches it with SuperPoint + MINIMA-LightGlue. It runs until it has a confident fit or reaches its 12 s cap.
3. **LightGlue** (kit fine search) on the 10 tiles ranked first by satwarp's list.
4. **satwarp rescue:** re-checks the 3 strongest satwarp fits at ±4 m shifts.
5. **v2:** CFOG refinement.
6. **Agreement rule:** if no branch passed its gate, two branches within max(3σ, 25 m) of each other answer. Otherwise the frame is `no_match`.

The cascade stops at the first branch that accepts. The whole frame has a 25 s budget.

---

## 1. Environment (Windows laptop)

| Item | Value |
|---|---|
| Python | `C:\ProgramData\anaconda3\envs\hp3_gpu\python.exe` (Python 3.11, torch 2.6.0+cu124) |
| GPU | RTX 3050 Laptop, 4 GB (a CPU-only run is far over the 25 s budget) |
| Shell | Git Bash, from the repo root |

Set this once per shell:

```bash
cd /d/projects/InterIIT-15-Ideaforge
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
PY=/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe
```

What the three variables do:
- `KMP_DUPLICATE_LIB_OK=TRUE` avoids the MKL/OpenMP crash with Windows conda;
- `PYTHONIOENCODING=utf-8` keeps the logs printable;
- `GEOLOC_FFT_BACKEND=torch` runs the coarse FFT on the GPU. Without it the coarse search runs on the CPU and is several seconds slower.

**Run one GPU job at a time.** The card has 4 GB and the laptop 7.3 GB of RAM. Before starting a run, check that nothing else is running (PowerShell):

```powershell
Get-CimInstance Win32_Process -Filter "name='python.exe'" | Select-Object ProcessId, CommandLine
```

---

## 2. Files the config needs

All paths are relative to the repo root.

| File | Used by | Notes |
|---|---|---|
| `dataset/reference/mosaic_1m.tif` (+ `.json`) | coarse search, LightGlue tiles, window descriptors | |
| `dataset/reference/mosaic_1m_cfog_2m_9.npy/.json` (+ 4 / 8 / 16 m caches) | CFOG coarse search | |
| `dataset/reference/mosaic_0p5m.tif` | satwarp rendering | |
| `dataset/reference/mosaic_1m_swin_{150..590}.npz/.desc.npy` | Swin window candidates and re-ranker feature | |
| `dataset/reference/mosaic_1m_dinov2_{150..590}.npz/.desc.npy` | re-ranker feature `z_dinov2` | built by `scripts/build_desc_index.py --tag dinov2 ...` |
| `weights/minima_lightglue.pth` | LightGlue matcher (satwarp and the LightGlue branch) | |
| `weights/torch_cache/hub/checkpoints/superpoint_v1.pth` and `superpoint_lightglue_v0-1_arxiv.pth` | SuperPoint, LightGlue | |
| `weights/swin_tiny_patch4_window7_224.pth` | Swin window descriptors | |
| `weights/dinov2_vits14.pth` | DINOv2 window descriptors | |
| `weights/rerank_model_v4_cheap.json` | candidate re-ranker | if missing, the code warns and falls back to the fused score; recall drops |
| `weights/confidence_model_dense_lg_v5.json` | LightGlue gate (v5 refit) | the config names it `confidence_model_{coarse}_lg_v5.json` |
| `weights/confidence_model_v3.json` | v2 gate and its feature ranges | |
| `weights/camera_calibration.json` | yaw / pitch / roll bias, altitude scale 1.05 | |
| `weights/confidence_model_satwarp.json` | **intentionally absent** | without it satwarp uses the fixed rule: ≥ 25 inliers and ≥ 1.5 × the best rival |

Quick check that every file in the config exists:

```bash
grep -oE '"(weights|dataset)/[^"]+"' configs/pipeline_config_v5.yaml | tr -d '"' | sed 's/{coarse}/dense/' |
  while read f; do [ -e "$f" ] && echo "ok      $f" || echo "MISSING $f"; done
```

The only expected `MISSING` line is `weights/confidence_model_satwarp.json`.

**Rebuilding the reference artefacts.** `scripts/geolocate.py prepare --reference-dir dataset --work-dir <dir> --config configs/pipeline_config_v5.yaml` builds:
- the mosaics;
- the CFOG caches;
- the Swin index and the DINOv2 index (from `extra_desc`).

It takes about 45–60 min on the GPU and needs about 20 GB of temporary space. It names the 0.5 m mosaic `mosaic_0.5m.tif`. The v5 config expects `mosaic_0p5m.tif`, so either rename the file or change `hybrid.satwarp.mosaic`.

**Do not modify `dataset/reference/`.** The midterm submission was built from it.

---

## 3. Input format

For each image the pipeline needs:
- one 16-bit thermal PNG (320 × 256);
- one metadata record with these fields.

| Key | Meaning |
|---|---|
| `lat`, `lon` | the **prior** position (in the CSVs: `lat_sc`, `lon_sc`), up to 5 km from the truth |
| `alt` | altitude above ground, m (raw; the calibration multiplies it by 1.05) |
| `yaw`, `pitch`, `roll` | attitude, degrees |
| `cam_fx`, `cam_fy`, `cam_cx`, `cam_cy` | intrinsics, pixels |
| `cam_k1`, `cam_k2`, `cam_k3`, `cam_p1`, `cam_p2` | distortion. **All five are required by the hybrid mode**: use 0 if there is no distortion. |

The output is a dict:
- `{"status": "match", "lat": …, "lon": …, "confidence": …}`, or
- `{"status": "no_match", …}`.

Scoring (problem statement): σ ≈ 8.1 m at 100 m and 9.6 m at 350 m.

| Answer | Points |
|---|---|
| within 1σ | +10 |
| within 2σ | +6 |
| within 4σ | +3 |
| within 8σ | 0 |
| beyond 8σ (wrong) | −20 |
| `no_match` | 0 |

---

## 4. Running it

### 4.1 From Python (one image or a folder you loop over)

```python
import pandas as pd
from src.pipeline import OnlinePipeline

pipe = OnlinePipeline("configs/pipeline_config_v5.yaml")      # loads all models once
md = pd.read_csv("dataset/images/metadata.csv")
row = md.iloc[0].to_dict()
meta = {k: v for k, v in row.items() if "gtruth" not in k}    # never pass the ground truth
meta.update(lat=row["lat_sc"], lon=row["lon_sc"])             # the prior
res = pipe.run(f"dataset/images/{row['filename']}", meta)
print(res)      # {'status': 'match', 'lat': ..., 'lon': ..., 'confidence': ...}
```

- Run it from the repo root: the config uses relative paths.
- `pipe.run(..., return_diag=True)` also returns the diagnostics: which branch answered, inliers, timings, and the candidate list.
- The first image is slower (GPU warm-up).
- **In the dev metadata `lat_sc == lat_gtruth`.** If you pass `lat_sc` unchanged, the prior is exact and the result is optimistic. To simulate the test, use the benchmark (§4.2): it moves the prior up to 5 km with a fixed seed.

### 4.2 The benchmark: the way every number in the docs was produced

`scripts/dev_benchmark.py` runs the pipeline on dev frames. The prior is offset uniformly within `--offset-m` (default 5000 m) using `--seed`. It writes one CSV row per image (flushed per row) and a summary.

```bash
# smoke test: 5 images, about 2 min
$PY scripts/dev_benchmark.py --config configs/pipeline_config_v5.yaml --limit 5 --seed 7 --out dump/smoke_v5b.csv

# Set A (fit set: even rows, seed 7), 250 images, about 45 min
bash scripts/run_bench_resume.sh dump/v5/v5b_A.csv dump/v5/v5b_A.log \
     --config configs/pipeline_config_v5.yaml --start 0 --every 2 --seed 7

# Set B (confirmation set: odd rows, seed 7), about 45 min
bash scripts/run_bench_resume.sh dump/v5/v5b_B.csv dump/v5/v5b_B.log \
     --config configs/pipeline_config_v5.yaml --start 1 --every 2 --seed 7

# held-out 500 (all rows, 4 chunks of 125, seeds 23-26), about 1 h 35 min.  NOT for tuning: see section 7
CFG=configs/pipeline_config_v5.yaml OUT=v5b_final bash scripts/run_v3_final.sh   # -> dump/v5b_final_c{0..3}.csv
```

How the scripts behave:
- `run_bench_resume.sh OUT LOG [args…]` restarts the benchmark with `--resume` after a crash (up to 30 times; a GPU driver reset loses at most one frame).
- It **skips the run if OUT already exists**. Use a new file name, or move the old file away.
- Progress goes to LOG, one line per image: `[i/N] alt= … err= … ratio= … conf= … match|no_match … s`.

Other benchmark options:

| Option | Effect |
|---|---|
| `--limit N` | stop after N images |
| `--max-alt A` | only frames below A m |
| `--set key=value ...` | override config keys for one run: `hybrid.satwarp.max_time_s=10`, `lg.n_tiles=8`; a key without a `hybrid.` / `lg.` prefix goes under `online.localizer` |
| `--offset-m` | prior offset radius |
| `--images-dir`, `--metadata` | another image set |

Do not compare runs made with different `--start/--every/--seed`: the frames and offsets differ.

### 4.3 Competition-style CLI (`scripts/geolocate.py`): not yet set up for v5b

```bash
$PY scripts/geolocate.py run --reference-dir <map dir> --input-dir <images + metadata.csv> \
    --output predictions.csv --work-dir <artefact dir> --config configs/pipeline_config_v5.yaml
```

What `run` does:
- prepares the artefacts if they are missing;
- runs each image in a worker process with a 29 s hard limit;
- writes `filename, status, latitude, longitude, confidence`, one row per image, flushed.

**Caveat:** the worker forces the satwarp mosaic to `<work-dir>/mosaic_0.5m.tif`. With `--work-dir dataset/reference`, which only has `mosaic_0p5m.tif`, the worker fails to start. Use a fresh work dir built by `prepare`. On this laptop, use §4.1 or §4.2 instead.

### 4.4 Container / organisers' harness: v5b is **not packaged yet**

`deploy/` holds the **midterm** container entry points (`run`, `preprocess`, `runtime_config.py`). They are frozen: do not edit them for development.

To ship v5b, `runtime_config.py` (in a copy for the final) must point to the v5 models instead of the midterm names. It currently writes:
- `confidence_model.json` for the v2 gate. v5b uses `confidence_model_v3.json`.
- `confidence_model_{coarse}_lg.json` for the LightGlue gate. v5b uses `confidence_model_{coarse}_lg_v5.json`.

It also does not rewrite:
- `hybrid.satwarp.rerank_model`;
- `hybrid.satwarp.extra_desc[].weights` (DINOv2).

`models/` must then also contain:
- `rerank_model_v4_cheap.json`;
- `dinov2_vits14.pth`;
- `confidence_model_v3.json`;
- `confidence_model_dense_lg_v5.json`.

`preprocess/` must also contain the DINOv2 index. That is a packaging task for the final submission; the steps are in `deploy/README.md` ("Rebuilding a team folder").

---

## 5. Reading the results

The benchmark summary (end of the log) looks like this:

```
images: 250   answered(cond. on conf gate): 205
oracle hit-rate within 1/2/4/8 sigma: ...
points with current gate: 2042 / 2500 (81.7 % of max)
time: mean 10.7s max 24.2s
```

Useful columns in the CSV:

| Column | Meaning |
|---|---|
| `status`, `err`, `sigma`, `ratio` (= err / σ), `pts_if_answer` | the result |
| `answered_by` | `satwarp`, `lg`, `v2`, or `a+b` (agreement rule); empty if declined |
| `time`, `t_coarse`, `t_satwarp`, `t_lg`, `t_v2` | timings, s |
| `satwarp__sw_inliers`, `satwarp__sw_rival`, `satwarp_n_verified` | the satwarp decision |
| `satwarp__sw_rescue_ran`, `satwarp__sw_pre_accept` | whether the rescue ran, and the decision before it |
| `gt_swcand_rank` | rank of the truth (within 30 m) in satwarp's list. NaN = not in the list: a retrieval loss |
| `sw_cands`, `sw_fits` | JSON: the candidate list and every satwarp fit (rank, inliers, geometry OK, x, y, matches) |

Reports:

```bash
# image-by-image comparison of two runs (same frames and seeds): headline, altitude bands, branch, transitions
$PY scripts/compare_runs.py --old dump/v4_B.csv --new dump/v5/v5b_B.csv --labels v4 v5b
# points lost to retrieval (truth never verified) vs pinpointing (truth verified, < 10 points)
$PY scripts/stage_report.py --runs v4=dump/v4_B.csv v5b=dump/v5/v5b_B.csv --max-alt 200
```

---

## 6. Settings that matter (`online.hybrid` in the v5 config)

| Key | v5b value | What it does |
|---|---|---|
| `total_budget_s` | 25 | per-image wall-clock budget (the competition allows 30 s) |
| `alt_split_m` | 200 | below: 3 yaw templates, 300 coarse peaks, list of 100; above: 1 template, 60 peaks, list of 40 |
| `order_low`, `order_high` | satwarp, lg, v2 | cascade order (the rescue is inserted after `lg`) |
| `satwarp.max_time_s` | 12 | satwarp cap, so LightGlue (≥ 8 s minimum) and v2 (≥ 1.5 s) keep their time |
| `satwarp.min_inliers`, `min_ratio` | 25, 1.5 | satwarp accept rule |
| `satwarp.early_stop` | after 10 candidates: ≥ 40 inliers and ≥ 1.5 × rival | ends the candidate loop early on easy frames |
| `satwarp.rescue` | top 3, ±4 m, 2.5 s, after `lg` | re-check of the strongest fits when satwarp declined |
| `lightglue_depth_confidence` | −1 | LightGlue early exit off (more matches, same speed on this GPU) |
| `lg_tile_source` | `verifier_order` | LightGlue tiles taken from satwarp's ranked list |
| `contradiction_min_inliers` | 15 | a satwarp fit elsewhere with ≥ 15 inliers vetoes a v2-alone answer |
| `v2_alone_max_alt_m` | 370 | above this, v2 may answer only by agreement |
| `agree` | true | agreement rule on |

Every v5 key defaults to v4 behaviour when it is missing, so `configs/pipeline_config_v4.yaml` still runs v4 unchanged.

**Other configs:**
- `configs/pipeline_config_v5m.yaml`: the MIND variant, not adopted.
- `configs/pipeline_config_v6b.yaml`: **current best** (§0). It adds these keys, each defaulting to v5b when missing:
  - `hybrid.satwarp.dominant`;
  - `hybrid.satwarp.rescue.variants`, `variant_top`, `variant_max_time_s`;
  - `hybrid.v2_end_margin_s`, `hybrid.v2_min_time_s`.
- `configs/pipeline_config_v6a.yaml`: v6b plus `hybrid.satwarp.max_keypoints: 2048`. Not adopted: noise-level, and it gave 1 wrong answer on Set B.
- `configs/pipeline_config.yaml`: the **frozen midterm config**. Do not edit it.

---

## 7. Rules for experiments

- **Fit on Set A** (even rows, seed 7) and **confirm on Set B** (odd rows, seed 7).
- **The held-out 500 (seeds 23–26) is never used to choose anything.** It has been run four times (midterm, v3, v4, v5b). Run it only for a final figure.
- Every change goes behind a config key whose default reproduces the previous version. Commit only if a Set A/B run improves.
- One GPU job at a time; check for stray Python processes first (§1).
- Leave these unchanged:
  - the midterm tag `midterm-hybrid`;
  - `configs/pipeline_config.yaml`;
  - `deploy/`;
  - `dataset/reference/`.
- Large outputs go to `dump/` (gitignored); results and decisions go into `docs/`.
- Safe points:
  - git tags `midterm-hybrid` and `v4-baseline`;
  - the copy in `backup/v4_baseline/`.

---

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `OMP: Error #15 ... libiomp5md.dll already initialized` | `KMP_DUPLICATE_LIB_OK=TRUE` not set |
| `UnicodeEncodeError` in the log | `PYTHONIOENCODING=utf-8` not set |
| Coarse search takes 8–10 s | `GEOLOC_FFT_BACKEND=torch` not set (CPU FFT) |
| `CUDA out of memory` | another GPU job is running; one job at a time |
| `run_bench_resume.sh` prints `skip ... (exists)` | the output CSV already exists; it is never overwritten |
| `Re-ranking model ... not found` warning | `weights/rerank_model_v4_cheap.json` missing; the list falls back to the fused score (lower recall) |
| `KeyError: 'cam_k1'` | hybrid mode needs all five distortion keys (use 0) |
| Frame takes slightly over 25 s at 350 m | known: v2 after satwarp + LightGlue + rescue can overrun by ≤ 0.3 s. The candidate fix is a v2 end margin, tested in v6a |
| Unit tests | `CUDA_VISIBLE_DEVICES="" $PY -m pytest -q tests` (CPU): 26 pass. 1 fails: `test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint`, a stale test stub that also fails before v6. There are no unit tests for the v5 rescue or the deferred order: they were checked by the Set A / B / held-out runs only |
