# How to Run the Pipeline (IIT_6621)

A self-contained runbook for the current pipeline. Read this first in a new chat or session. Last updated 13 Nov 2026.

## 0. What this is, in one paragraph

**The task.** Locate a UAV from one 320×256 16-bit thermal frame plus its metadata (altitude, yaw/pitch/roll, camera intrinsics, a prior within 5 km), or answer `no_match`.

**The final pipeline** is the **hybrid cascade** (`online.mode: "hybrid"` in `configs/pipeline_config.yaml`):
1. Orthorectify the frame with the metadata.
2. Run a dense CFOG + FFT coarse search over the 5 km disc, giving 60 candidate peaks.
3. Pass the candidates to a cascade, which stops at the first confident branch:
   - below 200 m: satwarp → SuperPoint/MINIMA-LightGlue → v2 CFOG refinement;
   - 200 m and above: LightGlue → v2.
4. If no branch is confident, an agreement rule decides; otherwise answer `no_match`.

Full description: `docs/PIPELINE.md`. Results: `docs/MIDTERM_RESULTS.md` and `midterm_results/RESULTS.md`.

**Results** (points out of 10 × number of images):
- Internal benchmark, 500 dev frames, 5 km simulated offsets: **2990 / 5000 (59.8 %)**.
- Organisers' harness logic on the dev set as supplied (prior = truth): **3144 / 5000 (62.9 %)**, mean 9 s per image.
- Midterm submitted on 10 Nov 2026 (team code `IIT_6621`, freeze value `6f62de7d…`; record in `deploy/midterm_freeze.json`).

## 1. Environment (Windows laptop)

| Item | Value |
|---|---|
| Python | `C:\ProgramData\anaconda3\envs\hp3_gpu\python.exe` (Python 3.11, torch 2.6.0+cu124, numpy 2.2, OpenCV 4.14, rasterio 1.4.4, kornia 0.9, timm 1.0) |
| GPU | RTX 3050 Laptop 4 GB; RAM 7.3 GB |
| Required env vars | `KMP_DUPLICATE_LIB_OK=TRUE` (MKL/OpenMP clash on Windows conda), `PYTHONIOENCODING=utf-8`, `GEOLOC_FFT_BACKEND=torch` (GPU FFT for the coarse search; leave unset to use scipy on the CPU) |
| Shell | Git Bash, from the repo root `D:\projects\InterIIT-15-Ideaforge` |

Set once per shell:

```bash
cd /d/projects/InterIIT-15-Ideaforge
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 GEOLOC_FFT_BACKEND=torch
PY=/c/ProgramData/anaconda3/envs/hp3_gpu/python.exe
```

**Rules learned the hard way:**
- Run **one heavy job at a time** (benchmark, preprocessing, build): the laptop has 7.3 GB RAM.
- Keep the GPU free, and keep at least 15 GB free on D:.
- Close Chrome and extra VS Code windows during long runs.

## 2. Data and artefacts

```
dataset/
  images/*.png, images/metadata.csv   500 dev frames + metadata (lat_sc == lat_gtruth in the dev set)
  268234921/BAND.tif, 268234931/BAND.tif   raw Cartosat-3 scenes (11.7 GB each)
  reference/                          prebuilt map artefacts used by configs/pipeline_config.yaml:
    mosaic_1m.tif(.json)              1 m UTM mosaic (LightGlue tiles, Swin index)
    mosaic_0p5m.tif(.json)            0.5 m mosaic (satwarp rendering)
    mosaic_1m_cfog_2m_9.npy/.json     2 m CFOG cache (coarse search)
    mosaic_1m_swin_{150..590}.npz + .desc.npy   Swin-Tiny window index
    mosaic_1m_tiles_800_400.npy       per-tile valid fraction
weights/                              minima_lightglue.pth, swin_tiny_patch4_window7_224.pth,
                                      torch_cache/hub/checkpoints/{superpoint_v1,superpoint_lightglue_v0-1_arxiv}.pth,
                                      camera_calibration.json, confidence_model.json (v2 gate),
                                      confidence_model_dense_lg.json (LightGlue gate), hybrid_decision.json (cascade)
```

If `dataset/reference/` is missing, rebuild it (§6 builds the same files for the container layout):

```bash
$PY scripts/geolocate.py prepare --reference-dir dataset --work-dir dataset/reference
```

This takes ~45–60 min with the GPU and needs ~20 GB of temporary space. `prepare` names the 0.5 m mosaic `mosaic_0.5m.tif`, but the config expects `mosaic_0p5m.tif`. Rename it, or set the config key `hybrid.satwarp.mosaic`.

## 3. Quick check: a few images (~2 min)

```bash
$PY scripts/dev_benchmark.py --mode hybrid --limit 5 --seed 23 --out dump/smoke.csv
```

- **What it shows:** one log line per image with altitude, error, error/σ, confidence, `match`/`no_match` and seconds. At the end: images answered, hit rates within 1/2/4/8σ, points out of 10 × images with the percentage, and time.
- **The fix:** `--offset-m 5000` (the default) moves the prior uniformly up to 5 km from the truth with the given `--seed`, as in the blind test.
- **Unit tests** (CPU, seconds): `CUDA_VISIBLE_DEVICES="" $PY -m pytest -q tests`. 16 should pass.

## 4. Full internal benchmark: the 2990 / 5000 result (~1.5 h)

```bash
bash scripts/run_hybrid_final.sh        # 4 x 125 images, seeds 23-26 -> dump/final_hybrid_c{0..3}.csv
$PY scripts/summarize_final.py > dump/final_tables.md
```

- **Crash safety:** `scripts/run_bench_resume.sh OUT LOG <dev_benchmark args>` retries up to 30 times and resumes from `OUT.partial.jsonl`. Use it for any long run.
- **The time budget is wall-clock** (25 s per image), so heavy background load can lower the results slightly.

### Development halves (fitting and confirming the cascade decision)

```bash
# record every branch for each image (slower, ~17 s per image)
bash scripts/run_bench_resume.sh dump/hyb_A.csv dump/hyb_A.log --mode hybrid --start 0 --every 2 --seed 7 --resume --set hybrid.record_all=true
bash scripts/run_bench_resume.sh dump/hyb_B.csv dump/hyb_B.log --mode hybrid --start 1 --every 2 --seed 7 --resume --set hybrid.record_all=true
$PY scripts/fit_hybrid.py --bench dump/hyb_A.csv --out weights/hybrid_decision.json   # fit (Set A only)
$PY scripts/fit_hybrid.py --bench dump/hyb_B.csv --eval weights/hybrid_decision.json  # confirm (Set B)
```

The frozen decision is **split 200 m, low [satwarp, lg, v2], high [lg, v2], agreement rule on, satwarp rule gate** (≥ 25 inliers and ≥ 1.5× the best rival).

- **Never retune on the final 500-image run** (seeds 23–26). It is the held-out test.
- `--set key=value` overrides config keys: `localizer` keys, `lg.<key>` and `hybrid.<a>.<b>`. `--max-alt` limits the run to low-altitude frames.

### Robustness (13 edge cases, ~3 min)

```bash
$PY scripts/robustness_check.py      # uses online.mode from the config (hybrid)
```

## 5. Production entry point: a folder of images, writing a CSV

```bash
$PY scripts/geolocate.py prepare --reference-dir dataset --work-dir artefacts          # once per map
$PY scripts/geolocate.py run --reference-dir dataset --input-dir <folder with PNGs + metadata.csv> \
    --output predictions.csv --work-dir artefacts
```

- One worker process answers the images one at a time, with a 29 s watchdog per image.
- Output columns: filename, status, latitude, longitude, confidence.

## 6. Competition container (team kit interface)

The organisers' interface is described in `team_kit/interface/SPEC.md`:
- the entry point is `/data/code/run serve`;
- input is one CSV metadata row per image on stdin;
- each answer is printed as `RESULT,<file>,match,<lat>,<lon>,<conf>` within 30 s.

Our entry points and Dockerfile are in **`deploy/`**. `deploy/README.md` shows how to rebuild a team folder from `src/`, `weights/` and `deploy/`.

1. Set up WSL Ubuntu-22.04 with Docker Desktop. Docker's disk is on `D:\DockerWSL`; **don't purge it**, because it holds the organisers' base image `uav-geoloc-base:jp6-arm64`.
2. Check the base image: `python3 team_kit/tools/freeze.py --check-base`. It must print `BASE OK`.
3. Build the image: `docker buildx build --platform linux/arm64 --load -t iit_6621:<tag> <team folder>`. All pins have arm64 Python 3.10 wheels.
4. Run the preprocessing natively from the team folder:
   ```bash
   GEOLOC_MAP=dataset GEOLOC_MODELS=<team>/models GEOLOC_PREPROCESS=<team>/preprocess $PY <team>/code/preprocess
   ```
   Afterwards delete any leftover `*.accum.f32` files on Windows.
5. Freeze:
   ```bash
   python3 team_kit/tools/freeze.py <team> --image iit_6621:<tag> --team IIT_6621 --public-datasets none --preprocess-hardware "..."
   ```
6. Harness:
   - **On a Jetson:** `python3 team_kit/harness/evaluate.py --submission <team> --freeze-value <v> --map dataset --dataset <dev set with images/ + metadata.csv>`.
   - **On this laptop:** `scripts/native_harness.py`. It runs the frozen files natively on the GPU with the kit's harness logic. Under arm64 emulation every image exceeds 30 s.
   - `scripts/native_harness.py`, `scripts/make_midterm_zip.py` and `scripts/report_native_results.py` were written for the midterm layout (`submission/`, `midterm_package/`). Adjust their paths before reusing them.

## 6b. Final-phase development (v3, branch `final-dev`, from 14 Nov 2026)

The midterm pipeline is untouched: `configs/pipeline_config.yaml`, the original gate files and git tag `midterm-hybrid` (commit 901c0a4 on branch `pipeline`). Running anything with that config reproduces the midterm behaviour; every v3 change is behind config keys whose defaults keep the old behaviour.

The development configuration is `configs/pipeline_config_v3.yaml` (what changed is listed in its header; the plan is `docs/IMPLEMENTATION_PLAN.md`, the results `docs/V3_RESULTS.md`). Same commands, with `--config configs/pipeline_config_v3.yaml`:

```bash
# Set A with every branch recorded (fits the decision rules), Set B to confirm, final 500 held out
bash scripts/run_bench_resume.sh dump/v3_A.csv dump/v3_A.log --config configs/pipeline_config_v3.yaml --start 0 --every 2 --seed 7 --resume --set hybrid.record_all=true
$PY scripts/fit_hybrid.py --bench dump/v3_A.csv --out weights/hybrid_decision_v3.json
$PY scripts/analyze_candidates.py --bench dump/v3_A.csv --max-alt 200     # recall@K by ordering, early stopping
$PY scripts/compare_runs.py --old dump/hyb_B.csv --new dump/v3_B.csv --labels midterm v3
$PY scripts/add_feature_ranges.py                                          # writes weights/*_v3.json (gates + feature ranges)
```

**Results (15 Nov 2026, `docs/V3_RESULTS.md`):** Set B 1568 → 1768 / 2500, held-out 500 (seeds 23–26) **2990 → 3502 / 5000 (70.0 %)**, 360 answered, 3 wrong (was 5), mean 9.9 s, max 26.9 s, no frame worse than in the midterm run.

**v4 (19 Nov 2026, `docs/PIPELINE_V4.md`, results `docs/V4_RESULTS.md`):** `configs/pipeline_config_v4.yaml` = v3 + yaw hypotheses -4 / 0 / +4 deg in the dense search below 200 m, a logistic candidate re-ranker (CFOG, Swin, DINOv2, rank) and a DINOv2 window index (built by `prepare`, 302 MB for the dev mosaic). Set B 1768 -> 1852 / 2500, held-out 500 **3502 -> 3592 / 5000 (71.8 %)**, 2 wrong, mean 11.1 s. Same commands with `--config configs/pipeline_config_v4.yaml`; the full measurement is `bash scripts/run_v4_measure.sh`, the per-stage tables `python scripts/stage_report.py --runs v3=dump/v3_B.csv v4=dump/v4_B.csv`.

**Reference artefacts for other altitudes.** `scripts/geolocate.py prepare` now also builds overview pyramids on both mosaics and CFOG caches at 4 / 8 / 16 m. To keep `dataset/reference/` byte-identical for the midterm pipeline, these were built in a copy, `dataset/reference_v3/` (mosaics copied, the unchanged 2 m cache / Swin index / tile table hard-linked):

```bash
$PY scripts/geolocate.py prepare --reference-dir dataset --work-dir dataset/reference_v3 --config configs/pipeline_config_v3.yaml
$PY scripts/robustness_check.py --config configs/pipeline_config_v3_pyramid.yaml   # 500-3000 m code path, edge cases
OUT=v3_pyr_final bash scripts/run_v3_final.sh   # with CFG=configs/pipeline_config_v3_pyramid.yaml: consistency run
```

`configs/pipeline_config_v3_pyramid.yaml` is `pipeline_config_v3.yaml` with the paths pointing at `dataset/reference_v3/`. The dev-set scores above were produced with `pipeline_config_v3.yaml` and `dataset/reference/`. Do not run `prepare` while a benchmark is reading the same directory.

**Known residual weaknesses (v3):** v2 alone at about 350 m on repetitive terrain (2 of the 3 wrong answers; LightGlue had no fit or no time); one look-alike at 150 m passed the satwarp rule with exactly 25 inliers (also wrong in the midterm); below 160 m, 37 % of frames still have no candidate near the truth.

## 7. Where things are

| Path | What |
|---|---|
| `src/geoloc/` | Pipeline code: `lg_localizer.py` (hybrid cascade), `satwarp.py`, `localizer.py` (dense CFOG/FFT and v2), `matcher.py` (FFT), `features.py` (CFOG), `geometry.py`, `refmap.py`, `swin_coarse.py`, `lg_fine/` (team LightGlue fine-search kit, vendored) |
| `src/pipeline.py` | `OnlinePipeline`: picks the mode from the config |
| `configs/pipeline_config.yaml` | All parameters (frozen hybrid config) |
| `scripts/` | Benchmark, fitting, calibration, robustness, tables, entry point, harness tools |
| `deploy/` | Container entry points, Dockerfile, freeze record |
| `dump/` | Per-image benchmark CSVs (`final_hybrid_c*`, `hyb_A/B`, `bench_full_*`) and `final_tables.md` |
| `runs/iit_6621_midterm_native/` | Midterm evidence run (harness outputs) |
| `midterm_results/` | Results package for reports: `RESULTS.md`, per-image CSV, internal benchmark tables, declarations |
| `docs/` | `PIPELINE.md`, `MIDTERM_RESULTS.md`, `EVALUATION_RESULTS.md`, submitted report PDF |
| `team_kit/`, `PS_guidelines/` | Organisers' kit and problem and submission guidelines |
| `hp3_midterm_team/` | Teammate's original fine-search kit (LightGlue A profile) |
| `HYBRID_SATWARP.md` | Teammate's satwarp idea (XoFTR experiments) |

## 8. Backups and caveats

- **The code is not committed to git** (`src/`, `scripts/`, `weights/` and others are untracked).
- **Backup:** `D:\IIT_6621_backups\IIT_6621_pipeline_backup_2026-11-13.zip` (code, weights, configs, results; no dataset). Keep a copy off this laptop.
- **Known weak spots:**
  - below 120 m only about a third of frames are answered, because the coarse candidates miss the truth;
  - v2 can accept look-alikes at about 350 m;
  - no DEM is used;
  - nothing above 351 m, or from night or other seasons, has been tested;
  - **the Jetson Orin NX at 15 W has not been measured.**
