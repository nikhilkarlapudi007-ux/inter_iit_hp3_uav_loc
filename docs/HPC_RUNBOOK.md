# Running the pipeline on the college HPC (branch `nikhil`)

Everything is run from the **laptop terminal**. The laptop sends code up, starts jobs with `ssh hpc "..."`,
and pulls results back. On the HPC every Python run is a SLURM job (`slurm/workers/*.sbatch`); the login
node only does file listing, conda and pip.

## Folder layout on the HPC

```
~/nikhil_hp3/                (a link to /scratch/<user>/nikhil_hp3 when /scratch is writable)
  code/                      this repo (bash slurm/laptop.sh push)
  maps/<name>/               map artefacts built by prepare_map.sbatch (mosaics, CFOG caches, Swin/DINOv2 indices)
  runs/<RUN_ID>/             bench.csv, bench.log, run_info.txt, config_used.yaml, trace/*.json, analysis/
  shell_outputs/out|err/     SLURM logs <job-name>_<jobid>
~/provided_datasets/         READ ONLY (dahiser = old dev data, pokhran = new data)
```

## One-time setup

1. SSH key + `hpc` alias on the laptop (no more passwords).
2. `bash slurm/laptop.sh push` (code + weights to the HPC).
3. The HPC has **no internet**. The laptop downloads the Linux packages and copies them:
   `bash slurm/make_wheelhouse.sh` (about 3.5 GB, into `../hpc_wheelhouse`), then
   `ssh hpc "bash ~/nikhil_hp3/code/slurm/setup_env_offline.sh"` makes the venv
   `~/nikhil_hp3/env_hp3_nikhil` (anaconda3-2024 base Python + `--no-index` pip install).
   `slurm/requirements_hpc_linux.txt` lists torch's Linux-only GPU libraries, which pip on a Mac skips.
4. Swin-Tiny weights: the pipeline uses timm's public ImageNet `swin_tiny_patch4_window7_224`.
   Download `model.safetensors` from `huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k` to
   `weights/swin_tiny_patch4_window7_224.safetensors`. The loader uses it when the `.pth` is missing.
   When the teammate's `.pth` arrives, compare: `check_env` prints both SHA-256 values and the window index
   built from either should be the same.
5. `sbatch code/slurm/workers/check_env.sbatch` (GPU, weights, 27 unit tests).

## Per map / per experiment

| Step | Job | Time (estimate) |
|---|---|---|
| build map artefacts | `prepare_map.sbatch <map> <raw satellite folder>` | ~1 h for the Dahisar-size map |
| smoke test | `bench.sbatch <RUN_ID> <map> <images> <metadata.csv> --limit 5` | ~3 min |
| Set A (even rows, seed 7) | `bench.sbatch <RUN_ID> ... --start 0 --every 2` | ~1 h / 250 frames |
| Set B (odd rows, seed 7) | `bench.sbatch <RUN_ID> ... --start 1 --every 2` | ~1 h |
| A + B together | `analyze.sbatch <name> <map> <images> <metadata> <RUN_A> <RUN_B>` | minutes |

Rules kept from the team: fit / choose on Set A, confirm on Set B. Never overwrite a finished run (a new
RUN_ID is needed; `bench.sbatch` refuses otherwise). A job killed by the time limit resumes with the same
RUN_ID.

## What the analysis gives (scripts/analyze_run.py)

- One outcome label per frame: `OK_*`, `IMPRECISE`, `WRONG`, `MISS_COARSE`, `MISS_RERANK`,
  `MISS_NOT_REACHED`, `MATCH_FAIL`, `MATCH_WEAK`, `DECLINED_GOOD`, `DECLINED_CORRECT`, `SKIP_*`. The
  points lost per label show which stage to improve first.
- Recall of the coarse search and the candidate list, matcher inliers at the truth vs the best rival.
- Each branch alone (satwarp, LightGlue, v2): positions found, accepted, accepted wrong, correct but declined.
- A what-if table for satwarp's accept rule.
- **Calibration check**: the median signed scale / rotation of good satwarp fits (columns `sw_scale`,
  `sw_rot_signed`, new in this branch) gives suggested `alt_scale` and `yaw_bias_deg` for this dataset.
  The along / cross-track error of correct answers points at pitch / roll bias.
- Breakdowns by altitude, tilt, yaw, prior offset, thermal contrast / entropy / flatness and satellite
  texture at the truth (featureless sand shows up here), plus AUC of every input as a failure predictor.
- Panels in `analysis/cases/<label>/`: thermal | satellite rendered at the truth | at the answer | both
  footprints north-up | search map (prior, peaks, candidates, fits) | all numbers of the frame.
- Per-frame traces (`trace/<frame>.json`) hold the complete diagnostics of every stage.

## High altitude (Pokhran has frames up to ~3 km; the PS range is 100-3000 m)

v6b was only ever run at 100-351 m. What reading the code shows above that:

| Part | Behaviour at high altitude |
|---|---|
| coarse CFOG search | scales: template res = footprint / 280 px, snapped to the 2 / 4 / 8 / 16 m caches (3 km: ~16 m) |
| satwarp | scales: renders from the 0.5 m mosaic's overviews (3 km: 4 m reads); the main answering branch up high |
| LightGlue kit | 1 m BEV limited to 4 Mpx, so it gives up quickly above ~700 m (caught, no crash) |
| v2 | may only answer alone up to 370 m (v2_alone_max_alt_m) |
| Swin / DINOv2 windows | v6b indices stop at 590 m windows; a 3 km frame sees ~4.8 km. `prepare` now also builds 830-4650 m windows; they are used only when `hybrid.satwarp.window_sides` lists them (experiment, not default) |
| gates | fitted on 100-351 m; inputs clamped, unvalidated above |

The analysis reports every table by the organisers' bands (0-300, 300-1000, 1000-2000, >= 2000 m).

## Caveat on timing

The HPC GPU is much faster than the laptop RTX 3050 the v6b numbers came from, and far faster than the
Jetson Orin NX of the final. With a fixed 25 s budget the pipeline checks more candidates on the HPC,
so HPC scores are optimistic for the final hardware. Compare versions with each other on the HPC; do not
compare an HPC score with a laptop score.

## Changes in this branch (all diagnostics; v6b decisions unchanged)

- `src/geoloc/satwarp.py`: each fit record also stores signed scale and rotation (appended, old indices unchanged).
- `src/geoloc/lg_localizer.py`: satwarp features `sw_scale`, `sw_rot_signed` (not used by any gate).
- `src/geoloc/swin_retriever.py`: reads `.safetensors` weights (fallback when the `.pth` is missing).
- `scripts/dev_benchmark.py`: `--reference-dir`, `--trace-dir`, `--gt-lat-col/--gt-lon-col`; prior offset columns;
  a crashing frame is recorded as `reason=crash` instead of ending the run; truth columns are removed from
  the metadata the pipeline sees.
- `src/geoloc/swin_coarse.py` + `scripts/geolocate.py`: `SIDES_M_HIGH` window indices built by prepare;
  `src/geoloc/lg_localizer.py`: `hybrid.satwarp.window_sides` selects them (default: v6b sizes).
- `slurm/*`: conda activation runs with `set +u` (the site's activate hooks use unset variables); the env is a
  venv installed offline from a laptop-made wheelhouse (no internet on the college HPC).
- `scripts/analyze_run.py`, `slurm/`: new.
