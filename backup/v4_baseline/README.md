# Backup: the v4 pipeline before the v5 experiments (23 Nov 2026)

These are byte-identical copies of every file the v5 experiments may change (`SHA256SUMS.txt`), taken before any v5 edit. The same state is in git as the tag **`v4-baseline`** on branch `pipeline-v3`.

The midterm pipeline is separate and is not touched by v5:
- git tag `midterm-hybrid`;
- `configs/pipeline_config.yaml`;
- `dataset/reference/`;
- `deploy/`.

## What v4 is

`configs/pipeline_config_v4.yaml`. Results are in `docs/V4_RESULTS.md` and `docs/V4_STAGE_RESULTS.md`; the description is in `docs/PIPELINE_V4.md`.
- Set B: 1852 / 2500.
- Held-out 500: 3592 / 5000.

## How to get v4 back if v5 does not work

Either way restores v4 in full:

```
# 1. from git (preferred): restore just these files from the tag
git checkout v4-baseline -- src/geoloc/satwarp.py src/geoloc/lg_localizer.py src/geoloc/lg_fine/fine_engine.py \
    src/geoloc/localizer.py src/geoloc/features.py src/geoloc/refmap.py src/geoloc/swin_coarse.py \
    scripts/dev_benchmark.py scripts/record_coarse.py scripts/retrieval_bench.py scripts/stage_report.py \
    scripts/fit_hybrid.py scripts/calibrate_confidence.py configs/pipeline_config_v4.yaml

# 2. without git: copy this folder back over the repo
cp -r backup/v4_baseline/src backup/v4_baseline/scripts backup/v4_baseline/configs backup/v4_baseline/weights .
```

v5 is designed so that this should not be necessary:
- every v5 change sits behind a config key whose default reproduces v4;
- v5 uses its own config, `configs/pipeline_config_v5.yaml`;
- v5 uses its own gate files (`weights/*_v5.json`).

So `--config configs/pipeline_config_v4.yaml` keeps running v4 on the v5 code. The log of the v5 work is `docs/V5_EXPERIMENTS.md`.
