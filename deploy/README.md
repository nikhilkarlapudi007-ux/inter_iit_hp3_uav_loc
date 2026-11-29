# deploy/: Container Entry Points (from the 10 Nov midterm submission)

These are the only files of the midterm submission that are not part of the repository pipeline itself. The rest of the submitted solution was byte-identical to `src/`, `third_party/`, `scripts/geolocate.py`, `scripts/build_reference.py`, `configs/pipeline_config.yaml` and `weights/` (verified on 13 Nov against the frozen `solution.tar`: 43/43 files identical).

## Files

| File | Role |
|---|---|
| `run` | `/data/code/run serve`: the serve protocol (team_kit `interface/SPEC.md` §3). It loads the hybrid pipeline from `/data/models` and `/data/preprocess`, warms up the GPU, prints `READY`, then prints one `RESULT` line per metadata row. 25 s internal budget, 28.5 s hard guard, RNG reset per image. |
| `preprocess` | `/data/code/preprocess`: builds the map artefacts from `/data/map` into `/data/preprocess`: 1 m and 0.5 m mosaics, 2 m CFOG cache, Swin index, tile valid fractions (SPEC §4). |
| `runtime_config.py` | Rewrites the pipeline config so every path points to `/data/models` and `/data/preprocess`. |
| `Dockerfile`, `requirements.txt`, `gpu_check.py`, `.dockerignore` | Team image `FROM uav-geoloc-base:jp6-arm64`, with pinned arm64 Python 3.10 wheels. |
| `midterm_freeze.json` | Record of the midterm freeze. Freeze value `6f62de7df8314f39b1a52ef7e467833e049df7ea56bf95092366d855d07eb6dd` = sha256 of this file. |

## Building the team folder for v7.x (29 Nov 2026)

```
bash deploy/build_team_folder.sh configs/pipeline_config_v7_3.yaml <out>/team
python3 scripts/serve_test.py --team <out>/team --preprocess <map artefacts> --images <dev images> \
    --metadata <dev metadata.csv> --priors-from <a bench.csv> --out <out>/serve      # serve protocol, kit score.py
```

`runtime_config.py` maps every `weights/` path to `/data/models` and every map path to `/data/preprocess`, and forces
the 30 s plan (`online.time_limit: true`). The section below is the midterm recipe, kept for the record.

## Rebuilding a team folder (midterm recipe)

```
team/
  Dockerfile requirements.txt gpu_check.py .dockerignore     <- deploy/
  code/run  code/preprocess                                  <- deploy/
  code/app/runtime_config.py                                 <- deploy/
  code/app/src/          <- src/
  code/app/third_party/  <- third_party/
  code/app/scripts/      <- scripts/geolocate.py, scripts/build_reference.py
  code/app/config.yaml   <- configs/pipeline_config.yaml
  models/                <- weights/{minima_lightglue.pth, swin_tiny_patch4_window7_224.pth,
                            camera_calibration.json, confidence_model.json,
                            confidence_model_dense_lg.json, hybrid_decision.json,
                            torch_cache/hub/checkpoints/*.pth}
  preprocess/            <- output of code/preprocess on the released map
```

Then:

1. `docker build --platform linux/arm64 -t <tag> team/`
2. `python3 team_kit/tools/freeze.py team/ --image <tag> --team IIT_6621 ...`
3. Run the harness: `team_kit/harness/evaluate.py --submission team/` on a Jetson, or `scripts/native_harness.py` on a PC.

The midterm evidence, results and declarations are in `midterm_results/`.
