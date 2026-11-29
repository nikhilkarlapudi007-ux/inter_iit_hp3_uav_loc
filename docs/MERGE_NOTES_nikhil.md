# Merging branch `nikhil` (v7.7) with the team pipeline - notes for the merge

29-30 Nov 2026. Branch `nikhil` already contains everything on `pipeline-v3` (merged 29 Nov, including the v8 MIND
pass), so a merge only has to bring in work that is not yet on either branch.
Full description of v7.7, every change and every result: [PIPELINE_v7_7.md](PIPELINE_v7_7.md).

## 1. The one thing to know

**Every change on `nikhil` is behind a config key, and a missing key means the old (v6b / pipeline-v3) behaviour.**
So a merged pipeline can take both sets of changes and choose with the config. Our final config is
`configs/pipeline_config_v7_7.yaml`.

## 2. Config keys added on `nikhil` (all off when missing)

| Key | Section | v7.7 value | What it does | Evidence (Pokhran, 0 wrong unless noted) |
|---|---|---|---|---|
| `pose_answer` | hybrid.satwarp | `p05_in` | position from a camera-pose fit of the winning matches (`src/geoloc/pose_refine.py`) | +342 |
| `render_blur_px` | hybrid.satwarp | 1.0 | blur the satellite render | +143 |
| `render_blur_ramp` | hybrid.satwarp | [1.0, 2.0] | scale that blur by how much the map is shrunk into the render (none for low frames) | old Dahisar +110, Pokhran level |
| `window_sides` | hybrid.satwarp | 150 ... 4650 | Swin / DINOv2 window sizes up to 4.65 km (high altitude) | +32 |
| `rescue.variants[].prep` | hybrid.satwarp | `lcn` first | second look with local-contrast-normalised thermal | +34 (>= 2000 m 28 -> 36 %) |
| `rescue.variant_max_time_s` | hybrid.satwarp | 3.0 | +1 s for that variant | |
| `polarity_check` | hybrid.satwarp | {top 2, ratio 1.5, min_inliers 15, min_time_s 8} | per-image polarity: use the inverted frame when it matches clearly better | night at Jetson speed +75, day level |
| `v2_alone_max_alt_m` | hybrid | 200 (was 370) | v2 may answer alone only below 200 m | removes v2's wrong answers |
| `v2_min_sw_inliers` | hybrid | 12 | answers resting on v2 need a satwarp fit with >= 12 inliers | removes all wrong answers under altitude errors |
| `coarse_alt_scales` | localizer | [0.87, 1.0, 1.15] | coarse search also at altitude x0.87 / x1.15 (terrain) | altitude 15 % off: +336 / +290 |
| `coarse_scales_yaw0_only` | localizer | true | the extra scales only with yaw 0 (half the cost) | keeps the slow-clock score |
| `refine_grace_s` | localizer | 1.0 | v2's final refinement stops 1 s after its budget | no overruns on slow hardware |
| `time_limit` | online | false (container forces true) | false = no deadlines anywhere (experiments); true = the 30 s plan | |

Record-only / experiment keys (off in v7.7): `pose_record`, `src_px_per_px`, `rescue.variants[].blur / src`,
`thermal_prep` (`kit` / `plain` / `clahe16` / `lcn`), `hybrid.mind_pass` (teammate's v8, kept; no effect on v7.x).

## 3. Files changed on `nikhil` (relative to `pipeline-v3`)

| File | Change |
|---|---|
| `src/geoloc/satwarp.py` | render blur + ramp; pose fit hooks; variant `blur` / `src` / `prep`; `thermal_local_contrast` (clahe16 / lcn); `polarity_check` (variants' `invert` relative to it) |
| `src/geoloc/pose_refine.py` | **new**: camera-pose fit of the inlier matches |
| `src/geoloc/lg_localizer.py` | time-limit switch (`UNLIMITED_S`); pose answer; `v2_min_sw_inliers`; polarity features recorded; satwarp keys wired |
| `src/geoloc/localizer.py` | `coarse_scales_yaw0_only`, `refine_grace_s` |
| `src/geoloc/swin_coarse.py`, `swin_retriever.py` | window sizes up to 4.65 km, extra descriptors (DINOv2) |
| `src/geoloc/refmap.py` | `bands` for multi-band rasters |
| `src/geoloc/dense_match.py` | RoMa without the compiled `local_corr` (probe only; RoMa rejected) |
| `src/pipeline.py` | passes `online.time_limit` |
| `scripts/dev_benchmark.py` | `--time-limit`, `--clock-scale` (slow hardware, validated against a real Orin Nano), `--alt-scale` (terrain), `--invert-thermal` (night), `--reference-dir`, `--trace-dir`, `--resume`, pre-flight |
| `scripts/geolocate.py` | `run --time-limit`; `prepare --bands`, `--no-index`; MIND cache when the config has `mind_pass` |
| `deploy/runtime_config.py` | maps every `weights/` path to `/data/models`, every map path to `/data/preprocess`, forces `time_limit: true` (the midterm version hard-coded old model names) |
| `deploy/build_team_folder.sh` | **new**: builds the submission folder for any config |
| `scripts/serve_test.py` | **new**: serve-protocol test of a team folder with the kit's `score.py` (resumable) |
| `scripts/analyze_run.py`, `matcher_probe_alt.py`, `pose_report.py`, `compare_runs_table.py`, `config_paths.py`, `no_answer_gallery.py` | analysis tools |
| `scripts/jetson_timing.sh`, `docs/JETSON_TIMING.md` | Jetson timing kit |
| `slurm/` | HPC jobs and tools (no effect on the pipeline) |

## 4. How to check the merged pipeline (what we used to accept every change)

1. **Pokhran Set A + B with the 30 s plan** (`--time-limit`): no new wrong answers; compare with v7.7 = 3857 (H100).
2. **Jetson speed**: the same with `--clock-scale 4.5` (reproduces a real Orin Nano within ~1 %): v7.7 = 3804 by day.
3. **Night**: `--invert-thermal`, Set A at Jetson speed: v7.7 = 1686.
4. **Terrain**: `--alt-scale 1.15`, Set B: v7.6 = 1864, 0 wrong (v7.3 had 2 wrong).
5. **Container**: `bash deploy/build_team_folder.sh <config> <out>` then `scripts/serve_test.py`; the score must equal
   the benchmark's (v7.7 Set B: 1934 = 1934).
6. **Held-out priors**: `--seed 23` (v7.7 result in [PIPELINE_v7_7.md](PIPELINE_v7_7.md) section 4).

Rule we followed: keep a change only if it gains on Set A, holds on Set B, adds no wrong answer, and does not lose at
Jetson speed. Changes that only helped on an H100 were rejected (e.g. the polarity check without a time guard: night
+52, but -153 at 6x slow speed).

## 5. Things to decide in the merged pipeline

- **LightGlue tile branch**: never answers on Pokhran (0 of 452 answers) but costs ~0 s at Jetson speed (skipped once
  satwarp accepts); it answered often on the old Airbus Dahisar data. No reason to drop it.
- **What to try next**: the ranked list with analysis is in [FINAL_IMPROVEMENT_PLAN.md](FINAL_IMPROVEMENT_PLAN.md).
- **`time_limit` default**: `false` on `nikhil` for experiments; the container forces `true`. For a merged `main`,
  `true` as the default may be safer.
- **Calibration file** (`weights/camera_calibration.json`): fitted on the first dataset, wrong for Pokhran's camera;
  the pose fit absorbs it. Consider removing it for the unseen final camera after a check.
