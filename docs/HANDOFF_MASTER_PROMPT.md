# MASTER PROMPT for a new chat (copy everything below the line into the first message)

---

You are continuing my Inter-IIT Tech Meet 15.0 work on the **ideaForge HP3** problem (GPS-denied UAV
geo-localisation: one 320x256 16-bit thermal frame + metadata -> lat/lon of the drone, or no_match).
Team code IIT_6621. Today is 28 Nov 2026; the final evaluation is about one week away.

**First, read these files** (repo worktree `~/Documents/InterIIT-15-Ideaforge/nikhil_branch`, branch `nikhil`
on GitHub YasirZak/InterIIT-15-Ideaforge):
1. `docs/WORKING_PRINCIPLES.md` - how I want you to work. Binding. (Copied in full at the end of this prompt.)
2. `docs/CHANGES_AND_RESULTS.md` - every change, result, findings log, method review, week plan.
3. `docs/PIPELINE_v7.md` - how the current pipeline works.
4. `docs/HPC_RUNBOOK.md` - how we run on the college HPC.
5. `PS_guidelines/ideaforge HP3.pdf` and `team_kit/interface/SPEC.md` (SPEC overrides the PS PDF).
Your memory files also hold the essentials.

## 1. Where we are

- **Current model: v7.1** = `configs/pipeline_config_v7_1.yaml` (v6b from branch `pipeline-v3` + 3 changes, all
  per-image, behind config keys whose absence reproduces v6b).
- **Pokhran (new dataset, 500 frames, 100-2017 m), Set A + Set B, seed 7, H100:**

  | Version | Points | Score | /60 | 0-300 | 300-1000 | 1000-2000 | >=2000 | Wrong |
  |---|---|---|---|---|---|---|---|---|
  | v6b | 3296 | 65.9 % | 39.6 | 81.5 | 72.0 | 55.0 | 29.1 | 0 |
  | v7 | 3781 | 75.6 % | 45.4 | 85.9 | 83.5 | 68.9 | 24.7 | 0 |
  | **v7.1** | **3813** | **76.3 %** | **45.8** | 85.9 | 83.5 | 70.5 | 26.9 | 0 |

- **What made the gains:** (1) camera-pose fit of satwarp's inlier matches for the final position
  (`pose_answer: p05_in`, `src/geoloc/pose_refine.py`): the drone's pitch/roll readings are off ~1 deg per frame,
  +342; (2) 1 px blur of the satellite render (`render_blur_px: 1.0`), +143; (3) Swin/DINOv2 window indices up
  to 4.65 km (`window_sides`), +32. All held on unseen map halves with 0 wrong answers.
- **Where points are still lost (v7, 1219):** precision 639 (answers at 1-4 sigma); no answer 580, mostly
  > 1000 m on "high-contrast" flights (soft, low-detail thermal frames): the matcher finds < 15 matches at
  the true place in 42 frames. Coarse search is fine (truth is a candidate in 495/500). Decision rules: 0 wrong.
- **Rejected (measured):** 3x SuperPoint upscale (loses on unseen map halves), thermal inversion as main input,
  plain normalisation, render blur 2-3 px, v2 answering alone at altitude, second-look variants 3x / src1
  (mixed). The LightGlue tile branch never answers on Pokhran.
- **Dahisar calibration constants** (`weights/camera_calibration.json`) are wrong for the Pokhran camera
  (yaw ~3 deg, scale 2.5 %); the pose fit absorbs it.

## 2. Running right now on the HPC (check first)

```bash
ssh hpc "sacct -S 2026-11-28 -X --format=JobID,JobName%16,State,Elapsed | grep hp3_ | tail -16"
cd ~/Documents/InterIIT-15-Ideaforge/nikhil_branch && bash slurm/laptop.sh pull
```

- **Round 5** (jobs 103045-103062; `slurm/submit_round5.sh`, run IDs `r5_1128_1657_*`):
  - Dahisar 500 frames + the **Airbus Pleiades Neo 6-band** image (all frames inside it): v6b vs v7.1 on an RGB
    map, v7.1 on NIR (band 4) and RGB+NIR maps -> generalisation to an unseen region/camera/satellite type,
    and which bands to use. Note: the Airbus image is only 6.6 x 4.1 km, so the 5 km search disc is mostly
    off-map (easier than reality); compare versions with each other, not with Pokhran.
  - Night proxy: Pokhran with every thermal frame brightness-inverted (`--invert-thermal`), v7.1.
    **Set A done: 1784 / 2500 (71.4 %) vs 1888 normal** (~4 points of score lost). Set B pending.
  - Tables: `runs/r5_1128_1657_dahiser_compare.txt`, `runs/r5_1128_1657_night_compare.txt`.
- **Round 6** (job 103092; `slurm/submit_round6.sh`): **MINIMA-RoMa dense matcher** probe on all 367 Pokhran
  frames >= 600 m (+60 lower): variants base / blur1 / roma / roma_blur1, at the truth, near it and at decoys.
  Report: `python scripts/matcher_probe_alt.py --report runs/r6_*_roma_probe/probe.csv` (also at the end of
  its log). Local test: RoMa 267/165 inliers at the truth vs 31/38 at a 900 m decoy (SuperPoint 191/143 vs 0),
  17 s/pair on the laptop CPU. RoMa needs its own stricter accept rule (decoys reach ~30 inliers).

## 3. What to do next (in order)

1. Read rounds 5 and 6; update `docs/CHANGES_AND_RESULTS.md` (findings log + tables); push.
2. **If RoMa separates truth from decoys on the hard frames:** add it as a second look in satwarp (top 1-3
   candidates, only when nothing was accepted; strict rule fitted on Set A, confirmed on Set B, map-half
   check, Dahisar). `src/geoloc/dense_match.py` already has `minima_roma`; `SatWarp.verify_dense` exists.
   Measure its time (H100 in the probe; Jetson unknown). Tiny RoMa needs XFeat (online download) - skip unless
   needed for speed.
3. **Night**: from round 5, decide whether to strengthen polarity robustness (inverted second look exists).
4. **Bands / reference type**: SPEC says final map = Cartosat-3 PAN 0.28 m (tentative); PS says Airbus 6-band.
   Use round 5 to pick the default for multi-band rasters (`geolocate.py prepare --bands`).
5. **Precision round** (record-only): pose fit on wider matches (`p05_w` was best on Set B), pooled matches of
   agreeing fits, dense sub-pixel refinement.
6. **Jetson timing and memory**: teammate Yasir has an Orin Nano 8 GB (slower than the final Orin NX 16 GB) -
   ask for time per frame and peak memory of v7.1; official harness on the x86 twin (midterm feedback).
   H100 mean is 3.2 s; Jetson is many times slower. Speed fixes if needed.
7. **Package the final model into the competition container** (`deploy/` still holds the MIDTERM pipeline),
   test with `team_kit/harness/evaluate.py --submission`, freeze, one held-out run (new seeds) for the final number.
8. 100 x 100 km map: ~6.5 h prep on the HPC, ~65 GB; caches are memory-mapped; check the 10-min start-up.

## 4. HPC facts (college HPC, never name it in the repo)

- SSH alias `hpc` (key login). **No internet on the HPC.** Code up: `bash slurm/laptop.sh push`; results down:
  `bash slurm/laptop.sh pull`; queue: `bash slurm/laptop.sh status` or `sacct`.
- Python env: venv `~/nikhil_hp3/env_hp3_nikhil` installed offline from a laptop-made wheelhouse
  (`slurm/make_wheelhouse.sh`, `slurm/setup_env_offline.sh`; RoMa add-on `slurm/add_dense_env.sh`). New packages
  must go through a laptop download.
- Every Python run is a SLURM job (`slurm/workers/*.sbatch`); **Nikhil submits**, the assistant may read logs
  over `ssh hpc` (read-only) and push code. Login node: no Python. Jobs ask 1.5 h (bench) / 3 h (probe) so
  SLURM backfills them; 12 h requests wait for hours.
- **The login node shows stale folder listings** (new folders may look missing). Trust `sacct` and the job
  logs; read files via `/scratch/b142301037-akkoorath/nikhil_hp3/...`.
- Layout: `~/nikhil_hp3/{code,maps/<map>,runs/<RUN_ID>,shell_outputs/out|err}`. Maps built: `pokhran`,
  `dahiser_rgb`, `dahiser_nir`, `dahiser_rgbn`. Datasets: `~/provided_datasets/{pokhran,dahiser}` (read-only).
- Job tools: `bench.sbatch` (`CONFIG=` env, `--set`, `--invert-thermal`, `--limit`, `--start/--every`),
  `analyze.sbatch`, `compare.sbatch`, `probe.sbatch`, `prepare_map_cpu.sbatch` + `prepare_map.sbatch` (`BANDS=`).
- Laptop testing: `../.venv/bin/python` (no timm, no yaml: put pyyaml / romatch in a scratch `--target` dir).

## 5. Evaluation rules we follow

Tune on Pokhran Set A (even rows, seed 7), confirm on Set B (odd rows); **map-half check** (choose on one
half of the map, score on the other - A/B share ground); second dataset Dahisar + Airbus; record-only runs
first when possible; keep a change only with no new wrong answers; held-out seeds 23-26 only for a final
figure. Normal runs are deterministic on the H100 (0 frames change below 300 m between runs).

## 6. Documentation

After every round / significant improvement: dated entry in the findings log of
`docs/CHANGES_AND_RESULTS.md`, version table, push. Team summaries: `docs/TEAM_RESULT_v7.md`. Detailed
round-by-round analysis: `docs/POKHRAN_ANALYSIS.md`. Never name the college or its HPC in the repo (PS rule);
the GitHub history of `nikhil` was squashed once to remove it (local backup branch `nikhil-history-local`:
never push it).

## 7. WORKING PRINCIPLES (full copy of docs/WORKING_PRINCIPLES.md)


# Working principles and session summary (read first; paste into every new chat)

## THE GOAL: produce the best model for the final, unseen data - ROBUST above all

**Robustness comes first.** The model must perform really well on the final's unseen region, flights and
camera, by day and by night, at 100-3000 m. Every change is judged by how it will do there, not by its
Pokhran score: tune on Pokhran, confirm on unseen map halves AND on a second dataset (Dahisar + Airbus),
stress-test (night proxy, high altitude, other bands), and prefer per-image methods over fitted constants.
A smaller gain that holds everywhere beats a bigger one that holds only on Pokhran.

**Document every significant improvement as it happens**, for the team leader: a dated entry in the
findings log of `docs/CHANGES_AND_RESULTS.md` (what, why, the numbers, how it was checked) and the
version table, then push the branch.

Everything below serves this one goal. The final is a new region, new flights, maybe a new camera,
100-3000 m, day and night, on a Jetson Orin NX in 30 s per frame. A model that is tuned to our dev data but
weaker there has failed.

1. **Question the whole approach, every time.** For each stage (frame preparation, coarse search,
   candidate list, matcher, decision rules, position estimate, map preparation, runtime) ask: is this the
   best *method and model* for the job, not only the best *setting*? Look at the problem statement as a
   whole. Do not tie your hands: propose small fixes and fundamental changes alike (another matcher,
   training or fine-tuning, a rebuilt stage, dropping a stage), whatever the data says gives the best model.
2. **Let the data decide.** Find where the points are lost (per-frame failure labels, points lost per cause
   and altitude), fix the biggest loss first, say plainly when a stage is the wrong tool (e.g. "settings are
   exhausted; a different method is needed").
3. **Robust on unseen data, not tuned to ours.** Prefer methods that work out what they need from each
   image over constants fitted to one dataset. Check every gain on a split that shares no ground (map
   halves / flights), not only on alternate rows. Reject a change that loses on an unseen split, even if
   its total is higher. Test on a second dataset (Dahisar) whenever possible.
4. **Never risk wrong answers.** -20 each. Keep a change only with no new wrong answers.
5. **Think about the final, not just Pokhran.** Jetson time and memory, night, 2000-3000 m, hilly terrain,
   100 x 100 km map, the reference type (SPEC: Cartosat-3 PAN; PS PDF: Airbus 6-band). Rank these risks
   and work on them.
6. **Use the 30 s well**, judged on the Jetson (H100 times are many times optimistic): spend spare time
   where the data says it pays (e.g. a stronger second look on the few frames that would otherwise get no
   answer), never past the limit.
7. **Follow the problem statement** (PS_guidelines/ideaforge HP3.pdf and team_kit/interface/SPEC.md, which
   overrides it): one image at a time, nothing shared between test images, no network at run time, no
   manual tuning after the map release, declared public models / data only, automatic preprocessing within
   24-48 h, never reveal the IIT name (team code IIT_6621; never name the college HPC in the repo).

## How to work

1. **Very simple, plain English**; ready-to-run commands, each in its own `bash` block, from the laptop.
2. **Only the best option**, with the reason; correct Nikhil when he is wrong.
3. **Check before claiming**; label untested code "not executed"; verify numbers against the data before
   they go into a document.
4. **No surprises on the HPC**: test locally first (real code, real config), pre-flight checks, fast clear
   failures, never let one failing step block a chain. Read the HPC logs yourself (`ssh hpc ...`, read-only);
   Nikhil submits jobs.
5. **Save HPC time**: record-only experiments share one run; decision-changing ones run as parallel jobs,
   submitted together, compared in one table. Jobs request 1.5 h so SLURM backfills them.
6. **Document often** (the leader asked): after every round, update `docs/CHANGES_AND_RESULTS.md`
   (findings log + tables) and push the branch. Team-facing summaries in `docs/TEAM_RESULT_*.md`.

## Session summary (26-28 Nov 2026)

- **Code**: branch `nikhil` on GitHub (worktree `nikhil_branch/` in the main repo folder), based on
  `pipeline-v3` (v6b). Current model **v7.1** = `configs/pipeline_config_v7_1.yaml`.
- **Docs**: `PIPELINE_v7.md` (how it works), `CHANGES_AND_RESULTS.md` (every change, result, findings log,
  method review, risks), `POKHRAN_ANALYSIS.md` (round-by-round detail), `TEAM_RESULT_v7.md`, `HPC_RUNBOOK.md`.
- **HPC**: no internet. `bash slurm/laptop.sh push | pull | status`; SSH alias `hpc`. Python env = venv
  from a laptop-made wheelhouse (`slurm/make_wheelhouse.sh`). Login node shows stale listings: use `sacct`
  and `/scratch/...` paths. Maps in `~/nikhil_hp3/maps/` (pokhran built).
- **Results on Pokhran** (500 frames): v6b 65.9 % -> v7 75.6 % -> **v7.1 76.3 %**, 0 wrong.
  Wins: camera-pose fit from the matches (tilt readings off ~1 deg/frame), 1 px render blur, high-altitude
  windows. Remaining loss: precision 639, matcher failures on soft high-altitude frames 420.
- **Round 5** (running 28 Nov): Dahisar + Airbus 6-band (unseen region / camera / satellite type, three
  band choices) and a night proxy (inverted thermal; Set A 71.4 % vs 75.5 % normal).
- **Round 6** (submitted 28 Nov): MINIMA-RoMa dense matcher probe on the 367 Pokhran frames >= 600 m
  (local test: more matches at the truth than SuperPoint, but ~30 at wrong places: needs a strict rule).
- **Next**: read rounds 5-6; RoMa as second look if it separates truth from decoys; night / bands decisions;
  precision round; Jetson timing (Orin Nano, team) and the official harness; package the final model into the
  container (`deploy/` still holds the midterm pipeline). New chat: start from `docs/HANDOFF_MASTER_PROMPT.md`.
