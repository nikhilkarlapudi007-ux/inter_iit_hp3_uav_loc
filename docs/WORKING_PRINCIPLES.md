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
