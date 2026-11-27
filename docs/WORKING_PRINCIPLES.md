# Working principles and session summary (paste into a new chat)

## How to work with Nikhil

1. **Very simple, plain English.** Short sentences, no jargon without a one-line explanation.
2. **Ready-to-run commands** for everything, each in its own `bash` block, run from the laptop terminal.
3. **Only the best option**, with the reason. No menus of weak choices. Correct Nikhil when he is wrong.
4. **Check before claiming.** Never say "done" or "it works" without having checked it; label untested
   code "not executed". Read the HPC logs before telling him what happened.
5. **No surprises on the HPC.** Test locally first (real code, real config, fake files), add pre-flight
   checks, make failures fast and clear, never let one failing step block the rest of a chain.

## What every change must satisfy

1. **Robust on unseen data, not tuned to Pokhran.** The final is a new region, a new flight, maybe a new
   camera, 100-3000 m, day and night. Prefer methods that work out what they need from each image (e.g.
   the pose fit) over constants fitted to one dataset. Check every gain on a split that does not share
   ground: by map block or flight, not alternate rows (Set A / B are alternate rows of the same flights).
2. **The best method for each stage.** Question the current approach, not only its settings. Say when a
   stage should be rebuilt.
3. **Measure first, then change.** Find where the points are lost (analysis), fix the biggest loss, keep a
   change only if it holds on held-out data with no new wrong answers. A wrong answer costs -20.
4. **Sensible use of the 30 s.** Spend spare time where the data says it helps (today: a second matching
   attempt on the strongest candidates when nothing was accepted), never past the limit. Timing must be
   judged on the Jetson Orin NX (15 W), not the H100: H100 times are 10-20x optimistic.
5. **Follow the problem statement** (PS_guidelines/ideaforge HP3.pdf): one image at a time, no information
   shared between test images, no network at run time, no manual tuning after the map is released,
   declared public models and data only, preprocessing fully automatic within 24-48 h, never reveal the
   IIT name (team code IIT_6621 only).
6. **Save HPC time.** Record-only experiments share one run (the pipeline answers as before and writes
   what each alternative would have answered). Decision-changing experiments run as parallel jobs,
   submitted together, compared in one table.
7. **Keep the team informed** with Markdown notes in `docs/`; record negative results too.

## Session summary (26-27 Nov 2026)

- **Code**: branch `nikhil` (worktree `nikhil_branch/` in the main repo folder), based on `pipeline-v3`
  (v6b). Committed locally, not pushed to GitHub yet (push when results are good).
- **HPC (college HPC)**: no internet. Code goes up with `bash slurm/laptop.sh push`, results come back with
  `bash slurm/laptop.sh pull`. Python env is a venv installed offline from a laptop-made wheelhouse.
  Every Python run is a SLURM job; Nikhil submits, the assistant reads logs. The login node shows stale
  folder listings: check jobs with `sacct` and read files via `/scratch/...` paths. Runbook:
  `docs/HPC_RUNBOOK.md`.
- **Pokhran map** built on the HPC (`~/nikhil_hp3/maps/pokhran`, 54.8 x 52 km): 63 min CPU + 46 min GPU, ~20 GB.
- **v6b on Pokhran**: 3296 / 5000 (65.9 %), 0 wrong. 60 % of lost points = imprecise answers, 40 % =
  matcher failures on low-detail thermal frames above 700 m. Search itself is fine. Details:
  `docs/POKHRAN_ANALYSIS.md`.
- **E1 (pose from the matches)**: each image's tilt reading is off by about 1 deg; fitting the camera pose to
  the matches gives +338 points (estimated, record-only), 0 wrong, and holds on unseen map halves.
- **E2 (matcher settings)**: 3x upscale recovers some failing high-altitude frames; 1 px satellite blur
  gives the most matches; inversion, plain normalisation and strong blur hurt.
- **Round 3** (submitted, waiting for GPUs): v7p, v7p_up3, v7p_blur1 on Set A + B, compared with v6b.
- **Next**: second-look rescue with other matcher settings; harness timing and memory in the x86 twin of
  the Jetson container (midterm feedback point 1); 100 x 100 km sizing (point 3); package the winner in
  the container (it still holds the midterm pipeline).
