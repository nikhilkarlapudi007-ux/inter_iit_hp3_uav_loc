# v5 experiments: log

Started 23 Nov 2026, about 01:30. This file is the running record of what was done, in order, and why. Results go to `docs/V5_RESULTS.md`, raw outputs to `dump/v5/`.

## Ground rules

- **Backup point:** branch `pipeline-v3`, commit `7552188`, tag `v4-baseline`. Copies of every file that may change are in `backup/v4_baseline/`, with restore steps in its `README.md`.
- **Midterm pipeline untouched:** tag `midterm-hybrid`, `configs/pipeline_config.yaml`, `deploy/`, `dataset/reference/`.
- **Every v5 change is off by default.** v5 has its own config (`configs/pipeline_config_v5.yaml`) and its own gate files (`weights/*_v5.json`), so `configs/pipeline_config_v4.yaml` still runs v4.
- **Data use:** fit on Set A (even rows, offset seed 7) and confirm on Set B (odd rows, seed 7). Nothing is tuned on the 500 (seeds 23–26).
- **One GPU job at a time.**

## Why this order

From `docs/V4_STAGE_RESULTS.md`, below 200 m:
- the fine stage loses 1316 points: 130 frames are declined although satwarp checked the true candidate;
- coarse retrieval loses 680 points: 68 frames never reach satwarp.

The declined frames got candidates as close to the truth as the accepted ones (median 3.6 m). Re-checking them at the exact true position still gives a median of 4 inliers, against 25 needed. So the matcher (SuperPoint + LightGlue) fails on these thermal/satellite pairs, and the first test is of cross-modal matchers.

| Step | What | Planned time |
|---|---|---|
| 1–3 | Offline comparison of fine matchers inside satwarp | about 2 h |
| 4 | One set of code changes: LightGlue early exit off; LightGlue tiles ranked from the re-ranked list; the new matcher as a fallback if step 3 is positive | 1–1.5 h |
| 5 | Set A run with all branches recorded | 1.5–2 h |
| 6 | Gate refit on Set A | 20 min |
| 7 | Set B confirmation | about 1 h |
| 8 | Stage tables against v4 | 15 min |
| 9 | Coarse experiment: a second hand-made dense descriptor next to CFOG | 1.5–2 h |

## Log

### Setup (01:30–01:50)
- Renamed branch `final-dev` to `pipeline-v3`. Committed v3 and v4 with the backup folder, tagged `v4-baseline`.
- Added `weights/convnext_tiny_timm.pth` to `.gitignore`: unused by v4 and over GitHub's 100 MB limit.
- Downloaded the MINIMA weights from https://github.com/LSXI7/storage/releases/tag/MINIMA into `weights/v5/` (gitignored):
  - `minima_loftr.ckpt`, 46 MB;
  - `minima_xoftr.ckpt`, 44 MB.
- Cloned https://github.com/OnderT/XoFTR (commit `e0fbea4`) into `third_party/XoFTR` (gitignored).
- Installed `einops` and `yacs` into the `hp3_gpu` environment.

### Step 1: fine-matcher comparison (started 01:55)
- **New `src/geoloc/dense_match.py`:** `DenseMatcher` wraps LoFTR (kornia implementation) and XoFTR, both with MINIMA multimodal weights.
  - Images are upscaled 2×, like the SuperPoint path, and sized to a multiple of 8.
  - Matches are kept only inside the eroded valid masks.
  - For XoFTR, image0 is the visible render and image1 the thermal frame, as in its training.
- **`src/geoloc/satwarp.py`:** the RANSAC part of `verify` moved into `_fit`, so both matcher paths share it. `verify_dense` was added, and the query dict now also carries the undistorted thermal image. `verify` behaves exactly as before.
- **New `scripts/matcher_probe.py`:** for 159 frames it renders the satellite at the true candidate and at the three strongest wrong candidates of the v4 run, and runs four matchers (v4 SuperPoint + LightGlue with early exit on, the same with it off, MINIMA-LoFTR, MINIMA-XoFTR). The frames are:
  - 89 declined by v4;
  - 50 below 200 m that v4 answered correctly;
  - 20 at 200 m and above that v4 answered correctly.
- Output: `dump/v5/matcher_probe.jsonl`, log `dump/v5/matcher_probe.log`.
- 02:00: the first pass crashed in `_fit`, which still used the candidate position from the old function body (`cx`/`cy`). Fixed by taking them from the result dict, then restarted.
- 02:20: the first full pass gave almost no dense matches (median 0–2). Cause: the 2× upscale copied from the SuperPoint path. LoFTR and XoFTR expect images near their training resolution; on one frame the raw matches fell from 134/177 at 1× to 56/13 at 2×. The SuperPoint + LightGlue results of that pass are valid (`dump/v5/matcher_probe_up2.jsonl`).
- 02:25: dense matchers re-run at 1.0× and 1.5× (`dump/v5/matcher_probe_dense.jsonl`, log `dump/v5/matcher_probe_dense.log`).

### Step 3: result and decision (02:45)
Full table: `dump/v5/matcher_probe_report.md`. Summary: `docs/V5_RESULTS.md` §1.
- **MINIMA-LoFTR and MINIMA-XoFTR are much weaker than SuperPoint + LightGlue here.** At the true candidate below 200 m, on frames v4 answers, they find a median of 3–4 inliers against 64. On the declined frames the median is 0. They work only at 200 m and above, where v4 already answers every frame.
- **As a fallback after LightGlue declines, the best recovers 2 of 88 declined frames.** Not worth 0.12–0.25 s per check.
- **Turning off LightGlue's early exit helps:** 12 of 88 declined frames accepted at T = 25 (3 with it on), 16 at T = 20, and none of the 264 wrong candidates passes.
- **Decision:** no new matcher in v5. Step 4 keeps the early exit off and the tile-ranking fix, and adds an optional re-check at shifted centres when satwarp declines.
- **Not tried: MINIMA-RoMa.** It is a much larger model (DINOv2-L backbone), likely does not fit the 4 GB laptop GPU, and would take seconds per check on the Orin.
