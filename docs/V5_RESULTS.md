# v5 experiments: results

Log of what was done and why: `docs/V5_EXPERIMENTS.md`. Raw outputs: `dump/v5/`.

## 1. Fine matcher inside the satwarp verifier (offline test, 23 Nov 2026)

`scripts/matcher_probe.py`, `scripts/matcher_probe_report.py`. Full table: `dump/v5/matcher_probe_report.md`.

**Frames (158):**
- 88 frames where v4 checked the true candidate but declined. A 89th frame's query image could not be prepared.
- 50 frames below 200 m that v4 answered correctly.
- 20 frames at 200 m and above that v4 answered correctly.

**Method:** each frame is rendered at the true candidate and at the three strongest wrong candidates of its v4 run, then the same similarity RANSAC is applied. A frame is accepted if the true fit has at least T inliers, plausible geometry, and at least 1.5 × the best wrong candidate.

| Matcher | Time per check | Declined frames: true-fit inliers, median | Answered below 200 m: inliers, median | Answered at 200 m and above: inliers, median | Declined frames accepted at T = 25 (of 88) | Wrong candidates accepted |
|---|---|---|---|---|---|---|
| SuperPoint + LightGlue, early exit on (v4) | 130 ms | 4 | 64 | 162 | 3 | 0 |
| **SuperPoint + LightGlue, early exit off** | 136 ms | 8 | 66 | 158 | **12** (16 at T = 20) | 0 |
| MINIMA-LoFTR at 1.0× | 136 ms | 0 | 3 | 44 | 0 | 0 |
| MINIMA-XoFTR at 1.0× | 119 ms | 0 | 4 | 92 | 0 | 0 |
| MINIMA-LoFTR / XoFTR at 1.5× or 2× | 200–410 ms | 0 | 0 | 10–22 | 0 | 0 |
| Fallback: early exit off, then XoFTR at 1.0× | | | | | 14 | 0 |

**Reading:**
- The detector-free cross-modal matchers do not help on these 320 × 256 thermal frames against the satellite render. Below 200 m they find a fraction of LightGlue's inliers even on easy frames, and almost nothing on the declined ones.
- The declined pairs do not match with any of the tested matchers.
- Turning off LightGlue's early exit is the only change that recovers frames, as found on 19 Nov. Its accepted fits are as accurate (median error 3.8 m) and no wrong candidate is accepted.
- **Caveat:** the wrong candidates are the strongest ones for LightGlue in the v4 run, so a full pipeline run is the real test. That is step 5.
