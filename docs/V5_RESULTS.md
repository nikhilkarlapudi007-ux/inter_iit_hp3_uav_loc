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

## 2. Set A record-all run and gate refit (fit set, 23 Nov 2026)

Run: `dump/v5/v5_A.csv` (250 frames, 161 below 200 m; every branch on every frame), 02:13–03:27, mean 17.6 s per frame.
Analysis: `scripts/fit_gates_v5.py`, full output `dump/v5/fit_gates_A.txt`. **These are fit-set numbers**; the confirmation is Set B (§3).

**LightGlue tile recall** (truth tile among the 10 tiles LightGlue matches):

| Frames | v4 order (nominal CFOG peaks) | v5 order (verifier list) |
|---|---|---|
| all (250) | 59.6 % | **80.8 %** |
| below 200 m (161) | 37.3 % | **70.2 %** |
| below 200 m, satwarp declined before the rescue (65) | 12.3 % | **50.8 %** |

**LightGlue gate refit** (`weights/confidence_model_dense_lg_v5.json`, threshold 0.92, 175 frames with a fit):

| Gate | LightGlue alone: answered | points | wrong |
|---|---|---|---|
| v3 gate (unchanged) | 140 | 1396 | 0 |
| v5 gate (out-of-fold) | 144 | 1402 | 1 |

**Cascade** satwarp → LightGlue → v2, agreement rule, 25 s budget simulation (`fit_hybrid.simulate`), Set A:

| Variant | Points / 2500 | Answered | Wrong | Below 200 m | 200 m and above |
|---|---|---|---|---|---|
| satwarp without rescue, LightGlue gate v3 | 1952 | 196 | 0 | 1062 | 890 |
| satwarp without rescue, LightGlue gate v5 | 1952 | 196 | 0 | 1062 | 890 |
| **satwarp with rescue**, LightGlue gate v3 | **2025** | 204 | 0 | 1135 | 890 |
| **satwarp with rescue**, LightGlue gate v5 | **2025** | 204 | 0 | 1135 | 890 |

**Rescue pass:** ran on 66 frames (mean 1.47 s), turned 14 into satwarp acceptances: 14 correct, 0 wrong (+73 points).

**satwarp acceptance threshold sweep** (inliers ≥ T and ≥ 1.5 × rival, satwarp alone):

| T | 15 | 18 | 20 | 22 | 25 | 30 |
|---|---|---|---|---|---|---|
| before rescue: points / wrong | 1880 / 3 | 1858 / 2 | 1828 / 1 | 1842 / 0 | 1832 / 0 | 1806 / 0 |
| after rescue: points / wrong | 1965 / 3 | 1942 / 3 | 1962 / 1 | 1972 / 0 | 1972 / 0 | 1926 / 0 |

**Reading:**
- The tile fix works as intended: below 200 m the truth tile is among LightGlue's 10 almost twice as often. It does not change the cascade total, because the frames LightGlue now reaches are mostly ones satwarp already answers.
- The refitted LightGlue gate is neutral in the cascade (same 2025). It is used in the Set B run (the queue switched the config to it); the v3 gate would give the same result on Set A.
- The rescue is the gain: +73 points on Set A, all correct. **Kept on.**
- T = 25 stays: T = 22 ties after the rescue, and lower thresholds add wrong answers.
- No earlier Set A run exists for v4 under the same simulator (v4 was confirmed on Set B and the 500 only), so the v4 → v5 comparison is Set B (§3).
