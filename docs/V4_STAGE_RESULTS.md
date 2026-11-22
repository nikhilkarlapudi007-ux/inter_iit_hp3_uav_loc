# v4: coarse retrieval and fine matching measured separately

Pipeline: `configs/pipeline_config_v4.yaml`. Runs: Set B (`dump/v4_B.csv`, 250 frames, odd rows, offset seed 7) and the 500-frame run (`dump/v4_final_c0..3.csv`, offset seeds 23–26). "Combined" = both, 750 frame runs over 500 distinct images (Set B's images are half of the 500, with different offsets). Set B and the 500 agree within about 2 points on every metric, so only the combined column is shown; the per-set tables are in `dump/v4_stage_combined.md` and `dump/v4_stage_combined_high.md`.

Generated with:

```
python scripts/stage_report.py --runs SetB=dump/v4_B.csv 500=dump/v4_final_c0.csv,dump/v4_final_c1.csv,dump/v4_final_c2.csv,dump/v4_final_c3.csv combined=dump/v4_B.csv,dump/v4_final_c0.csv,dump/v4_final_c1.csv,dump/v4_final_c2.csv,dump/v4_final_c3.csv
python scripts/stage_report.py --runs (same) --min-alt 200
```

## Definitions

- **Hit:** a candidate within 30 m of the true drone position.
- **Dense order:** the raw CFOG search order of the 300 peaks.
- **Matcher order:** the order in which satwarp checks candidates (re-ranker plus Swin windows, up to 100 below 200 m and 40 above).
- **Fine-stage metrics** count only frames where satwarp checked the true candidate. Coarse and fine methods can therefore be compared independently.
- **Points:** +10 / +6 / +3 within 1 / 2 / 4 σ, −20 beyond, 0 when not answered.
- **Lost to retrieval:** 10 points per frame whose true candidate was never checked.
- **Lost to pinpointing:** 10 minus the points scored, on frames whose true candidate was checked.

## 1. Coarse retrieval

| Metric | All altitudes (750) | Below 200 m (483) | 200 m and above (267) |
|---|---|---|---|
| truth among the 300 dense peaks | 92.0 % | 87.6 % | 100 % |
| dense order recall@1 / 5 / 10 | 38.4 / 53.6 / 60.1 % | 11.2 / 29.4 / 38.7 % | 87.6 / 97.4 / 98.9 % |
| dense order recall@20 / 40 / 60 / 100 / 300 | 65.7 / 70.8 / 74.9 / 81.5 / 92.0 % | 46.8 / 54.7 / 61.1 / 71.2 / 87.6 % | 100 % from K = 20 |
| truth in the matcher's list (any rank) | 91.1 % | 86.1 % | 100 % |
| matcher order recall@1 / 5 / 10 | 54.7 / 70.0 / 75.9 % | 36.4 / 54.9 / 63.1 % | 87.6 / 97.4 / 98.9 % |
| matcher order recall@20 / 40 / 60 / 100 | 81.5 / 86.0 / 88.5 / 91.1 % | 71.2 / 78.3 / 82.2 / 86.1 % | 100 % |
| truth actually checked by satwarp within its time limit | 90.9 % | 85.9 % | 100 % |
| retrieval misses: nearest peak to the truth, median | 368 m | 368 m | – |
| mean coarse time | 4.0 s | 4.6 s | 3.0 s |
| **points lost to retrieval** | **680** of 7500 | **680** of 4830 | 0 |

## 2. Fine matching and pinpointing (frames whose true candidate was checked)

| Metric | All altitudes | Below 200 m | 200 m and above |
|---|---|---|---|
| frames | 682 | 415 | 267 |
| answered | 80.9 % | 68.7 % | 100 % |
| answered correctly (within 4 σ) | 80.6 % | 68.7 % | 99.3 % |
| within 1 σ (+10) / within 2 σ (+6) | 80.1 / 0.6 % | 67.7 / 1.0 % | 99.3 / 0 % |
| answered wrong (−20) | 2 | 0 | 2 (v2 alone at 350 m) |
| declined although the true candidate was checked | 130 (19 %) | 130 (31 %) | 0 |
| error of correct answers, median / 90th percentile | 3.6 / 6.1 m | 3.6 / 5.9 m | 3.7 / 6.2 m |
| error in σ units, median | 0.42 | 0.43 | 0.40 |
| precision of answers (correct / answered) | 99.6 % | 100 % | 99.3 % |
| frames whose true candidate was never checked, left unanswered | 68 / 68 | 68 / 68 | – |
| mean time after the coarse stage (total − coarse) | ≈ 7.2 s | ≈ 9.2 s | ≈ 3.3 s |
| **points lost to pinpointing** | **1376** | **1316** | 60 |

| Answers by branch, correct / wrong | All | Below 200 m | 200 m and above |
|---|---|---|---|
| satwarp | 514 / 0 | 259 / 0 | 255 / 0 |
| LightGlue tiles | 15 / 0 | 13 / 0 | 2 / 0 |
| v2 alone | 14 / 2 | 6 / 0 | 8 / 2 |
| satwarp + v2 agreeing | 6 / 0 | 6 / 0 | 0 |

### Why the fine stage declines below 200 m

| Frames whose true candidate satwarp checked, below 200 m | Accepted (285) | Declined (130) |
|---|---|---|
| distance of the closest candidate to the truth, median / 90th percentile | 3.6 / 6.3 m | 3.6 / 6.4 m |
| satwarp inliers of the best fit, median | 67 | 7 |
| rank of the truth in matcher order, median | 0 | 10 |

The declined frames received candidates as close to the truth as the accepted ones. Re-checking 89 declined frames at the exact true position (`scripts/satwarp_declined_probe.py`, `dump/noexit_upside_v4.jsonl`) gave a median of 4 inliers; 79 of the 89 stayed below 15, against an acceptance threshold of 25. These are matcher failures: the thermal and satellite images do not match with SuperPoint + LightGlue. They are not candidate-position failures.

## 3. End to end

| | Set B | 500 | Combined |
|---|---|---|---|
| points / max | 1852 / 2500 (74.1 %) | 3592 / 5000 (71.8 %) | 5444 / 7500 (72.6 %) |
| lost to retrieval / to pinpointing / wrong answers | 200 / 448 / 0 | 480 / 928 / 2 | 680 / 1376 / 2 |
| mean / max time | 11.4 / 23.8 s | 11.1 / 28.0 s | 11.2 / 28.0 s |
