# v4 results (19 Nov 2026)

v4 = `configs/pipeline_config_v4.yaml`: v3 plus yaw hypotheses −4 / 0 / +4° in the dense search below a 320 m footprint (200 m altitude with the dev camera), a logistic candidate re-ranker (CFOG, Swin, DINOv2, rank: `weights/rerank_model_v4_cheap.json`), a DINOv2 window index as second descriptor stream, one Swin window per eight candidate slots, and the satwarp verifier capped at 12 s instead of 14 s. The study behind it and the per-stage reading of these numbers are in `docs/RETRIEVAL_STUDY.md` (§5). Nothing was fitted on seeds 23–26.

| Run | Set B (250 frames) | Held-out 500 (seeds 23–26) |
|---|---|---|
| midterm | 1568 / 2500 (62.7 %) | 2990 / 5000 (59.8 %), 5 wrong |
| v3 | 1768 / 2500 (70.7 %), 0 wrong | 3502 / 5000 (70.0 %), 3 wrong |
| v4 | 1852 / 2500 (74.1 %), 0 wrong, max 23.8 s | 3592 / 5000 (71.8 %), 2 wrong, mean 11.1 s, max 28.0 s |

Reproduce:

```
bash scripts/run_v4_measure.sh          # Set B then the 500 (resumable; ~2 h 20 min on the RTX 3050 laptop)
python scripts/compare_runs.py --old dump/v3_B.csv --new dump/v4_B.csv --labels v3 v4
python scripts/compare_runs.py --old dump/v3_final_c0.csv dump/v3_final_c1.csv dump/v3_final_c2.csv dump/v3_final_c3.csv --new dump/v4_final_c0.csv dump/v4_final_c1.csv dump/v4_final_c2.csv dump/v4_final_c3.csv --labels v3 v4
python scripts/stage_report.py --runs v3=dump/v3_B.csv v4=dump/v4_B.csv
python scripts/stage_report.py --runs v3=dump/v3_final_c0.csv,dump/v3_final_c1.csv,dump/v3_final_c2.csv,dump/v3_final_c3.csv v4=dump/v4_final_c0.csv,dump/v4_final_c1.csv,dump/v4_final_c2.csv,dump/v4_final_c3.csv
```

The sections below are the verbatim outputs of these commands.

## Set B: v3 vs v4

250 common frames

### Headline

| Run | Points (% of max) | Answered | <= 1 sigma | Wrong (> 8 sigma) | Best estimate <= 1 sigma | Time mean / p95 / max |
|---|---|---|---|---|---|---|
| v3 | 1768 / 2500 (70.7 %) | 178 | 175 | 0 | 74.8 % | 10.3 / 21.4 / 26.8 s |
| v4 | 1852 / 2500 (74.1 %) | 186 | 184 | 0 | 76.4 % | 11.4 / 22.4 / 23.8 s |

### By altitude band (points / max, answered, wrong)

| Band | n | v3 | v4 |
|---|---|---|---|
| 0-120 m | 76 | 406 / 760 (53.4 %), ans 41, wrong 0 | 446 / 760 (58.7 %), ans 45, wrong 0 |
| 120-160 m | 80 | 422 / 800 (52.8 %), ans 43, wrong 0 | 466 / 800 (58.2 %), ans 47, wrong 0 |
| 160-200 m | 5 | 50 / 50 (100.0 %), ans 5, wrong 0 | 50 / 50 (100.0 %), ans 5, wrong 0 |
| 200-250 m | 10 | 100 / 100 (100.0 %), ans 10, wrong 0 | 100 / 100 (100.0 %), ans 10, wrong 0 |
| 250-400 m | 79 | 790 / 790 (100.0 %), ans 79, wrong 0 | 790 / 790 (100.0 %), ans 79, wrong 0 |

### Answered by (new run)

| Branch | Images | <= 1 sigma | Wrong | Mean altitude |
|---|---|---|---|---|
| lg | 7 | 7 | 0 | 173 m |
| satwarp | 169 | 168 | 0 | 213 m |
| satwarp+v2 | 3 | 2 | 0 | 105 m |
| v2 | 7 | 7 | 0 | 224 m |

### Per-image transitions

| v3 \ v4 | 1-8 sigma | correct | declined |
|---|---|---|---|
| 1-8 sigma | 2 | 1 | 0 |
| correct | 0 | 174 | 1 |
| declined | 0 | 9 | 63 |

net points: +84  (frames improved 10, worsened 1)
t_coarse: v3 mean 2.5 s (ran on 250), v4 mean 4.0 s (ran on 250)
t_satwarp: v3 mean 5.5 s (ran on 250), v4 mean 5.4 s (ran on 250)
t_lg: v3 mean 3.9 s (ran on 91), v4 mean 3.7 s (ran on 81)
t_v2: v3 mean 2.6 s (ran on 84), v4 mean 2.6 s (ran on 74)

## Set B: midterm vs v4

250 common frames

### Headline

| Run | Points (% of max) | Answered | <= 1 sigma | Wrong (> 8 sigma) | Best estimate <= 1 sigma | Time mean / p95 / max |
|---|---|---|---|---|---|---|
| midterm | 1568 / 2500 (62.7 %) | 158 | 155 | 0 | 62.8 % | 16.3 / 24.8 / 31.2 s |
| v4 | 1852 / 2500 (74.1 %) | 186 | 184 | 0 | 76.4 % | 11.4 / 22.4 / 23.8 s |

### By altitude band (points / max, answered, wrong)

| Band | n | midterm | v4 |
|---|---|---|---|
| 0-120 m | 76 | 266 / 760 (35.0 %), ans 27, wrong 0 | 446 / 760 (58.7 %), ans 45, wrong 0 |
| 120-160 m | 80 | 362 / 800 (45.2 %), ans 37, wrong 0 | 466 / 800 (58.2 %), ans 47, wrong 0 |
| 160-200 m | 5 | 50 / 50 (100.0 %), ans 5, wrong 0 | 50 / 50 (100.0 %), ans 5, wrong 0 |
| 200-250 m | 10 | 100 / 100 (100.0 %), ans 10, wrong 0 | 100 / 100 (100.0 %), ans 10, wrong 0 |
| 250-400 m | 79 | 790 / 790 (100.0 %), ans 79, wrong 0 | 790 / 790 (100.0 %), ans 79, wrong 0 |

### Answered by (new run)

| Branch | Images | <= 1 sigma | Wrong | Mean altitude |
|---|---|---|---|---|
| lg | 7 | 7 | 0 | 173 m |
| satwarp | 169 | 168 | 0 | 213 m |
| satwarp+v2 | 3 | 2 | 0 | 105 m |
| v2 | 7 | 7 | 0 | 224 m |

### Per-image transitions

| midterm \ v4 | 1-8 sigma | correct | declined |
|---|---|---|---|
| 1-8 sigma | 2 | 1 | 0 |
| correct | 0 | 155 | 0 |
| declined | 0 | 28 | 64 |

net points: +284  (frames improved 29, worsened 0)
t_coarse: midterm mean 2.6 s (ran on 250), v4 mean 4.0 s (ran on 250)
t_satwarp: midterm mean 6.4 s (ran on 250), v4 mean 5.4 s (ran on 250)
t_lg: midterm mean 3.9 s (ran on 250), v4 mean 3.7 s (ran on 81)
t_v2: midterm mean 3.4 s (ran on 250), v4 mean 2.6 s (ran on 74)

## Held-out 500: v3 vs v4

500 common frames

### Headline

| Run | Points (% of max) | Answered | <= 1 sigma | Wrong (> 8 sigma) | Best estimate <= 1 sigma | Time mean / p95 / max |
|---|---|---|---|---|---|---|
| v3 | 3502 / 5000 (70.0 %) | 360 | 355 | 3 | 74.4 % | 9.9 / 21.3 / 26.9 s |
| v4 | 3592 / 5000 (71.8 %) | 366 | 362 | 2 | 76.2 % | 11.1 / 22.6 / 28.0 s |

### By altitude band (points / max, answered, wrong)

| Band | n | v3 | v4 |
|---|---|---|---|
| 0-120 m | 147 | 746 / 1470 (50.7 %), ans 75, wrong 0 | 756 / 1470 (51.4 %), ans 76, wrong 0 |
| 120-160 m | 165 | 936 / 1650 (56.7 %), ans 97, wrong 1 | 1016 / 1650 (61.6 %), ans 102, wrong 0 |
| 160-200 m | 10 | 100 / 100 (100.0 %), ans 10, wrong 0 | 100 / 100 (100.0 %), ans 10, wrong 0 |
| 200-250 m | 21 | 210 / 210 (100.0 %), ans 21, wrong 0 | 210 / 210 (100.0 %), ans 21, wrong 0 |
| 250-400 m | 157 | 1510 / 1570 (96.2 %), ans 157, wrong 2 | 1510 / 1570 (96.2 %), ans 157, wrong 2 |

### Answered by (new run)

| Branch | Images | <= 1 sigma | Wrong | Mean altitude |
|---|---|---|---|---|
| lg | 8 | 8 | 0 | 165 m |
| satwarp | 345 | 345 | 0 | 212 m |
| satwarp+lg | 1 | 0 | 0 | 150 m |
| satwarp+v2 | 3 | 2 | 0 | 118 m |
| v2 | 9 | 7 | 2 | 301 m |

### Per-image transitions

| v3 \ v4 | 1-8 sigma | correct | declined | wrong |
|---|---|---|---|---|
| 1-8 sigma | 1 | 1 | 0 | 0 |
| correct | 1 | 350 | 4 | 0 |
| declined | 0 | 10 | 130 | 0 |
| wrong | 0 | 1 | 0 | 2 |

net points: +90  (frames improved 12, worsened 5)
t_coarse: v3 mean 2.5 s (ran on 500), v4 mean 4.0 s (ran on 500)
t_satwarp: v3 mean 5.3 s (ran on 500), v4 mean 5.1 s (ran on 500)
t_lg: v3 mean 3.9 s (ran on 164), v4 mean 3.6 s (ran on 155)
t_v2: v3 mean 2.6 s (ran on 155), v4 mean 2.7 s (ran on 147)

## Held-out 500: midterm vs v4

500 common frames

### Headline

| Run | Points (% of max) | Answered | <= 1 sigma | Wrong (> 8 sigma) | Best estimate <= 1 sigma | Time mean / p95 / max |
|---|---|---|---|---|---|---|
| midterm | 2990 / 5000 (59.8 %) | 316 | 306 | 5 | 62.8 % | 9.7 / 15.2 / 23.4 s |
| v4 | 3592 / 5000 (71.8 %) | 366 | 362 | 2 | 76.2 % | 11.1 / 22.6 / 28.0 s |

### By altitude band (points / max, answered, wrong)

| Band | n | midterm | v4 |
|---|---|---|---|
| 0-120 m | 147 | 496 / 1470 (33.7 %), ans 50, wrong 0 | 756 / 1470 (51.4 %), ans 76, wrong 0 |
| 120-160 m | 165 | 776 / 1650 (47.0 %), ans 81, wrong 1 | 1016 / 1650 (61.6 %), ans 102, wrong 0 |
| 160-200 m | 10 | 100 / 100 (100.0 %), ans 10, wrong 0 | 100 / 100 (100.0 %), ans 10, wrong 0 |
| 200-250 m | 21 | 206 / 210 (98.1 %), ans 21, wrong 0 | 210 / 210 (100.0 %), ans 21, wrong 0 |
| 250-400 m | 157 | 1412 / 1570 (89.9 %), ans 154, wrong 4 | 1510 / 1570 (96.2 %), ans 157, wrong 2 |

### Answered by (new run)

| Branch | Images | <= 1 sigma | Wrong | Mean altitude |
|---|---|---|---|---|
| lg | 8 | 8 | 0 | 165 m |
| satwarp | 345 | 345 | 0 | 212 m |
| satwarp+lg | 1 | 0 | 0 | 150 m |
| satwarp+v2 | 3 | 2 | 0 | 118 m |
| v2 | 9 | 7 | 2 | 301 m |

### Per-image transitions

| midterm \ v4 | 1-8 sigma | correct | declined | wrong |
|---|---|---|---|---|
| 1-8 sigma | 1 | 4 | 0 | 0 |
| correct | 1 | 305 | 0 | 0 |
| declined | 0 | 50 | 134 | 0 |
| wrong | 0 | 3 | 0 | 2 |

net points: +602  (frames improved 57, worsened 1)
t_coarse: midterm mean 2.6 s (ran on 500), v4 mean 4.0 s (ran on 500)
t_satwarp: midterm mean 4.5 s (ran on 320), v4 mean 5.1 s (ran on 500)
t_lg: midterm mean 3.9 s (ran on 376), v4 mean 3.6 s (ran on 155)
t_v2: midterm mean 2.9 s (ran on 216), v4 mean 2.7 s (ran on 147)

## Per-stage report, Set B (v3 vs v4)

### all frames

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |            250 |            250 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |         87.2 % |         92.4 % |
| dense order recall@1                                              |         37.6 % |         39.2 % |
| dense order recall@5                                              |         52.4 % |         54.8 % |
| dense order recall@10                                             |         58.0 % |         60.4 % |
| dense order recall@20                                             |         62.0 % |         65.2 % |
| dense order recall@40                                             |         69.2 % |         70.8 % |
| dense order recall@60                                             |         74.0 % |         74.4 % |
| dense order recall@100                                            |         81.6 % |         80.8 % |
| dense order recall@300                                            |         87.2 % |         92.4 % |
| truth in verifier list (any rank)                                 |         86.0 % |         92.0 % |
| verifier order recall@1                                           |         45.2 % |         53.6 % |
| verifier order recall@5                                           |         58.0 % |         70.4 % |
| verifier order recall@10                                          |         63.2 % |         76.4 % |
| verifier order recall@20                                          |         69.6 % |         81.6 % |
| verifier order recall@40                                          |         78.0 % |         86.8 % |
| verifier order recall@60                                          |         83.2 % |         88.4 % |
| verifier order recall@100                                         |         86.0 % |         92.0 % |
| truth actually verified by satwarp                                |         86.0 % |         92.0 % |
| retrieval misses: nearest peak to truth (median m)                |            264 |            497 |
| mean coarse time (s)                                              |            2.5 |            4.0 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |            215 |            230 |
| answered                                                          |         82.3 % |         80.9 % |
| answered correctly (<= 4 sigma)                                   |         82.3 % |         80.9 % |
| answered within 1 sigma (+10)                                     |         80.9 % |         80.0 % |
| answered within 2 sigma (+6)                                      |          1.4 % |          0.9 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              0 |              0 |
| not answered despite the truth verified                           |             38 |             44 |
| error of correct answers: median / 90th pct (m)                   |     3.6 /  5.8 |     3.6 /  6.2 |
| error of correct answers in sigma units: median                   |           0.41 |           0.41 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |             35 |             20 |
| correctly left unanswered                                         |         97.1 % |        100.0 % |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              1 |              0 |
| **answers by branch (correct / wrong)** | | |
| lg                                                                |         7 /  0 |         7 /  0 |
| satwarp                                                           |       159 /  0 |       169 /  0 |
| satwarp+v2                                                        |         4 /  0 |         3 /  0 |
| v2                                                                |         8 /  0 |         7 /  0 |
| **points** | | |
| points / max                                                      |    1768 / 2500 |    1852 / 2500 |
| lost to retrieval (truth never verified)                          |            340 |            200 |
| lost to pinpointing (truth verified, < 10 pts)                    |            392 |            448 |
| wrong answers (-20)                                               |              0 |              0 |
| mean / max time (s)                                               |    10.3 / 26.8 |    11.4 / 23.8 |

### below 200 m

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |            161 |            161 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |         80.1 % |         88.2 % |
| dense order recall@1                                              |          9.3 % |         11.8 % |
| dense order recall@5                                              |         26.1 % |         29.8 % |
| dense order recall@10                                             |         34.8 % |         38.5 % |
| dense order recall@20                                             |         41.0 % |         46.0 % |
| dense order recall@40                                             |         52.2 % |         54.7 % |
| dense order recall@60                                             |         59.6 % |         60.2 % |
| dense order recall@100                                            |         71.4 % |         70.2 % |
| dense order recall@300                                            |         80.1 % |         88.2 % |
| truth in verifier list (any rank)                                 |         78.3 % |         87.6 % |
| verifier order recall@1                                           |         21.1 % |         34.2 % |
| verifier order recall@5                                           |         36.6 % |         54.0 % |
| verifier order recall@10                                          |         42.9 % |         63.4 % |
| verifier order recall@20                                          |         52.8 % |         71.4 % |
| verifier order recall@40                                          |         65.8 % |         79.5 % |
| verifier order recall@60                                          |         73.9 % |         82.0 % |
| verifier order recall@100                                         |         78.3 % |         87.6 % |
| truth actually verified by satwarp                                |         78.3 % |         87.6 % |
| retrieval misses: nearest peak to truth (median m)                |            264 |            497 |
| mean coarse time (s)                                              |            2.3 |            4.6 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |            126 |            141 |
| answered                                                          |         69.8 % |         68.8 % |
| answered correctly (<= 4 sigma)                                   |         69.8 % |         68.8 % |
| answered within 1 sigma (+10)                                     |         67.5 % |         67.4 % |
| answered within 2 sigma (+6)                                      |          2.4 % |          1.4 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              0 |              0 |
| not answered despite the truth verified                           |             38 |             44 |
| error of correct answers: median / 90th pct (m)                   |     3.6 /  5.5 |     3.6 /  6.2 |
| error of correct answers in sigma units: median                   |           0.43 |           0.43 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |             35 |             20 |
| correctly left unanswered                                         |         97.1 % |        100.0 % |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              1 |              0 |
| **answers by branch (correct / wrong)** | | |
| lg                                                                |         7 /  0 |         6 /  0 |
| satwarp                                                           |        74 /  0 |        84 /  0 |
| satwarp+v2                                                        |         4 /  0 |         3 /  0 |
| v2                                                                |         4 /  0 |         4 /  0 |
| **points** | | |
| points / max                                                      |     878 / 1610 |     962 / 1610 |
| lost to retrieval (truth never verified)                          |            340 |            200 |
| lost to pinpointing (truth verified, < 10 pts)                    |            392 |            448 |
| wrong answers (-20)                                               |              0 |              0 |
| mean / max time (s)                                               |    12.6 / 23.0 |    14.2 / 23.3 |

### 200 m and above

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |             89 |             89 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |        100.0 % |        100.0 % |
| dense order recall@1                                              |         88.8 % |         88.8 % |
| dense order recall@5                                              |        100.0 % |        100.0 % |
| dense order recall@10                                             |        100.0 % |        100.0 % |
| dense order recall@20                                             |        100.0 % |        100.0 % |
| dense order recall@40                                             |        100.0 % |        100.0 % |
| dense order recall@60                                             |        100.0 % |        100.0 % |
| dense order recall@100                                            |        100.0 % |        100.0 % |
| dense order recall@300                                            |        100.0 % |        100.0 % |
| truth in verifier list (any rank)                                 |        100.0 % |        100.0 % |
| verifier order recall@1                                           |         88.8 % |         88.8 % |
| verifier order recall@5                                           |         96.6 % |        100.0 % |
| verifier order recall@10                                          |        100.0 % |        100.0 % |
| verifier order recall@20                                          |        100.0 % |        100.0 % |
| verifier order recall@40                                          |        100.0 % |        100.0 % |
| verifier order recall@60                                          |        100.0 % |        100.0 % |
| verifier order recall@100                                         |        100.0 % |        100.0 % |
| truth actually verified by satwarp                                |        100.0 % |        100.0 % |
| retrieval misses: nearest peak to truth (median m)                |              - |              - |
| mean coarse time (s)                                              |            2.7 |            3.0 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |             89 |             89 |
| answered                                                          |        100.0 % |        100.0 % |
| answered correctly (<= 4 sigma)                                   |        100.0 % |        100.0 % |
| answered within 1 sigma (+10)                                     |        100.0 % |        100.0 % |
| answered within 2 sigma (+6)                                      |          0.0 % |          0.0 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              0 |              0 |
| not answered despite the truth verified                           |              0 |              0 |
| error of correct answers: median / 90th pct (m)                   |     3.7 /  5.9 |     3.6 /  6.3 |
| error of correct answers in sigma units: median                   |           0.39 |           0.38 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |              0 |              0 |
| correctly left unanswered                                         |             -  |             -  |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              0 |              0 |
| **answers by branch (correct / wrong)** | | |
| satwarp                                                           |        85 /  0 |        85 /  0 |
| v2                                                                |         4 /  0 |         3 /  0 |
| **points** | | |
| points / max                                                      |      890 / 890 |      890 / 890 |
| lost to retrieval (truth never verified)                          |              0 |              0 |
| lost to pinpointing (truth verified, < 10 pts)                    |              0 |              0 |
| wrong answers (-20)                                               |              0 |              0 |
| mean / max time (s)                                               |     6.0 / 26.8 |     6.2 / 23.8 |

## Per-stage report, held-out 500 (v3 vs v4)

### all frames

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |            500 |            500 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |         86.8 % |         91.8 % |
| dense order recall@1                                              |         37.6 % |         38.0 % |
| dense order recall@5                                              |         52.4 % |         53.0 % |
| dense order recall@10                                             |         57.6 % |         60.0 % |
| dense order recall@20                                             |         63.0 % |         66.0 % |
| dense order recall@40                                             |         70.4 % |         70.8 % |
| dense order recall@60                                             |         75.8 % |         75.2 % |
| dense order recall@100                                            |         80.4 % |         81.8 % |
| dense order recall@300                                            |         86.8 % |         91.8 % |
| truth in verifier list (any rank)                                 |         85.8 % |         90.6 % |
| verifier order recall@1                                           |         45.4 % |         55.2 % |
| verifier order recall@5                                           |         58.6 % |         69.8 % |
| verifier order recall@10                                          |         63.4 % |         75.6 % |
| verifier order recall@20                                          |         68.4 % |         81.4 % |
| verifier order recall@40                                          |         77.4 % |         85.6 % |
| verifier order recall@60                                          |         82.2 % |         88.6 % |
| verifier order recall@100                                         |         85.8 % |         90.6 % |
| truth actually verified by satwarp                                |         85.4 % |         90.4 % |
| retrieval misses: nearest peak to truth (median m)                |            267 |            310 |
| mean coarse time (s)                                              |            2.5 |            4.0 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |            427 |            452 |
| answered                                                          |         83.4 % |         81.0 % |
| answered correctly (<= 4 sigma)                                   |         82.7 % |         80.5 % |
| answered within 1 sigma (+10)                                     |         82.2 % |         80.1 % |
| answered within 2 sigma (+6)                                      |          0.5 % |          0.4 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              3 |              2 |
| not answered despite the truth verified                           |             71 |             86 |
| error of correct answers: median / 90th pct (m)                   |     3.6 /  5.9 |     3.6 /  6.0 |
| error of correct answers in sigma units: median                   |           0.41 |           0.42 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |             73 |             48 |
| correctly left unanswered                                         |         94.5 % |        100.0 % |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              4 |              0 |
| **answers by branch (correct / wrong)** | | |
| lg                                                                |         9 /  0 |         8 /  0 |
| satwarp                                                           |       335 /  1 |       345 /  0 |
| satwarp+lg                                                        |         1 /  0 |         1 /  0 |
| satwarp+v2                                                        |         3 /  0 |         3 /  0 |
| v2                                                                |         9 /  2 |         7 /  2 |
| **points** | | |
| points / max                                                      |    3502 / 5000 |    3592 / 5000 |
| lost to retrieval (truth never verified)                          |            690 |            480 |
| lost to pinpointing (truth verified, < 10 pts)                    |            808 |            928 |
| wrong answers (-20)                                               |              3 |              2 |
| mean / max time (s)                                               |     9.9 / 26.9 |    11.1 / 28.0 |

### below 200 m

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |            322 |            322 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |         79.5 % |         87.3 % |
| dense order recall@1                                              |         10.2 % |         10.9 % |
| dense order recall@5                                              |         28.3 % |         29.2 % |
| dense order recall@10                                             |         35.1 % |         38.8 % |
| dense order recall@20                                             |         42.5 % |         47.2 % |
| dense order recall@40                                             |         54.0 % |         54.7 % |
| dense order recall@60                                             |         62.4 % |         61.5 % |
| dense order recall@100                                            |         69.6 % |         71.7 % |
| dense order recall@300                                            |         79.5 % |         87.3 % |
| truth in verifier list (any rank)                                 |         78.0 % |         85.4 % |
| verifier order recall@1                                           |         22.4 % |         37.6 % |
| verifier order recall@5                                           |         38.8 % |         55.3 % |
| verifier order recall@10                                          |         45.3 % |         63.0 % |
| verifier order recall@20                                          |         51.9 % |         71.1 % |
| verifier order recall@40                                          |         64.9 % |         77.6 % |
| verifier order recall@60                                          |         72.4 % |         82.3 % |
| verifier order recall@100                                         |         78.0 % |         85.4 % |
| truth actually verified by satwarp                                |         77.3 % |         85.1 % |
| retrieval misses: nearest peak to truth (median m)                |            267 |            310 |
| mean coarse time (s)                                              |            2.3 |            4.6 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |            249 |            274 |
| answered                                                          |         71.5 % |         68.6 % |
| answered correctly (<= 4 sigma)                                   |         71.1 % |         68.6 % |
| answered within 1 sigma (+10)                                     |         70.3 % |         67.9 % |
| answered within 2 sigma (+6)                                      |          0.8 % |          0.7 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              1 |              0 |
| not answered despite the truth verified                           |             71 |             86 |
| error of correct answers: median / 90th pct (m)                   |     3.6 /  5.6 |     3.5 /  5.8 |
| error of correct answers in sigma units: median                   |           0.44 |           0.43 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |             73 |             48 |
| correctly left unanswered                                         |         94.5 % |        100.0 % |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              4 |              0 |
| **answers by branch (correct / wrong)** | | |
| lg                                                                |         9 /  0 |         7 /  0 |
| satwarp                                                           |       165 /  1 |       175 /  0 |
| satwarp+lg                                                        |         1 /  0 |         1 /  0 |
| satwarp+v2                                                        |         3 /  0 |         3 /  0 |
| v2                                                                |         3 /  0 |         2 /  0 |
| **points** | | |
| points / max                                                      |    1782 / 3220 |    1872 / 3220 |
| lost to retrieval (truth never verified)                          |            690 |            480 |
| lost to pinpointing (truth verified, < 10 pts)                    |            748 |            868 |
| wrong answers (-20)                                               |              1 |              0 |
| mean / max time (s)                                               |    12.0 / 23.1 |    13.6 / 23.4 |

### 200 m and above

|                                                                   |             v3 |             v4 |
|-------------------------------------------------------------------|----------------|----------------|
| frames                                                            |            178 |            178 |
| **coarse retrieval** | | |
| truth among dense peaks (any rank)                                |        100.0 % |        100.0 % |
| dense order recall@1                                              |         87.1 % |         87.1 % |
| dense order recall@5                                              |         96.1 % |         96.1 % |
| dense order recall@10                                             |         98.3 % |         98.3 % |
| dense order recall@20                                             |        100.0 % |        100.0 % |
| dense order recall@40                                             |        100.0 % |        100.0 % |
| dense order recall@60                                             |        100.0 % |        100.0 % |
| dense order recall@100                                            |        100.0 % |        100.0 % |
| dense order recall@300                                            |        100.0 % |        100.0 % |
| truth in verifier list (any rank)                                 |        100.0 % |        100.0 % |
| verifier order recall@1                                           |         87.1 % |         87.1 % |
| verifier order recall@5                                           |         94.4 % |         96.1 % |
| verifier order recall@10                                          |         96.1 % |         98.3 % |
| verifier order recall@20                                          |         98.3 % |        100.0 % |
| verifier order recall@40                                          |        100.0 % |        100.0 % |
| verifier order recall@60                                          |        100.0 % |        100.0 % |
| verifier order recall@100                                         |        100.0 % |        100.0 % |
| truth actually verified by satwarp                                |        100.0 % |        100.0 % |
| retrieval misses: nearest peak to truth (median m)                |              - |              - |
| mean coarse time (s)                                              |            2.7 |            3.0 |
| **fine matching / pinpointing (frames with the truth verified)** | | |
| frames with the truth verified                                    |            178 |            178 |
| answered                                                          |        100.0 % |        100.0 % |
| answered correctly (<= 4 sigma)                                   |         98.9 % |         98.9 % |
| answered within 1 sigma (+10)                                     |         98.9 % |         98.9 % |
| answered within 2 sigma (+6)                                      |          0.0 % |          0.0 % |
| answered within 4 sigma (+3)                                      |          0.0 % |          0.0 % |
| answered wrong (-20) despite the truth verified                   |              2 |              2 |
| not answered despite the truth verified                           |              0 |              0 |
| error of correct answers: median / 90th pct (m)                   |     3.7 /  6.1 |     3.7 /  6.1 |
| error of correct answers in sigma units: median                   |           0.40 |           0.40 |
| **frames without the truth verified (retrieval failures)** | | |
| retrieval-failure frames                                          |              0 |              0 |
| correctly left unanswered                                         |             -  |             -  |
| answered anyway (wrong, -20)                                      |              0 |              0 |
| answered anyway and correct (other branch found it)               |              0 |              0 |
| **answers by branch (correct / wrong)** | | |
| satwarp                                                           |       170 /  0 |       170 /  0 |
| v2                                                                |         6 /  2 |         5 /  2 |
| **points** | | |
| points / max                                                      |    1720 / 1780 |    1720 / 1780 |
| lost to retrieval (truth never verified)                          |              0 |              0 |
| lost to pinpointing (truth verified, < 10 pts)                    |             60 |             60 |
| wrong answers (-20)                                               |              2 |              2 |
| mean / max time (s)                                               |     6.1 / 26.9 |     6.4 / 28.0 |
