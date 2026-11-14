### Headline (full 500, seeds 23–26)

| pipeline | points / max (%) | answered | ≤1σ (+10) | 1–2σ (+6) | 2–4σ (+3) | 4–8σ (0) | >8σ wrong (−20) | declined | precision ≤1σ | median / p90 err (≤1σ) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense v2 | **2024 / 5000 (40.5 %)** | 222 (44.4 %) | 212 | 4 | 0 | 0 | 6 | 278 | 95.5 % | 3.4 / 5.9 m |
| swin_lg | **1116 / 5000 (22.3 %)** | 115 (23.0 %) | 113 | 1 | 0 | 0 | 1 | 385 | 98.3 % | 3.2 / 5.9 m |
| dense_lg | **2208 / 5000 (44.2 %)** | 222 (44.4 %) | 219 | 3 | 0 | 0 | 0 | 278 | 98.6 % | 3.5 / 5.4 m |
| **hybrid (final)** | **2990 / 5000 (59.8 %)** | 316 (63.2 %) | 306 | 5 | 0 | 0 | 5 | 184 | 96.8 % | 3.6 / 5.6 m |

### Answered within kσ (cumulative)

| pipeline | answered ≤1σ (% of all) | answered ≤2σ (% of all) | answered ≤4σ (% of all) | answered ≤8σ (% of all) | answered ≤1σ (% of answered) | answered ≤2σ (% of answered) | answered ≤4σ (% of answered) | answered ≤8σ (% of answered) |
|---|---|---|---|---|---|---|---|---|
| dense v2 | 42.4 % | 43.2 % | 43.2 % | 43.2 % | 95.5 % | 97.3 % | 97.3 % | 97.3 % |
| swin_lg | 22.6 % | 22.8 % | 22.8 % | 22.8 % | 98.3 % | 99.1 % | 99.1 % | 99.1 % |
| dense_lg | 43.8 % | 44.4 % | 44.4 % | 44.4 % | 98.6 % | 100.0 % | 100.0 % | 100.0 % |
| **hybrid (final)** | 61.2 % | 62.2 % | 62.2 % | 62.2 % | 96.8 % | 98.4 % | 98.4 % | 98.4 % |

### Best estimate within kσ, whether answered or not (localisation ceiling)

| pipeline | best estimate ≤1σ | best estimate ≤2σ | best estimate ≤4σ | best estimate ≤8σ | answered / reachable (≤1σ) |
|---|---|---|---|---|---|
| dense v2 | 53.4 % | 55.6 % | 55.6 % | 55.6 % | 79.4 % |
| swin_lg | 25.0 % | 25.6 % | 25.8 % | 25.8 % | 90.4 % |
| dense_lg | 45.0 % | 46.2 % | 46.2 % | 46.2 % | 97.3 % |
| **hybrid (final)** | 62.8 % | 63.8 % | 63.8 % | 63.8 % | 97.5 % |

### Time per image (whole pipeline, laptop RTX 3050)

| pipeline | mean | median | p95 | max | > 29 s |
|---|---|---|---|---|---|
| dense v2 | 9.5 s | 8.3 s | 15.6 s | 22.0 s | 0 |
| swin_lg | 4.0 s | 4.2 s | 4.6 s | 6.3 s | 0 |
| dense_lg | 12.9 s | 12.3 s | 16.7 s | 18.8 s | 0 |
| **hybrid (final)** | 9.7 s | 7.9 s | 15.2 s | 23.4 s | 0 |

### Points / max (%) by altitude, all pipelines

| pipeline | 0–120 m | 120–160 m | 160–200 m | 200–250 m | 250–400 m |
|---|---|---|---|---|---|
| dense v2 | 100 / 1480 (6.8 %) | 210 / 1640 (12.8 %) | 90 / 100 (90.0 %) | 246 / 250 (98.4 %) | 1378 / 1530 (90.1 %) |
| swin_lg | 220 / 1480 (14.9 %) | 210 / 1640 (12.8 %) | 60 / 100 (60.0 %) | 86 / 250 (34.4 %) | 540 / 1530 (35.3 %) |
| dense_lg | 270 / 1480 (18.2 %) | 360 / 1640 (22.0 %) | 100 / 100 (100.0 %) | 246 / 250 (98.4 %) | 1232 / 1530 (80.5 %) |
| **hybrid (final)** | 496 / 1480 (33.5 %) | 776 / 1640 (47.3 %) | 100 / 100 (100.0 %) | 246 / 250 (98.4 %) | 1372 / 1530 (89.7 %) |

### Hybrid by altitude

| altitude | images | answered | ≤1σ | wrong | best estimate ≤1σ | points / max (%) |
|---|---|---|---|---|---|---|
| 0–120 m | 148 | 50 (33.8 %) | 49 | 0 | 36.5 % | 496 / 1480 (33.5 %) |
| 120–160 m | 164 | 81 (49.4 %) | 79 | 1 | 50.0 % | 776 / 1640 (47.3 %) |
| 160–200 m | 10 | 10 (100.0 %) | 10 | 0 | 100.0 % | 100 / 100 (100.0 %) |
| 200–250 m | 25 | 25 (100.0 %) | 24 | 0 | 96.0 % | 246 / 250 (98.4 %) |
| 250–400 m | 153 | 150 (98.0 %) | 144 | 4 | 94.1 % | 1372 / 1530 (89.7 %) |

### Hybrid: which branch answered

| answered by | images | ≤1σ | wrong | mean alt |
|---|---|---|---|---|
| declined | 184 | 0 | 0 | 125 m |
| lg | 160 | 157 | 0 | 281 m |
| satwarp | 124 | 122 | 1 | 129 m |
| satwarp+lg | 1 | 1 | 0 | 150 m |
| satwarp+v2 | 2 | 1 | 0 | 127 m |
| v2 | 29 | 25 | 4 | 328 m |

### Hybrid: per-branch time (only when the branch ran)

| stage | ran on | mean | p95 | max |
|---|---|---|---|---|
| dense coarse | 500 | 2.6 s | 3.5 s | 7.7 s |
| satwarp | 320 | 4.5 s | 5.6 s | 7.5 s |
| LightGlue | 376 | 3.9 s | 4.8 s | 5.6 s |
| v2 | 216 | 2.9 s | 5.4 s | 8.6 s |

### Hybrid: coarse recall (candidate within 30 m of the true nadir / tile containing it)

| candidate list | R@1 | R@5 | R@10 | R@40 | any |
|---|---|---|---|---|---|
| dense peaks (60), all frames (n=500) | 37.6 % | 52.4 % | 57.6 % | 70.4 % | 75.8 % |
| dense peaks (60), frames where satwarp ran (n=320) | 9.7 % | 27.8 % | 34.7 % | 53.8 % | 62.2 % |
| satwarp candidates (≤40, peaks + Swin), frames where satwarp ran (n=320) | 9.7 % | 21.6 % | 27.8 % | 47.2 % | 47.2 % |
| LightGlue 800 m tiles, all frames (n=500) | 37.6 % | 52.6 % | 59.2 % | 78.6 % | 80.6 % |

### Development halves (record-all runs, frozen cascade simulated, 25 s budget)

| set | budget | points / max (%) | answered | ≤1σ | wrong |
|---|---|---|---|---|---|
| Set A (even rows, seed 7, tuning) | 25 s | 1644 / 2500 (65.8 %) | 166 (66.4 %) | 162 | 0 |
| Set A (even rows, seed 7, tuning) | 15 s | 1624 / 2500 (65.0 %) | 164 (65.6 %) | 160 | 0 |
| Set A (even rows, seed 7, tuning) | 12 s | 1604 / 2500 (64.2 %) | 162 (64.8 %) | 158 | 0 |
| Set B (odd rows, seed 7, held out) | 25 s | 1568 / 2500 (62.7 %) | 158 (63.2 %) | 155 | 0 |
| Set B (odd rows, seed 7, held out) | 15 s | 1548 / 2500 (61.9 %) | 156 (62.4 %) | 153 | 0 |
| Set B (odd rows, seed 7, held out) | 12 s | 1528 / 2500 (61.1 %) | 154 (61.6 %) | 151 | 0 |
