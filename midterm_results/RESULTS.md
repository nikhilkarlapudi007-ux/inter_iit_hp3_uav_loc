# Midterm Evidence Run: Results (Team IIT_6621)

This package is **not part of the submission ZIP**. It holds the results of the evidence run for the team's report. All numbers are computed from the run's own files in `run_files/` (official `score.py` output and the harness logs).

## Run setup

- **Solution:** the frozen submission, freeze value `6f62de7df8314f39b1a52ef7e467833e049df7ea56bf95092366d855d07eb6dd`. Frozen `code/`, `models/` and `preprocess/` were verified and extracted from `solution.tar`.
- **Data:** all 500 development images, order `--shuffle 0`. The dev metadata is used as supplied, so **the prior (`lat_sc`, `lon_sc`) equals the ground truth.** Our internal benchmark with simulated 5 km offsets is a separate test (2990 / 5000 points, 59.8 %).
- **Harness:** `scripts/native_harness.py`. It runs the kit's harness logic (serve protocol, 30 s late rule, 60 s hard limit, restarts, validator, official scorer) with `python code/run serve` instead of `docker run`.
- **Host:** Windows-10-10.0.26300-SP0; CPU AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (12 threads); GPU NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 592.82; Python 3.11.18.
- **Not measured on a Jetson Orin NX 16 GB at 15 W.** Power and energy are not available on a PC.

## Headline

- **Points:** **3144 / 5000 (62.9 %)**. Official accuracy 0.6288, 95 % CI 0.5856–0.6724.
- **Answered (availability):** 319 (63.8 %). Points per answer 9.86.
- **Outcomes:** 314 within 1σ (+10), 4 within 1–2σ (+6), 0 within 2–4σ (+3), 0 within 4–8σ (0), **1 wrong** (−20), 181 declined (0).
- **Error of correct answers (≤ 1σ), median / p90:** 3.6 / 5.8 m. Official median / p90 over all answers: 3.6 / 5.9 m.
- **Run health:** valid output True; late 0, timeouts 0, crashes 0, restarts 0; start-up [23.7] s.

## Answers within kσ (cumulative)

| k | images | % of all 500 | % of answered |
|---|---|---|---|
| ≤1σ | 314 | 62.8 % | 98.4 % |
| ≤2σ | 318 | 63.6 % | 99.7 % |
| ≤4σ | 318 | 63.6 % | 99.7 % |
| ≤8σ | 318 | 63.6 % | 99.7 % |

## By altitude: official bands (harness/score.py)

| group | images | points / max (%) | answered | ≤1σ | 1–2σ | 2–4σ | 4–8σ | wrong >8σ | declined | points / answer | median / p90 error (≤1σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-300 m (official band) | 410 | 2258 / 4100 (55.1 %) | 230 (56.1 %) | 226 | 3 | 0 | 0 | 1 | 180 | 9.82 | 3.6 / 5.7 m |
| 300-1000 m (official band) | 90 | 886 / 900 (98.4 %) | 89 (98.9 %) | 88 | 1 | 0 | 0 | 0 | 1 | 9.96 | 3.4 / 5.9 m |

## By altitude: finer bands

| group | images | points / max (%) | answered | ≤1σ | 1–2σ | 2–4σ | 4–8σ | wrong >8σ | declined | points / answer | median / p90 error (≤1σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0–120 m | 148 | 486 / 1480 (32.8 %) | 52 (35.1 %) | 50 | 1 | 0 | 0 | 1 | 96 | 9.35 | 4.0 / 5.3 m |
| 120–160 m | 164 | 806 / 1640 (49.1 %) | 81 (49.4 %) | 80 | 1 | 0 | 0 | 0 | 83 | 9.95 | 3.5 / 5.6 m |
| 160–200 m | 10 | 100 / 100 (100.0 %) | 10 (100.0 %) | 10 | 0 | 0 | 0 | 0 | 0 | 10.00 | 1.4 / 2.5 m |
| 200–250 m | 25 | 236 / 250 (94.4 %) | 24 (96.0 %) | 23 | 1 | 0 | 0 | 0 | 1 | 9.83 | 3.0 / 5.8 m |
| 250–400 m | 153 | 1516 / 1530 (99.1 %) | 152 (99.3 %) | 151 | 1 | 0 | 0 | 0 | 1 | 9.97 | 3.8 / 6.2 m |

## Overall

| group | images | points / max (%) | answered | ≤1σ | 1–2σ | 2–4σ | 4–8σ | wrong >8σ | declined | points / answer | median / p90 error (≤1σ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 500 | 3144 / 5000 (62.9 %) | 319 (63.8 %) | 314 | 4 | 0 | 0 | 1 | 181 | 9.86 | 3.6 / 5.8 m |

## Latency per image (time from metadata row sent to RESULT line received)

| mean | median | p90 | p95 | max | > 30 s | total (latency tie-breaker) |
|---|---|---|---|---|---|---|
| 9.05 s | 7.20 s | 13.36 s | 13.98 s | 15.33 s | 0 | 4524.7 s |

## Memory

- **Host used RAM:** idle 6438 MiB; per-image peak median 6756 MiB, max 7181 MiB; run peak 7245 MiB.
- **Scope:** this is whole-machine RAM, including other programs. The GPU VRAM is separate on a PC and is not included.

## Storage (freeze.json)

- code 0.00 GB, image_above_base 1.55 GB, models 0.21 GB, preprocess 4.63 GB, total 6.40 GB

## Files

- `run_files/`: the run's own outputs, unchanged:
  - `results.csv`, `score.json`, `summary.json`, `runtime_profile.csv`, `timing.csv`;
  - `metadata_used.csv` (the order used);
  - `serve.stderr.log` (the solution's log).
- `per_image_results.csv`: one row per image with altitude, σ, status, error, error/σ, points and seconds.
- Regenerate with `python scripts/report_native_results.py --run runs/iit_6621_midterm_native --out midterm_results`.
