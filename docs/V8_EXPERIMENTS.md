# V8 experiments: the separate MIND pass

26 Nov 2026. Design and offline evidence: [V8_MIND_DEM_FEASIBILITY.md](V8_MIND_DEM_FEASIBILITY.md) §1.
Suggestion: [SUGGESTIONS.md](SUGGESTIONS.md) item 1.9.

## Result

**v8 = v6b + `hybrid.mind_pass`** (`configs/pipeline_config_v8.yaml`). Set A and Set B, seed 7, production
cascade. The held-out seeds 23–26 have **not** been run.

| Set | Run | Points / 2500 | < 200 m / 1610 | ≥ 200 m / 890 | Answered | Wrong | Mean / p95 / max time | Over 25 s |
|---|---|---|---|---|---|---|---|---|
| A | v6b | 2102 | 1212 | 890 | 211 | 0 | 10.8 / 24.4 / 25.2 s | 1 |
| A | **v8** | **2132** | 1242 | 890 | 214 | **0** | 10.6 / 24.3 / 24.6 s | 0 |
| B | v6b | 2048 | 1162 | 886 | 206 | 0 | 11.3 / 24.4 / 25.6 s | 1 |
| B | **v8** | **2082** | 1196 | 886 | 209 | **0** | 11.4 / 24.4 / 25.4 s | 1 |
| A + B | v6b | 4150 / 5000 (83.0 %) | | | 417 | 0 | | |
| A + B | **v8** | **4214 / 5000 (84.3 %)** | | | 423 | **0** | | |

**Per frame** (`dump/v8/v8_report.md`):

| Set | Frames changed | Answered by the MIND pass | Lost because v2 has no time below 200 m | Other (run-to-run noise) |
|---|---|---|---|---|
| A | 3, net +30 | `ad75bc09`, `71aa1a71`: +20, both ≤ 0.7 σ | — | `1cb2481a` +10 (v6b had a 25.2 s coarse stall on it) |
| B | 5, net +34 | `be5b8f3c`, `532d401b`, `c446cf84`: +30, all ≤ 0.7 σ | `10c35294` −6 (v6b: satwarp + v2 agreement) | `1dbf5118` +10 (a LightGlue timing flip) |

- **Attributable to v8:** +20 on Set A and +24 on Set B, so **+44 points per 500 frames**, with 0 wrong. The other
  +20 is timing noise. Few frames changed at all, so the comparison is clean.
- **The offline simulation predicted +40 / +40** at K = 1 (feasibility §1.4). The run differs on four frames:
  - `3ed64e70` (28 inliers) and `6b0a00c5` (24) came out just below the rule;
  - `21474240` reached 37 inliers, but against a rival of 19 (the rule needs 38);
  - `532d401b` passed exactly at 30 / 14, and was not in the simulation's list.

  All four near-misses were *correct* fits.
- **The wrong-answer guard works:** the Set A look-alike `ec109144` (27 inliers, 123 σ off) was declined, as designed.
- **The pass itself:**
  - it ran on 39 (A) and 46 (B) frames: every low-altitude frame still declined after the rescue;
  - mean time 2.75 / 2.83 s, max 3.58 s; the MIND search took 1.9 s on average, with the read at 0.36 s thanks to
    the prefetch;
  - on average 7.0 / 6.9 of the 7 checks were completed.
- **v2 below 200 m** was skipped (`no_time`) on 37 / 43 of those frames. This cost one agreement answer
  (`10c35294`, −6).
- **Timing:** the only frame over 25 s is `f29a841f` at 350 m (v2 post-processing, SUGGESTIONS 1.8), where the pass
  does not run. The mean time is unchanged.

**Adoption rule** (improves Set A, holds on Set B, no new wrong answers, mean time ≤ 12–15 s): **met. v8 was adopted as the current pipeline on 28 Nov 2026. By the user's decision, the held-out 500 was not run for v8.**
- The K and accept-rule settings were chosen offline on Set A (feasibility §1.4).
- Set B confirms them, with +30 from the pass and 0 wrong.

## Implementation

| What | Where |
|---|---|
| Branch `mindpass` | `src/geoloc/lg_localizer.py`: `_branch_mind`, the rule `LGLocalizer.mind_decide`, `_mind_prefetch`; inserted before `v2` in the low-altitude order |
| Extra checks | `src/geoloc/satwarp.py`: `SatWarp.check_points`, which checks in order: base at the peak, the variants at the peak, then the ±4 m shifts |
| Config | `hybrid.mind_pass` in `configs/pipeline_config_v8.yaml`; v6b has no such key, so it is unchanged |
| Tests | `tests/test_v8_mind_pass.py` (7 tests; 34 / 34 pass on CPU) |

**Behaviour:**
- **Where it runs:** below `max_alt_m` (200 m), only when no branch has accepted after satwarp, LightGlue and the
  rescue, and only when the coarse resolution is the MIND cache's 2 m. It is never used in record mode.
- **The search:** one MIND nominal-template FFT search over the whole disc (6-channel 2 m cache
  `dataset/reference_v3/mosaic_1m_mind_2m_6.*`, registered at start-up with a grid check). The top `top_k` = 1 peak
  is checked.
- **The checks:**
  1. the base query at the peak (reusing satwarp's query);
  2. upscale 1.5 at the peak;
  3. the inverted input at the peak;
  4. the base query at the four ±4 m diagonal shifts.

  They stop `end_margin_s` (0.3 s) before the deadline.
- **The rule:** the best geometry-OK MIND fit is accepted when it has ≥ 30 inliers and ≥ 2× the best geometry-OK fit
  farther than max(3 σ, 25 m). Every satwarp fit and rescue fit of the frame counts as a possible rival. The answer is
  the best fit's position, and answers are labelled `mindpass`. The pass is excluded from the agreement rule.
- **Time:**
  - the rescue stops `reserve_s` (3.5 s) before the deadline instead of v2's 2.5 s;
  - v2 runs afterwards only if ≥ 2.5 s are left (rarely);
  - a background thread pages the disc's MIND cache into the OS file cache at frame start. Without it, the read takes
    2.2 s at the end of the cascade instead of 0.4 s, and frames ran to 25.8 s in the first smoke test.

## How the run was done (pausable and resumable)

- `bash scripts/v8_ctl.sh start` launches `scripts/run_v8_queue.sh` detached (it survives the session): Set A, then
  Set B.
- `pause` kills the running frame and leaves the per-frame checkpoints in `dump/v8/v8_{A,B}.partial.jsonl`.
- `resume` continues from them. The queue always passes `--resume`; `run_bench_resume.sh` does not on its first
  attempt, which would delete a paused run's checkpoint.
- `status` shows progress.

This was tested once: a pause after 3 frames, then a resume that continued at frame 4.

**Timeline:** Set A ran 12:08–12:53 and Set B 12:53–13:41, with no crashes.

**Outputs:**
- `dump/v8/v8_{A,B}.csv` and `.log`;
- `dump/v8/v8_report.md` (`scripts/v8_report.py`);
- the smoke test `scripts/v8_smoke.py`.

## Smoke test (before the run, 6 frames with the benchmark's seed-7 offsets)

| | Result |
|---|---|
| First version (no prefetch, shifts before variants) | MIND search 3.2–4.2 s (cold read 2.2 s). `ad75bc09` got 0 checks and ended at 25.8 s |
| Final version | Search 2.0–2.4 s (read 0.4–0.55 s), pass 2.8–3.3 s, all 7 checks done, every frame ≤ 24.6 s. 4 correct `mindpass` answers; `ec109144` declined |

## Open follow-ups (not tested)

1. **K = 3.** `441ba412` and `df69fc78` (Set B) have the truth at MIND rank 2–3 and pass the rule there (probe 2).
   Each extra peak costs about 0.4 s for the base and variant checks, which means a reserve of about 4.3 s that comes
   out of the rescue's variant pass. Size it with record mode plus the simulator. **Fit on Set A only:** Set B has
   now been used to confirm K = 1.
2. **Near-miss rule.** Four correct fits came out at 24–37 inliers or a ratio just under 2×, against one wrong one at
   27 / 11. There is not enough data to move the threshold safely; leave it.
3. **v2 below 200 m.** It is now skipped on almost every declined low frame. A v2 time reserve after the pass would
   cost the pass time; on v6b's evidence it is worth about 1 agreement answer per 250 frames.
4. **Held-out 500** (seeds 23–26): not run for v8 (user, 28 Nov). Testing moves to the larger HPC dataset.
