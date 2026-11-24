# Pipeline v5, explained (team brief, 23 Nov 2026)

> **Superseded:** the current pipeline (v6b) is explained in [CURRENT_PIPELINE.md](CURRENT_PIPELINE.md). The repo guide and AI-agent context are in [REPO_GUIDE_AND_AGENT_CONTEXT.md](REPO_GUIDE_AND_AGENT_CONTEXT.md).

v5 is the v4 pipeline with a better final checking step. The way it searches for candidate locations is unchanged; it is now much better at confirming the right location once that location is among the candidates.

| Held-out 500 frames | Points | Wrong answers | Time (mean / max) |
|---|---|---|---|
| Midterm | 2990 / 5000 (59.8 %) | 5 | 9.7 / 23.4 s |
| v4 | 3592 / 5000 (71.8 %) | 2 | 11.1 / 28.0 s |
| **v5b (current)** | **3984 / 5000 (79.7 %)** | **2** | **10.9 / 25.3 s** |

"v5b" is the final v5 configuration, `configs/pipeline_config_v5.yaml`. The "b" is explained in change 5 below. For the full technical reference see [PIPELINE_V5.md](PIPELINE_V5.md); every number is in [V5_RESULTS.md](V5_RESULTS.md).

---

## 1. The task and how it is scored

Each test case is one thermal frame from the drone plus its metadata:
- a position prior that can be up to 5 km off;
- the altitude (100–351 m in our dev data);
- the camera attitude.

We must return the latitude and longitude of the point directly below the drone, or decline, within **25 s per frame**.

Errors are measured in units of **σ**, which grows with altitude: about 8.1 m at 100 m and 9.6 m at 350 m.

| Error of the answer | Points |
|---|---|
| ≤ 1 σ | +10 |
| ≤ 2 σ | +6 |
| ≤ 4 σ | +3 |
| 4–8 σ | 0 |
| > 8 σ (a wrong answer) | −20 |
| declined (`no_match`) | 0 |

One wrong answer wipes out two perfect ones. That is why every stage below either proves its answer or stays quiet.

---

## 2. How one frame is located

The steps run in this order on every frame. The steps marked **[v5]** changed in v5; everything else is exactly as in v4.

1. **Prepare the frame.** Normalise the thermal image, remove lens distortion, and use altitude and attitude to warp it north-up, so it looks like a small patch of map.

2. **Coarse search over the 5 km disc.** Slide that patch over the whole search area of the satellite map using FFT correlation.
   - Thermal and daylight images look nothing alike, so we compare *edge-orientation patterns* (the CFOG descriptor) instead of pixel values.
   - Below 200 m we also try the frame rotated by −4° and +4°, because the metadata heading is often a few degrees off.
   - Output: up to 300 peaks, in about 4 s below 200 m.

3. **Build the candidate list.** A small logistic model re-orders the peaks. It combines the CFOG score with how similar each area looks to two neural image descriptors (Swin and DINOv2). The list holds at most 100 candidates below 200 m and 40 above.

4. **satwarp, the main checker [v5: LightGlue early exit off].** For each candidate, in list order:
   - render the 0.5 m satellite map as the camera would see it from that position;
   - find matching keypoints between the render and the thermal frame (SuperPoint + LightGlue);
   - fit a transform with RANSAC. Matches that agree with the fit are *inliers*.

   satwarp **accepts** when the best fit has at least 25 inliers and at least 1.5× as many as the best fit somewhere else (the *rival*). It stops early when a fit is clearly strong, with a hard cap of 12 s.

5. **LightGlue tile branch [v5: new tile order, refitted gate].** A second, independent matcher compares the frame against ten 800 m map tiles. A logistic *gate* decides whether its fit is trustworthy. It needs at least 8 s left on the clock to start.

6. **satwarp rescue [v5: new].** If satwarp declined, its 3 strongest fits are checked again with the render moved 4 m diagonally in four directions (12 extra checks). The same 25-inlier / 1.5× rule is then applied to all fits. The rescue takes at most 2.5 s and always leaves v2 its 1.5 s.

7. **v2 fallback.** A finer CFOG correlation around the best 60 peaks, with its own gate. It may answer alone only in the altitude range it was trained on, and only if satwarp did not find a strong fit somewhere else.

8. **Answer or decline.** The first branch whose rule or gate accepts gives the answer. If none accepts but two branches land within about 25 m of each other, the higher-priority one answers. Otherwise we decline.

```
frame ─► prepare ─► coarse search ─► candidate list ─► satwarp ─► LightGlue ─► rescue ─► v2 ─► answer / no_match
                     (5 km disc)      (≤100 / ≤40)     (≤12 s)    (needs 8 s)  (≤2.5 s)
                                                       └─ the first accepted answer stops the cascade ─┘
```

---

## 3. What v5 changed, and why

Where v4 lost its points below 200 m on the held-out set:

| Loss | Points | Meaning |
|---|---|---|
| Pinpointing | 868 | the right place was in satwarp's list and was checked, but no answer was given |
| Retrieval | 480 | the right place never made the list |

So v5 left the search alone and worked on the checking.

### Change 1: LightGlue early exit turned off

- **Problem:** by default the LightGlue matcher stops after fewer layers when it thinks it is confident. On hard thermal frames, moving the render just 4 m could flip a fit between about 60 inliers and about 3, so the right place was sometimes rejected through bad luck.
- **Change:** `hybrid.lightglue_depth_confidence: -1` makes LightGlue always run all its layers. satwarp and the tile branch share this matcher, so both change.
- **Evidence:** on 88 frames v4 had declined, 12 became correct acceptances (3 before), with no wrong place gaining enough inliers. The cost per check went from 130 to 136 ms.

### Change 2: LightGlue looks at the tiles satwarp ranks first

- **Problem:** the tile branch ranked its 10 tiles from the raw CFOG peak order, which ignores the re-ranker. Below 200 m the right tile was among its 10 only 37 % of the time.
- **Change:** `hybrid.lg_tile_source: verifier_order` takes the tiles in the order of satwarp's candidate list.
- **Evidence:** the right tile is now among the 10 in 70–73 % of frames below 200 m, and in 51–56 % of the frames satwarp declines (12 % before).

### Change 3: LightGlue gate refitted

- **Why:** changes 1 and 2 shift what LightGlue's fits look like, so its acceptance model was refitted on Set A: `weights/confidence_model_dense_lg_v5.json`, threshold 0.92.
- **Effect:** neutral on Set A. It is behind one of the two held-out wrong answers (section 6).

### Change 4: the satwarp rescue

- **Problem:** the same sensitivity to where the render is centred. A near-miss fit at the right place can become a clear win a few metres away.
- **Change:** when satwarp declines, its 3 strongest fits are checked again at ±4 m offsets and the decision is taken again (`hybrid.satwarp.rescue`).
- **Evidence:**
  - Set A: the rescue ran on 66 frames and gave 14 new acceptances, all correct (+73 points).
  - Held-out 500: it ran on 120 frames; on 22 of them satwarp's final answer was a match, 1 of which was wrong.

### Change 5: the rescue runs after LightGlue (the "b" in v5b)

- **Problem:** the first v5 run did the rescue straight after satwarp. On hard frames satwarp uses its full 12 s, so the rescue pushed the time left below LightGlue's 8 s minimum. LightGlue was then skipped on 52 Set B frames, and frames it used to answer were lost.
- **Change:** `rescue.after: "lg"` gives the order satwarp → LightGlue → rescue → v2. The rescue uses whatever time is left, up to 2.5 s.
- **Evidence:** Set B went from 1958 to 2038 points, with 8 frames improved, none worse and 0 wrong.

Where the time goes on a hard frame below 200 m (illustrative timings from the logged runs):

```
time (s)          0    4.3                    16.3       18.3      21.0                  25
first v5 run      |coarse|  satwarp (12 s cap)  | rescue | v2 ...  |   LightGlue SKIPPED (6.7 s left < 8 s)

time (s)          0    4.3                    16.3       19.8   21.3      23.8           25
v5b               |coarse|  satwarp (12 s cap)  | LightGlue | rescue | v2  |
```

### One defensive fix

`SatWarp.run` now clears the image it keeps for the rescue at the start of every frame, so a rescue can never re-check the previous frame's image. This never happened in any run.

---

## 4. Results

| Version | Set A (fit) | Set B (confirm) | Held-out 500 | Wrong on held-out |
|---|---|---|---|---|
| midterm | — | 1568 / 2500 | 2990 / 5000 | 5 |
| v4 | — | 1852 / 2500 | 3592 / 5000 | 2 |
| v5 (first run) | — | 1958 / 2500 | not run | — |
| **v5b** | **2042 / 2500** | **2038 / 2500** | **3984 / 5000** | **2** |

Where the 5000 held-out points go:

| | Earned | Lost to pinpointing | Lost to retrieval |
|---|---|---|---|
| v4 | 3592 | 928 | 480 |
| **v5b** | **3984** | **536** | **480** |

By altitude (held-out):

| Band | Frames | v4 | v5b |
|---|---|---|---|
| 0–120 m | 147 | 756 / 1470 | 910 / 1470 |
| 120–160 m | 165 | 1016 / 1650 | 1198 / 1650 |
| 160–200 m | 10 | 100 / 100 | 100 / 100 |
| 200–250 m | 21 | 210 / 210 | 210 / 210 |
| 250–400 m | 157 | 1510 / 1570 | 1566 / 1570 |

- **Retrieval loss is unchanged (480 in both),** as intended. The whole gain is in confirming the right place.
- **Below 200 m,** the share of frames that are answered when the right place was checked rose from 68.6 % to 83.2 %.
- **Frame by frame against v4:** 43 better and 5 worse. Of the 5, 3 dropped from 10 to 6 points on borderline errors, and 2 are new wrong answers.
- **v4's two wrong answers** (v2 answering alone at 350 m) are now correct.
- **The gain held up on unseen data:** +7.4 percentage points over v4 on Set B and +7.8 on the held-out 500.

---

## 5. Tried and not adopted

- **Detector-free cross-modal matchers (MINIMA-LoFTR, MINIMA-XoFTR).** They are built for matching across image types, but on our thermal frames against satellite renders they found almost nothing: a median of 3–4 inliers on frames that SuperPoint + LightGlue matches with about 65. The code is kept behind a config key and is off.
- **MIND descriptor for the coarse search.** MIND compares local self-similarity instead of edge orientation, and it is a much better coarse search below 200 m: the right place is the top peak 45–50 % of the time, against 9–13 % for CFOG.
  - Mixing its peaks into satwarp's list still scored lower end to end: 2006 vs 2042 on Set A (with 1 wrong answer) and 2008 vs 2038 on Set B.
  - satwarp often still could not confirm the right place, even at the top of the list. **The matcher at the right place is now the limit, not the search.**
  - MIND stays in the code, off, for when the checker improves.

---

## 6. Open issues

**Two wrong answers on the held-out 500.** Both are new, both are below 200 m, and in each there was strong evidence at the right place that should have blocked the answer:
- At 109 m, the LightGlue branch was accepted 6.3 km off with 13 inliers, while satwarp had 20 inliers at the true position.
- At 150 m, the rescue accepted a fit 7.2 km off with exactly 25 inliers, while LightGlue's rejected fit was 2 m from the truth.

A "contradiction veto" already exists for v2. Extending it to LightGlue and rescue answers is the next candidate rule. It must be tuned on Set A and confirmed on Set B, never on these two frames.

**Slight overruns at 350 m.** When satwarp, LightGlue and the rescue all run, v2 can finish 0.06–0.3 s past 25 s (2 held-out frames). Two possible fixes:
- give v2 an earlier deadline. This is the candidate fix.
- Putting v2 before LightGlue above 200 m looked like a fix but is wrong. LightGlue still answers about one frame per set at 350 m, always correctly. More importantly, the two 350 m frames where v2 alone gave a wrong answer in v4 are answered correctly in v5b by the rescue, which runs after LightGlue. Putting v2 first would hand those frames back to v2.

**Still not tested** (needs hardware or data we do not have):
- Jetson Orin NX timing;
- height above ground from a DEM;
- frames above 351 m or at night;
- preprocessing for a 100 × 100 km map.

---

## 7. Working with it

- **Config:** `configs/pipeline_config_v5.yaml`. Every v5 change is a config key whose default reproduces v4, so `configs/pipeline_config_v4.yaml` still runs v4 unchanged.
- **Docs:**
  - [RUN_PIPELINE_V5.md](RUN_PIPELINE_V5.md): how to set up, run and evaluate it;
  - [PIPELINE_V5.md](PIPELINE_V5.md): technical reference;
  - [V5_RESULTS.md](V5_RESULTS.md): all numbers;
  - [V5_EXPERIMENTS.md](V5_EXPERIMENTS.md): time-stamped log of what was tried.
- **Safe points:** git tags `midterm-hybrid` and `v4-baseline`, plus a file copy in `backup/v4_baseline/`.
- **Evaluation rules:**
  - Fit on Set A (even rows, seed 7) and confirm on Set B (odd rows, seed 7).
  - Never choose anything using the held-out seeds 23–26; they have been used four times already.
  - Run one GPU job at a time (4 GB card).

```bash
# held-out 500 (~1 h 35 min on the RTX 3050)
CFG=configs/pipeline_config_v5.yaml OUT=v5b_final bash scripts/run_v3_final.sh
# compare two runs, and split losses into retrieval vs pinpointing
python scripts/compare_runs.py --old dump/v5/v4_final_all.csv --new dump/v5/v5b_final_all.csv --labels v4 v5b
python scripts/stage_report.py --runs v4=dump/v5/v4_final_all.csv v5b=dump/v5/v5b_final_all.csv
```

---

## 8. Glossary

| Term | Meaning |
|---|---|
| σ (sigma) | The scoring unit for position error. It grows with altitude (about 8 m at 100 m). |
| candidate / peak | A possible drone position from the coarse search. |
| render | The satellite map redrawn as the drone's camera would see it from a candidate position. |
| inliers | Keypoint matches that agree with one geometric fit. More inliers means more evidence. |
| rival | The best inlier count at a *different* place. The 1.5× rule demands a clear winner. |
| gate | A small logistic model that turns a branch's fit statistics into accept or decline. |
| early exit | LightGlue's option to stop after fewer layers when it is confident. v5 turns it off. |
| CFOG / MIND | Hand-made descriptors that compare structure rather than brightness, so thermal and daylight images can be matched. |
| retrieval vs pinpointing | Retrieval means getting the right place into the candidate list; pinpointing means confirming it with an answer within 1 σ. |
| Set A / Set B / held-out | Fit set, confirmation set, and the 500 frames with new position offsets used only for the final figure. |

Branch `pipeline-v3`; held-out run at commit `bbc2e42`. Timings are from the laptop (RTX 3050 4 GB).
