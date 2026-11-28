# The current pipeline (v8), explained from scratch

Team brief, last updated 28 Nov 2026. v8 = v6b plus the MIND pass (section 4.7).

**Who this is for:** teammates who know the problem statement but have not followed the pipeline work. You need no other document.

**What it covers:**
- what the current pipeline (**v8**) does, step by step, and why each step exists;
- how well it works and where it still loses points;
- how we got here, and what is still open.

**Other docs:**
- **how to run it, and what each part of the repo does:** [REPO_GUIDE_AND_AGENT_CONTEXT.md](REPO_GUIDE_AND_AGENT_CONTEXT.md);
- **every open idea and decision:** [SUGGESTIONS.md](SUGGESTIONS.md).

---

## 0. In short

**What it does.**
1. It turns each thermal frame into a north-up "mini map", using the altitude and attitude in the metadata.
2. It searches that map against the whole 5 km disc around the prior, which gives a list of candidate positions.
3. Up to five independent checks then try to confirm one candidate. We answer only when a check is confident; otherwise we return `no_match`.

**How well it works.** The dev set is 500 frames at 100–351 m, all daytime; times are on a laptop RTX 3050.

| | Points | % of 5000 | Wrong answers (−20) | Mean time per frame |
|---|---|---|---|---|
| Midterm submission (10 Nov) | 2990 | 59.8 % | 5 | 9.7 s |
| v6b: tuning sets A + B | 4150 | 83.0 % | 0 | 11.1 s |
| v6b: held-out run | 4024 | 80.5 % | 2 | 11.1 s |
| **v8 (current): tuning sets A + B** | **4214** | **84.3 %** | **0** | **11.0 s** |
| v8: held-out run | not run (user's decision, 28 Nov) | | | |

The last held-out figure is v6b's 4024 (80.5 %). Further testing moves to a larger dataset on the HPC.

**Where it lives.**
- config: `configs/pipeline_config_v8.yaml`;
- branch: `pipeline-v3`;
- v8 differs from v6b (commit `f4ede60`) by one config block, `hybrid.mind_pass`. Without it the code behaves exactly as v6b.

**Status (28 Nov).** v8 adopted. The v7 round of no-training experiments found nothing; v8's MIND pass (section 4.7) gained +30 / +34 points on Set A / B. The next phase is fine-tuning (section 9).

**Not packaged yet.** The competition container in `deploy/` still runs the **midterm** pipeline. Packaging v8 is a separate task before the final.

---

## 1. The problem, in the terms the pipeline uses

**Input.** Each query is one 16-bit thermal frame (320 × 256 px) plus metadata:
- altitude;
- yaw, pitch and roll;
- camera intrinsics and lens distortion;
- a position prior that can be **up to 5 km** from the truth.

**Output.** The latitude and longitude of the point directly below the drone (the nadir), or `no_match`.

**Time.** We give ourselves **25 s per frame**. The competition limit is 30 s, so we keep a margin.

**Scoring.** Errors are measured in **σ**, a unit that grows with altitude: about 8.1 m at 100 m and 9.6 m at 350 m.

| Error | Points |
|---|---|
| ≤ 1 σ | +10 |
| ≤ 2 σ | +6 |
| ≤ 4 σ | +3 |
| 4–8 σ | 0 |
| > 8 σ (a wrong answer) | **−20** |
| `no_match` | 0 |

**One wrong answer cancels two perfect ones.** This shapes the whole design:
- every answer must be **verified**, not just found;
- declining is a normal result, not a failure.

**The dev data we have:**
- 500 daytime frames at 100–351 m, near Dahisar / Shilphata (Thane);
- one satellite mosaic of about 24 × 37 km over flat coastal terrain.

The final evaluation is wider (section 8).

---

## 2. The key idea

The metadata already tells us the camera's altitude and orientation. Projecting the thermal frame onto the ground therefore gives it **the same scale and the same north-up orientation as the satellite map**. The only big unknown left is *where* it sits: a 2-D shift inside the 5 km disc.

So the pipeline has two halves:

1. **Search (retrieval).** Slide the frame over the whole disc and list the places where it fits best.
   - The search is exhaustive, so the true place is never skipped.
   - It can, however, be outscored by look-alike places: fields, roads and rooftops repeat.
2. **Check (pinpointing).** Take the candidates one by one and look for hard geometric evidence. Many keypoints must agree on a single, plausible transform. That gives the exact position, or a refusal.

Thermal and daylight-satellite images look very different: a road can be bright in one and dark in the other. Every step therefore compares **structure** (edges, shapes, layout), never raw brightness.

---

## 3. Before the competition: preparing the map (offline, once)

The organisers release the satellite map 24–48 h before the final. One command (`scripts/geolocate.py prepare`) builds everything automatically. Nothing depends on the test frames.

| What is built | Why |
|---|---|
| 1 m mosaic: all satellite rasters merged into one UTM grid | the coarse search and the LightGlue tiles read it |
| 0.5 m mosaic | satwarp renders it into the camera view (section 4.4) |
| CFOG descriptor cache at 2 m (plus 4, 8 and 16 m for high altitude) | lets the coarse search correlate the whole disc in about 2–4 s |
| MIND descriptor cache at 2 m (6 channels) | the MIND pass searches the whole disc with it (section 4.7) |
| Swin-Tiny and DINOv2 "window" descriptors (squares of 150–590 m) | neural similarity used to re-order candidates |
| 800 m tile grid | the LightGlue tile branch |

On the laptop it takes about 45–60 min for the dev map.

---

## 4. One frame, step by step

```
frame + metadata
  │
  ├─ 4.1 Prepare          normalise, undistort, project north-up onto the ground
  ├─ 4.2 Coarse search    CFOG + FFT over the whole 5 km disc → up to 300 peaks
  ├─ 4.3 Candidate list   re-order the peaks with Swin + DINOv2 similarity → up to 100 candidates
  │
  ├─ 4.4 satwarp          render the satellite at each candidate, match keypoints  (≤ 12 s)   ─┐
  ├─ 4.5 LightGlue tiles  second matcher on 10 map tiles                           (needs 8 s) │
  ├─ 4.6 satwarp rescue   re-check near-misses with small shifts and other inputs  (≤ 4.5 s)   │ stop at the
  ├─ 4.7 MIND pass        below 200 m: MIND search + satwarp at its top peak       (≈ 3 s)     │ first branch
  ├─ 4.8 v2               fine CFOG correlation, the last fallback                 (≥ 2.5 s)  ─┘ that accepts
  │
  └─ 4.9 Decide           an answer from the first confident branch, or two branches agreeing, else no_match
```

All of it runs inside one 25 s clock. A branch is skipped when too little time is left for it.

### 4.1 Prepare the frame

1. **Normalise** the 16-bit thermal values robustly to 8 bits.
2. **Undistort** the lens, using the supplied intrinsics.
3. **Project to the ground.** Each pixel's viewing ray is rotated by yaw, pitch and roll (and the −90° camera mount from the problem statement) and intersected with flat ground at the given altitude. This gives one pixel-to-ground mapping (a homography).
4. **Calibration correction.** Boresight and lever arm are not supplied, so we estimated small fixed corrections once from the dev flights (`weights/camera_calibration.json`):
   - altitude scale ×1.05;
   - yaw −1°;
   - pitch +0.31°;
   - roll −0.95°.
5. **Warp** the frame onto a north-up ground grid. It now looks like a small patch of map. The footprint is about 1.6 × the altitude, so about 160 × 130 m at 100 m.

### 4.2 Coarse search: where could this patch be?

- **Descriptor: CFOG** (channel features of oriented gradients). For each pixel it records how strong the edges are in 9 directions.
  - It uses the absolute edge strength, so it does not care whether a road is hot or cold. Only its outline counts.
- **Search:** one normalised cross-correlation of the frame's CFOG against the entire disc (5 km + 150 m margin) at 2 m/px. It is done with FFTs on the GPU and scores *every* position in the disc in a few seconds.
- **Yaw templates (below 200 m).** The metadata heading is often a few degrees off, and a 2° error costs about 10 % of the correlation score. Below 200 m we therefore also search with the frame rotated −4° and +4°, and merge the results.
- **Output:** the best well-separated peaks: 300 at low altitude, 60 at high altitude.

### 4.3 Candidate list: which peaks to check first?

Checking a candidate costs about 0.13 s, and at low altitude the true place is often not the top CFOG peak. So a small logistic model (the *re-ranker*) re-orders the peaks, combining three scores:
- the CFOG score;
- how similar the area looks to a **Swin-Tiny** network descriptor;
- how similar it looks to a **DINOv2** network descriptor.

Both networks are pretrained and used as-is, with no training on our data. A few top Swin windows are mixed in as extra candidates (one per 8 list slots).

The list holds up to 100 candidates below 200 m and 40 above.

### 4.4 satwarp: the main checker

**Why it exists.** At low altitude, perspective and tilt are strong, so the flattened frame from 4.1 is distorted. satwarp turns the comparison round: it **renders the satellite map as the drone's camera would have seen it** from each candidate position, and compares image to image.

For each candidate, in list order:
1. **Render** the 0.5 m satellite map through a virtual copy of the real camera (same altitude and attitude), placed at the candidate.
2. **Match keypoints** between the render and the thermal frame:
   - **SuperPoint** finds 1024 keypoints per image, at 2× upscale;
   - **MINIMA-LightGlue**, a matcher trained for matching across image types, pairs them up.
3. **Fit a transform** with RANSAC: a similarity transform (shift, rotation, scale) in ground metres. Matches that agree with it are **inliers**, and the inlier count is our evidence.
   - The fit is *geometry-OK* only if scale is 0.8–1.25 and rotation is within ±10°. The metadata is good enough that a real fit should be close to identity.
   - The fitted shift corrects the candidate to the exact position.

**Accept rule.** The best geometry-OK fit is accepted if both hold:
- it has **≥ 25 inliers**;
- it has **≥ 1.5 × the inliers of the best fit somewhere else** (the *rival*). The answer must be a clear winner, not one of two look-alikes.

**Dominant-fit rule (new in v6).** A fit that fails *only* the rotation check is also accepted when all of these hold:
- its rotation is ≤ 20°;
- it has ≥ 60 inliers;
- it has ≥ 4 × every geometry-OK fit elsewhere.

These are real matches whose heading metadata was off by more than 10°.

**Stopping.**
- It stops early when a fit is clearly strong: ≥ 40 inliers after ≥ 10 candidates.
- It always stops at **12 s**, so the other branches keep their time.

satwarp gives most of our answers, at every altitude.

### 4.5 LightGlue tile branch: a second opinion

- **What it is:** the team's own fine-matching code (`src/geoloc/lg_fine/`). It runs SuperPoint + LightGlue between the flattened frame and **10 map tiles of 800 m**, taken in satwarp's candidate order.
- **Gate:** a logistic model (the *gate*) looks at the fit's statistics (inliers, coverage, residuals, tile rank and so on) and accepts only above a confidence of 0.92.
- **Time:** it needs at least 8 s left to start. In practice it starts with about 8.7 s and finishes in about 3 s.
- **When it matters:** it catches frames where the satwarp render did not line up.

### 4.6 satwarp rescue: re-check the near-misses

It runs only if nothing has been accepted yet, after LightGlue. It has two parts.

1. **Shift pass.** A fit can jump from about 3 to about 60 inliers when the render moves by just 4 m. So the 3 strongest satwarp fits are re-checked with the render shifted by ±4 m in four diagonal directions (at most 2.5 s).
2. **Variant pass (new in v6).** The first 5 candidates in the list are re-checked with two other versions of the thermal image (at most 2 s more):
   - **inverted** (hot ↔ cold), because some materials flip contrast between thermal and daylight;
   - **upscaled 1.5×** instead of 2×.

All new fits are added to the pool, and the accept rule from 4.4 is applied again.

### 4.7 MIND pass (new in v8, below 200 m only)

**Why it exists.** MIND is a self-similarity descriptor: each pixel describes how its neighbourhood resembles nearby
patches, rather than raw edges. For thermal against satellite below 200 m, it puts the true place first far more
often than CFOG: rank-1 recall is 45–50 % for MIND against 9–13 % for CFOG. But mixing MIND's peaks into satwarp's list
(tried in v5) lost points: it took satwarp's time and pushed out deep CFOG candidates. So v8 keeps MIND **separate** and
uses it only as a last chance.

**When it runs:** below 200 m, only if nothing has been accepted after satwarp, LightGlue and the rescue. It takes v2's
place there, because v2 had answered none of those frames.

**What it does:**
1. **Search:** one MIND FFT search over the whole 5 km disc (2 m cache, about 2 s). A background thread pre-loads
   the cache from disk at the start of the frame, so the search does not wait for a cold read.
2. **Check:** satwarp at MIND's **top peak**, with 7 checks in this order:
   - the normal input;
   - upscale 1.5;
   - the inverted input;
   - the normal input shifted by ±4 m on the four diagonals.

   The checks stop 0.3 s before the deadline.
3. **Accept:** only with **≥ 30 inliers and ≥ 2× the best fit anywhere else**, counting every satwarp and rescue fit
   of the frame. This is stricter than satwarp's 25 / 1.5×, because MIND's top peak is sometimes a convincing
   look-alike: one wrong answer at 28 inliers in testing.
   - The MIND pass never answers through the agreement rule.

**Cost:** about 3 s on the frames where it runs (the hard ones). Because of it, the rescue stops 3.5 s before the
deadline instead of 2.5 s. Mean time is unchanged.

**Effect on Set A / B:**
- 5 new correct answers (+50 points), 0 wrong;
- 1 frame lost an answer that v6b got from satwarp agreeing with v2 (−6).

### 4.8 v2: the last fallback

- **What it does:** a finer CFOG correlation around the best peaks. It tries small yaw and scale changes and has its own logistic gate.
- **Why it is restricted:** it is the branch most fooled by repetitive terrain. 4 of the 5 midterm wrong answers came from v2 alone. It may therefore answer alone only:
  - within the altitude range its gate was fitted on (≤ 370 m after calibration);
  - and only if satwarp has no strong fit (≥ 15 inliers) somewhere else.
- **Time:** it keeps at least 2.5 s and its search loop ends 1.5 s before the deadline. Below 200 m (v8) it runs
  only if time is left after the MIND pass, which is rare.

### 4.9 Decide

- **First confident branch wins**, and later branches are not run.
- **Agreement rule:** if no branch is confident, but two branches put the drone within max(3σ, 25 m) of each other, we answer. Two independent methods agreeing is strong evidence.
- **Otherwise `no_match`.** The best guess is logged but not returned.
- **Output:** the nadir is converted from UTM to WGS-84 latitude and longitude, with a confidence in [0, 1].

**A hard frame below 200 m** (one where nothing is accepted early) uses the 25 s like this:

```
0 s     4 s                         16 s          ~19 s     21.5 s          25 s
|coarse | satwarp (up to 12 s cap)   | LightGlue   | rescue + | MIND pass     |
        |                            | (needs 8 s) | variants | (search + 7   |
        |                            |             |          |  checks ≈ 3 s)|
```

Above 200 m the MIND pass does not run, and v2 keeps its 2.5 s at the end as in v6b.

Easy frames stop after satwarp: the median time is about 6 s.

---

## 5. Why it is built this way (design rules)

1. **Search everything, then verify.** A learned retrieval network could skip the true place; an exhaustive correlation cannot. The cost is many look-alike candidates, and verification handles those.
2. **Independent checkers in a cascade.** satwarp, LightGlue and v2 fail on different frames. Running them in order gives each frame several chances within the budget.
3. **Every acceptance demands a clear winner.** That means either an inlier ratio over the rival, or a gate fitted to maximise *points* with the −20 built in. That is why the pipeline has had **0 wrong answers on the 500 tuning frames** since v5b.
4. **Every change sits behind a config switch** whose default reproduces the previous version. Any older version can be re-run and compared frame by frame.

---

## 6. How we got here

| Version | Main change | Held-out 500 | Wrong |
|---|---|---|---|
| Midterm (10 Nov) | coarse search plus three checkers; satwarp only below 200 m | 2990 (59.8 %) | 5 |
| v3 | deeper candidate list (300 peaks, up to 100 checked); satwarp at every altitude; v2 restricted | 3502 (70.0 %) | 3 |
| v4 | yaw templates (−4°, 0°, +4°) in the coarse search; Swin + DINOv2 re-ranker | 3592 (71.8 %) | 2 |
| v5b | matcher always runs all layers (more stable fits); LightGlue looks at satwarp's best tiles; rescue (shift pass) | 3984 (79.7 %) | 2 |
| v6b | rescue variant pass (inverted / 1.5× upscale); dominant-fit rule; v2 timing reserve | 4024 (80.5 %) | 2 |
| v7 (no change adopted) | timing fixes (score-neutral); repeatability check; three ideas sized and dropped | — | — |
| **v8** | separate MIND pass below 200 m (section 4.7) | not run; Set A + B 4214 vs 4150 | 0 on A + B |

Ideas that were tested and **rejected** are kept on record so they are not retried blindly. Examples:
- other cross-modal matchers (LoFTR / XoFTR variants, and the RoMa matchers from a teammate's benchmark) found too few
  correct matches on our data;
- MIND peaks mixed into satwarp's candidate list lost points (v5m); kept separate, as the v8 MIND pass, they gain;
- 2048 keypoints gave the only wrong answer;
- a wider yaw grid would add 1–2 frames at most, for 2 s more per frame.

The full list is in [SUGGESTIONS.md](SUGGESTIONS.md), section 4.

A teammate's fine-tuned Swin retriever (`swin_retriever_infonce_update/`) is **parked**: it was probably trained on our own dev images, so it cannot be evaluated fairly yet. See `docs/V7_EXPERIMENTS.md` section 2.

---

## 7. Results of v8 (and v6b)

**Tuning sets** (Set A + Set B, 500 frames, prior offsets from seed 7):

| | Set A | Set B | Total |
|---|---|---|---|
| v5b | 2042 / 2500 | 2038 / 2500 | 4080 / 5000 (81.6 %) |
| v6b | 2102 / 2500 | 2048 / 2500 | 4150 / 5000 (83.0 %), 0 wrong |
| **v8** | **2132 / 2500** | **2082 / 2500** | **4214 / 5000 (84.3 %)**, 0 wrong |

**v8 against v6b, frame by frame:**
- 5 new correct answers from the MIND pass (+50);
- 1 frame lost a v2 agreement answer (−6);
- 2 frames gained from ordinary run-to-run timing noise (+20).
- Details are in [V8_EXPERIMENTS.md](V8_EXPERIMENTS.md).

**v8 time per frame:** mean 10.6 / 11.4 s (A / B), the same as v6b; max 25.4 s (a 350 m frame where v2's post-processing overruns; the MIND pass does not run there; SUGGESTIONS 1.8).

**The held-out 500 was not run for v8** (user's decision, 28 Nov); testing continues on a larger dataset on the HPC.
The figures below are v6b's.

**v6b time per frame:** mean 11.1 s, median 6.1 s, 90 % of frames within 24.2 s, max 25.6 s.

**v6b held-out 500** (the same frames with new prior offsets, seeds 23–26; never used to choose anything): **4024 / 5000 (80.5 %)**, against 3984 for v5b.
- Frame by frame: 8 better (all new satwarp answers), 4 worse.
- The 2 wrong answers are the same frames and answers as in v5b; v6 added none.
- Mean 11.1 s, median 6.1 s, max 24.8 s; no frame over 25 s.
- The held-out score is lower than the tuning sets for two reasons: settings were chosen on Set A, which makes A slightly optimistic, and different prior offsets make some frames harder or easier. The held-out number is the one to quote.

**Run-to-run variation.** Two runs of the *same* pipeline differ by about ±10–20 points per 250 frames. The matchers themselves are deterministic (checked in v7); the variation comes from timing at the hard limits:
- LightGlue's 8 s minimum;
- satwarp's 12 s cap;
- LightGlue's short proposal stage.

A small change, such as 1–2 frames, cannot be seen by comparing two normal runs. Such comparisons use the record mode described in the repo guide.

**Where points are still lost.** Almost all losses are below 200 m; above 200 m the pipeline is nearly perfect on the dev data. Counts are frames per 250, measured on v5b just before v6:

| Cause | Set A | Set B |
|---|---|---|
| Retrieval: the true place is not among the 300 coarse peaks | 20 | 18 |
| Retrieval: in the peaks but not reached by satwarp | 3 | 2 |
| Pinpointing: the true place was checked, but it gave 0–4 inliers | 14 | 16 |
| Pinpointing: the true place was checked, 5–14 inliers | 7 | 6 |
| Pinpointing: ≥ 15 inliers at the true place, still declined | 1 | 3 |

Both big rows need learning:
- the CFOG descriptor does not see the truth in about 20 frames per set;
- the matcher finds too few points at the truth in about 20 more.

The tweaks that need no training are used up (v7).

---

## 8. What is not covered yet

The final evaluation is wider than our dev data:

| | Dev data (what we measured) | Final evaluation |
|---|---|---|
| Altitude | 100–351 m | 100–3000 m |
| Time of day | day | day and night |
| Map | about 24 × 37 km | about 100 × 100 km |
| Hardware | RTX 3050 laptop GPU | Jetson Orin NX at 15 W |

The code already scales to high altitude:
- map pyramids and CFOG caches at 4, 8 and 16 m;
- the gates' inputs are clamped so they never extrapolate.

But none of this is **measured** above 351 m, at night, or on the Jetson. These are the open coverage items in [SUGGESTIONS.md](SUGGESTIONS.md), section 3. Packaging v8 into the container (`deploy/`) is also still to do.

---

## 9. What comes next: fine-tuning

The plan is to fine-tune the matcher (SuperPoint + MINIMA-LightGlue) on thermal frames paired with satellite renders, and possibly the coarse descriptor. Two things must be agreed first:

1. **Training images.** Set A, Set B and the held-out run all use **the same 500 images**; only the prior offsets differ. Training on any of them makes every later score look better than it is. We need either images outside the 500, or a split by image (for example train on Set A images, evaluate on Set B images only).
2. **How to compare versions.** Use record-mode runs, which are deterministic, plus the budget simulator. Comparing two normal runs does not work, because they differ by ±10–20 points from timing alone. The simulator needs the v6 rescue added first (SUGGESTIONS.md item 1.7).

---

## 10. How we evaluate (rules everyone should follow)

- **Set A** (even rows of the 500, seed 7) is for fitting and choosing settings.
- **Set B** (odd rows, seed 7) only confirms.
- **The held-out run** uses all 500 frames with seeds 23–26.
  - It is run only for a final figure, and **nothing is ever chosen from it**; choosing from it would make the number optimistic.
  - It has been run 5 times so far, once per version.
- **Keep a change only if** it improves Set A and holds on Set B with no new wrong answers, and the mean time stays within 12–15 s.
- **One GPU job at a time:** the laptop card has 4 GB.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| σ (sigma) | The scoring unit for position error; it grows with altitude (about 8 m at 100 m). |
| nadir | The ground point directly below the drone. This is what we report. |
| prior | The approximate position in the metadata, up to 5 km off. |
| footprint | The ground area the frame covers (about 1.6 × altitude in width). |
| orthorectify / project | Warp the frame onto a flat north-up ground grid, using the altitude and attitude. |
| CFOG | Edge-direction descriptor that ignores whether an edge is bright or dark. Used for the coarse search and v2. |
| MIND | Self-similarity descriptor: how each pixel's neighbourhood resembles nearby patches. Finds the true place first more often than CFOG below 200 m; used by the v8 MIND pass. |
| FFT correlation | A fast way to score a template at every position of a large map at once. |
| peak / candidate | A possible drone position from the coarse search. |
| re-ranker | The small logistic model that orders candidates using CFOG, Swin and DINOv2 scores. |
| render | The satellite map drawn as the drone's camera would see it from a candidate position. |
| SuperPoint / LightGlue | A keypoint detector, and a neural matcher that pairs keypoints between two images. MINIMA-LightGlue is trained for different image types. |
| RANSAC | Fits a transform while ignoring wrong matches. |
| inliers | Matches that agree with one RANSAC fit. More inliers means more evidence. |
| rival | The best inlier count at a *different* place. The 1.5× rule demands a clear winner over it. |
| gate | A small logistic model that turns a branch's fit statistics into accept or decline. It is fitted to maximise points, with −20 included. |
| cascade | The branches run in a fixed order; the first confident one answers. |
| retrieval vs pinpointing | Retrieval means getting the true place into the candidate list. Pinpointing means confirming it with an accurate answer. |
| record mode | A benchmark mode where every branch runs on every frame with fixed budgets. It is deterministic, and is used to compare versions. |
| Set A / Set B / held-out | The fitting set, the confirmation set, and the final-figure run. All use the same 500 images, with different prior offsets. |
