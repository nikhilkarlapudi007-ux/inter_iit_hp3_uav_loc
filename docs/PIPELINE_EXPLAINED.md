# Our pipeline, explained from scratch (team brief, 23 Nov 2026)

This brief is for teammates who know the problem statement but have not followed the pipeline work. It explains the current pipeline (**v6b**) end to end: what each step does, why it is there, and how well it works. It also explains how we got here and where points are still lost.

You do not need any other document to follow it. Links to the detailed references are in section 10.

---

## 0. In short

- **What it does.** It turns each thermal frame into a north-up "mini map", using the altitude and attitude in the metadata. That map is searched against the whole 5 km disc around the prior, which gives a list of candidate positions. Up to four independent checks then try to confirm one candidate. We answer only when a check is confident; otherwise we return `no_match`.
- **How well it works.** On the dev set (500 frames, 100–351 m, daytime, laptop RTX 3050):

| | Points | % of 5000 | Wrong answers (−20) | Mean time per frame |
|---|---|---|---|---|
| Midterm submission | 2990 | 59.8 % | 5 | 9.7 s |
| **v6b (current), tuning sets A + B** | **4150** | **83.0 %** | **0** | **11.1 s** |
| **v6b (current), held-out run** | **4024** | **80.5 %** | 2 | 11.1 s |

- **Where it lives.** Config `configs/pipeline_config_v6b.yaml`, branch `pipeline-v3`, commit `f4ede60`.

---

## 1. The problem, in the terms the pipeline uses

Each query is one 16-bit thermal frame (320 × 256 px) plus metadata:
- altitude;
- yaw, pitch and roll;
- camera intrinsics and lens distortion;
- a position prior that can be **up to 5 km** from the truth.

We return the latitude and longitude of the point directly below the drone (the nadir), or `no_match`. The budget is **25 s per frame**; the competition limit is 30 s, so we keep a margin.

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
- 500 daytime frames at 100–351 m;
- one satellite mosaic of about 24 × 37 km over flat coastal terrain.

The final evaluation is wider (section 8).

---

## 2. The key idea

The metadata already tells us the camera's altitude and orientation. Projecting the thermal frame onto the ground therefore gives it **the same scale and the same north-up orientation as the satellite map**. The only big unknown left is *where* it sits: a 2-D shift inside the 5 km disc.

So the pipeline has two halves:

1. **Search (retrieval).** Slide the frame over the whole disc and list the places where it fits best. The search is exhaustive, so the true place is never skipped. It can, however, be outscored by look-alike places: fields, roads and rooftops repeat.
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
| Swin-Tiny and DINOv2 "window" descriptors (squares of 150–590 m) | neural similarity used to re-order candidates |
| 800 m tile grid | the LightGlue tile branch |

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
  ├─ 4.5 LightGlue tiles  second matcher on 10 map tiles                           (needs 8 s) │ stop at the
  ├─ 4.6 satwarp rescue   re-check near-misses with small shifts and other inputs  (≤ 4.5 s)   │ first branch
  ├─ 4.7 v2               fine CFOG correlation, the last fallback                 (≥ 2.5 s)  ─┘ that accepts
  │
  └─ 4.8 Decide           an answer from the first confident branch, or two branches agreeing, else no_match
```

All of it runs inside one 25 s clock. A branch is skipped when too little time is left for it.

### 4.1 Prepare the frame

1. **Normalise** the 16-bit thermal values robustly to 8 bits.
2. **Undistort** the lens, using the supplied intrinsics.
3. **Project to the ground.** Each pixel's viewing ray is rotated by yaw, pitch and roll (and the −90° camera mount from the problem statement) and intersected with flat ground at the given altitude. This gives one pixel-to-ground mapping (a homography).
4. **Calibration correction.** Boresight and lever arm are not supplied, so we estimated small fixed corrections once from the dev flights:
   - altitude scale ×1.05;
   - yaw −1°;
   - pitch +0.31°;
   - roll −0.95°.
5. **Warp** the frame onto a north-up ground grid. It now looks like a small patch of map. At 100 m it covers about 160 × 130 m; the footprint is about 1.6 × the altitude.

### 4.2 Coarse search: where could this patch be?

- **Descriptor: CFOG** (channel features of oriented gradients). For each pixel, it records how strong the edges are in 9 directions.
  - It uses the absolute edge strength, so it does not care whether a road is hot or cold. Only its outline counts.
- **Search:** one normalised cross-correlation of the frame's CFOG against the entire disc (5 km + 150 m margin) at 2 m/px. It is done with FFTs on the GPU. It scores *every* position in the disc in a few seconds.
- **Yaw templates (below 200 m).** The metadata heading is often a few degrees off, and a 2° error costs about 10 % of the correlation score. Below 200 m we therefore also search with the frame rotated −4° and +4°, and merge the results.
- **Output:** the best well-separated peaks: 300 at low altitude, 60 at high altitude.

### 4.3 Candidate list: which peaks to check first?

Checking a candidate costs about 0.13 s, and at low altitude the true place is often not the top CFOG peak. So the peaks are re-ordered by a small logistic model that combines three scores:
- the CFOG score;
- how similar the area looks to a **Swin-Tiny** network descriptor;
- how similar it looks to a **DINOv2** network descriptor.

Both networks are pretrained and used as-is, with no training on our data.

The list holds up to 100 candidates below 200 m and 40 above.

### 4.4 satwarp: the main checker

**Why it exists.** At low altitude, perspective and tilt are strong, so the flattened frame from 4.1 is distorted. satwarp turns the comparison round: it **renders the satellite map as the drone's camera would have seen it** from each candidate position, and compares image to image.

For each candidate, in list order:
1. **Render** the 0.5 m satellite map through a virtual copy of the real camera (same altitude and attitude), placed at the candidate.
2. **Match keypoints** between the render and the thermal frame:
   - **SuperPoint** finds 1024 keypoints per image, at 2× upscale;
   - **MINIMA-LightGlue**, a matcher trained for matching across image types, pairs them up.
3. **Fit a transform** with RANSAC: a similarity transform (shift, rotation, scale) in ground metres. Matches that agree with it are **inliers**, and the inlier count is our evidence.
   - The fit is *geometry-OK* only if scale is 0.8–1.25 and rotation is within ±10°. The metadata is good enough that a real fit should be near-identity.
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

- **What it is:** the team's own fine-matching code. It runs SuperPoint + LightGlue between the flattened frame and **10 map tiles of 800 m**, taken in satwarp's candidate order.
- **Gate:** a logistic model (the *gate*) looks at the fit's statistics (inliers, coverage, residuals, rank and so on) and accepts only above a confidence of 0.92.
- **Time:** it needs at least 8 s left to start.
- **When it matters:** it catches frames where the satwarp render did not line up.

### 4.6 satwarp rescue: re-check the near-misses

It runs only if nothing has been accepted yet, after LightGlue. It has two parts.

1. **Shift pass.** A fit can jump from about 3 to about 60 inliers when the render moves by just 4 m. So the 3 strongest satwarp fits are re-checked with the render shifted by ±4 m in four diagonal directions (at most 2.5 s).
2. **Variant pass (new in v6).** The first 5 candidates in the list are re-checked with two other versions of the thermal image (at most 2 s more):
   - **inverted** (hot ↔ cold), because some materials flip contrast between thermal and daylight;
   - **upscaled 1.5×** instead of 2×.

All new fits are added to the pool, and the same accept rule from 4.4 is applied again.

### 4.7 v2: the last fallback

- **What it does:** a finer CFOG correlation around the best peaks. It tries small yaw and scale changes and has its own logistic gate.
- **Why it is restricted:** it is the branch most fooled by repetitive terrain. 4 of the 5 midterm wrong answers came from v2 alone. It may therefore answer alone only:
  - within the altitude range its gate was fitted on (≤ 370 m after calibration);
  - and only if satwarp has no strong fit (≥ 15 inliers) somewhere else.
- **Time:** it always keeps at least 2.5 s and ends 1.5 s before the deadline (v6 timing fix).

### 4.8 Decide

- **First confident branch wins**, and later branches are not run.
- **Agreement rule:** if no branch is confident, but two branches put the drone within max(3σ, 25 m) of each other, we answer. Two independent methods agreeing is strong evidence.
- **Otherwise `no_match`.** The best guess is logged but not returned.
- **Output:** the nadir is converted from UTM to WGS-84 latitude and longitude, with a confidence in [0, 1].

**A hard frame below 200 m** (one where nothing is accepted early) uses the 25 s like this:

```
0 s     4 s                         16 s          ~20 s        ~22.5 s     25 s
|coarse | satwarp (up to 12 s cap)   | LightGlue   | rescue +    | v2         |
        |                            | (needs 8 s) | variants    | (≥ 2.5 s)  |
```

Easy frames stop after satwarp: the median time is about 6 s.

---

## 5. Why it is built this way (design rules)

1. **Search everything, then verify.** A learned retrieval network could skip the true place; an exhaustive correlation cannot. The cost is many look-alike candidates, and verification handles those.
2. **Independent checkers in a cascade.** satwarp, LightGlue and v2 fail on different frames. Running them in order gives each frame several chances within the budget.
3. **Every acceptance demands a clear winner** (inlier ratio over the rival, or a gate fitted to maximise *points*, with −20 built in). That is why the pipeline has had **0 wrong answers on 500 tuning frames** since v5b.
4. **Every change sits behind a config switch** whose default reproduces the previous version. Any older version can be re-run and compared frame by frame.

---

## 6. How we got here

| Version | Main change | Held-out 500 | Wrong answers |
|---|---|---|---|
| Midterm (10 Nov) | coarse search plus three checkers; satwarp only below 200 m | 2990 (59.8 %) | 5 |
| v3 | deeper candidate list (300 peaks, up to 100 checked); satwarp at every altitude; v2 restricted | 3502 (70.0 %) | 3 |
| v4 | yaw templates (−4°, 0°, +4°) in the coarse search; Swin + DINOv2 re-ranker | 3592 (71.8 %) | 2 |
| v5b | matcher always runs all layers (more stable fits); LightGlue looks at satwarp's best tiles; rescue | 3984 (79.7 %) | 2 |
| **v6b** | rescue variant pass (inverted / 1.5× upscale); dominant-fit rule; v2 timing reserve | **4024 (80.5 %)** | 2 |

Ideas that were tested and **rejected** are kept on record so they are not retried blindly. Examples:
- other cross-modal matchers (LoFTR / XoFTR variants) found almost no matches on our data;
- the MIND descriptor improves the search but does not turn into more points yet;
- 2048 keypoints gave the only wrong answer.

The full list is in [SUGGESTIONS.md](SUGGESTIONS.md), section 4.

---

## 7. Results of v6b

**Tuning sets** (Set A + Set B, 500 frames, prior offsets from seed 7):

| | Set A | Set B | Total |
|---|---|---|---|
| v5b | 2042 / 2500 | 2038 / 2500 | 4080 / 5000 (81.6 %) |
| **v6b** | **2102 / 2500** | **2048 / 2500** | **4150 / 5000 (83.0 %)**, 0 wrong |

- **Time per frame:** mean 11.1 s, median 6.1 s, 90 % of frames within 24.2 s, max 25.6 s.
- **Held-out 500** (the same frames with new prior offsets, seeds 23–26; never used to choose anything): **4024 / 5000 (80.5 %)**, against 3984 for v5b.
  - Frame by frame: 8 better (all new satwarp answers), 4 worse.
  - The 2 wrong answers are the same frames and answers as in v5b; v6 added none.
  - Mean 11.1 s, median 6.1 s, max 24.8 s; no frame over 25 s.
  - Why the held-out score is lower than the tuning sets: settings were chosen on Set A, which makes A slightly optimistic, and different prior offsets make some frames harder or easier. The held-out number is the one to quote.

**Where points are still lost.** Almost all losses are below 200 m. Above 200 m the pipeline is nearly perfect on the dev data. Counts are in frames per 250, measured on v5b just before v6.

| Cause | Set A | Set B |
|---|---|---|
| Retrieval: the true place is not among the 300 coarse peaks | 20 | 18 |
| Retrieval: in the peaks but not reached by satwarp | 3 | 2 |
| Pinpointing: the true place was checked, but it gave 0–4 inliers | 14 | 16 |
| Pinpointing: the true place was checked, 5–14 inliers | 7 | 6 |
| Pinpointing: ≥ 15 inliers at the true place, still declined | 1 | 3 |

In about 20 frames per set, the true place was checked but the matcher found almost nothing there. A better search cannot fix those; only a **better thermal-to-satellite matcher** can. That is why fine-tuning the matcher is the next phase (see [SUGGESTIONS.md](SUGGESTIONS.md), section 2).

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

But none of this is **measured** above 351 m, at night, or on the Jetson. These are the open coverage items in [SUGGESTIONS.md](SUGGESTIONS.md), section 3.

---

## 9. How we evaluate (rules everyone should follow)

- **Set A** (even rows of the 500, seed 7) is for fitting and choosing settings.
- **Set B** (odd rows, seed 7) only confirms.
- **The held-out run** uses all 500 frames with seeds 23–26. It is run only for a final figure, and **nothing is ever chosen from it**. Choosing from it would make the number optimistic. It has been run 5 times so far, once per version.
- All three use **the same 500 images**; only the prior offsets differ. Before fine-tuning on any dev images, we must agree on a split, or the scores will look better than they are.
- A change is kept only if it improves Set A and holds on Set B with no new wrong answers, and the mean time stays within 12–15 s.
- **One GPU job at a time:** the laptop card has 4 GB.

How to run everything is in [RUN_PIPELINE_V5.md](RUN_PIPELINE_V5.md); it covers v6b too. A held-out run is one command:

```bash
CFG=configs/pipeline_config_v6b.yaml OUT=v6b_final bash scripts/run_v3_final.sh
```

---

## 10. Where to find things

| What | Where |
|---|---|
| Current config | `configs/pipeline_config_v6b.yaml` |
| Cascade (the order, budgets and decisions) | `src/geoloc/lg_localizer.py` |
| satwarp (render-and-match, rescue, variants) | `src/geoloc/satwarp.py` |
| Coarse search, v2 | `src/geoloc/localizer.py`, `matcher.py`, `features.py` |
| Projection and calibration | `src/geoloc/geometry.py`, `weights/camera_calibration.json` |
| Models and gates | `weights/` (gates are small JSON logistic models) |
| How to run and evaluate | [RUN_PIPELINE_V5.md](RUN_PIPELINE_V5.md) |
| v6 experiment log | [V6_EXPERIMENTS.md](V6_EXPERIMENTS.md) |
| Earlier versions in depth | [PIPELINE.md](PIPELINE.md) (midterm), [PIPELINE_V3.md](PIPELINE_V3.md), [PIPELINE_V4.md](PIPELINE_V4.md), [PIPELINE_V5.md](PIPELINE_V5.md) |
| All open ideas and decisions | [SUGGESTIONS.md](SUGGESTIONS.md) |
| Midterm submission (frozen) | git tag `midterm-hybrid`, `configs/pipeline_config.yaml`, `deploy/` |

---

## 11. Glossary

| Term | Meaning |
|---|---|
| σ (sigma) | The scoring unit for position error; it grows with altitude (about 8 m at 100 m). |
| nadir | The ground point directly below the drone. This is what we report. |
| prior | The approximate position in the metadata, up to 5 km off. |
| footprint | The ground area the frame covers (about 1.6 × altitude in width). |
| orthorectify / project | Warp the frame onto a flat north-up ground grid, using the altitude and attitude. |
| CFOG | Edge-direction descriptor that ignores whether an edge is bright or dark. It is used for the coarse search and v2. |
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
| Set A / Set B / held-out | The fitting set, the confirmation set, and the final-figure run. All use the same 500 images, with different prior offsets. |
