# V8 feasibility study: MIND as a separate pass, DEM height, and the teammate's hand-off bundle

26 Nov 2026. Offline analysis plus two short GPU probes. **No pipeline code or config was changed.** Everything was
measured on Set A / Set B (seed 7). The held-out seeds 23–26 were not touched.

**Questions:**
1. Can MIND propose a few places in the 5 km disc that are handed to the fine matcher separately, and would that
   raise the score?
2. The pipeline uses altitude above take-off. Can we use height above the ground (AGL) from an external DEM instead?
3. Does anything in the teammate's `pipeline_handoff/` bundle improve our pipeline?

**Answers in short:**

| Question | Answer | Expected effect on the dev data |
|---|---|---|
| 1. Separate MIND pass | **Yes, worth building.** Take MIND's top 1–3 peaks and run them through satwarp in their own pass, after the cascade and below 200 m, in the time v2 now spends there for nothing. Keep MIND out of satwarp's list. MIND-only fits need a stricter accept rule (≥ 30 inliers and ≥ 2× the rival) | **+40 points per 250-frame set** in simulation (4 frames per set, 0 wrong). Confirmation still needs an A/B run |
| 2. DEM height | **Yes, and needed for the final, but neutral on the dev data.** AGL = `alt` + `alt_takeoff_pt_dem` − DEM(ground). This must be taken *per candidate*, because the DEM value depends on where we are. The dev flights are over flat ground, and satwarp absorbs the small scale errors that remain | About 0 points on the dev data. In hilly terrain it protects low-altitude frames from scale errors over 20 %, which make satwarp's geometry check fail |
| 3. Hand-off bundle | Two things help: the **spatial train/test split** (important before fine-tuning) and the **DEM height**. The RoMa matchers, the ray-based solver and the consensus features do **not** beat what we have, measured frame by frame on our frames | See section 3 |

Scripts and outputs:
- GPU probes: `scripts/mind_dem_probe.py`, `scripts/mind_pass_probe.py`;
- outputs: `dump/v8/mind_dem_probe.txt`, `dump/v8/mind_pass_probe.txt`, `dump/v8/dem_scale_probe.csv`;
- the offline checks are in `dump/v8/offline/` (`dem_stats.py`, `mind_sep.py`, `roma_vs_ours.py`, `consensus.py`).

---

## 1. MIND as a separate pass

### 1.1 Why the earlier MIND attempts lost points

MIND finds the true place far more often than CFOG below 200 m: rank-1 recall is 45–50 % for MIND against 9–13 % for
CFOG (V5_RESULTS §4). Yet every earlier way of using it lost points (V5_RESULTS §6–7, §10.2). The main attempt, v5m,
interleaved MIND's peaks into satwarp's list, with three effects:
- the MIND search (2 s) used up part of satwarp's 12 s cap;
- deep CFOG candidates were pushed past the 100-candidate limit;
- LightGlue lost borderline frames;
- MIND's look-alike places produced one wrong answer.

The net result was −30 to −36 points per set.

A **separate** pass avoids all four problems:
- satwarp's list, satwarp's time and LightGlue are untouched;
- the pass runs only on frames the cascade has already declined;
- its fits face a stricter accept rule.

### 1.2 Where it could gain: frames v6b loses below 200 m

Frames below 200 m with fewer than 10 points in v6b, taken from `dump/v6/v6b_{A,B}.csv`. "MIND@K" means the truth
is within 30 m of one of the first K MIND peaks.

| Set | Lost frames | Truth checked by satwarp (matcher failed) | Truth not in satwarp's list | …of which in MIND top-5 / top-20 |
|---|---|---|---|---|
| A | 41 | 19 | 22 (1 in the list but not reached) | 3 / 7 |
| B | 46 | 26 | 20 | 3 / 6 |

About half the low-altitude losses are retrieval losses. MIND's top 5 contains the truth on only 3 of them per set.

### 1.3 Probe 1: does satwarp confirm the truth at MIND's peak?

`scripts/mind_dem_probe.py`, part 1. The 13 frames whose truth only MIND lists (top-20). satwarp runs at the MIND peak
the way the v6 rescue does: the base input with ±4 m shifts, the inverted input, and upscale 1.5.

- **6 of the 13 would pass the accept rule:** 3 in Set A, 3 in Set B. All 6 are within 1 σ (1.4–5.7 m).
- 5 of the 6 are at MIND rank 0. The other is at rank 12.
- The other 7 frames have only 5–17 inliers at the MIND peak, a matcher failure.

### 1.4 Probe 2: the full simulated pass, including wrong answers

`scripts/mind_pass_probe.py`. This simulates the pass on **every** frame v6b declines below 200 m (39 in Set A, 44 in
Set B), not only the frames where the truth is in MIND's list:
- satwarp on MIND's top-K peaks, with the same inputs as in probe 1;
- the new fits are pooled with v6b's own satwarp fits for that frame;
- the accept rule is then applied, with the rival being the best geometry-OK fit more than 30 m away.

| K (MIND peaks) | Accept rule for MIND fits | Set A: correct / wrong / points | Set B: correct / wrong / points |
|---|---|---|---|
| 1 | v6b rule (≥ 25 inliers, ≥ 1.5× rival) | 4 / **1** / +20 | 4 / 0 / +40 |
| **1** | **≥ 30 inliers, ≥ 2× rival** | **4 / 0 / +40** | **4 / 0 / +40** |
| 3 | ≥ 30 inliers, ≥ 2× rival | 4 / 0 / +40 | 5 / 0 / +50 |
| 5 | v6b rule (≥ 25 inliers, ≥ 1.5× rival) | 4 / **1** / +20 | 6 / 0 / +60 |
| 5 | ≥ 30 inliers, ≥ 2× rival | 4 / 0 / +40 | 6 / 0 / +60 |
| 5 | ≥ 40 inliers, ≥ 2× rival | 3 / 0 / +30 | 4 / 0 / +40 |

**Reading:**
- **The wrong answer** (Set A, `ec109144`) is a MIND rank-0 look-alike 1 km off: 28 inliers against a rival of 11.
  This is the same failure as in v5m. The ≥ 30 inlier rule (chosen on Set A) removes it, and Set B confirms 0 wrong.
  The margin is thin, though (28 against 30), so the threshold must be re-checked on every new run.
- **About half the gains come from frames whose truth satwarp had already checked and failed.** Examples are
  `1cb2481a`, `441ba412`, `6b0a00c5`, `df69fc78` and `21474240`. The MIND peak is centred a few metres from the CFOG
  candidate, and that alone turns 0–10 inliers into 31–64. This is the same sensitivity the ±4 m shift rescue exploits.
- **K = 1 already gives most of the gain** (+40 / +40), and it is the cheapest choice.

### 1.5 Time budget

On declined frames below 200 m the 25 s are fully used (median 24.3 s). The time breakdown (medians) is:

| Stage | Time |
|---|---|
| coarse search | 4.3 s |
| satwarp + rescue | 14.6 s |
| LightGlue | 2.7–3.1 s |
| v2 | 2.2 s |

**v2 ran on all 83 declined low-altitude frames and accepted none.** Below 200 m it scored 6 points in total on
Set A + B (one agreement answer). Its slot is the natural place for the MIND pass:
- the MIND FFT search takes about 2.0 s (measured in v5m);
- K = 1 with 7 satwarp checks (shifts and variants) takes about 1.2 s;
- the total is about 3.2 s, against the 2.5 s v2 reserve. The extra 0.7–1 s has to come from the end of the rescue's
  variant pass.

The alternative is to run the MIND search right after the CFOG search on every low-altitude frame. That adds about
1.3 s to the mean time (11.1 → about 12.4 s, still within the 12–15 s rule), but it moves every later deadline. Doing
it only when the frame is still declined is cheaper.

### 1.6 Proposed design (not implemented)

New config key `hybrid.mind_pass`, off by default:

| Setting | Proposed value |
|---|---|
| Altitude | below `alt_split_m` (200 m) only; nothing is lost above 200 m on the dev data |
| When it runs | after the rescue, only if nothing has been accepted; it replaces v2 below 200 m (`order_low: satwarp, lg, mind, v2`, with v2 skipped when time is short) |
| Search | one MIND FFT search (nominal template, 2 m cache), reusing the `hybrid.mind_coarse` code in `lg_localizer.py` (MIND cache, `_templates(..., "mind")`) |
| Candidates | top K = 1, or 3 if time allows; skip peaks within 25 m of a candidate satwarp has already checked |
| Checks | the base input with ±4 m shifts, inverted, upscale 1.5 |
| Accept rule | ≥ 30 inliers and ≥ 2× the best fit elsewhere, counting the whole satwarp pool |
| Reserve | about 3.5 s before the deadline, taken from the end of the rescue's variant pass |

**Test plan:**
1. Record mode plus the simulator (SUGGESTIONS 1.7) to set K and the reserve.
2. A production A/B run. Adopt only if Set A improves and Set B holds with 0 new wrong answers.

The expected gain is +40 per set. That is above the ±10–20 run-to-run noise, but only about twice as large, so
decide on the record-mode comparison.

**Why this beats the other MIND uses:** below 200 m, MIND's extra candidates are worth checking *only* where nothing
else has worked. They are never mixed into satwarp's ranked list, so they cannot crowd out deep CFOG candidates or
LightGlue.

---

## 2. Height above ground from a DEM

### 2.1 What the inputs mean, and what the code does today

- **`alt`:** the problem statement defines it as the "UAV altitude above the take-off point".
- **`alt_takeoff_pt_dem`:** the metadata schema (`team_kit/interface/metadata.schema.json`) defines it as "take-off
  point elevation above mean sea level from a DEM, meters". It is 4 m on every dev frame.
- **External DEMs are allowed** if declared: "No … elevation model … supplied. Teams may use public datasets, such as
  elevation models …" (PS, Reference Data).
- **What our pipeline assumes:** the ground under the drone is at the take-off elevation. It uses
  `h = alt × alt_scale` as the height above a flat ground plane (`src/geoloc/geometry.py:115`; the calibration is
  applied in `lg_localizer.py:208`). It never reads `alt_takeoff_pt_dem`.

So **yes, the pipeline can use height above ground directly.** Every module (orthorectify, CFOG templates, satwarp's
virtual camera, the LightGlue kit's `eff_alt`, v2's scale grid) already takes "height above the ground plane" as its
input. The difficulty is not plumbing but **where to sample the DEM**: the drone position is unknown, up to 5 km from
the prior, and on the dev map each 5 km disc spans **200–300 m** of relief (1st–99th percentile, from SRTM).

The formula is:

> **AGL = `alt` + `alt_takeoff_pt_dem` − DEM(ground point)**

### 2.2 The dev data (SRTM GL1, the teammate's `pipeline_handoff/dem/srtm/`)

| | Value |
|---|---|
| Ground elevation at the 500 true nadirs | 3–18 m (median 9 m); take-off elevation 4 m |
| AGL / `alt` | median 0.975; −8 % to 0 % (5th–95th percentile); off by more than 5 % on 114 frames and by more than 10 % on 8 |
| By band | −5 % mean at 0–120 m, −1.4 % at 200–400 m |
| Relief inside each frame's 5 km disc | 206 / 268 / 303 m (5th / 50th / 95th percentile) |
| Camera tilt | median 8°, 95th percentile 15.5° |

**Probe:** is satwarp's fitted scale explained by the DEM? `scripts/mind_dem_probe.py`, part 2. satwarp was run at the
truth on all 500 frames, and 382 fits had ≥ 25 inliers with geometry OK. We correlated the fitted log scale against
log(AGL / `alt`).

| Band | n | Median fitted scale | SD of scale | Correlation with AGL / `alt` | Slope |
|---|---|---|---|---|---|
| < 200 m | 209 | 0.994 | 2.6 % | +0.43 | +0.40 |
| ≥ 200 m | 173 | 1.027 | 0.8 % | +0.49 | +0.37 |

The scale left after each correction:

| Height used | Overall SD | Band means (< 200 / ≥ 200 m) |
|---|---|---|
| `alt` (today) | 2.65 % | −1.6 % / +1.9 % |
| full AGL | 2.2 % | −0.2 % / +0.2 % |
| half the AGL correction | 2.05 % | −0.9 % / +1.1 % |

**Reading:**
- **The DEM signal is real.** It explains why one fixed `alt_scale` (×1.05) leaves low frames about 3.5 % smaller
  than high frames. With AGL, the band gap almost disappears.
- **It is small on this data.** SRTM's own error is about ±5 m and it includes some building heights, which at
  100 m is as large as the signal. The slope is therefore 0.4, not 1.
- **The remaining scale errors (2–3 %) are well inside the tolerances:** satwarp accepts scale 0.8–1.25, v2 searches
  ±6 %, and v4 found no gain from ±5 % CFOG scale templates.
- **Expected dev score change: about 0.**

### 2.3 Why it still matters for the final

- **The final evaluation is unknown terrain:** a 100 × 100 km map at 100–3000 m altitude.
- **The low-altitude failure is large.** If the take-off site and the ground under the drone differ by more than
  about 20 % of the flight height, the following fail together on that frame:
  - satwarp's scale check (0.8–1.25);
  - the CFOG correlation;
  - LightGlue's scale.

  At 100 m that is a 20 m height difference. That is common near hills, or when the drone takes off from a roof or
  a road above a valley.
- **The nadir error is small.** A height error Δh moves the reported nadir by about Δh·tan(tilt): about 3 m for a
  20 m error at the median 8° tilt.
- **At 3000 m** a 300 m terrain difference is a 10 % scale error, which is also inside satwarp's tolerance.

### 2.4 Proposed design (not implemented)

| Stage | How to take the height |
|---|---|
| Coarse search | `dense.cfg.coarse_alt_scales` already supports several scale templates. Use one template at the DEM *median* of the 5 km disc. Add 2–3 scale templates (DEM 10th and 90th percentiles) only when the disc's DEM spread exceeds about 8 % of the height. The dev discs need none, because their spread is mostly hills the drone does not fly over |
| satwarp, LightGlue tiles, v2 | **Per candidate:** AGL = `alt` + `alt_takeoff_pt_dem` − DEM(candidate), using the median over the footprint rather than one pixel. This is a cheap lookup |
| Calibration | Refit `camera_calibration.json` (`alt_scale`) against AGL, because ×1.05 partly absorbs the −3.4 % mean terrain offset |
| Fallback | If the DEM is missing or invalid, use `alt` (today's behaviour). Never clamp |

**Data and caveats:**
- **Which DEM:** prefer Copernicus GLO-30 (free, better vertical accuracy than SRTM) or SRTM GL1, downloaded for the
  final map during the advance window. Declare it, as the PS requires.
- **Datum:** `alt_takeoff_pt_dem` comes "from a DEM" whose datum and product are not stated. **Ask the organisers
  which DEM and datum.** Any bias between their DEM and ours becomes an AGL bias. We do not know the take-off position,
  so we cannot cancel the bias ourselves.
- **One DEM, two uses:** the same DEM is needed for RPC orthorectification of the "not orthorectified" Airbus map
  (SUGGESTIONS 3.6). Get one product and use it for both.
- **Test:** an A/B run should be score-neutral. The real test is a synthetic one: shift `alt_takeoff_pt_dem` by
  ±20–40 m on Set B, then compare `alt`-only against AGL. On the dev data alone, the run only shows it does no harm.

---

## 3. The teammate's hand-off bundle (`pipeline_handoff/`)

### 3.1 What it is

`pipeline_handoff/` is a **matching benchmark, not a full pipeline**:
- candidate crops are placed using the ground truth;
- Track A uses one crop centred on the truth;
- Track B uses 10 candidates (1 positive and 9 random or overlapping distractors);
- it does no 5 km search (its "open problem #1").

The method it chose:
1. Rectify the thermal frame to a nadir view (full rotation).
2. Normalise with 2–98 % percentiles.
3. Crop the satellite to the footprint size, with the height from the DEM (H2).
4. Match with MatchAnything-RoMa or MINIMA-RoMa (dense matchers on a DINOv2 ViT-L backbone).
5. Solve with a RANSAC homography, then compute the position from the inlier rays at the AGL height (G1).
6. Rank candidates with a calibrated logistic model, and decide answer or no-match with a second logistic model that
   uses cross-candidate consensus.

Its most reliable figures, from cross-fitting:

| Track | Result |
|---|---|
| Track A | 0.636–0.664 |
| Track B | 0.475 (ceiling 0.759) |

### 3.2 Frame-by-frame check against our pipeline

`reference_outputs/xfit_02/*/predictions.json` holds per-query Track A results for 387 of our 500 frames, keyed by
filename. That allows a direct comparison (`dump/v8/offline/roma_vs_ours.py`):

| Check | MatchAnything-RoMa | MINIMA-RoMa | Ours (v6b satwarp) |
|---|---|---|---|
| Track A points (crop centred on the truth) | 2460 / 3870 (63.6 %), 12 wrong | 2569 / 3870 (66.4 %), 14 wrong | satwarp at the truth: ≥ 25 inliers on 382 / 500 (76 %); the full v6b pipeline *with* the 5 km search scores 83 % on A + B |
| Position error on the 280 frames both answer (median / p90) | 6.5 / 18.1 m | — | **3.7 / 6.2 m** |
| v6b pinpointing losses below 200 m (truth checked, satwarp declined; 28 frames in Track A) | within 4 σ on 9; accepted and wrong on **15** | within 4 σ on 9; accepted and wrong on 17 | — |
| v6b retrieval losses below 200 m (33 frames in Track A) | within 4 σ on **0** | within 4 σ on **0** | — |
| Matcher time per pair | 0.54 s on an A30 (several seconds on the RTX 3050; Jetson unknown); 1.6 GB of weights | 0.62 s on an A30 | about 0.13 s per candidate |

### 3.3 What helps, what does not

| # | Bundle method | Does it help us? | Why | Action |
|---|---|---|---|---|
| 1 | **Spatial train/test split** (2 km cells, footprint-overlap exclusion, cross-fitting) | **Yes, important** | Our fine-tuning plan was "train on Set A images, test on Set B images" (SUGGESTIONS §2). **99 % of Set B frames overlap a Set A footprint by more than half** (median 10 m apart), so that split leaks almost completely. The bundle shows how much an honest split shrinks the data: only 40 of 241 test queries survived its hold-out | Use spatial cells with footprint exclusion, or cross-fitting, for any training on the dev images. Expect small, unbalanced folds |
| 2 | **DEM height (H2)**, per candidate | **Yes, for the final** | See section 2. The bundle's smoke runs (12 queries) also favour it: Track A 0.77 → 0.86. It already has the SRTM tile, the AGL formula and the NoData handling (`src/benchmark/dem/`, METHOD_SPECIFICATION §4) | Reuse its DEM code and conventions; see 2.4 |
| 3 | Calibrated answer/no-match model instead of an inlier threshold | **Small for satwarp; already done elsewhere** | Our LightGlue and v2 gates are already logistic models fitted to maximise points with the −20 built in. For satwarp the headroom is small: declined best fits with 10–24 inliers are correct on 7 and wrong on 22 (≥ 15 inliers: 3 correct, 2 wrong), so the fixed 25 / 1.5× rule is close to the best cut | Low priority; revisit after fine-tuning changes the inlier counts (SUGGESTIONS 2.4) |
| 4 | Cross-candidate consensus features | **No (not with our candidates)** | They need overlapping candidate crops. Our candidates are at least 25 m apart (NMS), and in v6b's fit pool only 1 of 29 borderline declined frames had any supporting fit. Our ±4 m shift rescue already checks overlapping renders | None |
| 5 | Calibrate on the deployment GPU (A30 and L40 gave different matcher outputs) | **Yes** | Our gates were fitted on RTX 3050 runs | Add to the Jetson item (SUGGESTIONS 3.2): refit or check the gate thresholds from Jetson record-mode runs |
| 6 | RoMa-family matcher (MatchAnything-RoMa, MINIMA-RoMa) | **No, not as a replacement or a second opinion** | Section 3.2: less accurate than satwarp; wrong on 15–17 of our 28 pinpointing losses *even with the crop centred on the truth*; 0 of 33 on our retrieval losses; 4–5× slower and 1.6 GB more weights for a 4 GB card | Not worth integrating now |
| 7 | Full-rotation rectification, footprint-sized crops, percentile normalisation | **Already in our pipeline** | 4.1 orthorectifies with full attitude. satwarp renders the satellite into the actual camera view, which is the exact footprint. Normalisation is robust-percentile. (The bundle found satellite inversion harmful as a *replacement*; ours is only an extra rescue attempt, which helped in v6) | None |
| 8 | G1 ray-based position solver | **No** | Our satwarp position is more accurate (median 3.7 against 6.5 m on the same frames) | None |
| 9 | PnP solvers G2/G3, H3, CropTTA, P1 prior consistency, listwise ranking | No | The bundle itself rejected them | None |

**Overall:** the bundle confirms several of our design choices (footprint-scale comparison, full-attitude
rectification, metadata attitude, point-maximising gates). Its value to us is the **evaluation method** (spatial
cross-fitting) and the **DEM height**, not the RoMa matcher. Its open problem, finding candidates in the 5 km disc,
is the part our pipeline already does well, and section 1 shows MIND can still add to it.

---

## 4. Recommended next steps (in order)

1. **MIND pass:**
   - implement `hybrid.mind_pass` behind a config key, off by default (design 1.6);
   - size K and the reserve with record mode and the simulator;
   - A/B run;
   - expected gain about +40 per set.
2. **Before any fine-tuning:** replace the planned Set A / Set B image split with a spatial split (3.3 #1).
3. **DEM:**
   - per-candidate AGL with the coarse DEM-median template (design 2.4);
   - refit the calibration;
   - check score neutrality on A/B and run the synthetic take-off-offset test;
   - ask the organisers which DEM and datum `alt_takeoff_pt_dem` uses;
   - get Copernicus GLO-30 for the final map in the advance window.
4. On the Jetson: refit or check the gate thresholds there (3.3 #5).
