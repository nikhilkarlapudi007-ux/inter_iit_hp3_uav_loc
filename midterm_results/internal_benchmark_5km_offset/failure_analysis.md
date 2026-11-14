# Failure Analysis: Team IIT_6621

Where and why the hybrid pipeline fails or declines. The figures come from our internal benchmark:
- all 500 development frames;
- the approximate fix moved uniformly within 5 km of the truth, seeds 23–26, as in the blind test;
- run on the development laptop (RTX 3050).

Per-image results: `dump/final_hybrid_c{0..3}.csv` in the source repository. Tables are produced by `scripts/summarize_final.py`.

Total: **2990 / 5000 points (59.8 %)**:

| Outcome | Images |
|---|---|
| Answered | 316 |
| ≤ 1σ (correct) | 306 |
| 1–2σ | 5 |
| Wrong (> 8σ) | 5 |
| Declined | 184 |

## 1. Summary

| Outcome | Images | Share | Main cause |
|---|---|---|---|
| Correct answer (≤ 2σ) | 311 | 62.2 % | — |
| Declined, and no estimate was correct | 176 | 35.2 % | No candidate near the truth (coarse miss), or verifiers found no consistent fit. Declining was the right decision. |
| Declined, but the best estimate was correct | 8 | 1.6 % | Gates too conservative. At most 80 points lost. |
| Wrong answer (> 8σ, −20 each) | 5 | 1.0 % | Look-alike area accepted (4 by v2 at about 350 m, 1 by satwarp at 150 m) |

- **The reject step decides almost perfectly.** 97.5 % of the frames with a correct best estimate are answered, and only 5 of 500 answers are wrong.
- **Without the reject step**, answering every frame, the same pipeline gets −450 / 5000 points (−9.0 %), which the rules score as 0 (`ablation_study.csv`).
- **Remaining losses are mostly localisation failures,** not decision failures.

## 2. Failures by altitude

| Altitude | Images | Answered | Correct (≤ 1σ) | Wrong | Declined | Points (% of max) |
|---|---|---|---|---|---|---|
| ≤ 120 m | 148 | 50 (33.8 %) | 49 | 0 | 98 | 496 / 1480 (33.5 %) |
| 120–160 m | 164 | 81 (49.4 %) | 79 | 1 | 83 | 776 / 1640 (47.3 %) |
| 160–200 m | 10 | 10 | 10 | 0 | 0 | 100 / 100 (100.0 %) |
| 200–250 m | 25 | 25 | 24 | 0 | 0 | 246 / 250 (98.4 %) |
| 250–400 m | 153 | 150 | 144 | 4 | 3 | 1372 / 1530 (89.7 %) |

**Low altitude (≤ 160 m)** accounts for 181 of the 184 declines.
- **Small footprint:** at 100 m a frame covers only about 160 × 130 m, a tiny fraction of the roughly 80 km² search disc. Such a small patch is often not distinctive, so many places look alike.
- **Coarse search misses the truth:** for 118 of the 184 declined frames, none of the 60 coarse candidates lies within 30 m of the true position. Satwarp, LightGlue and v2 can only verify candidates, so these frames cannot be recovered.
- **Verification fails even when the candidate is right:** in the other 66 declined frames a candidate was close, but no verifier produced a consistent fit. Causes are strong perspective and tilt, thermal texture that does not resemble the optical image (shadows, wet soil, vegetation temperature), and relief, since the flat-ground assumption breaks at low altitude.

**High altitude (250–400 m)**: almost everything is answered. The risk here is wrong answers, not declines (section 3).

## 3. The 5 wrong answers

| # | Altitude | Accepted by | Error / σ | Situation |
|---|---|---|---|---|
| 1–4 | about 350 m | v2 (CFOG refinement) | 816–932 | LightGlue found no valid fit (3) or its gate rejected it (1). The v2 gate gave confidence 0.93–0.99. |
| 5 | 150 m | satwarp | 861 | A look-alike area passed the inlier rule (≥ 25 inliers, ≥ 1.5× rival) |

- **Cause:** repetitive structure (regular field patterns, similar road junctions) produces a second, equally sharp correlation peak about 0.8–1 km from the truth. The v2 distinctiveness features cannot tell them apart when the true peak is absent from the candidates.
- **Not time pressure:** none of these cases hit the time budget.
- **Not retuned:** we did not adjust the cascade to these 5 cases, because that would tune on the evaluation run. See "planned mitigation" in section 5.

## 4. Conditions named in the guidelines

| Condition | In the dev set? | Expected behaviour of our system |
|---|---|---|
| **Open water** | Little | Water is almost featureless in thermal. CFOG descriptors are weak, the coarse peaks are flat, and no verifier finds enough inliers, so the system declines. This is the intended behaviour (−20 avoided). |
| **Cloud / haze** | Not observed | Cloud or haze in the thermal frame lowers contrast in the same way. Cloud in the *satellite* map removes structure from the reference, so the system declines in those areas. There is no cloud masking yet. |
| **Featureless terrain** (bare soil, uniform crops) | Yes, part of the low-altitude declines | Coarse search cannot separate places, and verifiers find no fit, so the system declines. |
| **Night imagery** | Not labelled in the dev metadata | CFOG uses the absolute gradient direction, so hot/cold polarity flips (day vs night) do not change the descriptor. LightGlue (MINIMA) was trained for cross-modal matching. Untested on labelled night frames. |
| **Seasonal change** | No (one season) | Vegetation and moisture change thermal *and* optical appearance; roads, buildings and field boundaries persist. Expected impact: fewer answers, with the gates keeping wrong answers rare. Untested. |
| **High altitude (> 351 m, up to 3000 m)** | **No:** the dev set stops at 351 m | Larger footprints are more distinctive, but the GSD per pixel grows. All code paths run correctly from 500 to 3000 m (robustness test, synthetic altitude), within 13.6 s. Accuracy above 351 m is unmeasured. |
| **Extreme attitude, bad metadata** | Synthetic tests | Tilt > 35°, altitude ≤ 5 m, NaN yaw, corrupt or missing image, or a fix outside the map: the system returns `no_match` immediately and never crashes (`scripts/robustness_check.py`). |

## 5. Planned mitigation (before the final)

1. **Low-altitude recall:** a denser coarse search below 160 m (more peaks, finer resolution), and a cross-modally trained retriever to add candidates. Satwarp already turns candidates within about 30 m into correct answers.
2. **v2 false positives at high altitude:** require v2 to agree with a second branch, or raise its threshold above 250 m. To be validated on new offset seeds, not on this run.
3. **Relief:** use a public DEM (declared) in the orthorectification and in satwarp rendering.
4. **High-altitude and night validation:** synthetic altitude scaling of dev frames, and checks on any new organiser data.
