# Changes, results and findings (branch `nikhil`)

Running log, newest first in section 1. Every change: what, why, the evidence, the result. Pipeline
description: **[PIPELINE_v7_7.md](PIPELINE_v7_7.md) (current, v7.7: full pipeline, every change since 29 Nov, all results)**; v7.1: [PIPELINE_v7.md](PIPELINE_v7.md). Detailed analysis of each round: [POKHRAN_ANALYSIS.md](POKHRAN_ANALYSIS.md).
Team summary of v7: [TEAM_RESULT_v7.md](TEAM_RESULT_v7.md).

## 1. Findings log

| Date | Finding / update |
|---|---|
| 30 Nov | **Final analysis and improvement plan for the team merge**: [FINAL_IMPROVEMENT_PLAN.md](FINAL_IMPROVEMENT_PLAN.md) - losses by cause x altitude x condition, Jetson-speed time per stage (low frames: coarse search 14 of 18.7 s; high frames: satwarp 11-15 s), decision rules already at the right place (looser rules gain <= 2 right per wrong), v2 above 1000 m worth ~48 points for ~5 s, LightGlue branch ~0 s on the Jetson (earlier '~8 s' note corrected), ranked list of 10 next steps. |
| 30 Nov | **v7.7 held-out priors (seed 23)**: Set A 1874, Set B 1958 = **3832 / 5000 (76.6 %)**, 0 wrong (seed 7: 3857). v7.7 frozen on `nikhil` before the team merge: [PIPELINE_v7_7.md](PIPELINE_v7_7.md), [TEAM_RESULT_v7_7.md](TEAM_RESULT_v7_7.md), [MERGE_NOTES_nikhil.md](MERGE_NOTES_nikhil.md). |
| 29 Nov | **v7.7 container test passed** (team folder through the serve protocol, kit score.py, Pokhran Set B, H100): **1934**, 0 wrong (= v7.6 on Set B by day), READY 26 s, mean 3.9 s, max 22.4 s, 0 frames > 30 s. |
| 29 Nov | **v7.7 adopted** (`configs/pipeline_config_v7_7.yaml`, = v7.7b): v7.6 + per-image polarity check (top 2 candidates both ways, only with >= 8 s left). At Jetson Nano speed (clock x4.5, 30 s plan): day Set A **1891** (v7.6 1875), Set B **1913**; night Set A **1686** (v7.6 **1611**, +75); 0 wrong; the only frame > 30 s in each run is its first (warm-up). Day at Jetson speed: 3804 / 5000 (76.1 %) vs 3857 on the H100. |
| 29 Nov | **Jetson-speed score of the submission** (validated emulator: `--clock-scale 4.5`, 30 s plan on, Pokhran Set A): **v7.6 1875** (H100 1923, -2.5 %), **v7.7b 1891**, 0 wrong; only frame > 30 s is the first one (warm-up, 56 s; the container warms up before READY). Speed is no longer a major risk on the Nano, and the final NX is faster. v7.7b gains even by day at Jetson speed (+16) and at night (Set B +37) -> provisional v7.7; Set B day + night A at Jetson speed running. |
| 29 Nov | **First Jetson run** (team, Orin Nano 8 GB, 15 W, v7.6, no time limit, 50 Pokhran frames every 10th): score 363 / 500, 0 wrong; mean 17.1 s, median 12.5 s, p95 36.5 s, 9 frames > 30 s; peak RAM **4.2 / 7.6 GB**; VDD_IN mean 8.0 W. Same 50 frames on the H100: 364, mean 4.1 s -> **the Nano is ~4.5x slower**. **The slow-clock emulator is validated**: H100 with `--clock-scale 4.5` gives 364, mean 17.0 s, median 13.0 s, p95 36.4 s, 8 frames > 30 s, the same per-band times (0-300 m 20.9 vs 20.1 s, >= 2000 m 28.1 vs 27.8 s). The final Orin NX 16 GB should be faster than the Nano. The "BEV exceeds 4M pixels" messages are the kit LightGlue branch's size guard at high altitude (also on the H100, ~33 per 250 frames; that branch never answers on Pokhran). |
| 29 Nov | **v7.7b** (polarity check only with >= 8 s left, top 2): night Set B **1809** (v7.6 1772), 6x clock Set A **1829** (v7.6 1852; v7.7 1699). Decision at the real Jetson speed (clock x4.5, 30 s plan) running. |
| 29 Nov | **v7.7 not adopted as is**: night Set B **1809** (v7.6 1772; night total 3577 vs 3525, 0 wrong), but on the 6x slow clock **1699 vs 1852 (-153)**, 6 frames > 30 s: the extra inverted query + verifies push frames past their deadline when time is short. -> **v7.7b**: the check runs only with >= 8 s of satwarp budget left, top 2 candidates (slow clock + night Set B running). **v7.6 container test passed**: 1923 = benchmark, READY 30 s, max 21.1 s (resumable test, 4th attempt after node kills). |
| 29 Nov | **v7.7 candidate, Set A**: day **1923 = v7.6** (0 of 249 day frames switched polarity; +0.4 s / frame on the H100); night **1753 -> 1768** (+15), 0 wrong, 61 of 242 night frames switched, night frames *faster* (mean 5.2 -> 4.4 s, p95 14.7 -> 10.9 s). The rest of the night gap is not polarity: the extra night loss is all MATCH_FAIL (260 vs 90 points by day), 26 frames at 774-2016 m with **0 inliers at the truth for every input** (probe), only 4 recoverable. Also: 60 of 249 *day* frames match better inverted (up to 14x) - polarity is per image, not per time of day. Set B night + 6x clock running. |
| 29 Nov | **Round 15, night probe** (all 500 Pokhran frames inverted, 4 inputs at the truth / near / decoys; accept >= 25 & 1.5x): frame as received **354** accepted, **flipped back 421**, lcn 377, lcn + flip 418; fooled 0 for all. >= 1000 m: 85 vs **122**. The main pass uses the frame as received, the flip is only a second look on 5 candidates -> most of the night loss. **v7.7 candidate**: per-image polarity check (`satwarp.polarity_check`, top 3 candidates both ways, inverted main pass if >= 15 inliers and >= 1.5x; second-look `invert` relative to the choice). No day / night guess: day frames keep their polarity. Also v7.6 with altitude x1.15, Set B: **1864**, 0 wrong (v7.5 1845, v7.3 1701 / 2 wrong). |
| 29 Nov | **Night proxy, v7.6**: **3525** (1753 + 1772), identical to v7.5, 0 wrong: the lcn second look neither helps nor hurts inverted frames. Night stays ~6 points of score below day (3857). |
| 29 Nov | **v7.6 adopted** (`configs/pipeline_config_v7_6.yaml`) = v7.5 + the lcn thermal variant first in the second look. Pokhran Set A + B: **3857 / 5000 (77.1 %)**, 0 wrong (v7.5 3823): +15 / +19, only 6 frames changed, all recovered at 1859-2017 m (>= 2000 m band 28.1 -> 35.6 %), none lost. 6x slow clock: 1852 + 1871 (v7.5 1807 + 1871), 0 frames > 30 s. |
| 29 Nov | **Night proxy, v7.5** (Pokhran, inverted thermal, Set A + B): **3525 / 5000 (70.5 %)** vs v7.1 3561, 0 wrong (Set A 1753 vs 1784, Set B 1772 vs 1777). The gap is mostly the v2 safety rule (2 right satwarp + v2 answers at ~2000 m); kept for its terrain safety. Night costs v7.5 about 6 points of score vs day (3823). |
| 29 Nov | **Round 13, high-altitude frames.** The 39 frames >= 1000 m that v7.5 misses (390 lost points) are wide-range thermal frames (range 1492 vs 723 counts, sharpness 172 vs 284; 0 inliers at the truth). The kit's 16 -> 8 bit step stretches p1..p99 into 256 levels before CLAHE, so their soft detail is lost first. Probe (`thermal_prep` clahe16 = CLAHE on 16 bit, lcn = local contrast normalisation in float; all 191 frames >= 1000 m + 40 lower): as a *replacement* no gain (lcn +13 / -9 frames, clahe16 +7 / -6); as a *second look*, lcn is accepted at the truth on **8 of the 45 frames v7.5 leaves unanswered** (current input: 1), **fooled 0**; below 1000 m unchanged. -> v7.6 candidate: lcn as the first second-look variant (+1 s). Set A normal + 6x clock running. |
| 29 Nov | **Container test passed (v7.5)**, Pokhran Set B: **1915 = the benchmark's 1915**, 0 wrong, READY after 25 s, mean 3.7 s, max 20.4 s, 0 frames > 30 s (H100). Night proxy (inverted thermal) Set A: v7.5 **1753** vs v7.1 1784, 0 wrong; 26 of the 31 changed frames are 1 / 2 sigma flips both ways; the real cost is the v2 safety rule dropping 2 right satwarp + v2 answers at ~2000 m (5 and 9 inliers, -16). Kept: the wrong answers it blocks cost 20 each. Set B pending. |
| 29 Nov | **Container test passed (v7.3)**: the team folder from `deploy/build_team_folder.sh`, run through the serve protocol (`scripts/serve_test.py`, kit `score.py`) on Pokhran Set A with the benchmark's priors: **1884 points = the benchmark's 1884**, 0 wrong, READY after 23 s, mean 3.1 s, max 19.9 s, 0 frames > 30 s (H100). v7.5 container test on Set B submitted. Still to do on the real platform: Docker arm64 build, official harness on the Jetson. |
| 29 Nov | **v7.5 adopted** (`configs/pipeline_config_v7_5.yaml`). Set B (with the v2 rule): normal **1915** (v7.3 1920; total **3823** vs 3804, Set A 1908 with the rule applied offline), altitude x1.15 **1845, 0 wrong** (v7.3 1701, 2 wrong), 6x slow clock **1871**, 0 frames > 30 s (v7.3 1873, 4 frames). Robust to terrain / altitude errors at no cost on normal frames or slow hardware. |
| 29 Nov | **Round 12, v7.5 candidate** (`configs/pipeline_config_v7_5_candidate.yaml` = v7.3 + coarse scales [0.87, 1, 1.15] on the nominal yaw only + v2 refinement time check), Pokhran Set A: normal **1918** (v7.3 1884, full grid 1918), 0 wrong; altitude x0.85 **1880** (v7.3 1701, 1 wrong -> 0); x1.15 **1764** (v7.3 1633) but 2 wrong; 6x slow clock **1807** (v7.3 1832, full grid 1646), 2 frames > 30 s (v7.3 3, full grid 19). **Every wrong answer under altitude errors (v7.3 and v7.5 alike) rested on v2 with 5-11 satwarp inliers** -> `hybrid.v2_min_sw_inliers: 12` added to v7.5 (answers resting on v2 need a satwarp fit with >= 12 inliers). Offline on all runs: removes all 4 stress wrong answers, costs 0-10 points per normal set (0 on Dahisar). Set B (with the rule) running: normal, x1.15, clock x6. |
| 29 Nov | **Container packaging for v7.x** (`deploy/`): `runtime_config.py` now remaps every `weights/...` path to `/data/models` and every map path to `/data/preprocess` (the midterm version hard-coded the old v6 model names, so a v7 container would not have found its models) and **forces `online.time_limit: true`**; `deploy/build_team_folder.sh <config> <out>` builds the whole team folder (289 MB code + models for v7.3); `scripts/serve_test.py` (+ `slurm/workers/serve_test.sbatch`) runs `code/run serve` through the serve protocol (one image in the folder at a time, no truth columns, 30 s / 60 s rules, kit `score.py`), with the priors of a benchmark run so the answers can be compared frame by frame. Driver tested locally with a fake server; v7.3 end-to-end test on Pokhran Set A submitted. |
| 29 Nov | **Round 11, multi-scale coarse search** (`localizer.coarse_alt_scales` [1.0] -> [0.87, 1.0, 1.15]; extra-scale peaks feed satwarp only), Pokhran Set A + B: normal **3804 -> 3839 (+35)**, 0 wrong; altitude x0.85 **3433 -> 3769 (+336)**, wrong 1 -> 0; altitude x1.15 **3334 -> 3624 (+290)**, wrong 2 -> 2; truth missed by the coarse search 670-700 -> 70-150 lost points. **But** the coarse search takes 2x as long (0.7 -> 1.4 s on the H100), so with the 6x slow clock 37 frames pass 30 s (was 7): **3705 -> 3298 (-407)**. Keep the robustness, cut the time (next). |
| 29 Nov | **Round 10, MIND pass (teammate's v8) on v7.3**: identical results on Pokhran (3804) and Dahisar (4758), 0 wrong, same time - it never fires on frames v7.3 misses. Not adopted (no gain, extra code path); stays available behind its key. |
| 29 Nov | **Final map spec from the organisers** (overrides the PS's Airbus 6-band): **CartoSat-3 PAN, 1 band, 0.28 m, 11-bit in uint16 GeoTIFF, orthorectified with CartoDEM 10 m, UTM 43N** - the same product as Pokhran. So Pokhran is the representative dev set; band choice and RPC orthorectification are moot. The Dahisar set we used (`~/provided_datasets/dahiser`, Airbus PNEO3) was an old, mistaken upload; a new one is coming. Dahisar results stay as a generalisation check (other region, camera and satellite). |
| 29 Nov | **Round 9, stress tests of v7.3 (Pokhran, Set A + B, 30 s plan)** - the two biggest risks for the final: <br>• **Slow hardware** (`--clock-scale K`, every budget acts as on hardware K x slower): x6 **3705** (-99, -2.6 %; emulated mean 15.4 s, 7 frames > 30 s); x12 **3128** (-676, -18 %; 0-300 m falls 85 % -> 42 %; 55 frames > 30 s). Dahisar Set A x12: 2354 -> 1560 (-34 %). Low frames suffer most: their coarse search takes the time. Overruns: first-frame warm-up (97.9 s emulated, 68.6 s coarse), coarse search at low altitude (22-24 s), v2 past its deadline at 1500-2000 m (satwarp ~18 s + v2 10-13 s). <br>• **Terrain** (`--alt-scale F`, ground (1 - F) x altitude above / below take-off): x0.85 **3433** (-371, -10 %, **1 wrong**); x1.15 **3334** (-470, -12 %, **2 wrong**); 0-300 m falls to 64-68 %. -> per-candidate height above ground (take-off DEM + public DEM) is needed, and speed work once the Jetson factor is known. 0 wrong in both clock runs. Three runs killed by the node were resumed (`slurm/resume_killed.sh`). |
| 29 Nov | **Teammate's v8 merged** (`pipeline-v3` -> `nikhil`, merge was clean). v7.4 candidate = v7.3 + `hybrid.mind_pass` (settings unchanged, `configs/pipeline_config_v7_4_candidate.yaml`). `geolocate.py prepare` now builds the 2 m MIND cache when the config has the pass; `slurm/workers/build_mind_cache.sbatch` adds it to old maps (tested locally on the Dahisar map: same grid as the CFOG 2 m cache). Round 10 (`slurm/submit_round10.sh`) runs it on Pokhran + Dahisar. |
| 29 Nov | **Method review (data from v7.2 / v7.3 runs)**, details in section 4a: (1) Pokhran precision loss is **not ours to fix**: the answer offset changes from flight leg to flight leg (+10-12 m East on East / South legs, +1-3 m on North / West legs, same 5 km patch), no common ground, drone or time-lag pattern; Dahisar gets 99 % of answers within 1 sigma (median 3.9 m) with the same code. Precision round dropped. (2) RoMa stays rejected even with geometry checks (fooled 13-46 vs 0). (3) Answering from coarse-search agreement is not safe (top peak right on only 51 % of unanswered frames). (4) The two untested final risks are **Jetson speed** and **hilly terrain** -> round 9 stress tests (`--clock-scale`, `--alt-scale` in `scripts/dev_benchmark.py`). (5) The metadata's `alt_takeoff_pt_dem` (take-off ground height) is unused: with a public DEM it gives height above ground per candidate. (6) Teammate's v8 (MIND pass below 200 m, +44 / 500 on the old dev set) is on `pipeline-v3`, not in v7.3. |
| 29 Nov | **v7.3 adopted** (`configs/pipeline_config_v7_3.yaml`) = v7.2 + v2 alone only below 200 m (`v2_alone_max_alt_m` 370 -> 200, = `alt_split_m`). Scored offline on round 8 (the cap only changes the final decision): RGB+NIR 4730 / 1 wrong -> **4750 / 0**; RGB mean **4758 / 0** unchanged; Pokhran unchanged (v2 never answers alone there). Over every run so far it removes 2 wrong and 0 right answers. |
| 29 Nov | **Round 8, v7.2 on the real Airbus band maps** (Dahisar, Set A + B, 30 s plan): RGB mean v7.1 4686 / 2 wrong -> **v7.2 4758 / 0 wrong** (+72); RGB + NIR 4744 / 1 -> 4730 / 1 (-14; the wrong one is v2 alone at 350 m). With v7.3, RGB mean (4758) and RGB + NIR (4750) are equal: **default for a multi-band raster stays the plain build (mean of bands 1-3)** - no band order to assume. One run was killed by the node and resumed. |
| 29 Nov | **No-time-limit smoke test** (6 Pokhran frames, v7.2): limit on and off both run cleanly, same answers (52 / 60); every frame was accepted early, so the limit never mattered there. |
| 29 Nov | **Our HPC runs keep the 30 s plan**: `slurm/workers/bench_body.sh` passes `--time-limit` unless the job has `TIME_LIMIT=0`, so every benchmark stays comparable with the earlier rounds while the branch default (for teammates) is "no time limit". |
| 29 Nov | **Wrong answers, all runs** (8981 answers in every Pokhran and Dahisar bench run so far): **6 wrong, all on Dahisar + Airbus, none on Pokhran**. By path: tile LightGlue alone 2 (both on the NIR-only map, 104-110 m); v2 alone 2 (both at 350 m, the edge of `v2_alone_max_alt_m: 370`); satwarp 1 (25 inliers vs 14 rival, RGB mean); satwarp + v2 agreement 1 (13 inliers, RGB mean). Cost of a fix in right answers (same data): v2 alone only below 200 m (= `alt_split_m`) catches both v2 cases and **costs 0** (all 13 right v2-alone answers are at 109-150 m); every rule against the other three costs 31-206 right answers for 1-2 wrong. -> keep the rest, consider the v2 cap (scored offline on round 8). |
| 29 Nov | **v7.2 adopted** (`configs/pipeline_config_v7_2.yaml`). Round 7, Set A + B, 0 wrong: Dahisar 4492 -> **4602** (+110; every map half +46 to +64); Pokhran 3813 -> **3804** (-9: 4 frames below 175 m, all still answered, error moving ~1 m across the 1-sigma line; halves -8 / -1 / -9 / 0). No blur at all: Dahisar 4642 but Pokhran **3636 (-177)**: rejected. |
| 28 Nov | **Round 6, MINIMA-RoMa: does not separate the truth from wrong places** (367 Pokhran frames >= 600 m + 111 lower; truth, near-truth and 3 decoys each; accept = >= 25 inliers and >= 1.5x the best decoy). Fooled by a decoy: RoMa **124**, SuperPoint + 1 px blur **9**; median inliers at the best decoy 57 vs 6. On the hard frames (thermal range > 1100, >= 700 m) it recovers 6-8 frames, but is fooled on 71 of 108. 1-sigma precision 53 % vs 62 %. ~17 s per pair on CPU. Verdict: not as a second look. |
| 28 Nov | **Round 5b, bands** (v7.1, Dahisar, Set A + B; band passing fixed): red only 4492 / 0 wrong, NIR only 4358 / 3, **RGB mean 4686 / 2**, **RGB + NIR 4744 / 1**. More bands averaged = more points. (Superseded by round 8: with v7.2 / v7.3 RGB mean = RGB + NIR, so the plain build stays the default.) (The final map is more likely Cartosat PAN, one band.) |
| 29 Nov | **Time limit removed by default** (Nikhil's request): `online.time_limit` (config) / `--time-limit` (`scripts/geolocate.py run`, `scripts/dev_benchmark.py`). Off (default, also when the key is missing) = no deadline anywhere: total budget, satwarp `max_time_s`, rescue and variant caps, v2 loop, LightGlue fine budget, and no per-frame kill in `geolocate.py`. On = the 30 s plan exactly as before. **Results with the limit off are not comparable with earlier runs** (more candidates verified, later branches never skipped). The final submission must run with `--time-limit` (PS: 30 s per frame on the Jetson). |
| 28 Nov | **Local blur probe** (laptop CPU, Airbus RGB map, 43 Dahisar frames: the 27 where v6b and v7.1 disagree + 16 others, inliers at the truth and at decoys): at shrink 1.2-1.7 (120-150 m) median inliers at the truth: no blur 22, 1 px blur **10**, ramp **26**; above 2x (270-300 m) ramp = blur. Accept rule (>= 25 and >= 1.5x best decoy) passes: disagreeing frames 6 / 6 / **8**, others 16 / 14 / 15. Per frame the effect is noisy (blur helps some low frames, hurts others), so the HPC run decides. |
| 28 Nov | **Round 7 prepared** (`slurm/submit_round7.sh`): v7.1 without blur, and the v7.2 candidate (`configs/pipeline_config_v7_2_candidate.yaml`, `render_blur_ramp: [1, 2]`: the 1 px blur scaled by how much the satellite is shrunk into the render, r = frame GSD / map level res; 0 for an enlarged render, full from 2x). Per image and follows the map resolution, no dataset constant. Dahisar (red-band map) + Pokhran, Set A + B. |
| 28 Nov | **Round 5, Dahisar + Airbus RGB: v7.1 loses to v6b** (all frames 100-351 m): v6b 2260 + 2298 = **4558**, v7.1 2242 + 2250 = **4492 (-66)**, 0 wrong in both. The changed frames are almost all < 150 m; at the true place satwarp finds far fewer inliers under the 1 px render blur (e.g. 36 -> 13, 51 -> 11, 54 -> 12) with the same candidate list. Cause: a frame at 100-150 m has GSD ~0.5-0.8 m, (Dahisar fx = 200: 0.52 m at 100 m, 0.79 m at 150 m), so the render is about the map's own resolution or enlarged and the blur only removes real detail. Pokhran gained from the blur at altitude, where the render is shrunk 2-4x. -> round 7. |
| 28 Nov | **Round 5 band test was broken; redo = round 5b** (`slurm/submit_round5b.sh`): `sbatch --export=ALL,BANDS=1,2,3` splits on the commas, so the "RGB" and "RGB+NIR" Dahisar maps were both **band 1 (red) only** (log: `bands [1] of 6`; the two files are identical). NIR (band 4) was right. Measured: red **4492**, NIR **4358 with 3 wrong answers** (v7.1, Set A + B). So NIR alone is out. All "RGB" Dahisar numbers above are red-band maps (v6b vs v7.1 is still a fair comparison: same map). Fix: bands go as a 3rd argument to the prepare jobs; round 5b builds a real RGB-mean map and an RGB+NIR map. |
| 28 Nov | **Night proxy, both sets** (Pokhran, inverted thermal, v7.1): **3561 / 5000 (71.2 %) vs 3813 (76.3 %)**, 0 wrong. 0-300 m 83.0 vs 85.9, 300-1000 m 79.5 vs 83.5, 1000-2000 m 61.2 vs 70.5, >= 2000 m 29.1 vs 26.9. Most of the loss is precision (1 sigma answers 261 vs 297) and 8 more matcher failures. A full polarity flip costs ~5 points of score: robust enough, no urgent fix. |
| 28 Nov | **HPC note**: when one of our jobs ends on a node, our other jobs on the same node are killed (signal 9; seen on gpu01 twice, and for another user). A rerun with the same RUN_ID resumes from `bench.partial.jsonl`. RoMa probe failed because `romatch` uses a compiled CUDA add-on on Linux; fixed (`use_custom_corr=False`, the pure-torch path the laptop test used). |
| 28 Nov | **Dense matcher (MINIMA-RoMa) works locally** (real Dahisar frames, Airbus map): 267 / 165 inliers at the true place vs 191 / 143 for SuperPoint + LightGlue, but 31-38 at a wrong place 900 m away (SuperPoint: 0). Needs its own, stricter accept rule. Round 6 probes it on all 367 Pokhran frames >= 600 m against decoys. |
| 28 Nov | **Round 5 submitted**: v7.1 on Dahisar frames with the Airbus Pleiades Neo 6-band image (unseen region, camera and satellite type; all 500 Dahisar frames lie inside it), three band choices, and a night proxy (Pokhran with brightness-inverted thermal frames). |
| 28 Nov | **Spec check**: `team_kit/interface/SPEC.md` (which overrides the PS PDF) says the final map is Cartosat-3 panchromatic 0.28 m, like Pokhran (tentative). The PS PDF says Airbus 6-band. We hedge for both. |
| 28 Nov | **Band handling risk**: for multi-band rasters the map builder averages bands 1-3 (R, G, B for Airbus). The files carry no band names; RGB and NIR correlate only 0.57. Added `--bands`. |
| 28 Nov | **v7.1 adopted**: + window indices up to 4.65 km (round 4): 3813 / 5000 (76.3 %), +32 over v7, never loses on a map half. |
| 28 Nov | **Round 4**: second-look settings (3x upscale, sharper read) give +10 / +16, mixed on map halves: not adopted. Removing the second look costs -20: kept. Matcher settings have reached their limit; the 42 hard frames need a different matcher (section 4). |
| 27 Nov | **v7 adopted**: pose-fit position + 1 px render blur: 3781 / 5000 (75.6 %), 0 wrong. Gains on all four unseen map halves. |
| 27 Nov | **Round 2**: the drone's pitch / roll readings are off by ~1 deg per frame; the pose fit from the matches gains +338 (record-only), confirmed +342 in a real run. |
| 27 Nov | **v6b on Pokhran**: 3296 / 5000 (65.9 %), 0 wrong; 60 % of lost points precision, 40 % matcher failures above 700 m. |
| 26-27 Nov | HPC set up (offline env, CPU / GPU map build, job chains, pre-flight checks, analysis tools). |

## 2. Versions on Pokhran (500 frames, Set A + Set B, seed 7, H100)

| Version | Points | Score | /60 | 0-300 m | 300-1000 | 1000-2000 | >= 2000 | Answered | Wrong | Mean s |
|---|---|---|---|---|---|---|---|---|---|---|
| v6b | 3296 | 65.9 % | 39.6 | 81.5 | 72.0 | 55.0 | 29.1 | 432 | 0 | 3.6 |
| v7p (pose fit) | 3638 | 72.8 % | 43.7 | 83.2 | 82.0 | 63.1 | 27.5 | 432 | 0 | 3.6 |
| v7 (+ blur 1 px) | 3781 | 75.6 % | 45.4 | 85.9 | 83.5 | 68.9 | 24.7 | 442 | 0 | 3.1 |
| v7.1 (+ windows) | 3813 | 76.3 % | 45.8 | 85.9 | 83.5 | 70.5 | 26.9 | 445 | 0 | 3.2 |
| v7.2 (+ blur by shrink factor) | 3804 | 76.1 % | 45.6 | 85.1 | 83.5 | 70.5 | 26.9 | 445 | 0 | 3.0 |
| v7.3 (+ v2 alone < 200 m) | 3804 | 76.1 % | 45.6 | 85.1 | 83.5 | 70.5 | 26.9 | 445 | 0 | 3.0 |
| v7.5 (+ multi-scale coarse, v2 safety) | 3823 | 76.5 % | 45.9 | 85.0 | 85.0 | 69.6 | 28.1 | 446 | 0 | 3.7 |
| v7.6 (+ lcn second look) | 3857 | 77.1 % | 46.3 | 85.0 | 85.0 | 70.2 | 35.6 | 452 | 0 | 3.6 |
| **v7.7 (+ polarity check)** | **3857** (H100, = v7.6 by day) / **3804 at Jetson speed** | **77.1 %** | **46.3** | | | | | | 0 | 4.0 |

**Dahisar + Airbus Pleiades Neo** (500 frames, 100-351 m, Set A + B; the 6.6 x 4.1 km image leaves most of the 5 km
search disc off the map, so compare versions with each other, not with Pokhran):

| Version | Map | Points | Wrong |
|---|---|---|---|
| v6b | red band | 4558 | 0 |
| v7.1 | red band | 4492 | 0 |
| v7.1, no blur | red band | 4642 | 0 |
| **v7.2** | red band | **4602** | 0 |
| v7.1 | NIR | 4358 | 3 |
| v7.1 | RGB mean | 4686 | 2 |
| v7.1 | RGB + NIR | 4744 | 1 |
| v7.2 | RGB mean | 4758 | 0 |
| v7.2 | RGB + NIR | 4730 | 1 |
| **v7.3** | **RGB mean** | **4758** | **0** |
| v7.3 | RGB + NIR | 4750 | 0 |

## 3. Every change, why, and its result

### 3.1 Pipeline changes (all behind config keys; missing key = v6b)

| Change | Why | Evidence | Result |
|---|---|---|---|
| Position from a camera-pose fit (`pose_answer: p05_in`, `src/geoloc/pose_refine.py`) | satwarp's similarity fit trusts the metadata tilt, which is off by ~1 deg per frame | record-only run predicted +338; choose on A, confirm on B; all 4 unseen map halves +83 to +179 | **+342**, 0 wrong, within 1 sigma 47 -> 64 % |
| 1 px blur of the satellite render (`render_blur_px: 1.0`) | the render is sharper than the thermal frame; probe: most accepted, fewest decoys | round 3, map halves +20 to +123 | **+143**, 10 more answers, faster |
| Window indices up to 4.65 km (`window_sides`) | windows stopped at 590 m while a 3 km frame sees 4.8 km | round 4, map halves 0 / +32, never negative | **+32**, 3 more answers |
| Second-look variants configurable (`rescue.variants` take `blur`, `src`) | the existing inputs measured poorly in the probe | round 4: alternatives mixed | infrastructure only |
| `--bands` for the map builder | multi-band order is not in the files | round 5: NIR alone 4358 with 3 wrong vs red band 4492, 0 wrong; RGB mean / RGB+NIR in round 5b (round 5 maps were red only, job bug) | NIR alone rejected; default pending |
| Render blur scaled by the shrink factor (`render_blur_ramp`) | fixed 1 px blur loses Dahisar frames < 150 m (round 5: v7.1 -66 vs v6b) | round 7: Dahisar +110 (all halves), Pokhran -9 (precision noise), 0 wrong | **adopted (v7.2)** |
| No time limit by default (`online.time_limit`, `--time-limit`) | Nikhil's request | - | branch default for the team; our benchmarks keep the 30 s plan |
| 3x SuperPoint upscale as the main setting | probe recovered 12 hard frames | round 3: +75 total but **-42 / -36 on two unseen map halves** | **rejected** |

### 3.2 Tools and infrastructure

| Item | What it does |
|---|---|
| `scripts/analyze_run.py` | per-frame failure label (search / matcher / rules / precision / wrong), points lost per cause and altitude band, calibration check, failure predictors, case panels (thermal vs satellite at truth and answer) |
| `scripts/dev_benchmark.py` | `--reference-dir` (any map), `--trace-dir` (full per-frame diagnostics), pre-flight file check, crash guard, `--invert-thermal` (night proxy), truth columns removed from what the pipeline sees |
| `scripts/pose_report.py`, `scripts/matcher_probe_alt.py`, `scripts/compare_runs_table.py` | score recorded variants; probe matcher settings at the truth and at decoys; side-by-side tables |
| `scripts/config_paths.py` | switches every map path in a config; lists every file a config needs |
| `slurm/` | offline Python env from a laptop-made wheelhouse; CPU / GPU map build; benchmark, probe, compare jobs; one-command rounds; `laptop.sh` push / pull / status |
| `geolocate.py prepare --no-index` | CPU-only map build (the GPU part runs separately) |

### 3.3 How every result was checked

1. Measure first (failure labels per frame), change second.
2. Record-only runs where possible: the pipeline answers as before and records the alternative; the
   baseline is reproduced in the same run.
3. Choose on Set A, confirm on Set B, no new wrong answers.
4. **Map-half check**: choose on one half of the map, score on the other (A / B are alternate rows of the
   same flights and share ground; midterm feedback). A change that loses on an unseen half is rejected.
5. Prefer per-image estimation over constants fitted to one dataset.

## 4. Methodology review: is each stage the best we can do?

Verdicts from the data, and what we would change, from biggest expected gain to smallest.

| Stage | Verdict | Evidence | Best next step |
|---|---|---|---|
| **Matcher on hard frames** (no answer, 420 pts) | **wrong tool for these frames**: keypoints need corners; soft, low-detail thermal frames above 1000 m have few. Settings are exhausted (rounds 2-4 move 3-8 of 42 frames). | 42 frames have < 15 inliers *at the true place*; the coarse search found them | ~~Dense matcher (MINIMA-RoMa)~~: measured in round 6, fooled by decoys 124 times vs 9 (dense matches everywhere). Remaining options: fine-tune SuperPoint / LightGlue on thermal-render pairs from Dahisar + Pokhran (validated on held-out map blocks), or accept these frames as the floor. |
| **Position** (precision, 639 pts) | improved (v7), not finished | 67 % within 1 sigma; constant along / cross-track offset ~ +5 / -7 m remains | record-only: pose fit on the wider match set (`p05_w` was best on Set B), pooled matches of all agreeing fits, and a dense sub-pixel alignment of render vs thermal at the final pose |
| **Decision rules** | right on Pokhran, **weak spots on a new map** | 0 wrong in 5257 Pokhran answers; 6 wrong in 3724 Dahisar + Airbus answers, all weak evidence (29 Nov entry) | **done (v7.3)**: v2 alone only below 200 m; keep the others (fixes cost 31-206 right answers each; 2 of the remaining 4 were on the rejected NIR map) |
| **Coarse search** (CFOG + FFT) | right as is | truth is a candidate in 495 / 500 | keep; for hilly final terrain, use altitude above ground (public DEM, declared) instead of above take-off |
| **Candidate re-ranking** | fine | v7.1 windows | keep |
| **LightGlue tile branch** | dead weight on Pokhran | 0 answers; guard trips above ~700 m | check its value on Dahisar (round 5); drop if it never pays (saves Jetson time) |
| **v2** | fallback only | unsafe alone at altitude (32 right / 36 wrong) | keep restricted |
| **Camera calibration file** | **wrong for a new camera** | Dahisar constants vs Pokhran fits differ by ~3 deg yaw, 2.5 % scale | the pose fit absorbs it; consider removing the constants once round 5 shows the effect on Dahisar |

**Final-data risks Pokhran cannot show** (ranked by how much they could cost):

1. **Jetson time.** H100 mean 3.2 s; the Orin NX is many times slower. If frames pass 30 s, gains vanish.
   Needs: the Orin Nano run (team) and the official harness on the x86 twin (midterm feedback 1). Then
   profile: SuperPoint at 2x upscale and LightGlue per candidate are the likely costs (TensorRT, fewer
   candidates at high altitude).
2. **Night.** Matchers are trained on day polarity; CFOG is polarity-blind. Round 5 proxy (all frames
   inverted): 71.2 % vs 76.3 %, 0 wrong: a moderate loss, mostly precision.
3. **Reference type and bands** (Cartosat PAN per SPEC, Airbus 6-band per PS): round 5 tests Airbus bands.
4. **Hilly terrain / not-orthorectified imagery**: altitude is above take-off; Pokhran is flat. A public DEM
   (declared) would give height above ground and could orthorectify RPC imagery during preparation.
5. **2000-3000 m**: Pokhran stops at 2017 m; the >= 2000 m band is our weakest (27 %).
6. **100 x 100 km map**: ~65 GB, ~6.5 h preparation on the HPC; caches are memory-mapped, so RAM is not the
   limit, but the 10-minute start-up and the dropped page cache need a check.

## 4a. Method review, 29 Nov: what to change, ranked by expected effect on the final

| # | Item | Evidence | Action |
|---|---|---|---|
| 1 | **Jetson speed** (biggest unknown) | Round 9: 6x slower -2.6 %, 12x slower -18 % (low frames worst). H100 mean 3.0 s; RTX 3050 laptop ~3x slower (teammate: v6b mean 10.8 s, p95 24.4 s); Orin NX at 15 W likely slower again. Slow hardware = budgets run out = fewer candidates checked. | Round 9: `--clock-scale 6 / 12`. Then speed work where the time goes (TensorRT / fp16 SuperPoint + LightGlue, fewer keypoints or candidates at altitude), and Yasir's real Orin Nano numbers (no time limit). |
| 2 | **Hilly terrain** | Altitude is above take-off; the render scale uses it. Round 9: ground 15 % off costs 10-12 % and brings 1-2 wrong answers. Pokhran and Dahisar are flat. | **Build next.** Fix: height above ground per candidate from `alt_takeoff_pt_dem` + Copernicus GLO-30 (public, declared). |
| 3 | ~~Final map product~~ | Settled 29 Nov: CartoSat-3 PAN 0.28 m, orthorectified, like Pokhran. | none |
| 4 | **Submission container** | Rebuilt for v7.x 29 Nov (`deploy/build_team_folder.sh`, 30 s plan forced on); serve-protocol test on the HPC. | Docker build + official harness on the x86 twin / Jetson (team). |
| 5 | **One team pipeline** | `nikhil` (v7.3) and `pipeline-v3` (v8 = v6b + MIND pass) have split, both edit `lg_localizer.py` / `satwarp.py`. | Merge the MIND pass into v7.3 behind its config key; check on Pokhran + Dahisar. |
| 6 | Hard frames above 1000 m (MATCH_FAIL 370 + declined 100 on Pokhran) | SuperPoint + MINIMA-LightGlue is the best matcher we measured (RoMa, LoFTR, XoFTR worse); coarse-only answers unsafe. | Only a matcher trained on thermal-render pairs (Pokhran + Dahisar truth, held-out map blocks, polarity augmentation for night) could move it. Stretch goal if time remains. |
| 7 | Night | Inverted proxy: 71.2 % vs 76.3 %, 0 wrong. | Night proxy with v7.3 once; polarity augmentation if a matcher is trained (item 6). |
| - | ~~Precision round~~ | Pokhran offsets are per flight leg (truth / GPS), Dahisar 99 % within 1 sigma. | dropped |

## 5. Measured dead ends (do not retry blindly)

v2 answering alone at altitude; thermal inversion as a main input; plain normalisation; render blur 2-3 px;
3x upscale + 2 px blur; 3x upscale as the main setting (fails the map-half check); LightGlue tile branch on
Pokhran; Dahisar calibration constants on Pokhran; MINIMA-RoMa with our accept rule (round 6) and with geometry checks (29 Nov);
answering from coarse-search agreement (29 Nov); a precision round on Pokhran (its offsets are per flight leg); no render blur at all
(round 7: Pokhran -177); NIR band alone (round 5b: 3 wrong).

## 6. Pending

| Item | Status |
|---|---|
| Round 9: Jetson-speed and terrain stress tests of v7.3 | prepared (`slurm/submit_round9.sh`) |
| Height above ground per candidate (`alt_takeoff_pt_dem` + GLO-30) | after round 9 |
| Teammate's MIND pass (v8) on v7.3 = v7.4 candidate | merged; round 10 prepared (`slurm/submit_round10.sh`) |
| Jetson timing (Orin Nano), official harness on the x86 twin | team |
| Jetson timing of v7.3 (Orin Nano, **no time limit**, to see the real time per frame) | team (Yasir) |
| Package v7.3 into the container (with `--time-limit`) | open |

## 7. Plan for the final week (28 Nov - ~5 Dec; updated 29 Nov)

Order chosen by expected gain on the *unseen* final, not on Pokhran.

| Day | Work | Why |
|---|---|---|
| 1 (28 Nov, done) | Rounds 5, 5b, 6, 7: Dahisar + Airbus, bands, night proxy, RoMa probe, blur by shrink factor -> v7.2. | generalisation check |
| 2 (29 Nov) | Round 8 (v7.2 on the real band maps) + v2-alone cap scored offline. Jetson timing request to the team. Start packaging v7.2 into the container. | wrong answers on new maps; the submission must run |
| 3 | Jetson timing and memory (Orin Nano run, official harness on the x86 twin). Speed fixes where needed (fewer candidates at altitude, TensorRT). | a frame past 30 s scores 0 |
| 4 | Record-only precision round (pose on wider matches, pooled fits); night proxy with v7.2. | 639 precision points; night |
| 5 | Package the final model; test with the harness and on the Orin Nano; 100 x 100 km preparation timing. | the submission must run |
| 6 | Freeze. One held-out run (new seeds) for the final figure; final report. | an honest number |
