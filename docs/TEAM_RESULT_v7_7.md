# v7.7 (branch `nikhil`): team summary, 30 Nov 2026

Config `configs/pipeline_config_v7_7.yaml`. Full explanation and every result: [PIPELINE_v7_7.md](PIPELINE_v7_7.md).
Merge notes: [MERGE_NOTES_nikhil.md](MERGE_NOTES_nikhil.md). Pokhran = the same satellite product as the final map.
All runs with the 30 s plan on, prior up to 5 km off at random, 0 wrong answers in every run below.

| Pokhran, 500 frames | Points | Score | /60 |
|---|---|---|---|
| v6b (team baseline, H100) | 3296 | 65.9 % | 39.6 |
| v7.1 (H100) | 3813 | 76.3 % | 45.8 |
| **v7.7, H100, priors seed 7** | **3857** | **77.1 %** | **46.3** |
| **v7.7, H100, held-out priors seed 23** | **3832** | **76.6 %** | **46.0** |
| **v7.7 at Jetson Orin Nano speed** (validated emulator) | **3804** | **76.1 %** | **45.6** |
| v7.7 at night (inverted thermal), Set A, Jetson speed | 1686 / 2500 | 67.4 % | 40.5 |

By altitude (v7.7, H100): 0-300 m 85.0 %, 300-1000 m 85.0 %, 1000-2000 m 70.2 %, >= 2000 m 35.6 %.

**Robustness checks**: ground 15 % above take-off (terrain): 1864 / 2500, 0 wrong (v7.3: 1701, 2 wrong);
6x slower hardware: about level with v7.6; real Jetson Orin Nano (team run): 4.5x slower than the H100, peak RAM
4.2 / 7.6 GB, same answers as the H100.

**Submission**: the container (`deploy/build_team_folder.sh` + `code/run serve`) gives the benchmark's score through
the official serve protocol (v7.7 Set B: 1934 = 1934), start-up ~26 s, no frame over 30 s.

**Comparing pipelines**: use the 30 s plan (`--time-limit`) and the same priors seed; a run without the time limit
on an H100 is optimistic for the Jetson.
