# Jetson timing run (for Yasir)

**Why:** every score we have is from an H100. The final runs on a Jetson Orin NX 16 GB at 15 W with 30 s per image.
Our stress test says: if the Jetson is ~6x slower than the H100 we lose ~3 %, if ~12x slower ~18 %. This run tells us
which, and where the time goes. It runs **without the time limit**, so we see the real time each frame needs.

**Version:** branch `nikhil`, config `configs/pipeline_config_v7_6.yaml` (v7.6, our current model; `..._v7_6_candidate.yaml` has the same settings).

## What you need

1. The code: `git clone -b nikhil https://github.com/YasirZak/InterIIT-15-Ideaforge && cd InterIIT-15-Ideaforge`
   (or `git pull` on branch `nikhil`). Model weights come with git, except one file:
2. `weights/swin_tiny_patch4_window7_224.safetensors` (114 MB, not in git): Nikhil sends the copy command (team server, `code/weights/`).
3. The Pokhran map artefacts (20 GB) and the Pokhran images + `metadata.csv` onto the SSD (Nikhil sends the copy commands):
   - map: everything in the HPC folder `~/nikhil_hp3/maps/pokhran/`
   - images: the HPC folder `~/provided_datasets/pokhran/images/`
4. Python with the team environment (torch with CUDA, opencv, kornia, timm, rasterio, pyproj, pandas, pyyaml, scipy).
   Easiest: the team's Docker image (midterm image works). Native Python works too.

## Run

Set the power mode the final uses (15 W; on an Orin Nano the closest is its 15 W mode), then:

```
bash scripts/jetson_timing.sh <map folder> <images folder>
```

- 50 frames (every 10th, all altitudes), roughly 10-30 min. `bash scripts/jetson_timing.sh <map> <images> 5` = 100 frames.
- With Docker, mount the repo and the drive and run the same line inside the container; `tegrastats` then has to run
  on the host: `tegrastats --interval 1000 --logfile tegra.log` in a second terminal.

## Second run: with the 30 s plan on

The first run (no limit) shows the real time per frame. The second shows what the submission does on the Jetson
(every stage stops in time, frames should stay under 30 s):

```
TIME_LIMIT=1 bash scripts/jetson_timing.sh <map folder> <images folder>
```

Its folder ends in `_limit`. Send it back the same way.

## Send back

Copy the whole folder `jetson_timing_<date>/` to the team server folder Nikhil gives you (`jetson_results/`), so it can
be analysed directly. It holds `summary.txt` (time per altitude band, frames over 30 s, peak RAM), `nolimit.csv`
(per-frame stage times), `nolimit.log`, `tegrastats.log`, `run_info.txt` (device, power mode, commit).

Also say which device (Orin Nano 8 GB / Orin NX 16 GB) and power mode. An Orin Nano is slower and has half the memory
of the final Orin NX, so its times are an upper bound; if it runs out of memory, send the log anyway - that is useful too.
