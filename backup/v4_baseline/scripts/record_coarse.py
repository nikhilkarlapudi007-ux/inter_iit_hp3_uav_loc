"""
DEV: record the complete coarse-retrieval output of the v3 pipeline for every dev frame, so that
retrieval variants (re-ranking features, fusion weights, list depth) can be evaluated offline
without running the verifiers.

Per frame (one JSON line in --out):
  prior (lat, lon) drawn exactly as scripts/dev_benchmark.py does (same --start/--every/--seed),
  truth position (gx, gy), coarse resolution, the top --n-peaks dense CFOG peaks with
  [x, y, cfog_score, swin_sim, local_score, local_x, local_y], the coarse score at the truth
  (best score within 2.5 px + 5 m of the truth), the top Swin windows [x, y, sim], and timings.
  local_score is the 1 m/px CFOG re-score of each peak (the v2 verify tier), a candidate
  re-ranking feature.  The north-up 1 m ortho crop that the Swin query uses is saved as PNG
  under --crops (training data for a cross-modal re-ranker).

    python scripts/record_coarse.py --start 0 --every 2 --seed 7 --out dump/coarse_A.jsonl
    python scripts/record_coarse.py --start 1 --every 2 --seed 7 --out dump/coarse_B.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dev_benchmark import offset_point  # noqa: E402
from src.geoloc.geometry import orthorectify, to_uint8_robust, undistort  # noqa: E402
from src.pipeline import OnlinePipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/pipeline_config_v3.yaml")
    ap.add_argument("--metadata", type=Path, default=ROOT / "dataset/images/metadata.csv")
    ap.add_argument("--images-dir", type=Path, default=ROOT / "dataset/images")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--offset-m", type=float, default=5000.0)
    ap.add_argument("--max-alt", type=float, default=0.0, help="only frames below this altitude (offsets unchanged)")
    ap.add_argument("--n-peaks", type=int, default=300)
    ap.add_argument("--local-top", type=int, default=300, help="peaks re-scored at --local-res (0 = off)")
    ap.add_argument("--local-res", type=float, default=1.0)
    ap.add_argument("--swin-k", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crops", type=Path, default=ROOT / "dump/coarse_crops")
    a = ap.parse_args()

    pipe = OnlinePipeline(a.config)
    loc = pipe._impl.localizer                 # LGLocalizer: dense coarse search + Swin index + map
    dense = loc.dense
    dense.cfg.n_coarse_peaks = a.n_peaks       # the same depth at every altitude for this study
    dense.cfg.n_coarse_peaks_low = a.n_peaks
    n_orient = dense.cfg.coarse_n_orient
    df = pd.read_csv(a.metadata).iloc[a.start::a.every]
    if a.limit:
        df = df.head(a.limit)
    rng = np.random.default_rng(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.crops.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["filename"] for l in a.out.read_text(encoding="utf-8").splitlines() if l.strip()}
    fh = a.out.open("a", encoding="utf-8")
    for i, r in enumerate(df.itertuples(index=False)):
        lat, lon = offset_point(r.lat_gtruth, r.lon_gtruth, a.offset_m, rng)     # always drawn (same sequence)
        if r.filename in done or (a.max_alt and r.alt >= a.max_alt):
            continue
        t0 = time.perf_counter()
        meta = r._asdict(); meta.update(lat=lat, lon=lon)
        cam = loc._camera(meta)
        raw = cv2.imread(str(a.images_dir / r.filename), cv2.IMREAD_UNCHANGED)
        img = undistort(to_uint8_robust(raw).astype(np.float32), cam)
        x0, y0 = loc.map.lonlat_to_xy(lon, lat)
        gx, gy = loc.map.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
        gamma = loc.map.grid_convergence_deg(lon, lat)
        peaks, cres, cinfo = dense.coarse_search(img, cam, x0, y0, gamma)
        t_coarse = time.perf_counter() - t0
        # score at the truth: best coarse score within 2.5 px + 5 m of the true nadir
        temps = dense._templates(img, cam, cres, gamma, [0.0], [1.0], n_orient)
        tp, _ = dense._search(temps, cres, gx, gy, 2.5 * cres + 5.0, 1, n_orient)
        truth_score = float(tp[0]["score"]) if tp else float("nan")
        # Swin similarity of the window at each peak, and the top windows
        t1 = time.perf_counter()
        ortho, mask, nadir = orthorectify(img, cam, 1.0, rot_extra_deg=gamma, max_extent_m=8.0 * max(cam.alt, 100.0))
        qs = loc.swin.query_sims(ortho, mask, nadir, x0, y0, loc._radius())
        pts = [(p["x"], p["y"]) for p in peaks]
        sims = loc.swin.point_sims(qs, pts, 0.5 * float(qs["side"])) if pts else np.zeros(0)
        short = 2.0 * min(cam.cx, cam.cy) * max(cam.alt, 1.0) / cam.fx
        windows = loc.swin.rank_windows_from(qs, a.swin_k, 0.2 * short)
        crop, side_m, _ = loc.swin.query_image(ortho, mask, nadir)
        cv2.imwrite(str(a.crops / (Path(r.filename).stem + ".png")), crop)
        t_swin = time.perf_counter() - t1
        # local fine-resolution re-score of the peaks (the v2 verify tier)
        t2 = time.perf_counter()
        local = {}
        if a.local_top > 0 and peaks:
            fres = max(a.local_res, dense.cfg.fine_gsd_factor * cam.gsd)
            vt = dense._templates(img, cam, fres, gamma, [0.0], [1.0], dense.cfg.n_orient)
            frad = max(dense.cfg.fine_search_m, 2.5 * cres)
            for j, p in enumerate(peaks[: a.local_top]):
                vp, _ = dense._search(vt, fres, p["x"], p["y"], frad, 1, dense.cfg.n_orient)
                if vp:
                    local[j] = (float(vp[0]["score"]), float(vp[0]["x"]), float(vp[0]["y"]))
        t_local = time.perf_counter() - t2
        rec = dict(filename=r.filename, alt=float(r.alt), lat=lat, lon=lon, gx=gx, gy=gy, cres=cres,
                   footprint_m=2.0 * cam.cx * cam.alt / cam.fx, side_m=side_m, swin_side=int(qs["side"]),
                   truth_score=truth_score, best_score=float(peaks[0]["score"]) if peaks else float("nan"),
                   coarse_z=float(cinfo.get("z", 0.0)), n_peaks=len(peaks),
                   peaks=[[round(p["x"], 1), round(p["y"], 1), round(float(p["score"]), 5),
                           None if not np.isfinite(sims[j]) else round(float(sims[j]), 4),
                           *(([round(local[j][0], 5), round(local[j][1], 1), round(local[j][2], 1)]) if j in local
                             else [None, None, None])] for j, p in enumerate(peaks)],
                   swin_windows=[[round(w["x"], 1), round(w["y"], 1), round(w["score"], 4)] for w in windows],
                   t_coarse=t_coarse, t_swin=t_swin, t_local=t_local)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        d = [math.hypot(p["x"] - gx, p["y"] - gy) for p in peaks]
        near = [j for j, x in enumerate(d) if x <= 30.0]
        print(f"[{i + 1}/{len(df)}] alt={r.alt:6.1f} res={cres:g} peaks={len(peaks)} truth_rank={near[0] if near else -1} "
              f"min_dist={min(d) if d else float('nan'):6.1f} truth/best={truth_score / max(peaks[0]['score'], 1e-6) if peaks else float('nan'):.2f} "
              f"t={t_coarse:.1f}+{t_swin:.1f}+{t_local:.1f}s", flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
