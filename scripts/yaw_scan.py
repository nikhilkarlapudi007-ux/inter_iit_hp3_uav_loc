"""
DEV (retrieval study): the coarse CFOG score at the TRUE position as a function of the yaw offset
applied to the thermal template, for every frame of a set.  Tells whether the lost low-altitude
frames are a yaw misalignment (score peaks away from 0 deg), whether the error is a constant bias
(same sign everywhere, i.e. a calibration fix) or a spread (needs hypotheses online), and how wide
the hypothesis range must be.  Resumable (appends one JSON line per frame, skips frames already done).

    python scripts/yaw_scan.py --start 1 --every 2 --seed 7 --max-alt 200 --out dump/yaw_scan_B.jsonl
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
from src.geoloc.geometry import to_uint8_robust, undistort  # noqa: E402
from src.geoloc.localizer import pick_cache_resolution  # noqa: E402
from src.pipeline import OnlinePipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/pipeline_config_v3.yaml")
    ap.add_argument("--metadata", type=Path, default=ROOT / "dataset/images/metadata.csv")
    ap.add_argument("--images-dir", type=Path, default=ROOT / "dataset/images")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--offset-m", type=float, default=5000.0)
    ap.add_argument("--max-alt", type=float, default=0.0)
    ap.add_argument("--yaws", type=float, nargs="+", default=[float(v) for v in range(-8, 9)])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    pipe = OnlinePipeline(a.config)
    loc = pipe._impl.localizer
    dense = loc.dense
    cfg = dense.cfg
    n_orient = cfg.coarse_n_orient
    df = pd.read_csv(a.metadata).iloc[a.start::a.every]
    rng = np.random.default_rng(a.seed)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["filename"] for l in a.out.read_text(encoding="utf-8").splitlines() if l.strip()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fh = a.out.open("a", encoding="utf-8")
    for i, r in enumerate(df.itertuples(index=False)):
        lat, lon = offset_point(r.lat_gtruth, r.lon_gtruth, a.offset_m, rng)     # same sequence as the recordings
        if r.filename in done or (a.max_alt and r.alt >= a.max_alt):
            continue
        t0 = time.perf_counter()
        meta = r._asdict(); meta.update(lat=lat, lon=lon)
        cam = loc._camera(meta)
        raw = cv2.imread(str(a.images_dir / r.filename), cv2.IMREAD_UNCHANGED)
        img = undistort(to_uint8_robust(raw).astype(np.float32), cam)
        gx, gy = loc.map.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
        gamma = loc.map.grid_convergence_deg(r.lon_gtruth, r.lat_gtruth)
        footprint = 2.0 * cam.cx * cam.alt / cam.fx
        cres = float(np.clip(footprint / cfg.coarse_template_px, cfg.coarse_min_res, cfg.coarse_max_res))
        if cfg.coarse_snap_to_cache:
            snap = pick_cache_resolution(cres, loc.map.cache_resolutions(n_orient), cfg.cache_snap_finer, cfg.cache_snap_coarser)
            if snap is not None:
                cres = snap
        scores = []
        for yo in a.yaws:
            temps = dense._templates(img, cam, cres, gamma, [yo], [1.0], n_orient)
            tp, _ = dense._search(temps, cres, gx, gy, 2.5 * cres + 5.0, 1, n_orient)
            scores.append(float(tp[0]["score"]) if tp else float("nan"))
        sc = np.array(scores)
        k = int(np.nanargmax(sc)) if np.isfinite(sc).any() else -1
        rec = dict(filename=r.filename, alt=float(r.alt), cres=cres, yaws=list(a.yaws), scores=scores,
                   best_yaw=(a.yaws[k] if k >= 0 else None), best_score=(scores[k] if k >= 0 else None),
                   score0=(scores[a.yaws.index(0.0)] if 0.0 in a.yaws else None), t=time.perf_counter() - t0)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(f"[{i + 1}/{len(df)}] alt={r.alt:6.1f} best_yaw={rec['best_yaw']:+.0f} score {rec['score0']:.4f} -> {rec['best_score']:.4f} t={rec['t']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
