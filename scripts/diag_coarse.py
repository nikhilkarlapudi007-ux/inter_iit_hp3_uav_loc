"""
Diagnostic: how well does the TRUE position score on the coarse correlation
surface?  For each image reports the best score, the score at the GT
placement and the number of distinct peaks beating GT, for a set of
descriptor / resolution settings.  Search radius can be reduced for speed
(GT rank within a smaller disc is a lower bound on the problem).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.geoloc import features as F  # noqa: E402
from src.geoloc.geometry import CameraFrame, orthorectify, to_uint8_robust, undistort  # noqa: E402
from src.geoloc.matcher import MapSpectrum, correlate, fast_shape  # noqa: E402
from src.geoloc.refmap import ReferenceMap  # noqa: E402


def run(r, rm, res, radius, feat_kw, pre=None):
    cam = CameraFrame.from_metadata(r._asdict())
    x0, y0 = rm.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
    gamma = rm.grid_convergence_deg(r.lon_gtruth, r.lat_gtruth)
    raw = cv2.imread(f"dataset/images/{r.filename}", cv2.IMREAD_UNCHANGED)
    img = undistort(to_uint8_robust(raw).astype(np.float32), cam)
    if pre:
        img = pre(img)
    o, m, nd = orthorectify(img, cam, res, rot_extra_deg=gamma)
    tf, tv = F.cfog(o, m, **feat_kw)
    ext = max(o.shape) * res
    mimg, mval, (xl, yt) = rm.read(x0, y0, radius + ext, radius + ext, res)
    mf, mv = F.cfog(mimg, mval.astype(np.uint8), **{**feat_kw, "erode_px": 1})
    ms = MapSpectrum(mf, mv, fast_shape(*mf.shape[:2]))
    sc = correlate(ms, tf, tv).score
    Hs, Ws = sc.shape
    cols = (np.arange(Ws) + nd[0] + 0.5) * res + xl
    rows = yt - (np.arange(Hs) + nd[1] + 0.5) * res
    d2 = (cols[None, :] - x0) ** 2 + (rows[:, None] - y0) ** 2
    allowed = d2 <= radius ** 2
    near = d2 <= (2.5 * res + 5) ** 2
    s = np.where(allowed, sc, -np.inf)
    gt = float(s[near].max())
    # count distinct peaks above gt (non-max suppression on a grid)
    k = max(3, int(min(tf.shape[:2]) * 0.5))
    mx = cv2.dilate(np.where(np.isfinite(s), s, -9).astype(np.float32), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    peaks = (s == mx) & np.isfinite(s) & (s > gt) & ~near
    return gt, float(s.max()), int(peaks.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--radius", type=float, default=2000)
    ap.add_argument("--res", type=float, nargs="+", default=[2.0, 4.0])
    args = ap.parse_args()
    df = pd.read_csv("dataset/images/metadata.csv").iloc[::args.every]
    rm = ReferenceMap("dataset/reference/mosaic_1m.tif")
    settings = {
        "cfog9_s1.5": dict(n_orient=9, spatial_sigma=1.5),
        "cfog9_s3": dict(n_orient=9, spatial_sigma=3.0, pre_sigma=1.5),
        "cfog6_s2": dict(n_orient=6, spatial_sigma=2.0, pre_sigma=1.0),
    }
    rows = []
    for name, kw in settings.items():
        for res in args.res:
            t0 = time.time()
            ranks = []
            for r in df.itertuples(index=False):
                gt, best, nab = run(r, rm, res, args.radius, kw)
                ranks.append(nab)
                rows.append(dict(setting=name, res=res, file=r.filename, alt=r.alt, gt=gt, best=best, n_above=nab))
            ranks = np.array(ranks)
            print(f"{name:12s} res={res:4.1f}  top1={np.mean(ranks==0):.0%}  top3={np.mean(ranks<3):.0%} "
                  f"top10={np.mean(ranks<10):.0%}  median_rank={np.median(ranks):.0f}  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv("dump/diag_coarse.csv", index=False)


if __name__ == "__main__":
    main()
