"""Feasibility probe (docs/V8_MIND_DEM_FEASIBILITY.md), GPU, about 10 min.  Nothing here is tuned; Set A / B
(seed 7) only, the held-out seeds are not touched.

Part 1, MIND as a separate verification pass.  For the frames below 200 m that v6b fails (dump/v6/v6b_{A,B}.csv,
< 10 points) and whose truth is *not* in satwarp's checked list, but *is* in the MIND nominal top-20
(dump/v5/coarse_{A,B}_mind.jsonl): run satwarp exactly as a MIND pass would, at the MIND peak that holds the truth,
with the base input, the v6 variants (inverted, upscale 1.5) and the +-4 m diagonal shifts.  Also at the exact
truth (oracle).  Prints the best fit and whether it would pass the 25-inlier rule against the frame's best fit
elsewhere (the rival from v6b's satwarp pool).

Part 2, DEM height.  For every frame, satwarp at the exact truth (base input).  On fits with >= 25 inliers and
geometry OK, correlate the fitted log scale with log(AGL / alt), where AGL = alt + alt_takeoff_pt_dem - SRTM(nadir)
(pipeline_handoff/dem/srtm).  If the DEM explained the per-frame scale error, the slope would be near +-1.

    python scripts/mind_dem_probe.py > dump/v8/mind_dem_probe.txt
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from mind_merge_study import first_hit, load_mind  # noqa: E402
from src.pipeline import OnlinePipeline  # noqa: E402

HIT = 30.0
pipe = OnlinePipeline(ROOT / "configs/pipeline_config_v6b.yaml")
loc = pipe._impl.localizer
sw = loc.satwarp
md = pd.read_csv(ROOT / "dataset/images/metadata.csv").set_index("filename")


def query(fn, invert=False, up=None):
    row = md.loc[fn]
    meta = {k: v for k, v in row.to_dict().items() if "gtruth" not in k}
    meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
    cam = loc._camera(meta)
    raw = cv2.imread(str(ROOT / "dataset/images" / fn), cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
    up0 = sw.up
    if up is not None:
        sw.up = float(up)
    try:
        return sw.prepare_query(raw, cam, gamma, invert=invert)
    finally:
        sw.up = up0


def run_variant(fn, inv, up, cx, cy, shifts):
    up0 = sw.up
    if up is not None:
        sw.up = float(up)
    try:
        q = query(fn, inv, up)
        return [sw.verify(q, cx + dx, cy + dy) for dx, dy in shifts] if q is not None else []
    finally:
        sw.up = up0


def part1():
    print("## Part 1. satwarp at the MIND peak, frames v6b fails whose truth only MIND lists (top-20)\n")
    print("| Set | Frame | Alt | MIND rank | MIND peak to truth (m) | best inliers at MIND peak (variant) | geom OK | "
          "error of that fit (m) | oracle at truth | v6b rival | would pass 25 / 1.5x |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    shifts = [(0, 0), (4, 4), (4, -4), (-4, 4), (-4, -4)]
    for S in "AB":
        d = pd.read_csv(ROOT / f"dump/v6/v6b_{S}.csv")
        mind = load_mind(ROOT / f"dump/v5/coarse_{S}_mind.jsonl")
        d = d[d.alt < 200]
        pts = np.where(d.status == "match", d.pts_if_answer, 0)
        lost = d[pts < 10]
        checked = (lost.gt_swcand_rank >= 0) & (lost.gt_swcand_rank < lost.satwarp_n_verified.fillna(0))
        for _, r in lost[~checked].iterrows():
            peaks = mind.get(r.filename, [])
            k = first_hit(peaks, r.gt_x, r.gt_y)
            if k >= 20:
                continue
            px, py = peaks[k]
            fits = []
            for name, inv, up in (("base", False, None), ("inverted", True, None), ("up1.5", False, 1.5)):
                for v in run_variant(r.filename, inv, up, px, py, shifts if name == "base" else [(0, 0)]):
                    v["var"] = name; fits.append(v)
            ok = [f for f in fits if f["geom_ok"]] or fits
            b = max(ok, key=lambda f: f["inliers"]) if ok else {"inliers": 0, "geom_ok": False, "x": px, "y": py, "var": "-"}
            orc = run_variant(r.filename, False, None, r.gt_x, r.gt_y, [(0, 0)])
            oi = orc[0]["inliers"] if orc else 0
            rival = 0
            if isinstance(r.sw_fits, str):
                for f in json.loads(r.sw_fits):
                    if f[2] and math.hypot(f[3] - r.gt_x, f[4] - r.gt_y) > HIT:
                        rival = max(rival, f[1])
            err = math.hypot(b["x"] - r.gt_x, b["y"] - r.gt_y)
            passes = b["geom_ok"] and b["inliers"] >= 25 and b["inliers"] >= 1.5 * rival
            print(f"| {S} | {r.filename[:8]} | {r.alt:.0f} | {k} | {math.hypot(px - r.gt_x, py - r.gt_y):.1f} | "
                  f"{b['inliers']} ({b['var']}) | {b['geom_ok']} | {err:.1f} | {oi} | {rival} | {'yes' if passes else 'no'} |")
            sys.stdout.flush()


def part2():
    print("\n## Part 2. Fitted satwarp scale at the truth vs the DEM height ratio\n")
    dem = rasterio.open(ROOT / "pipeline_handoff/dem/srtm/srtmgl1_reference_area.tif")
    z = dem.read(1).astype(float)
    rows = []
    for fn, row in md.iterrows():
        r_, c_ = dem.index(row.lon_gtruth, row.lat_gtruth)
        agl = row.alt + row.alt_takeoff_pt_dem - z[r_, c_]
        gx, gy = loc.map.lonlat_to_xy(row.lon_gtruth, row.lat_gtruth)
        q = query(fn)
        if q is None:
            continue
        v = sw.verify(q, gx, gy)
        if v["geom_ok"] and v["inliers"] >= 25:
            rows.append(dict(fn=fn, alt=row.alt, agl=agl, scale=v["scale"], inl=v["inliers"]))
    t = pd.DataFrame(rows)
    t["x"] = np.log(t.agl / t.alt); t["y"] = np.log(t.scale)
    print(f"fits used: {len(t)} of {len(md)} frames (>= 25 inliers, geometry OK at the truth)\n")
    print("| Band | n | median fitted scale | sd log scale | median AGL/alt | sd log(AGL/alt) | corr | slope |")
    print("|---|---|---|---|---|---|---|---|")
    for name, m in (("all", t.alt > 0), ("< 200 m", t.alt < 200), (">= 200 m", t.alt >= 200)):
        s = t[m]
        if len(s) < 5:
            continue
        c = np.corrcoef(s.x, s.y)[0, 1]
        slope = np.polyfit(s.x, s.y, 1)[0]
        print(f"| {name} | {len(s)} | {np.exp(s.y.median()):.3f} | {s.y.std():.3f} | {np.exp(s.x.median()):.3f} | "
              f"{s.x.std():.3f} | {c:+.2f} | {slope:+.2f} |")
    out = ROOT / "dump/v8/dem_scale_probe.csv"
    t.to_csv(out, index=False)
    print(f"\nper-frame table: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    (ROOT / "dump/v8").mkdir(parents=True, exist_ok=True)
    part1()
    part2()
