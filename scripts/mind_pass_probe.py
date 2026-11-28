"""Feasibility probe 2 (docs/V8_MIND_DEM_FEASIBILITY.md), GPU, about 10 min.  Set A / B (seed 7) only.

Simulates a *separate MIND verification pass* on every frame below 200 m that v6b declines
(dump/v6/v6b_{A,B}.csv): satwarp on the MIND nominal top-K peaks (dump/v5/coarse_{A,B}_mind.jsonl) with the base
input + the +-4 m diagonal shifts, the inverted input and upscale 1.5 (the v6 rescue inputs).  The new fits are
pooled with v6b's satwarp fits of that frame (column sw_fits) and the v6b accept rule is re-applied:
geometry OK, >= 25 inliers, >= 1.5 x the best geometry-OK fit more than 30 m away.  Counts correct and wrong
accepts for K = 1, 3, 5, and for stricter rules (only for fits coming from the MIND pass).

    python scripts/mind_pass_probe.py > dump/v8/mind_pass_probe.txt
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mind_dem_probe import run_variant  # noqa: E402  (loads the v6b pipeline once)
from mind_merge_study import load_mind  # noqa: E402

SHIFTS = [(0, 0), (4, 4), (4, -4), (-4, 4), (-4, -4)]
KMAX = 5


def pts(ratio):
    return 10 if ratio <= 1 else 6 if ratio <= 2 else 3 if ratio <= 4 else 0 if ratio <= 8 else -20


rows = []
for S in "AB":
    d = pd.read_csv(ROOT / f"dump/v6/v6b_{S}.csv")
    mind = load_mind(ROOT / f"dump/v5/coarse_{S}_mind.jsonl")
    d = d[(d.alt < 200) & (d.status != "match")]
    for _, r in d.iterrows():
        pool = []
        if isinstance(r.sw_fits, str):
            pool = [dict(x=f[3], y=f[4], inliers=f[1], geom_ok=bool(f[2]), k=-1) for f in json.loads(r.sw_fits)]
        for k, (px, py) in enumerate(mind.get(r.filename, [])[:KMAX]):
            for name, inv, up in (("base", False, None), ("inverted", True, None), ("up1.5", False, 1.5)):
                for v in run_variant(r.filename, inv, up, px, py, SHIFTS if name == "base" else [(0, 0)]):
                    pool.append(dict(x=v["x"], y=v["y"], inliers=v["inliers"], geom_ok=v["geom_ok"], k=k))
        rows.append(dict(S=S, fn=r.filename, alt=r.alt, sigma=r.sigma, gx=r.gt_x, gy=r.gt_y, pool=pool))
        sys.stdout.flush()


def decide(row, K, min_inl, min_ratio):
    pool = [f for f in row["pool"] if f["k"] < K]
    ok = [f for f in pool if f["geom_ok"]]
    if not ok:
        return None
    best = max(ok, key=lambda f: f["inliers"])
    rival = max([f["inliers"] for f in ok if math.hypot(f["x"] - best["x"], f["y"] - best["y"]) > 30] or [0])
    need_i, need_r = (min_inl, min_ratio) if best["k"] >= 0 else (25, 1.5)
    if best["inliers"] >= need_i and best["inliers"] >= need_r * rival:
        return math.hypot(best["x"] - row["gx"], best["y"] - row["gy"]) / row["sigma"], best
    return None


print("## Separate MIND pass on the frames v6b declines below 200 m\n")
print(f"declined frames: Set A {sum(r['S'] == 'A' for r in rows)}, Set B {sum(r['S'] == 'B' for r in rows)}\n")
print("| K (MIND peaks) | rule for MIND fits | Set A correct / wrong / points | Set B correct / wrong / points |")
print("|---|---|---|---|")
for K in (1, 3, 5):
    for mi, mr in ((25, 1.5), (30, 2.0), (40, 2.0)):
        cells = []
        for S in "AB":
            c = w = p = 0
            for row in (x for x in rows if x["S"] == S):
                res = decide(row, K, mi, mr)
                if res is None:
                    continue
                q = pts(res[0]); p += q
                if q < 0:
                    w += 1
                else:
                    c += 1
            cells.append(f"{c} / {w} / {p:+d}")
        print(f"| {K} | >= {mi} inliers, >= {mr} x rival | {cells[0]} | {cells[1]} |")

print("\n### Accepts at K = 5, v6b rule (25 / 1.5x)\n")
print("| Set | Frame | Alt | MIND rank | inliers | rival | error (sigma) | points |")
print("|---|---|---|---|---|---|---|---|")
for row in rows:
    res = decide(row, 5, 25, 1.5)
    if res is None:
        continue
    ratio, b = res
    ok = [f for f in row["pool"] if f["geom_ok"]]
    rival = max([f["inliers"] for f in ok if math.hypot(f["x"] - b["x"], f["y"] - b["y"]) > 30] or [0])
    print(f"| {row['S']} | {row['fn'][:8]} | {row['alt']:.0f} | {b['k']} | {b['inliers']} | {rival} | {ratio:.2f} | {pts(ratio):+d} |")
