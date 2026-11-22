"""
DEV: offline study of the satwarp candidate list from a record-all benchmark CSV written by
scripts/dev_benchmark.py with the v3 code (columns ``sw_cands``, ``sw_fits``, ``gt_x``, ``gt_y``).

  * recall@K of the verified list under different orderings (coarse score, Swin similarity,
    fused with several weights), so the re-ranking weight is chosen from data, not guessed;
  * early-stopping rules for the verifier (stop after n_min candidates once the best fit has
    >= I_stop inliers and the rule gate accepts), with the answers they would change and the
    share of candidate verifications they save.

    python scripts/analyze_candidates.py --bench dump/v3_A.csv --max-alt 200
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_confidence import points  # noqa: E402

HIT_M = 30.0


def _cands(row):
    c = json.loads(row["sw_cands"])
    x = np.array([v[0] for v in c], float); y = np.array([v[1] for v in c], float)
    src = np.array([v[2] for v in c])
    score = np.array([np.nan if v[3] is None else v[3] for v in c], float)
    swin = np.array([np.nan if len(v) < 5 or v[4] is None else v[4] for v in c], float)
    d = np.hypot(x - row["gt_x"], y - row["gt_y"])
    return dict(x=x, y=y, src=src, score=score, swin=swin, dist=d)


def _z(v):
    v = np.asarray(v, float)
    m = np.isfinite(v)
    if m.sum() < 2:
        return np.zeros_like(v)
    out = np.full_like(v, np.nan)
    out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    return out


def recall_table(df, ks=(10, 20, 40, 60, 80, 120), weights=(0.0, 0.5, 1.0, 2.0)):
    rows = []
    orders = {"recorded order": None, "coarse score (dense only)": "score", "swin sim (dense only)": "swin"}
    for w in weights:
        orders[f"fused w={w:g} (dense) + swin windows interleaved"] = ("fused", w)
    res = {k: np.zeros(len(ks)) for k in orders}
    n = 0
    any_hit = 0
    for _, r in df.iterrows():
        if not isinstance(r.get("sw_cands"), str):
            continue
        c = _cands(r)
        n += 1
        any_hit += bool((c["dist"] <= HIT_M).any())
        dense = c["src"] == "dense"
        for name, how in orders.items():
            if how is None:
                order = np.arange(len(c["dist"]))
            elif how in ("score", "swin"):
                idx = np.nonzero(dense)[0]
                key = c[how][idx]
                key = np.where(np.isfinite(key), key, -np.inf)
                order = idx[np.argsort(-key, kind="stable")]
            else:
                _, w = how
                idx = np.nonzero(dense)[0]
                sw = c["swin"][idx]
                fill = np.nanmin(sw) if np.isfinite(sw).any() else 0.0
                sw = np.where(np.isfinite(sw), sw, fill)
                fused = _z(c["score"][idx]) + w * _z(sw)
                dense_order = idx[np.argsort(-fused, kind="stable")]
                swin_idx = np.nonzero(~dense)[0]          # keep the recorded Swin windows, interleaved
                order = []
                for i in range(max(len(dense_order), len(swin_idx))):
                    if i < len(dense_order):
                        order.append(dense_order[i])
                    if i < len(swin_idx):
                        order.append(swin_idx[i])
                order = np.array(order, int)
            hit = c["dist"][order] <= HIT_M
            first = int(np.argmax(hit)) if hit.any() else 10 ** 9
            res[name] += np.array([first < k for k in ks], float)
    print(f"\nrecall@K of the truth (<= {HIT_M:g} m) among the satwarp candidates, {n} frames "
          f"(truth anywhere in the list: {any_hit / max(n, 1):.1%})")
    print(f"{'ordering':55s}" + "".join(f"  K={k:<4d}" for k in ks))
    for name, v in res.items():
        print(f"{name:55s}" + "".join(f"  {x / max(n, 1):6.1%}" for x in v))


def _decide(fits, R):
    good = sorted([f for f in fits if f[2]], key=lambda f: -f[1])
    if not good:
        return None
    best = good[0]
    rival = max([f[1] for f in good if math.hypot(f[3] - best[3], f[4] - best[4]) > R], default=0)
    return dict(inliers=best[1], rival=rival, x=best[3], y=best[4])


def early_stop_table(df, n_mins=(10, 20, 40), i_stops=(30, 40, 60), min_inl=25, min_ratio=1.5):
    rows = []
    frames = [r for _, r in df.iterrows() if isinstance(r.get("sw_fits"), str)]
    print(f"\nearly stopping of the satwarp verifier ({len(frames)} frames; rule: inliers >= {min_inl} and "
          f">= {min_ratio} x rival)")
    print(f"{'rule':28s} {'answered':>9s} {'<=1s':>6s} {'wrong':>6s} {'points':>7s} {'cands verified':>15s}")
    for n_min, i_stop in [(None, None)] + [(a, b) for a in n_mins for b in i_stops]:
        ans = le1 = wrong = 0; pts = 0.0; verified = 0; total = 0
        for r in frames:
            fits = json.loads(r["sw_fits"])
            R = max(3.0 * float(r["sigma"]), 25.0)
            total += len(fits)
            stop_at = len(fits)
            if n_min is not None:
                for n in range(n_min, len(fits) + 1):
                    d = _decide(fits[:n], R)
                    if d and d["inliers"] >= i_stop and d["inliers"] >= min_inl and d["inliers"] >= min_ratio * d["rival"]:
                        stop_at = n
                        break
            verified += stop_at
            d = _decide(fits[:stop_at], R)
            if d and d["inliers"] >= min_inl and d["inliers"] >= min_ratio * d["rival"]:
                ans += 1
                e = math.hypot(d["x"] - r["gt_x"], d["y"] - r["gt_y"]) / float(r["sigma"])
                p = points([e])[0]
                pts += p; le1 += p == 10; wrong += p < 0
        name = "verify all (current)" if n_min is None else f"stop: n>={n_min}, best>={i_stop}"
        print(f"{name:28s} {ans:9d} {le1:6d} {wrong:6d} {pts:7.0f} {verified / max(total, 1):14.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, nargs="+", required=True)
    ap.add_argument("--max-alt", type=float, default=0.0)
    ap.add_argument("--min-alt", type=float, default=0.0)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(p) for p in a.bench], ignore_index=True)
    if a.max_alt:
        df = df[df.alt < a.max_alt]
    if a.min_alt:
        df = df[df.alt >= a.min_alt]
    print(f"{len(df)} frames, altitude {df.alt.min():.0f}-{df.alt.max():.0f} m")
    recall_table(df)
    early_stop_table(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
