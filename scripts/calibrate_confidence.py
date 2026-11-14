"""
Calibrate the match / no_match decision from a dev benchmark CSV.

Fits an L2-regularised logistic regression predicting P(error <= 8 sigma)
from the localiser's peak-distinctiveness features, using K-fold
cross-validated predictions to choose the acceptance threshold that
maximises the official points (+10/+6/+3/0/-20, decline = 0).  A safety
margin is applied: among thresholds whose CV points are within
``--tolerance`` of the best, the most conservative (highest) one is chosen,
since the blind region differs from the dev region.

Usage:
    python scripts/calibrate_confidence.py --bench dump/bench.csv \
        --out weights/confidence_model.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["coarse_s1", "coarse_margin", "coarse_ratio", "coarse_z",
            "fine_s1", "fine_margin", "fine_ratio",
            "verify_s1", "verify_margin", "verify_ratio",
            "best_coarse_rank", "coarse_shift_m", "abs_yaw_off", "abs_log_scale", "log_alt", "tilt_deg",
            # swin_lg / dense_lg (src/geoloc/lg_localizer.py LG_FEATURES); a bench CSV has one set or the other
            "lg_inliers", "lg_inlier_frac", "lg_cluster", "lg_minor_std", "lg_rmse",
            "lg_abs_log_scale", "lg_rot", "lg_coverage", "lg_extrap", "lg_ratio",
            "lg_alternatives", "lg_two_sources", "lg_rescue", "kit_accept",
            "coarse_tile_rank", "coarse_tile_s1", "coarse_tile_ratio"]


def fit_logreg(X, y, l2=1.0, iters=3000, lr=0.1):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = X.T @ (p - y) / n + l2 * w / n
        gb = float(np.mean(p - y))
        w -= lr * gw
        b -= lr * gb
    return w, b


def points(ratio):
    r = np.asarray(ratio, float)
    out = np.full(r.shape, -20.0)
    out[r <= 8] = 0
    out[r <= 4] = 3
    out[r <= 2] = 6
    out[r <= 1] = 10
    out[np.isnan(r)] = -20.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("weights/confidence_model.json"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--tolerance", type=float, default=0.03, help="fraction of best CV points")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.bench], ignore_index=True)
    df = df.dropna(subset=["err"]).reset_index(drop=True)   # rows that produced a position
    feats = [f for f in FEATURES if f in df.columns]
    X = df[feats].to_numpy(float)
    y = (df["ratio"].fillna(1e9) <= 8.0).to_numpy(float)
    pts = points(df["ratio"].fillna(1e9))
    mean, std = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mean) / std

    rng = np.random.default_rng(0)
    fold = rng.integers(0, args.folds, len(df))
    cv = np.zeros(len(df))
    for k in range(args.folds):
        tr, te = fold != k, fold == k
        w, b = fit_logreg(Xs[tr], y[tr], args.l2)
        cv[te] = 1 / (1 + np.exp(-(Xs[te] @ w + b)))

    ths = np.linspace(0.3, 0.99, 70)
    tot = np.array([pts[cv >= t].sum() for t in ths])
    best = tot.max()
    ok = ths[tot >= best - args.tolerance * max(abs(best), 1.0)]
    th = float(ok.max()) if len(ok) else 0.9
    w, b = fit_logreg(Xs, y, args.l2)

    n = len(df)
    acc = cv >= th
    print(f"samples={n}  positives(<=8sigma)={int(y.sum())}")
    print(f"oracle points (answer only good ones): {np.clip(pts,0,None).sum():.0f}")
    print(f"chosen threshold={th:.3f}  CV answered={acc.sum()}  CV points={pts[acc].sum():.0f} "
          f"(-20s: {(pts[acc] < 0).sum()})  score={60*max(0,pts[acc].sum()/(10*n)):.2f}/60")
    for t, s in zip(ths[::7], tot[::7]):
        print(f"  th={t:.2f}  pts={s:.0f}  answered={(cv>=t).sum()}  wrong={(pts[cv>=t]<0).sum()}")
    model = {"features": feats, "coef": w.tolist(), "intercept": b,
             "mean": mean.tolist(), "std": std.tolist(), "threshold": th,
             "trained_on": [str(p) for p in args.bench], "n": n}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
