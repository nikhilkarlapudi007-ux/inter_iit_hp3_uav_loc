"""
DEV: fit the hybrid decision rules from a record-all benchmark CSV (Set A only), or
evaluate frozen rules on another CSV (Set B).

    fit : python scripts/fit_hybrid.py --bench dump/hyb_A.csv --out weights/hybrid_decision.json
    eval: python scripts/fit_hybrid.py --bench dump/hyb_B.csv --eval weights/hybrid_decision.json

Fitting (same protocol as scripts/calibrate_confidence.py):
  * satwarp gate per variant: L2 logistic on SW features predicting P(error <= 8 sigma),
    threshold from 5-fold CV points with the most conservative choice within 3 % of the best;
    the decision search below uses the *out-of-fold* accepts (no in-sample optimism);
  * decision search: altitude split x branch order x v2 fallback x "two branches agree" rule,
    scored with the unchanged PS points (+10/+6/+3/0/-20, decline 0) over *all* images,
    with a wall-clock budget simulation (a branch that would start after the budget is skipped).
LG and v2 gates are the existing calibrated models (fitted earlier on Set A).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_confidence import fit_logreg, points  # noqa: E402

SW_FEATURES = ["sw_inliers", "sw_rival", "sw_ratio", "sw_agree", "sw_rank", "sw_from_swin", "sw_abs_log_scale",
               "sw_rot", "sw_rmse", "sw_spread", "sw_matches", "sw_inlier_frac", "sw_n_verified",
               "log_alt", "tilt_deg"]
MIN_TIME = dict(lg=8.0, satwarp=1.5, v2=1.5)


def fit_gate(df, prefix, folds=5, l2=2.0, tol=0.03):
    """Returns (model dict, out-of-fold accept Series indexed like df)."""
    rows = df[df[f"{prefix}_ok"].astype(bool)].copy()
    feats = [f for f in SW_FEATURES if f"{prefix}__{f}" in rows]
    X = rows[[f"{prefix}__{f}" for f in feats]].to_numpy(float)
    ratio = rows[f"{prefix}_ratio"].fillna(1e9)
    y = (ratio <= 8.0).to_numpy(float)
    pts = points(ratio)
    mean, std = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mean) / std
    fold = np.random.default_rng(0).integers(0, folds, len(rows))
    cv = np.zeros(len(rows))
    for k in range(folds):
        tr, te = fold != k, fold == k
        w, b = fit_logreg(Xs[tr], y[tr], l2)
        cv[te] = 1 / (1 + np.exp(-(Xs[te] @ w + b)))
    ths = np.linspace(0.3, 0.99, 70)
    tot = np.array([pts[cv >= t].sum() for t in ths])
    ok = ths[tot >= tot.max() - tol * max(abs(tot.max()), 1.0)]
    th = float(ok.max()) if len(ok) else 0.9
    w, b = fit_logreg(Xs, y, l2)
    model = {"features": feats, "coef": w.tolist(), "intercept": float(b), "mean": mean.tolist(),
             "std": std.tolist(), "threshold": th, "n": int(len(rows))}
    oof = pd.Series(False, index=df.index)
    oof.loc[rows.index] = cv >= th
    print(f"  {prefix}: n={len(rows)} pos={int(y.sum())} th={th:.2f} CV answered={(cv>=th).sum()} "
          f"CV pts={pts[cv>=th].sum():.0f} wrong={(pts[cv>=th]<0).sum()}")
    return model, oof


def apply_gate(df, prefix, model):
    rows = df[df[f"{prefix}_ok"].astype(bool)]
    X = rows[[f"{prefix}__{f}" for f in model["features"]]].to_numpy(float)
    z = ((X - np.asarray(model["mean"])) / np.asarray(model["std"])) @ np.asarray(model["coef"]) + model["intercept"]
    acc = pd.Series(False, index=df.index)
    acc.loc[rows.index] = 1 / (1 + np.exp(-z)) >= model["threshold"]
    return acc


def rule_gate(df, prefix, min_inl=25, min_ratio=1.5):
    ok = df[f"{prefix}_ok"].astype(bool)
    return ok & (df[f"{prefix}__sw_inliers"].fillna(0) >= min_inl) & \
        (df[f"{prefix}__sw_inliers"].fillna(0) >= min_ratio * df[f"{prefix}__sw_rival"].fillna(0))


def simulate(df, accept, cfg, budget):
    """PS points of the cascade for every image (declines = 0). ``accept``: branch -> bool Series."""
    sw = cfg["sw"]
    pts = np.zeros(len(df)); used = [""] * len(df); over = 0
    for i, (idx, r) in enumerate(df.iterrows()):
        low = r.alt < cfg["split"]
        order = cfg["low"] if low else cfg["high"]
        t = r.t_coarse
        ans = None
        ran = {}
        for b in order:
            col = sw if b == "satwarp" else b
            if budget - t < MIN_TIME[b]:
                continue
            t += r.get(f"t_{col}", 0.0) if pd.notna(r.get(f"t_{col}")) else 0.0
            ran[b] = col
            if accept[col].loc[idx]:
                ans = col
                break
        if ans == "v2":
            # v2 alone: altitude limit and satwarp-contradiction veto (same rules as lg_localizer._hybrid)
            demote = cfg.get("v2max") is not None and r.alt > cfg["v2max"]
            cm = cfg.get("contra", 0) or 0
            swc = ran.get("satwarp")
            if (cm and swc and bool(r.get(f"{swc}_ok")) and pd.notna(r.get(f"{swc}_lat"))
                    and (r.get(f"{swc}__sw_inliers") or 0) >= cm and pd.notna(r.get("v2_lat"))):
                dy = (r["v2_lat"] - r[f"{swc}_lat"]) * 111320.0
                dx = (r["v2_lon"] - r[f"{swc}_lon"]) * 111320.0 * math.cos(math.radians(r["v2_lat"]))
                if math.hypot(dx, dy) > max(3 * r.sigma, 25.0):
                    demote = True
            if demote:
                ans = None
        if ans is None and cfg["agree"]:
            # two branches that ran and produced positions agree within max(3 sigma, 25 m):
            # answer with the higher-priority one (positions only -- never the truth)
            okb = [c for c in ran.values() if bool(r.get(f"{c}_ok")) and pd.notna(r.get(f"{c}_lat"))]
            for a_, b_ in itertools.combinations(okb, 2):
                dy = (r[f"{a_}_lat"] - r[f"{b_}_lat"]) * 111320.0
                dx = (r[f"{a_}_lon"] - r[f"{b_}_lon"]) * 111320.0 * math.cos(math.radians(r[f"{a_}_lat"]))
                if math.hypot(dx, dy) <= max(3 * r.sigma, 25.0):
                    ans = a_
                    break
        over += t > budget
        if ans is not None:
            pts[i] = points([r[f"{ans}_ratio"]])[0]
            used[i] = ans
    return pts, used, over


def summarize(df, pts, used):
    n = len(df)
    ans = np.array([u != "" for u in used])
    return dict(points=int(pts.sum()), score=round(60 * max(0, pts.sum()) / (10 * n), 2), answered=int(ans.sum()),
                le1s=int((pts == 10).sum()), wrong=int((pts < 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--eval", type=Path)
    ap.add_argument("--budgets", type=float, nargs="*", default=[25.0, 15.0, 12.0])
    a = ap.parse_args()
    df = pd.read_csv(a.bench)            # "sigma" column written by dev_benchmark (official formula)
    variants = [v for v in ("satwarp", "satwarp_alt") if f"{v}_ok" in df]
    base = {b: df[f"{b}_accept"].astype(bool) for b in ("lg", "v2")}

    if a.eval:
        dec = json.loads(a.eval.read_text())
        acc = dict(base)
        sw = dec["cfg"]["sw"]
        acc[sw] = apply_gate(df, sw, dec["gate"]) if dec.get("gate") else rule_gate(df, sw)
        for budget in a.budgets:
            pts, used, over = simulate(df, acc, dec["cfg"], budget)
            print(f"budget {budget:4.0f}s:", summarize(df, pts, used), "over budget:", over,
                  "answered by:", pd.Series(used)[pd.Series(used) != ""].value_counts().to_dict())
        return 0

    print("satwarp gates (Set A, 5-fold CV):")
    gates, oof, rules = {}, {}, {}
    for v in variants:
        gates[v], oof[v] = fit_gate(df, v)
        rules[v] = rule_gate(df, v)
        r = rules[v]; p = points(df[f"{v}_ratio"].fillna(1e9))
        print(f"  {v}: teammate rule answered={int(r.sum())} pts={p[r.values].sum():.0f} wrong={(p[r.values]<0).sum()}")
    results = []
    orders_low = [["satwarp", "lg", "v2"], ["lg", "satwarp", "v2"], ["satwarp", "lg"], ["lg", "satwarp"], ["lg", "v2"]]
    orders_high = [["lg", "v2"], ["lg", "satwarp", "v2"], ["satwarp", "lg", "v2"], ["satwarp", "v2"], ["lg"],
                   ["lg", "satwarp"]]
    for v in variants:
        for gate_kind in ("logistic", "rule"):
            acc = dict(base); acc[v] = oof[v] if gate_kind == "logistic" else rules[v]
            for split, lo, hi, agree, v2max, contra in itertools.product(
                    [0, 150, 200, 250, 1000], orders_low, orders_high, [False, True], [None, 300], [0, 15]):
                cfg = dict(sw=v, split=split, low=lo, high=hi, agree=agree, v2max=v2max, contra=contra)
                pts, used, over = simulate(df, acc, cfg, a.budgets[0])
                results.append(dict(cfg=cfg, gate=gate_kind, over=over, **summarize(df, pts, used)))
    res = sorted(results, key=lambda d: (-d["points"], d["wrong"], len(d["cfg"]["low"]) + len(d["cfg"]["high"])))
    print("\ntop configurations (Set A, out-of-fold satwarp gate):")
    for d in res[:12]:
        print(f"  {d['score']:5.2f}/60 pts={d['points']} ans={d['answered']} wrong={d['wrong']} gate={d['gate']} "
              f"{d['cfg']} over={d['over']}")
    best = res[0]
    ref = [d for d in results if d["cfg"]["low"] == ["lg", "v2"] and d["cfg"]["high"] == ["lg", "v2"]][0]
    lg_only = [d for d in results if d["cfg"]["low"] == ["lg", "satwarp"] and d["cfg"]["split"] == 0
               and d["cfg"]["high"] == ["lg"]][0]
    print("\nreference: LG only:", {k: lg_only[k] for k in ("score", "answered", "wrong")},
          " LG+v2 fallback:", {k: ref[k] for k in ("score", "answered", "wrong")})
    if a.out:
        dec = dict(cfg=best["cfg"], gate=gates[best["cfg"]["sw"]] if best["gate"] == "logistic" else None,
                   gate_kind=best["gate"], fitted_on=str(a.bench), setA=best)
        a.out.write_text(json.dumps(dec, indent=2))
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
