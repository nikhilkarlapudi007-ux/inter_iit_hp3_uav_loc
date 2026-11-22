"""
v5 step 6 (docs/V5_EXPERIMENTS.md): from the Set A record-all run of configs/pipeline_config_v5.yaml
(dump/v5/v5_A.csv, every branch on every frame):

1. refit the LightGlue gate for the v5 changes (early exit off, tiles from the verifier order), with the
   calibrate_confidence protocol (L2 logistic, P(error <= 8 sigma), threshold from 5-fold CV points, the most
   conservative within 3 % of the best) -> weights/confidence_model_dense_lg_v5.json (feature ranges attached,
   z_clip 5, as the v3 gates);
2. score cascade variants on Set A with the scripts/fit_hybrid.py simulator, using OUT-OF-FOLD gate decisions
   for the refitted gate (no in-sample optimism):
     satwarp before / after the rescue pass  x  LightGlue gate v3 / v5;
3. the LightGlue tile recall (truth tile among the 10) in the v4 (nominal) and v5 (verifier) order, and
   the satwarp acceptance threshold sweep (kept at 25 / 1.5 unless a lower one is clearly better on Set A).

    python scripts/fit_gates_v5.py --bench dump/v5/v5_A.csv [--write]
    python scripts/fit_gates_v5.py --bench dump/v5/v5_B.csv --eval        (Set B: frozen gates, no fitting)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from calibrate_confidence import fit_logreg, points  # noqa: E402
import fit_hybrid as fh  # noqa: E402

LG_FEATURES = json.loads((ROOT / "weights/confidence_model_dense_lg_v3.json").read_text())["features"]
CFG = dict(split=200.0, low=["satwarp", "lg", "v2"], high=["satwarp", "lg", "v2"], agree=True,
           v2max=370.0, contra=15)


def logistic(model, X):
    lo, hi = np.asarray(model["range"][0]), np.asarray(model["range"][1])
    z = (np.clip(X, lo, hi) - np.asarray(model["mean"])) / np.asarray(model["std"])
    z = np.clip(z, -model.get("z_clip", 5.0), model.get("z_clip", 5.0))
    return 1 / (1 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))


def fit_lg(df, folds=5, l2=2.0, tol=0.03):
    rows = df[df["lg_ok"].astype(bool)].copy()
    X = rows[[f"lg__{f}" for f in LG_FEATURES]].to_numpy(float)
    ratio = rows["lg_ratio"].fillna(1e9)
    y = (ratio <= 8.0).to_numpy(float); pts = points(ratio)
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
    model = {"features": LG_FEATURES, "coef": w.tolist(), "intercept": float(b), "mean": mean.tolist(),
             "std": std.tolist(), "threshold": th, "n": int(len(rows)),
             "range": [X.min(0).tolist(), X.max(0).tolist()], "z_clip": 5.0,
             "trained_on": ["dump/v5/v5_A.csv"],
             "note": "v5: LightGlue gate refitted on Set A for early exit off + tiles from the verifier order "
                     "(scripts/fit_gates_v5.py); feature ranges clamped online"}
    oof = pd.Series(False, index=df.index)
    oof.loc[rows.index] = cv >= th
    print(f"LightGlue gate refit: n={len(rows)} with a fit, {int(y.sum())} within 8 sigma; threshold {th:.2f}; "
          f"CV answered {(cv >= th).sum()}, CV points {pts[cv >= th].sum():.0f}, CV wrong {(pts[cv >= th] < 0).sum()}")
    return model, oof


def apply_lg(df, model):
    rows = df[df["lg_ok"].astype(bool)]
    acc = pd.Series(False, index=df.index)
    if len(rows):
        acc.loc[rows.index] = logistic(model, rows[[f"lg__{f}" for f in LG_FEATURES]].to_numpy(float)) >= model["threshold"]
    return acc


def add_pre_branch(df):
    """pseudo-branch 'swpre' = satwarp decision before the rescue pass (= satwarp where no rescue ran)"""
    ran = df.get("satwarp__sw_rescue_ran", pd.Series(0, index=df.index)).fillna(0).astype(bool)
    df["swpre_ok"] = np.where(ran, df.get("satwarp__sw_pre_ok", 0).fillna(0).astype(bool), df["satwarp_ok"].astype(bool))
    for k in ("lat", "lon"):
        df[f"swpre_{k}"] = np.where(ran, df.get(f"satwarp__sw_pre_{k}", np.nan), df[f"satwarp_{k}"])
    for k in ("inliers", "rival"):
        df[f"swpre__sw_{k}"] = np.where(ran, df.get(f"satwarp__sw_pre_{k}", np.nan), df[f"satwarp__sw_{k}"])
    df["t_swpre"] = df["t_satwarp"] - np.where(ran, df.get("satwarp__sw_rescue_t", 0).fillna(0), 0)
    meta = pd.read_csv(ROOT / "dataset/metadata.csv").set_index("filename")
    g = meta.loc[df.filename]
    lat1, lon1 = np.radians(g.lat_gtruth.to_numpy()), np.radians(g.lon_gtruth.to_numpy())
    lat2, lon2 = np.radians(df.swpre_lat.to_numpy(float)), np.radians(df.swpre_lon.to_numpy(float))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    err = 2 * 6371008.8 * np.arcsin(np.sqrt(a))
    df["swpre_ratio"] = err / df["sigma"]
    return df


def report(df, label, accept, sw):
    pts, used, over = fh.simulate(df, accept, dict(CFG, sw=sw), 25.0)
    s = fh.summarize(df, pts, used)
    low = (df.alt < 200).to_numpy()
    print(f"  {label:52s} points {s['points']:5d} / {10 * len(df)}  answered {s['answered']:3d}  wrong {s['wrong']}  "
          f"(< 200 m: {int(pts[low].sum())}, >= 200 m: {int(pts[~low].sum())})  over budget {over}")
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--write", action="store_true", help="write weights/confidence_model_dense_lg_v5.json")
    ap.add_argument("--eval", action="store_true", help="frozen gates (Set B): no fitting")
    a = ap.parse_args()
    df = pd.read_json(a.bench, lines=True) if a.bench.suffix == ".jsonl" else pd.read_csv(a.bench)
    df = add_pre_branch(df)
    n = len(df); low = df.alt < 200
    print(f"{a.bench}: {n} frames ({int(low.sum())} below 200 m)")

    # --- LightGlue tile recall, v4 order vs v5 order
    if "gt_tile_rank_nominal" in df:
        for lab, m in (("all", np.ones(n, bool)), ("< 200 m", low.to_numpy()),
                       ("< 200 m, satwarp declined (pre-rescue)", (low & ~fh.rule_gate(df, "swpre")).to_numpy())):
            d = df[m]
            r5 = ((d.gt_tile_rank >= 0) & (d.gt_tile_rank < 10)).mean()
            r4 = ((d.gt_tile_rank_nominal >= 0) & (d.gt_tile_rank_nominal < 10)).mean()
            print(f"truth tile among LightGlue's 10, {lab:40s} ({len(d):3d}): v4 order {100 * r4:5.1f} %  ->  v5 order {100 * r5:5.1f} %")

    # --- gates
    acc = {"satwarp": fh.rule_gate(df, "satwarp"), "swpre": fh.rule_gate(df, "swpre"),
           "v2": df["v2_accept"].astype(bool)}
    lg_v3 = json.loads((ROOT / "weights/confidence_model_dense_lg_v3.json").read_text())
    acc_lg_v3 = apply_lg(df, lg_v3)
    if a.eval:
        lg_v5 = json.loads((ROOT / "weights/confidence_model_dense_lg_v5.json").read_text())
        acc_lg_v5 = apply_lg(df, lg_v5)
        tag5 = "LightGlue gate v5 (frozen)"
    else:
        lg_v5, acc_lg_v5 = fit_lg(df)
        tag5 = "LightGlue gate v5 (out-of-fold on Set A)"
        if a.write:
            out = ROOT / "weights/confidence_model_dense_lg_v5.json"
            out.write_text(json.dumps(lg_v5, indent=2)); print("wrote", out)
    lgr = df["lg_ratio"].fillna(1e9)
    for lab, ac in (("LightGlue gate v3", acc_lg_v3), (tag5, acc_lg_v5)):
        p = points(lgr[ac]); print(f"  {lab:40s}: LightGlue alone answers {int(ac.sum())}, points {p.sum():.0f}, wrong {(p < 0).sum()}")

    print("\ncascade satwarp -> lg -> v2 (+ agreement, v2-alone limits), 25 s budget simulation:")
    for sw in ("swpre", "satwarp"):
        for lab, al in (("lg v3", acc_lg_v3), ("lg v5", acc_lg_v5)):
            report(df, f"satwarp {'without' if sw == 'swpre' else 'with'} rescue, {lab}", dict(acc, lg=al), sw)

    # --- satwarp threshold sweep (pre-rescue and post-rescue)
    print("\nsatwarp alone, acceptance rule sweep (inliers >= T and >= 1.5 x rival):")
    for sw in ("swpre", "satwarp"):
        r = df[f"{sw}_ratio"].fillna(1e9)
        row = []
        for T in (15, 18, 20, 22, 25, 30):
            ac = fh.rule_gate(df, sw, T, 1.5); p = points(r[ac])
            row.append(f"T={T}: {p.sum():.0f} pts / {int(ac.sum())} ans / {(p < 0).sum()} wrong")
        print(f"  {'before' if sw == 'swpre' else 'after'} rescue: " + "; ".join(row))
    rr = df.get("satwarp__sw_rescue_ran", pd.Series(0, index=df.index)).fillna(0).astype(bool)
    if rr.any():
        gained = rr & fh.rule_gate(df, "satwarp") & ~fh.rule_gate(df, "swpre")
        p = points(df.loc[gained, "satwarp_ratio"].fillna(1e9))
        print(f"\nrescue: ran on {int(rr.sum())} frames, mean {df.loc[rr, 'satwarp__sw_rescue_t'].mean():.2f} s; "
              f"turned {int(gained.sum())} into satwarp acceptances: {int((p > 0).sum())} correct, {int((p < 0).sum())} wrong")


if __name__ == "__main__":
    main()
