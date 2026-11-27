"""
DEV (docs/POKHRAN_ANALYSIS.md, experiment E1): score the record-only pose variants of a benchmark run
made with ``--set hybrid.satwarp.pose_record=true``.

For every frame the pipeline answered through satwarp, the answer's position is replaced by each
variant's position (columns satwarp__pose_<variant>_x / _y, grid metres) and re-scored.  Decisions
(answer / decline) are those of the run, so every difference is due to the position estimate alone.

    python scripts/pose_report.py --fit runs/X_A/bench.csv --confirm runs/X_B/bench.csv

The variant is chosen on --fit and its gain is reported on --confirm.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geoloc.pose_refine import VARIANTS  # noqa: E402

BANDS = [0, 300, 700, 1000, 1500, 2000, 5000]


def pts(err, sig):
    r = np.asarray(err, float) / np.asarray(sig, float)
    return np.select([r <= 1, r <= 2, r <= 4, r <= 8], [10, 6, 3, 0], -20)


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d = d[(d.status == "match") & d.answered_by.astype(str).str.startswith("satwarp")].copy()
    d["p_now"] = pts(d.err, d.sigma)
    for v in list(VARIANTS) + ["fit"]:
        cx, cy = f"satwarp__pose_{v}_x", f"satwarp__pose_{v}_y"
        if cx in d:
            e = np.hypot(d[cx] - d.gt_x, d[cy] - d.gt_y)
            d[f"e_{v}"] = e.where(e.notna(), d.err)          # no pose for a frame: keep the current answer
            d[f"p_{v}"] = pts(d[f"e_{v}"], d.sigma)
    return d


def summary(d: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = [dict(variant="current answer", points=int(d.p_now.sum()), gain=0, within_1_sigma_pct=100 * (d.err <= d.sigma).mean(),
                 median_err_m=d.err.median(), wrong=int((d.p_now < 0).sum()))]
    for v in list(VARIANTS) + ["fit"]:
        if f"p_{v}" in d:
            rows.append(dict(variant=v, points=int(d[f"p_{v}"].sum()), gain=int(d[f"p_{v}"].sum() - d.p_now.sum()),
                             within_1_sigma_pct=100 * (d[f"e_{v}"] <= d.sigma).mean(), median_err_m=d[f"e_{v}"].median(),
                             wrong=int((d[f"p_{v}"] < 0).sum())))
    t = pd.DataFrame(rows)
    print(f"\n## {label}: {len(d)} satwarp answers\n")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--confirm", type=Path, required=True)
    a = ap.parse_args()
    A, B = load(a.fit), load(a.confirm)
    if not any(c.startswith("p_") and c != "p_now" for c in A.columns):
        print("no satwarp__pose_* columns: was the run made with --set hybrid.satwarp.pose_record=true ?")
        return 1
    ta = summary(A, f"fit set ({a.fit.parent.name})")
    summary(B, f"confirmation set ({a.confirm.parent.name})")
    best = ta.iloc[1:].sort_values(["wrong", "points"], ascending=[True, False]).iloc[0].variant
    gB = int(B[f"p_{best}"].sum() - B.p_now.sum())
    print(f"\nBest variant on the fit set (fewest wrong, then most points): **{best}**; on the confirmation set: "
          f"{gB:+d} points over {int(B.p_now.sum())}, wrong {int((B[f'p_{best}'] < 0).sum())}.")
    both = pd.concat([A, B])
    g = both.groupby(pd.cut(both.alt, BANDS), observed=True)
    t = g.agg(n=("alt", "size"), pts_now=("p_now", "sum"), pts_new=(f"p_{best}", "sum"), med_err_now=("err", "median"),
              med_err_new=(f"e_{best}", "median"), sigma=("sigma", "median"))
    t["within1_now_%"] = g.apply(lambda x: 100 * (x.err <= x.sigma).mean())
    t["within1_new_%"] = g.apply(lambda x: 100 * (x[f"e_{best}"] <= x.sigma).mean())
    print(f"\n## {best} by altitude (both sets)\n")
    print(t.to_string(float_format=lambda x: f"{x:.1f}"))
    for c in ("dpitch", "droll", "dyaw", "scale"):
        col = f"satwarp__pose_free_w_{c}"
        if col in both:
            q = both[col].quantile([.1, .5, .9])
            print(f"estimated {c} (free_w): 10 / 50 / 90 % = {q.iloc[0]:+.2f} / {q.iloc[1]:+.2f} / {q.iloc[2]:+.2f}")
    worse = both[both[f"p_{best}"] < both.p_now]
    print(f"\nframes that lose points with {best}: {len(worse)} (total {int((worse.p_now - worse[f'p_{best}']).sum())} points); "
          f"frames that gain: {int((both[f'p_{best}'] > both.p_now).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
