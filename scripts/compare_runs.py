"""
DEV: compare two benchmark runs (same frames and offset seeds) image by image.

    python scripts/compare_runs.py --old dump/hyb_B.csv --new dump/v3_B.csv --labels midterm v3
    python scripts/compare_runs.py --old dump/final_hybrid_c*.csv --new dump/v3_final_c*.csv

Prints, as Markdown: the headline table (points, answered, <= 1 sigma, wrong, time), the
breakdown by altitude band, which branch answered, and the per-image transitions
(for example "midterm declined -> v3 correct").  Points use the problem-statement rule
(+10 / +6 / +3 / 0 / -20, decline 0); "wrong" is an answer beyond 8 sigma.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [(0, 120), (120, 160), (160, 200), (200, 250), (250, 400)]


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    ans = df.status == "match"
    df["pts"] = np.where(ans, df.pts_if_answer.fillna(0.0), 0.0)
    df["correct"] = ans & (df.ratio <= 1)
    df["wrong"] = ans & ((df.ratio > 8) | df.ratio.isna())
    df["answered"] = ans
    df["best_le1"] = df.ratio <= 1          # best estimate, answered or not (localisation ceiling)
    return df


def summary(df):
    n = len(df)
    return dict(images=n, points=int(df.pts.sum()), pct=100.0 * df.pts.sum() / (10 * n) if n else float("nan"),
                answered=int(df.answered.sum()), le1=int(df.correct.sum()), wrong=int(df.wrong.sum()),
                ceiling=100.0 * df.best_le1.mean() if n else float("nan"),
                t_mean=df.time.mean(), t_p95=df.time.quantile(0.95), t_max=df.time.max())


def row(label, s):
    return (f"| {label} | {s['points']} / {10 * s['images']} ({s['pct']:.1f} %) | {s['answered']} | {s['le1']} | "
            f"{s['wrong']} | {s['ceiling']:.1f} % | {s['t_mean']:.1f} / {s['t_p95']:.1f} / {s['t_max']:.1f} s |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, nargs="+", required=True)
    ap.add_argument("--new", type=Path, nargs="+", required=True)
    ap.add_argument("--labels", nargs=2, default=["old", "new"])
    a = ap.parse_args()
    lo, ln = a.labels
    old, new = load(a.old), load(a.new)
    common = sorted(set(old.filename) & set(new.filename))
    old = old.set_index("filename").loc[common]; new = new.set_index("filename").loc[common]
    print(f"{len(common)} common frames\n")
    hdr = "| Run | Points (% of max) | Answered | <= 1 sigma | Wrong (> 8 sigma) | Best estimate <= 1 sigma | Time mean / p95 / max |\n|---|---|---|---|---|---|---|"
    print("### Headline\n\n" + hdr)
    print(row(lo, summary(old))); print(row(ln, summary(new)))

    print("\n### By altitude band (points / max, answered, wrong)\n")
    print("| Band | n | " + f"{lo} | {ln} |\n|---|---|---|---|")
    for b0, b1 in BANDS:
        m = (new.alt >= b0) & (new.alt < b1)
        if not m.any():
            continue
        so, sn = summary(old[m]), summary(new[m])
        print(f"| {b0}-{b1} m | {int(m.sum())} | {so['points']} / {10 * so['images']} ({so['pct']:.1f} %), "
              f"ans {so['answered']}, wrong {so['wrong']} | {sn['points']} / {10 * sn['images']} ({sn['pct']:.1f} %), "
              f"ans {sn['answered']}, wrong {sn['wrong']} |")

    if "answered_by" in new:
        print("\n### Answered by (new run)\n\n| Branch | Images | <= 1 sigma | Wrong | Mean altitude |\n|---|---|---|---|---|")
        g = new[new.answered].groupby(new[new.answered].answered_by.fillna("?"))
        for k, d in g:
            print(f"| {k} | {len(d)} | {int(d.correct.sum())} | {int(d.wrong.sum())} | {d.alt.mean():.0f} m |")

    print("\n### Per-image transitions\n")
    def state(d):
        return np.where(d.correct, "correct", np.where(d.wrong, "wrong", np.where(d.answered, "1-8 sigma", "declined")))
    t = pd.crosstab(pd.Series(state(old), name=lo), pd.Series(state(new), name=ln))
    print(f"| {lo} \\ {ln} | " + " | ".join(str(c) for c in t.columns) + " |")
    print("|---" * (len(t.columns) + 1) + "|")
    for idx, r in t.iterrows():
        print(f"| {idx} | " + " | ".join(str(int(v)) for v in r.values) + " |")
    gained = new.pts - old.pts
    print(f"\nnet points: {gained.sum():+.0f}  (frames improved {int((gained > 0).sum())}, worsened {int((gained < 0).sum())})")
    for c in ("t_coarse", "t_satwarp", "t_lg", "t_v2"):
        if c in new and c in old:
            print(f"{c}: {lo} mean {old[c].mean():.1f} s (ran on {int(old[c].notna().sum())}), "
                  f"{ln} mean {new[c].mean():.1f} s (ran on {int(new[c].notna().sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
