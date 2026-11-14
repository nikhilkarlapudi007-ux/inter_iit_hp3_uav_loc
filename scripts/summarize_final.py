"""
Final metric tables (markdown) for every full-500 run, from the per-image benchmark CSVs.

All runs use the same protocol: 500 dev frames, simulated uniform 5 km offset of the
approximate fix, seeds 23-26 (4 x 125 chunks), so every image has the same search centre
in every pipeline.  ``ratio`` = error / sigma of the pipeline's best estimate (also present
when the pipeline declined); points follow the PS rule (+10/+6/+3/0/-20, decline = 0).

    python scripts/summarize_final.py > dump/final_tables.md
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

RUNS = {
    "dense v2": ["dump/bench_full_500.csv"],
    "swin_lg": sorted(glob.glob("dump/bench_full_swin_lg_[0-3].csv")),
    "dense_lg": sorted(glob.glob("dump/bench_full_dense_lg_[0-3].csv")),
    "**hybrid (final)**": sorted(glob.glob("dump/final_hybrid_c[0-3].csv")),
}
SETS = {"Set A (even rows, seed 7, tuning)": "dump/hyb_A.csv",
        "Set B (odd rows, seed 7, held out)": "dump/hyb_B.csv"}
ALT_BINS = [0, 120, 160, 200, 250, 400]


def points(ratio, answered):
    r = np.asarray(ratio, float)
    p = np.select([r <= 1, r <= 2, r <= 4, r <= 8], [10, 6, 3, 0], -20)
    return np.where(answered, p, 0)


def load(files):
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert d.filename.is_unique, files
    d["ans"] = d.status.eq("match")
    d["ratio"] = d.ratio.fillna(np.inf)
    d["pts"] = points(d.ratio, d.ans)
    return d


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def pct(a, n):
    return f"{a} ({100 * a / n:.1f} %)" if n else "–"


def headline(name, d):
    n, a = len(d), d[d.ans]
    na = len(a)
    b = lambda lo, hi: int(((a.ratio > lo) & (a.ratio <= hi)).sum())
    ok = a[a.ratio <= 1]
    return {
        "pipeline": name, "images": n,
        "points / max (%)": f"**{int(d.pts.sum())} / {10 * n} ({100 * d.pts.sum() / (10 * n):.1f} %)**",
        "answered": pct(na, n),
        "≤1σ (+10)": b(-1, 1), "1–2σ (+6)": b(1, 2), "2–4σ (+3)": b(2, 4), "4–8σ (0)": b(4, 8),
        ">8σ wrong (−20)": int((a.ratio > 8).sum()), "declined": n - na,
        "precision ≤1σ": f"{100 * len(ok) / na:.1f} %" if na else "–",
        "median / p90 err (≤1σ)": f"{ok.err.median():.1f} / {ok.err.quantile(.9):.1f} m" if len(ok) else "–",
    }


def cumulative(name, d):
    n, a = len(d), d[d.ans]
    row = {"pipeline": name}
    for k in (1, 2, 4, 8):
        row[f"answered ≤{k}σ (% of all)"] = f"{100 * (a.ratio <= k).sum() / n:.1f} %"
    for k in (1, 2, 4, 8):
        row[f"answered ≤{k}σ (% of answered)"] = f"{100 * (a.ratio <= k).sum() / max(len(a), 1):.1f} %"
    return row


def oracle(name, d):
    n = len(d)
    row = {"pipeline": name}
    for k in (1, 2, 4, 8):
        row[f"best estimate ≤{k}σ"] = f"{100 * (d.ratio <= k).sum() / n:.1f} %"
    row["answered / reachable (≤1σ)"] = f"{100 * (d.ans & (d.ratio <= 1)).sum() / max((d.ratio <= 1).sum(), 1):.1f} %"
    return row


def timing(name, d):
    t = d.time
    return {"pipeline": name, "mean": f"{t.mean():.1f} s", "median": f"{t.median():.1f} s",
            "p95": f"{t.quantile(.95):.1f} s", "max": f"{t.max():.1f} s", "> 29 s": int((t > 29).sum())}


def by_alt(d):
    rows = []
    for iv, g in d.groupby(pd.cut(d.alt, ALT_BINS), observed=True):
        a = g[g.ans]
        rows.append({"altitude": f"{int(iv.left)}–{int(iv.right)} m", "images": len(g),
                     "answered": pct(len(a), len(g)), "≤1σ": int((a.ratio <= 1).sum()),
                     "wrong": int((a.ratio > 8).sum()),
                     "best estimate ≤1σ": f"{100 * (g.ratio <= 1).mean():.1f} %",
                     "points / max (%)": f"{int(g.pts.sum())} / {10 * len(g)} ({100 * g.pts.sum() / (10 * len(g)):.1f} %)"})
    return rows


def main():
    data = {k: load(v) for k, v in RUNS.items() if v}
    p = lambda s="": print(s)
    p("### Headline (full 500, seeds 23–26)"); p()
    p(md([headline(k, d) for k, d in data.items()],
         ["pipeline", "points / max (%)", "answered", "≤1σ (+10)", "1–2σ (+6)", "2–4σ (+3)",
          "4–8σ (0)", ">8σ wrong (−20)", "declined", "precision ≤1σ", "median / p90 err (≤1σ)"])); p()
    p("### Answered within kσ (cumulative)"); p()
    rows = [cumulative(k, d) for k, d in data.items()]
    p(md(rows, list(rows[0]))); p()
    p("### Best estimate within kσ, whether answered or not (localisation ceiling)"); p()
    rows = [oracle(k, d) for k, d in data.items()]
    p(md(rows, list(rows[0]))); p()
    p("### Time per image (whole pipeline, laptop RTX 3050)"); p()
    rows = [timing(k, d) for k, d in data.items()]
    p(md(rows, list(rows[0]))); p()
    p("### Points / max (%) by altitude, all pipelines"); p()
    alt_rows = []
    for k, d in data.items():
        r = {"pipeline": k}
        for x in by_alt(d):
            r[x["altitude"]] = x["points / max (%)"]
        alt_rows.append(r)
    p(md(alt_rows, list(alt_rows[0]))); p()
    hy = data["**hybrid (final)**"]
    p("### Hybrid by altitude"); p()
    rows = by_alt(hy)
    p(md(rows, list(rows[0]))); p()
    p("### Hybrid: which branch answered"); p()
    ab = hy.answered_by.fillna("").replace("", "declined")
    rows = []
    for name, g in hy.groupby(ab):
        a = g[g.ans]
        rows.append({"answered by": name, "images": len(g), "≤1σ": int((a.ratio <= 1).sum()),
                     "wrong": int((a.ratio > 8).sum()), "mean alt": f"{g.alt.mean():.0f} m"})
    p(md(rows, list(rows[0]))); p()
    p("### Hybrid: per-branch time (only when the branch ran)"); p()
    rows = []
    for c, nm in [("t_coarse", "dense coarse"), ("t_satwarp", "satwarp"), ("t_lg", "LightGlue"), ("t_v2", "v2")]:
        if c in hy:
            t = hy[c].dropna()
            rows.append({"stage": nm, "ran on": len(t), "mean": f"{t.mean():.1f} s",
                         "p95": f"{t.quantile(.95):.1f} s", "max": f"{t.max():.1f} s"})
    p(md(rows, list(rows[0]))); p()
    p("### Hybrid: coarse recall (candidate within 30 m of the true nadir / tile containing it)"); p()
    rows = []
    low = hy.t_satwarp.notna() if "t_satwarp" in hy else hy.alt < 200
    for c, nm, sel in [("gt_peak_rank", "dense peaks (60), all frames", hy.alt > 0),
                       ("gt_peak_rank", "dense peaks (60), frames where satwarp ran", low),
                       ("gt_swcand_rank", "satwarp candidates (≤40, peaks + Swin), frames where satwarp ran", low),
                       ("gt_tile_rank", "LightGlue 800 m tiles, all frames", hy.alt > 0)]:
        if c in hy:
            r = hy.loc[sel, c].fillna(-1)
            row = {"candidate list": f"{nm} (n={int(sel.sum())})"}
            for k in (1, 5, 10, 40):
                row[f"R@{k}"] = f"{100 * ((r >= 0) & (r < k)).mean():.1f} %"
            row["any"] = f"{100 * (r >= 0).mean():.1f} %"
            rows.append(row)
    p(md(rows, list(rows[0]))); p()
    p("### Development halves (record-all runs, frozen cascade simulated, 25 s budget)"); p()
    rows = []
    sys.path.insert(0, "scripts")
    import fit_hybrid as F
    import json
    cfg = json.load(open("weights/hybrid_decision.json"))["cfg"]
    for nm, f in SETS.items():
        d = pd.read_csv(f)
        acc = {"satwarp": F.rule_gate(d, "satwarp"), "lg": d.lg_accept.fillna(False).astype(bool),
               "v2": d.v2_accept.fillna(False).astype(bool)}
        for budget in (25, 15, 12):
            pts, used, over = F.simulate(d, acc, cfg, budget)
            s = F.summarize(d, pts, used)
            rows.append({"set": nm, "budget": f"{budget} s", "points / max (%)": f"{s['points']} / {10 * len(d)} ({100 * s['points'] / (10 * len(d)):.1f} %)",
                         "answered": pct(s["answered"], len(d)), "≤1σ": s["le1s"], "wrong": s["wrong"]})
    p(md(rows, list(rows[0])))


if __name__ == "__main__":
    main()
