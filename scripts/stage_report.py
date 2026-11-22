"""
DEV: per-stage report of a benchmark run (scripts/dev_benchmark.py CSVs): the coarse retrieval
(does the truth reach the candidate list, at which rank, is it verified) separately from the fine
matching / pinpointing (given the truth was verified, is it answered, how accurately, and how
often is something else answered instead), and the points lost to each stage.

    python scripts/stage_report.py --runs v3=dump/v3_B.csv v4=dump/v4_B.csv
    python scripts/stage_report.py --runs v3=dump/v3_final_c0.csv,dump/v3_final_c1.csv,... --max-alt 200

A frame counts as retrieved at rank r when a candidate lies within 30 m of the true nadir
(gt_peak_rank: dense CFOG peaks in coarse order; gt_swcand_rank: the list the verifier sees,
after re-ranking and window interleave).  Points follow the problem statement (+10 / +6 / +3 within
1 / 2 / 4 sigma, -20 beyond, 0 when not answered).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

K_DENSE = (1, 5, 10, 20, 40, 60, 100, 300)
K_VER = (1, 5, 10, 20, 40, 60, 100)


def load(spec: str):
    label, paths = spec.split("=", 1)
    df = pd.concat([pd.read_csv(p) for p in paths.split(",")], ignore_index=True)
    for c in ("gt_peak_rank", "gt_swcand_rank", "satwarp_n_verified"):
        if c not in df:
            df[c] = -1
        df[c] = df[c].fillna(-1)
    df["pts"] = np.where(df["status"] == "match", df["pts_if_answer"], 0.0)
    df["tv"] = (df.gt_swcand_rank >= 0) & (df.gt_swcand_rank < df.satwarp_n_verified)   # truth verified
    return label, df


def pct(a, b):
    return f"{100.0 * a / b:5.1f} %" if b else "    - "


def metrics(df: pd.DataFrame):
    n = len(df); m = {}
    m["frames"] = f"{n}"
    # ---- coarse retrieval
    m["-- coarse retrieval"] = ""
    m["truth among dense peaks (any rank)"] = pct((df.gt_peak_rank >= 0).sum(), n)
    for k in K_DENSE:
        m[f"dense order recall@{k}"] = pct(((df.gt_peak_rank >= 0) & (df.gt_peak_rank < k)).sum(), n)
    m["truth in verifier list (any rank)"] = pct((df.gt_swcand_rank >= 0).sum(), n)
    for k in K_VER:
        m[f"verifier order recall@{k}"] = pct(((df.gt_swcand_rank >= 0) & (df.gt_swcand_rank < k)).sum(), n)
    m["truth actually verified by satwarp"] = pct(df.tv.sum(), n)
    miss = df[df.gt_peak_rank < 0]
    m["retrieval misses: nearest peak to truth (median m)"] = f"{miss.gt_peak_min_dist.median():5.0f}" if len(miss) else "    -"
    m["mean coarse time (s)"] = f"{df.t_coarse.mean():5.1f}"
    # ---- fine matching / pinpointing, given the truth was verified
    tv = df[df.tv]; ntv = len(tv)
    m["-- fine matching / pinpointing (frames with the truth verified)"] = ""
    m["frames with the truth verified"] = f"{ntv}"
    ans = tv[tv.status == "match"]
    m["answered"] = pct(len(ans), ntv)
    m["answered correctly (<= 4 sigma)"] = pct((ans.pts > 0).sum(), ntv)
    m["answered within 1 sigma (+10)"] = pct((ans.pts == 10).sum(), ntv)
    m["answered within 2 sigma (+6)"] = pct((ans.pts == 6).sum(), ntv)
    m["answered within 4 sigma (+3)"] = pct((ans.pts == 3).sum(), ntv)
    m["answered wrong (-20) despite the truth verified"] = f"{int((ans.pts < 0).sum()):5d}"
    m["not answered despite the truth verified"] = f"{int((tv.status != 'match').sum()):5d}"
    ok = ans[ans.pts > 0]
    m["error of correct answers: median / 90th pct (m)"] = f"{ok.err.median():4.1f} / {ok.err.quantile(0.9):4.1f}" if len(ok) else "    -"
    m["error of correct answers in sigma units: median"] = f"{(ok.err / ok.sigma).median():4.2f}" if len(ok) else "    -"
    # ---- frames the retrieval lost
    nv = df[~df.tv]
    m["-- frames without the truth verified (retrieval failures)"] = ""
    m["retrieval-failure frames"] = f"{len(nv)}"
    m["correctly left unanswered"] = pct((nv.status != "match").sum(), len(nv))
    m["answered anyway (wrong, -20)"] = f"{int(((nv.status == 'match') & (nv.pts < 0)).sum()):5d}"
    m["answered anyway and correct (other branch found it)"] = f"{int(((nv.status == 'match') & (nv.pts > 0)).sum()):5d}"
    # ---- by branch
    m["-- answers by branch (correct / wrong)"] = ""
    for b, g in df[df.status == "match"].groupby(df.answered_by.fillna("?")):
        m[f"{b}"] = f"{int((g.pts > 0).sum()):4d} / {int((g.pts < 0).sum()):2d}"
    # ---- points
    m["-- points"] = ""
    m["points / max"] = f"{df.pts.sum():.0f} / {10 * n}"
    m["lost to retrieval (truth never verified)"] = f"{(10 - nv.pts).sum():.0f}"
    m["lost to pinpointing (truth verified, < 10 pts)"] = f"{(10 - tv.pts).sum():.0f}"
    m["wrong answers (-20)"] = f"{int((df.pts < 0).sum()):5d}"
    m["mean / max time (s)"] = f"{df.time.mean():4.1f} / {df.time.max():4.1f}"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=path[,path...]")
    ap.add_argument("--max-alt", type=float, default=0.0)
    ap.add_argument("--min-alt", type=float, default=0.0)
    a = ap.parse_args()
    runs = [load(s) for s in a.runs]
    splits = [("all frames", lambda d: d)]
    if not a.max_alt and not a.min_alt:
        splits += [("below 200 m", lambda d: d[d.alt < 200]), ("200 m and above", lambda d: d[d.alt >= 200])]
    else:
        splits = [(f"alt filter {a.min_alt}-{a.max_alt or 'inf'}", lambda d: d[(d.alt >= a.min_alt) & ((d.alt < a.max_alt) if a.max_alt else True)])]
    for title, sel in splits:
        ms = [(lab, metrics(sel(df))) for lab, df in runs]
        keys = list(ms[0][1].keys())
        w = max(len(k) for k in keys) + 2
        print(f"\n### {title}\n")
        print(f"| {'':{w}s} | " + " | ".join(f"{lab:>14s}" for lab, _ in ms) + " |")
        print(f"|{'-' * (w + 2)}|" + "|".join("-" * 16 for _ in ms) + "|")
        for k in keys:
            if k.startswith("--"):
                print(f"| **{k[3:]}** |" + " |" * len(ms)); continue
            print(f"| {k:{w}s} | " + " | ".join(f"{m.get(k, ''):>14s}" for _, m in ms) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
