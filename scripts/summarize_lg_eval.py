"""
DEV: aggregate the full-500 benchmark CSVs (seeds 23-26, 4 x 125) for the
dense baseline, swin_lg and dense_lg into one markdown report.  Scoring is the
unchanged PS rule (src/scoring.points_for); unanswered images score 0.

    python scripts/summarize_lg_eval.py > dump/lg_eval_summary.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DUMP = ROOT / "dump"
RUNS = {"dense (v2 baseline)": "bench_full_{i}.csv",
        "swin_lg": "bench_full_swin_lg_{i}.csv",
        "dense_lg": "bench_full_dense_lg_{i}.csv"}
ALT_BINS = [0, 160, 250, 1000]


def load(pat):
    parts = [DUMP / pat.format(i=i) for i in range(4)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        return None, missing
    return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True), []


def score(df, answered):
    pts = np.where(answered, df.pts_if_answer.fillna(0), 0)
    return pts.sum(), 60 * max(0.0, pts.sum() / (10 * len(df)))


def headline(name, df):
    ans = df.status == "match"
    r = df.ratio[ans]
    pts, s = score(df, ans)
    e = df.err[ans]
    return dict(pipeline=name, images=len(df), answered=int(ans.sum()),
                le1s=int((r <= 1).sum()), s1_2=int(((r > 1) & (r <= 2)).sum()),
                s2_4=int(((r > 2) & (r <= 4)).sum()), s4_8=int(((r > 4) & (r <= 8)).sum()),
                wrong=int((r > 8).sum()), points=int(pts), score_60=round(s, 2),
                precision_1s=f"{(r <= 1).mean():.1%}" if len(r) else "-",
                median_err_m=round(e.median(), 1) if len(e) else np.nan,
                p90_err_m=round(e.quantile(.9), 1) if len(e) else np.nan,
                t_mean=round(df.time.mean(), 2), t_p95=round(df.time.quantile(.95), 2),
                t_max=round(df.time.max(), 2), over_29s=int((df.time > 29).sum()))


def by_alt(name, df):
    out = []
    for lo, hi in zip(ALT_BINS[:-1], ALT_BINS[1:]):
        d = df[(df.alt >= lo) & (df.alt < hi)]
        if not len(d):
            continue
        ans = d.status == "match"
        pts, s = score(d, ans)
        out.append(dict(pipeline=name, alt=f"{lo}-{hi} m", images=len(d), answered=int(ans.sum()),
                        le1s=int((d.ratio[ans] <= 1).sum()), wrong=int((d.ratio[ans] > 8).sum()),
                        score_60=round(s, 2)))
    return out


def lg_stages(name, df):
    rk = df.gt_tile_rank
    found = rk >= 0
    rec = {f"R@{k}": f"{((rk >= 0) & (rk < k)).mean():.1%}" for k in (1, 5, 10, 20, 50)}
    in10 = (rk >= 0) & (rk < 10)
    has_fix = df.err.notna()
    fine = dict(
        pipeline=name, **rec, truth_ranked=f"{found.mean():.1%}",
        fine_fix_given_in10=f"{has_fix[in10].mean():.1%}",
        fine_le1s_given_in10=f"{(df.ratio[in10] <= 1).mean():.1%}",
        fix_wrong_tile=int((has_fix & ~df.best_tile_has_truth.astype(bool)).sum()),
        kit_accept_pts=int(score(df, df.kit_exit.eq("accepted"))[0]),
        kit_accept_score=round(score(df, df.kit_exit.eq("accepted"))[1], 2))
    t = {c: round(df[c].mean(), 3) for c in
         ("t_coarse", "t_rectification", "t_query_features", "t_reference_load", "t_learned_proposals",
          "t_fft_proposals", "t_verification", "t_rescue", "t_fine", "time")}
    t = dict(pipeline=name, **t, t_coarse_max=round(df.t_coarse.max(), 2), t_fine_max=round(df.t_fine.max(), 2))
    exits = df.kit_exit.fillna("").value_counts().rename(name)
    return fine, t, exits


def md(rows, index=False):
    df = pd.DataFrame(rows)
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    heads, alts, fines, times, exits = [], [], [], [], []
    for name, pat in RUNS.items():
        df, missing = load(pat)
        if df is None:
            print(f"> {name}: missing {missing}\n")
            continue
        heads.append(headline(name, df))
        alts += by_alt(name, df)
        if "gt_tile_rank" in df:
            f, t, e = lg_stages(name, df)
            fines.append(f); times.append(t); exits.append(e)
        else:
            rk = df.gt_coarse_rank
            print(f"> {name}: truth within the 60 dense coarse peaks {(rk >= 0).mean():.1%}, "
                  f"top-1 {(rk == 0).mean():.1%}, top-10 {((rk >= 0) & (rk < 10)).mean():.1%}; "
                  f"t_coarse mean {df.t_coarse.mean():.2f}s\n")
    print("## Headline (500 images, seeds 23-26)\n\n" + md(heads) + "\n")
    print("## By altitude\n\n" + md(alts) + "\n")
    if fines:
        print("## Coarse recall (true nadir inside a ranked 800 m tile) and fine stage\n\n" + md(fines) + "\n")
        print("## Mean stage time (s)\n\n" + md(times) + "\n")
        print("## Kit exit reasons\n\n" + md(pd.concat(exits, axis=1).fillna(0).astype(int), index=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
