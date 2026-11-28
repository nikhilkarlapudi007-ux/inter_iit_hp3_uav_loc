"""v8 vs v6b on Set A / Set B (docs/V8_EXPERIMENTS.md).  Production runs, same frames and seed-7 offsets.

    python scripts/v8_report.py > dump/v8/v8_report.md

Points, wrong answers and time per set and altitude band; per-frame changes, split into frames the MIND pass answered
(attributable to v8) and other changes (run-to-run timing noise, or the rescue stopping 1 s earlier).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)     # optional --a8=PATH --b8=PATH
RUNS = {"A": ("dump/v6/v6b_A.csv", _args.get("--a8", "dump/v8/v8_A.csv")),
        "B": ("dump/v6/v6b_B.csv", _args.get("--b8", "dump/v8/v8_B.csv"))}


def load(p):
    d = pd.read_csv(ROOT / p)          # an absolute p stays absolute
    d["pts"] = np.where(d.status == "match", d.pts_if_answer.fillna(0), 0).astype(int)
    d["wrong"] = (d.status == "match") & (d.pts < 0)
    d["by"] = d.answered_by.fillna("").astype(str)
    return d.set_index("filename")


def summary(d):
    low = d.alt < 200
    return dict(pts=int(d.pts.sum()), low=int(d.pts[low].sum()), high=int(d.pts[~low].sum()),
                answered=int((d.status == "match").sum()), wrong=int(d.wrong.sum()),
                mean=d.time.mean(), p95=d.time.quantile(.95), mx=d.time.max(), over25=int((d.time > 25).sum()))


print("# v8 (v6b + MIND pass) vs v6b, Set A / Set B production runs\n")
print("| Set | Run | Points / 2500 | < 200 m / 1610 | >= 200 m / 890 | Answered | Wrong | Mean / p95 / max time (s) | > 25 s |")
print("|---|---|---|---|---|---|---|---|---|")
tot = {}
pairs = {}
for S, (p6, p8) in RUNS.items():
    if not (ROOT / p8).exists():
        print(f"| {S} | v8 | (not run yet) | | | | | | |")
        continue
    a, b = load(p6), load(p8)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    pairs[S] = (a, b)
    for name, d in (("v6b", a), ("v8", b)):
        s = summary(d)
        tot.setdefault(name, []).append(s)
        print(f"| {S} | {name} | {s['pts']} | {s['low']} | {s['high']} | {s['answered']} | {s['wrong']} | "
              f"{s['mean']:.1f} / {s['p95']:.1f} / {s['mx']:.1f} | {s['over25']} |")
if len(tot.get("v8", [])) == 2:
    for name in ("v6b", "v8"):
        s = tot[name]
        print(f"| A+B | {name} | {sum(x['pts'] for x in s)} / 5000 | {sum(x['low'] for x in s)} | "
              f"{sum(x['high'] for x in s)} | {sum(x['answered'] for x in s)} | {sum(x['wrong'] for x in s)} | | |")

for S, (a, b) in pairs.items():
    d = pd.DataFrame({"alt": a.alt, "v6b": a.pts, "v8": b.pts, "by6": a.by, "by8": b.by, "t6": a.time, "t8": b.time})
    d["delta"] = d.v8 - d.v6b
    mp = b.filter(like="mindpass").copy()
    print(f"\n## Set {S}\n")
    ran = b.get("mindpass_ok") is not None
    if ran:
        r = b["t_mindpass"].notna()
        acc = b["mindpass_accept"].eq(True)
        byp = b.by == "mindpass"
        print(f"- MIND pass ran on {int(r.sum())} frames (all below 200 m, declined after the rescue); "
              f"accepted {int(acc.sum())}; answered {int(byp.sum())} "
              f"({int((b.pts[byp] > 0).sum())} correct, {int((b.pts[byp] < 0).sum())} wrong, {int(b.pts[byp].sum()):+d} points).")
        if r.any():
            print(f"- MIND pass time: mean {b.loc[r, 't_mindpass'].mean():.2f} s, max {b.loc[r, 't_mindpass'].max():.2f} s; "
                  f"search mean {b.loc[r, 'mindpass__mp_t_search'].mean():.2f} s (read {b.loc[r, 'mindpass__mp_t_read'].mean():.2f}); "
                  f"checks done mean {b.loc[r, 'mindpass__mp_n_checked'].mean():.1f} of 7.")
            v2r = b.loc[r, "v2_reason"].fillna("").astype(str).value_counts().to_dict() if "v2_reason" in b else {}
            print(f"- v2 on those frames: {v2r}")
    ch = d[d.delta != 0].sort_values("delta")
    attrib = ch.by8 == "mindpass"
    print(f"- frames changed: {len(ch)}; net {int(ch.delta.sum()):+d}. "
          f"MIND pass answers: {int(attrib.sum())} frames, {int(ch.delta[attrib].sum()):+d}; "
          f"other changes: {int((~attrib).sum())} frames, {int(ch.delta[~attrib].sum()):+d}.\n")
    print("| Frame | Alt | v6b pts (by) | v8 pts (by) | delta | v6b t | v8 t |")
    print("|---|---|---|---|---|---|---|")
    for f, x in ch.iterrows():
        print(f"| {f[:8]} | {x.alt:.0f} | {x.v6b:+d} ({x.by6 or '-'}) | {x.v8:+d} ({x.by8 or '-'}) | {x.delta:+d} | "
              f"{x.t6:.1f} | {x.t8:.1f} |")
