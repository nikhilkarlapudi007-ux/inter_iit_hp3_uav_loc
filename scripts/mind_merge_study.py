"""
v5 step 10 (docs/V5_EXPERIMENTS.md): how to put MIND coarse peaks into the satwarp verifier list, offline.

Inputs, same frames and seed-7 offsets:
  * the v5 verifier list as run (column sw_cands of dump/v5/v5_{A,B}.csv: CFOG yaw templates + Swin windows,
    re-ranked by the v4 logistic re-ranker);
  * the MIND nominal-template peak list (dump/v5/coarse_{A,B}_mind.jsonl, scripts/record_coarse.py).
Merge rules: MIND top-N first then the v5 list; round-robin interleave; v5 list only; MIND only.
A candidate within NMS metres of one already in the merged list is dropped.  Hit = within 30 m of the truth
(as dev_benchmark's gt_swcand_rank).  Frames below 200 m.  The rule is chosen on Set A; Set B is printed for the
record only.

    python scripts/mind_merge_study.py
"""
import json
import math

import numpy as np
import pandas as pd

HIT, NMS = 30.0, 25.0
KS = (1, 3, 5, 10, 20, 40, 60, 100)


def load_mind(p):
    out = {}
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); out[r["filename"]] = [(q[0], q[1]) for q in r["peaks"]]
    return out


def merge(*lists, pattern):
    """pattern: sequence of list indices to draw from, repeated until all lists are exhausted"""
    out, pos = [], [0] * len(lists)
    while any(pos[i] < len(l) for i, l in enumerate(lists)):
        for i in pattern:
            l = lists[i]
            while pos[i] < len(l):
                c = l[pos[i]]; pos[i] += 1
                if all(math.hypot(c[0] - q[0], c[1] - q[1]) > NMS for q in out):
                    out.append(c); break
    return out


def first_hit(lst, gx, gy):
    return next((i for i, c in enumerate(lst) if math.hypot(c[0] - gx, c[1] - gy) <= HIT), 10 ** 9)


def rules(v5, mind):
    r = {"v5 list as run": v5, "MIND only": mind}
    for n in (3, 5, 10, 20):
        r[f"MIND top-{n}, then v5 list"] = merge(mind[:n], v5, pattern=[0, 1]) if False else \
            _dedupe(mind[:n] + v5)
    r["interleave MIND / v5 (1:1)"] = merge(mind, v5, pattern=[0, 1])
    r["interleave v5 / MIND (1:1)"] = merge(v5, mind, pattern=[0, 1])
    r["interleave MIND, v5, v5 (1:2)"] = merge(mind, v5, pattern=[0, 1, 1])
    return r


def _dedupe(lst):
    out = []
    for c in lst:
        if all(math.hypot(c[0] - q[0], c[1] - q[1]) > NMS for q in out):
            out.append(c)
    return out


def main():
    for S in "AB":
        df = pd.read_csv(f"dump/v5/v5_{S}.csv")
        mind = load_mind(f"dump/v5/coarse_{S}_mind.jsonl")
        df = df[(df.alt < 200) & df.filename.isin(mind)]
        res, lens = {}, {}
        for _, r in df.iterrows():
            v5 = [(c[0], c[1]) for c in json.loads(r.sw_cands)]
            for name, lst in rules(v5, mind[r.filename]).items():
                res.setdefault(name, []).append(first_hit(lst, r.gt_x, r.gt_y))
                lens.setdefault(name, []).append(len(lst))
        tag = "fit set: the rule is chosen here" if S == "A" else "record only"
        print(f"\n### Set {S} below 200 m ({len(df)} frames, {tag})\n")
        print("| merge rule | " + " | ".join(f"@{k}" for k in KS) + " | any | mean list length |")
        print("|---|" + "---|" * (len(KS) + 2))
        for name, h in res.items():
            h = np.array(h)
            print(f"| {name} | " + " | ".join(f"{100 * np.mean(h < k):.1f} %" for k in KS) +
                  f" | {100 * np.mean(h < 10 ** 8):.1f} % | {np.mean(lens[name]):.0f} |")


if __name__ == "__main__":
    main()
