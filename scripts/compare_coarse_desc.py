"""
v5 step 9 (docs/V5_EXPERIMENTS.md): compare two coarse-retrieval descriptors from scripts/record_coarse.py
records of the same frames and offsets (e.g. CFOG dump/coarse_B.full.jsonl vs MIND dump/v5/coarse_B_mind.jsonl).

Per altitude band: truth anywhere in the 300-peak list, recall@K of each, the union of the two lists, and
simple fusions (round-robin interleave; score-z sum at matching positions).  A hit = a peak within 30 m.

    python scripts/compare_coarse_desc.py --a cfog=dump/coarse_A.full.jsonl,dump/coarse_B.full.jsonl \
        --b mind=dump/v5/coarse_A_mind.jsonl,dump/v5/coarse_B_mind.jsonl
"""
import argparse
import json
import math

import numpy as np

HIT = 30.0
KS = (1, 5, 10, 20, 40, 60, 100, 300)


def load(spec):
    name, paths = spec.split("=", 1)
    recs = {}
    for p in paths.split(","):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line); recs[r["filename"]] = r
    return name, recs


def first_hit(pts, gx, gy):
    for i, (x, y) in enumerate(pts):
        if math.hypot(x - gx, y - gy) <= HIT:
            return i
    return 10 ** 9


def interleave(a, b, nms):
    out = []
    for i in range(max(len(a), len(b))):
        for lst in (a, b):
            if i < len(lst) and all(math.hypot(lst[i][0] - q[0], lst[i][1] - q[1]) > nms for q in out):
                out.append(lst[i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--max-alt", type=float, default=200.0)
    a = ap.parse_args()
    na, A = load(a.a); nb, B = load(a.b)
    common = sorted(set(A) & set(B))
    frames = [f for f in common if A[f]["alt"] < a.max_alt]
    print(f"{len(frames)} frames below {a.max_alt:g} m in both records ({na}: {len(A)}, {nb}: {len(B)})\n")
    rows = {k: [] for k in (na, nb, "union", "interleave")}
    only_b, only_a = [], []
    for f in frames:
        ra, rb = A[f], B[f]
        gx, gy = ra["gx"], ra["gy"]
        pa = [(p[0], p[1]) for p in ra["peaks"]]; pb = [(p[0], p[1]) for p in rb["peaks"]]
        ha, hb = first_hit(pa, gx, gy), first_hit(pb, gx, gy)
        rows[na].append(ha); rows[nb].append(hb)
        rows["union"].append(min(ha, hb))         # union at depth K: the truth in either top-K
        nms = 0.2 * 0.8 * ra.get("footprint_m", 200.0)
        rows["interleave"].append(first_hit(interleave(pa, pb, nms), gx, gy))
        if hb < 300 and ha >= 300: only_b.append(f)
        if ha < 300 and hb >= 300: only_a.append(f)
    print("| list | any rank (of 300) | " + " | ".join(f"@{k}" for k in KS) + " |")
    print("|---|---|" + "---|" * len(KS))
    n = len(frames)
    for k, v in rows.items():
        v = np.array(v)
        lab = {"union": f"union {na} + {nb} (top-K of each, 2K positions)", "interleave": f"interleave {na}/{nb} (K positions)"}.get(k, k)
        print(f"| {lab} | {100 * np.mean(v < 300 if k in (na, nb) else v < 600):.1f} % | " +
              " | ".join(f"{100 * np.mean(v < K):.1f} %" for K in KS) + " |")
    print(f"\nframes whose truth is only in the {nb} list: {len(only_b)}; only in the {na} list: {len(only_a)}")
    ta = [A[f].get("t_coarse") or A[f].get("timing", {}).get("t_coarse") for f in frames]
    tb = [B[f].get("t_coarse") or B[f].get("timing", {}).get("t_coarse") for f in frames]
    ta = [t for t in ta if t]; tb = [t for t in tb if t]
    if ta and tb:
        print(f"mean coarse time: {na} {np.mean(ta):.2f} s, {nb} {np.mean(tb):.2f} s")


if __name__ == "__main__":
    main()
