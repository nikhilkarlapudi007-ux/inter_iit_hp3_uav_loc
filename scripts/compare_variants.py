"""
DEV: compare dense-search variants (scripts/record_coarse.py with another config) against the
baseline recording on the same frames: any-rank recall of the truth among the 300 peaks, recall@K
in coarse-score order, the score ratio at the truth, coarse time, and whether the variant finds
truths the baseline misses (union).

    python scripts/compare_variants.py --base dump/coarse_B.jsonl --variants dump/coarse_B_1m.jsonl dump/coarse_B_yaw.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HIT_M = 30.0
KS = (10, 20, 40, 100, 300)


def load(p):
    return {r["filename"]: r for r in (json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip())}


def stats(rec):
    d = np.array([math.hypot(p[0] - rec["gx"], p[1] - rec["gy"]) for p in rec["peaks"]]) if rec["peaks"] else np.array([1e9])
    hit = d <= HIT_M
    first = int(np.argmax(hit)) if hit.any() else 10 ** 9
    ratio = rec["truth_score"] / max(rec["best_score"], 1e-6) if np.isfinite(rec.get("truth_score", np.nan)) else np.nan
    return first, ratio, rec["t_coarse"], float(d.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--variants", type=Path, nargs="+", required=True)
    a = ap.parse_args()
    base = load(a.base)
    for vp in a.variants:
        var = load(vp)
        common = sorted(set(base) & set(var))
        if not common:
            print(f"{vp.name}: no common frames yet"); continue
        fb = {f: stats(base[f]) for f in common}; fv = {f: stats(var[f]) for f in common}
        print(f"\n=== {vp.name} vs {a.base.name}: {len(common)} common frames (alt {min(base[f]['alt'] for f in common):.0f}-{max(base[f]['alt'] for f in common):.0f} m)")
        print(f"{'':28s}" + "".join(f"  R@{k:<4d}" for k in KS) + "   any    ratio(med)  t_coarse")
        for name, fs in (("baseline", fb), ("variant", fv)):
            firsts = np.array([v[0] for v in fs.values()])
            print(f"{name:28s}" + "".join(f"  {np.mean(firsts < k):6.1%}" for k in KS)
                  + f"  {np.mean(firsts < 10**9):6.1%}   {np.nanmedian([v[1] for v in fs.values()]):.2f}       {np.mean([v[2] for v in fs.values()]):5.1f} s")
        bf = np.array([fb[f][0] < 10 ** 9 for f in common]); vf = np.array([fv[f][0] < 10 ** 9 for f in common])
        print(f"union of the two lists: {np.mean(bf | vf):.1%}   variant finds / baseline misses: {int((vf & ~bf).sum())}   "
              f"baseline finds / variant misses: {int((bf & ~vf).sum())}")
        out = [f for f in common if not bf[common.index(f)]]
        if out:
            r_b = np.nanmedian([fb[f][1] for f in out]); r_v = np.nanmedian([fv[f][1] for f in out])
            print(f"frames the baseline misses ({len(out)}): truth/best ratio median baseline {r_b:.2f} -> variant {r_v:.2f}; "
                  f"nearest peak to truth median {np.median([fb[f][3] for f in out]):.0f} m -> {np.median([fv[f][3] for f in out]):.0f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
