"""
v5 step 3: summarise scripts/matcher_probe.py outputs (docs/V5_EXPERIMENTS.md).

    python scripts/matcher_probe_report.py dump/v5/matcher_probe_up2.jsonl dump/v5/matcher_probe_dense.jsonl > dump/v5/matcher_probe_report.md

Per matcher and frame set:
- the inliers at the true candidate;
- whether the fit's geometry is plausible (scale 0.80–1.25, rotation within 10 degrees);
- the error of the true fit;
- the strongest wrong candidate.

Acceptance follows the satwarp rule: truth inliers >= T, geometry ok, and >= 1.5 x the best wrong candidate.
Scored at T = 25 (v4) and at T0 = the lowest threshold at which none of the probed wrong candidates (geometry ok)
would be accepted on any frame.  Fallback chains (matcher A, then B if A does not accept) are also scored.
Caveat: the wrong candidates are the strongest wrong ones *for SuperPoint + LightGlue in the v4 run*; a different
matcher may have other strong wrong candidates, which only a full pipeline run measures.
"""
import json
import sys

import numpy as np


def load(paths):
    recs = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            recs.setdefault(r["filename"], dict(r, results={}))["results"].update(r["results"])
    return list(recs.values())


def accepted(res, T, ratio=1.5):
    wrong = max([w for w, ok in zip(res["wrong_inliers"], res["wrong_ok"]) if ok] or [0])
    return res["truth_ok"] and res["truth_inliers"] >= T and res["truth_inliers"] >= ratio * wrong


def false_accepts(recs, name, T):
    """wrong candidates that would beat the truth: geometry ok, >= T and >= 1.5 x the truth inliers"""
    n = 0
    for r in recs:
        res = r["results"][name]
        tv = res["truth_inliers"] if res["truth_ok"] else 0
        n += sum(1 for w, ok in zip(res["wrong_inliers"], res["wrong_ok"]) if ok and w >= T and w >= 1.5 * tv)
    return n


def main():
    recs = load(sys.argv[1:])
    names = sorted({n for r in recs for n in r["results"]}, key=lambda n: (not n.startswith("sp"), n))
    recs = [r for r in recs if all(n in r["results"] for n in names)]
    sets = ["declined", "ctrl_low", "ctrl_high"]
    cnt = {s: sum(r["kind"] == s for r in recs) for s in sets}
    print(f"# Fine-matcher probe ({len(recs)} frames: " + ", ".join(f"{cnt[s]} {s}" for s in sets) + ")\n")
    print("| matcher | ms / verification | " + " | ".join(f"{s}: truth inliers median (geom ok %)" for s in sets)
          + " | wrong candidates: inliers median / max (geom ok) |")
    print("|---|---|" + "---|" * len(sets) + "---|")
    T0 = {}
    for n in names:
        row = [n, f"{np.median([r['results'][n]['ms'] for r in recs]):.0f}"]
        for s in sets:
            R = [r["results"][n] for r in recs if r["kind"] == s]
            row.append(f"{np.median([x['truth_inliers'] for x in R]):.0f} ({100*np.mean([x['truth_ok'] for x in R]):.0f} %)")
        W = [w for r in recs for w, ok in zip(r["results"][n]["wrong_inliers"], r["results"][n]["wrong_ok"]) if ok]
        row.append(f"{np.median(W) if W else 0:.0f} / {max(W) if W else 0}")
        print("| " + " | ".join(row) + " |")
        T0[n] = max(12, (max(W) + 1) if W else 12)
    print("\n## Accepted frames (satwarp rule)\n")
    print("| matcher | T | " + " | ".join(f"{s} accepted (of {cnt[s]})" for s in sets) + " | wrong candidates accepted | error of accepted truth fits, median m |")
    print("|---|---|" + "---|" * len(sets) + "---|---|")
    for n in names:
        for T in sorted({25, T0[n]}):
            acc = {s: sum(accepted(r["results"][n], T) for r in recs if r["kind"] == s) for s in sets}
            errs = [r["results"][n]["truth_err"] for r in recs if accepted(r["results"][n], T)]
            print(f"| {n} | {T}{' (T0)' if T == T0[n] else ''} | " + " | ".join(str(acc[s]) for s in sets)
                  + f" | {false_accepts(recs, n, T)} | {np.median(errs) if errs else float('nan'):.1f} |")
    print("\n## Fallback chains: first matcher at T = 25; if it does not accept, the second at its T0\n")
    print("| chain | " + " | ".join(f"{s} accepted (of {cnt[s]})" for s in sets) + " | wrong candidates accepted by the fallback |")
    print("|---|" + "---|" * len(sets) + "---|")
    for a in [n for n in names if n.startswith("sp")]:
        for b in [n for n in names if not n.startswith("sp")]:
            acc = {s: 0 for s in sets}; fa = 0
            for r in recs:
                if accepted(r["results"][a], 25):
                    acc[r["kind"]] += 1
                elif accepted(r["results"][b], T0[b]):
                    acc[r["kind"]] += 1
            fa = false_accepts([r for r in recs if not accepted(r["results"][a], 25)], b, T0[b])
            print(f"| {a} -> {b} | " + " | ".join(str(acc[s]) for s in sets) + f" | {fa} |")


if __name__ == "__main__":
    main()
