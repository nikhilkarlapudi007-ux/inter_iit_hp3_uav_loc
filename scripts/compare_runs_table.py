"""
Side-by-side score table of several benchmark runs (each a label=fileA,fileB pair), by the organisers'
altitude bands, with time and wrong answers.

    python scripts/compare_runs_table.py v6b=runs/a/bench.csv,runs/b/bench.csv v7p=...
"""
import sys
import numpy as np
import pandas as pd

BANDS = [("all", 0, 1e9), ("0-300", 0, 300), ("300-1000", 300, 1000), ("1000-2000", 1000, 2000), (">=2000", 2000, 1e9)]


def main() -> int:
    rows = []
    for spec in sys.argv[1:]:
        label, paths = spec.split("=", 1)
        parts = [pd.read_csv(p, low_memory=False) for p in paths.split(",")]
        for setname, d in zip("AB", parts):
            d["set"] = setname
        d = pd.concat(parts, ignore_index=True)
        d["p"] = np.where(d.status == "match", d.pts_if_answer.fillna(0), 0)
        r = {"run": label, "frames": len(d)}
        for s in ("A", "B"):
            r[f"pts {s}"] = int(d[d.set == s].p.sum())
        for name, lo, hi in BANDS:
            g = d[(d.alt >= lo) & (d.alt < hi)]
            r[f"{name} %"] = 10 * g.p.mean() if len(g) else np.nan
        r["answered"] = int((d.status == "match").sum())
        r["wrong"] = int((d.p < 0).sum())
        r["mean s"] = d.time.mean(); r["p95 s"] = d.time.quantile(.95); r["max s"] = d.time.max()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.insert(2, "points", t["pts A"] + t["pts B"])
    print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
