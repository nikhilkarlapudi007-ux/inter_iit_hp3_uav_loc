"""
Follow-up questions on v5b (docs/V5_RESULTS.md section 10), offline, no GPU:

  1. Order above 200 m: should v2 run before LightGlue (satwarp -> v2 -> lg)?  Lists every frame at >= 200 m that
     satwarp did not answer alone, in every production run, with what LightGlue / the rescue / v2 did there.
  2. MIND coarse descriptor, three more ways to use it (beyond v5m, sections 6-7):
     a. MIND nominal peaks instead of the CFOG +-4 deg yaw templates (time-neutral list): recall vs the v5 list;
     b. MIND rank-1 peak as a stand-alone answer on the frames v5b declines (z / ratio thresholds);
     c. MIND as agreement evidence: a declined satwarp / LightGlue fit within max(3 sigma, 25 m) of a MIND top-K peak.

Inputs: production runs dump/v3_*, dump/v4_*, dump/v5/v5b_{A,B}.csv, dump/v5b_final_c*.csv; record-all
dump/v5/v5_{A,B}.csv (verifier lists); coarse records dump/coarse_{A,B}.full.jsonl (CFOG nominal) and
dump/v5/coarse_{A,B}_mind.jsonl (MIND nominal).  Held-out frames are only *listed* in part 1 (nothing is fitted).

    python scripts/v5b_followup_study.py > dump/v5/v5b_followup_study.md
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mind_merge_study import first_hit, load_mind, merge  # noqa: E402

KS = (1, 5, 10, 20, 40, 100)


def pts(r):
    return np.select([r <= 1, r <= 2, r <= 4, r <= 8], [10, 6, 3, 0], -20)


def load(p):
    fs = sorted(glob.glob(str(ROOT / p)))
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def g(r, c):
    return r[c] if c in r and pd.notna(r[c]) else float("nan")


def part1():
    print("## 1. Frames at >= 200 m not answered by satwarp alone (all production runs)\n")
    runs = {"v3 Set B": "dump/v3_B.csv", "v4 Set B": "dump/v4_B.csv", "v5b Set A": "dump/v5/v5b_A.csv",
            "v5b Set B": "dump/v5/v5b_B.csv", "v3 held-out": "dump/v3_final_c[0-3].csv",
            "v4 held-out": "dump/v4_final_c[0-3].csv", "v5b held-out": "dump/v5b_final_c[0-3].csv"}
    print("| Run | Frame | Alt | Answered by | Error (sigma) | Time (s) | satwarp t (s) | rescue answered | "
          "LightGlue accepted | LightGlue t (s) | v2 accepted | v2 error (sigma) | v2 t (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, p in runs.items():
        d = load(p)
        if d is None:
            continue
        h = d[(d.alt >= 200) & (d.answered_by.fillna("").astype(str) != "satwarp")]
        for _, r in h.iterrows():
            resc = (g(r, "satwarp__sw_rescue_ran") == 1) and str(r.answered_by) == "satwarp"
            print(f"| {name} | {r.filename[:8]} | {r.alt:.0f} | {r.answered_by} | {r.err / r.sigma:.2f} | {r.time:.1f} | "
                  f"{g(r, 't_satwarp'):.1f} | {'yes' if resc else '-'} | {g(r, 'lg_accept')} | {g(r, 't_lg'):.1f} | "
                  f"{g(r, 'v2_accept')} | {g(r, 'v2_err') / r.sigma:.2f} | {g(r, 't_v2'):.1f} |")
        d5 = d[(d.alt >= 200)]
        if "satwarp__sw_rescue_ran" in d5:
            won = (d5.satwarp__sw_rescue_ran == 1) & (d5.answered_by == "satwarp")
            if won.any():
                print(f"| {name} | " + ", ".join(f[:8] for f in d5[won].filename) +
                      " | 350 | satwarp after the rescue | " +
                      ", ".join(f"{x:.2f}" for x in (d5[won].err / d5[won].sigma)) + " | | | yes | | | | | |")


def cfog_peaks(p):
    out = {}
    for line in open(ROOT / p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["filename"]] = [(q[0], q[1]) for q in r["peaks"]]
    return out


def part2a():
    print("\n## 2a. Recall of the satwarp list below 200 m (hit = within 30 m, lists capped at 100)\n")
    for S in "AB":
        df = pd.read_csv(ROOT / f"dump/v5/v5_{S}.csv")
        mind = load_mind(ROOT / f"dump/v5/coarse_{S}_mind.jsonl")
        cf = cfog_peaks(f"dump/coarse_{S}.full.jsonl")
        df = df[(df.alt < 200) & df.filename.isin(mind) & df.filename.isin(cf)]
        res = {}
        for _, r in df.iterrows():
            v5 = [(c[0], c[1]) for c in json.loads(r.sw_cands)]
            m, c = mind[r.filename], cf[r.filename]
            lists = {"v5 list as run (CFOG yaw x3 + re-ranker + windows)": v5, "CFOG nominal only": c,
                     "MIND nominal only": m,
                     "MIND / CFOG nominal 1:1 (MIND instead of the yaw templates)": merge(m, c, pattern=[0, 1]),
                     "MIND / v5 list 1:1 (v5m)": merge(m, v5, pattern=[0, 1])}
            for k, lst in lists.items():
                res.setdefault(k, []).append(first_hit(lst[:100], r.gt_x, r.gt_y))
        print(f"Set {S} ({len(df)} frames{', fit set' if S == 'A' else ', record only'})\n")
        print("| List | " + " | ".join(f"@{k}" for k in KS) + " |")
        print("|---|" + "---|" * len(KS))
        for k, h in res.items():
            h = np.array(h)
            print(f"| {k} | " + " | ".join(f"{100 * np.mean(h < q):.1f} %" for q in KS) + " |")
        print()


def mind_top(p):
    rows = []
    for line in open(ROOT / p, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pk = r["peaks"]
        if not pk:
            continue
        x, y, s = pk[0][0], pk[0][1], pk[0][2]
        riv = next((q[2] for q in pk[1:] if math.hypot(q[0] - x, q[1] - y) > 50), float("nan"))
        rows.append(dict(filename=r["filename"], err_m=math.hypot(x - r["gx"], y - r["gy"]), z=r["coarse_z"],
                         ratio=s / riv if riv and riv > 0 else float("nan")))
    return pd.DataFrame(rows)


def part2b():
    print("## 2b. MIND rank-1 peak as a stand-alone answer on the frames v5b declines (below 200 m)\n")
    for S in "AB":
        m = mind_top(f"dump/v5/coarse_{S}_mind.jsonl")
        v = pd.read_csv(ROOT / f"dump/v5/v5b_{S}.csv")[["filename", "status", "sigma", "alt"]]
        d = m.merge(v, on="filename")
        d = d[d.alt < 200]
        d["r"] = d.err_m / d.sigma
        dec = d[d.status == "no_match"]
        print(f"Set {S}: {len(d)} frames, {len(dec)} declined by v5b; MIND rank-1 within 1 sigma on all "
              f"{100 * (d.r <= 1).mean():.1f} %, on the declined {100 * (dec.r <= 1).mean():.1f} %\n")
        print("| Threshold | Answered | Within 1 sigma | Wrong (> 8 sigma) | Points |")
        print("|---|---|---|---|---|")
        for col in ("z", "ratio"):
            for q in (0.5, 0.7, 0.8, 0.9):
                thr = float(np.quantile(d[col].dropna(), q))
                sel = dec[dec[col] >= thr]
                print(f"| {col} >= {thr:.3f} (q{int(100 * q)}) | {len(sel)} | {int((sel.r <= 1).sum())} | "
                      f"{int((sel.r > 8).sum())} | {int(pts(sel.r).sum()):+d} |")
        print()


def part2c():
    import pyproj
    import rasterio
    with rasterio.open(ROOT / "dataset/reference/mosaic_1m.tif") as ds:
        tr = pyproj.Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
    print("## 2c. MIND as agreement evidence on the frames v5b declines (below 200 m)\n")
    print("Rule: the branch's best (rejected) fit lies within max(3 sigma, 25 m) of one of MIND's top-K peaks.\n")
    print("| Set | Branch | K | Min inliers | Answered | Within 1 sigma | Wrong | Points |")
    print("|---|---|---|---|---|---|---|---|")
    for S in "AB":
        v = pd.read_csv(ROOT / f"dump/v5/v5b_{S}.csv")
        mp = load_mind(ROOT / f"dump/v5/coarse_{S}_mind.jsonl")
        d = v[(v.alt < 200) & (v.status == "no_match") & v.filename.isin(mp)]
        for br, inl in (("satwarp", "satwarp__sw_inliers"), ("lg", "lg_inliers")):
            for K in (1, 3, 5):
                for minin in (0, 15):
                    n = good = bad = p = 0
                    for _, r in d.iterrows():
                        if not (pd.notna(r.get(f"{br}_lat")) and bool(r.get(f"{br}_ok"))) or (r.get(inl) or 0) < minin:
                            continue
                        x, y = tr.transform(r[f"{br}_lon"], r[f"{br}_lat"])
                        if any(math.hypot(x - a, y - b) <= max(3 * r.sigma, 25) for a, b in mp[r.filename][:K]):
                            rr = r[f"{br}_err"] / r.sigma
                            n += 1; good += rr <= 1; bad += rr > 8; p += int(pts(np.array([rr]))[0])
                    print(f"| {S} | {br} | {K} | {minin} | {n} | {good} | {bad} | {p:+d} |")


if __name__ == "__main__":
    part1()
    part2a()
    part2b()
    part2c()
