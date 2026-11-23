"""
v6 step 1 (docs/V6_EXPERIMENTS.md): no-training variants of the satwarp verifier input, offline.

Frames (v5b production runs on Set A and Set B, seed 7, below 200 m; the held-out runs are NOT used):
  declined   the truth candidate was verified (gt_swcand_rank < satwarp_n_verified) but the frame was declined
  ctrl       answered correctly by satwarp (first 25 per set by filename): regression / false-positive control

For each frame the satellite is rendered at the truth candidate (the run's candidate within 30 m of the truth) and at
the run's three strongest wrong candidates (fits > 60 m from the truth), and every variant is run on all four:

  base       production v5b (early exit off, 2x upscale, 1024 keypoints, kit thermal normalisation)
  inv        thermal intensity inverted before normalisation (hot <-> cold polarity)
  up1.5/up3  SuperPoint upscale 1.5x / 3x (both sides)
  kp2048     2048 keypoints per side
  yaw-3/+3   render with the heading -3 / +3 deg (the grid rotation passed to prepare_query)
  alt-5/+5   render with the altitude x0.95 / x1.05

Also recorded: rotation / scale of the truth fit (why the geometry check fails on strong fits).

    python scripts/fine_probe_v6.py dump/v6/fine_probe.jsonl            (resumable)
    python scripts/fine_probe_v6.py dump/v6/fine_probe.jsonl --report
"""
import dataclasses
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.WARNING)

RUNS = {"A": "dump/v5/v5b_A.csv", "B": "dump/v5/v5b_B.csv"}
N_CTRL = 25
VARIANTS = ["base", "inv", "up1.5", "up3", "kp2048", "yaw-3", "yaw+3", "alt-5", "alt+5"]


def frames():
    out = []
    for S, p in RUNS.items():
        d = pd.read_csv(ROOT / p)
        d = d[d.alt < 200]
        ctrl = []
        for _, r in d.iterrows():
            rk = r.gt_swcand_rank
            if pd.isna(rk) or rk < 0 or rk >= (r.satwarp_n_verified or 0):
                continue
            ok_sw = r.status == "match" and r.answered_by == "satwarp" and r.err <= r.sigma
            kind = "declined" if r.status == "no_match" else ("ctrl" if ok_sw else None)
            if kind is None:
                continue
            sc = json.loads(r.sw_cands)
            fits = json.loads(r.sw_fits)
            c = sc[int(rk)]
            far = sorted([f for f in fits if math.hypot(f[3] - r.gt_x, f[4] - r.gt_y) > 60], key=lambda f: -f[1])[:3]
            rec = dict(set=S, filename=r.filename, kind=kind, alt=r.alt, sigma=r.sigma, gx=r.gt_x, gy=r.gt_y,
                       cx=c[0], cy=c[1], rank=int(rk), wrong=[(sc[f[0]][0], sc[f[0]][1], f[1]) for f in far])
            (ctrl if kind == "ctrl" else out).append(rec)
        out += sorted(ctrl, key=lambda v: v["filename"])[:N_CTRL]
    return out


def run(out_path):
    from src.pipeline import OnlinePipeline
    todo = frames()
    done = set()
    if out_path.exists():
        done = {json.loads(l)["filename"] + json.loads(l)["set"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"{len(todo)} frames ({sum(t['kind'] == 'declined' for t in todo)} declined); {len(done)} done", flush=True)
    pipe = OnlinePipeline(ROOT / "configs/pipeline_config_v5.yaml")
    loc = pipe._impl.localizer
    sw = loc.satwarp
    sp = sw.engine.sp_crop
    meta_df = pd.read_csv(ROOT / "dataset/images/metadata.csv").set_index("filename")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as fo:
        for i, d in enumerate(todo):
            if d["filename"] + d["set"] in done:
                continue
            fn = d["filename"]
            row = meta_df.loc[fn]
            meta = row.to_dict(); meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
            cam0 = loc._camera(meta)
            raw = cv2.imread(str(ROOT / "dataset/images" / fn), cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3:
                raw = raw[:, :, 0]
            gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
            pts = [(d["cx"], d["cy"])] + [(x, y) for x, y, _ in d["wrong"]]
            res = {}
            for v in VARIANTS:
                cam, g, rr, up, kp = cam0, gamma, raw, 2.0, 1024
                if v == "inv":
                    rr = (int(raw.max()) + int(raw.min()) - raw.astype(np.int64)).astype(raw.dtype)
                elif v.startswith("up"):
                    up = float(v[2:])
                elif v == "kp2048":
                    kp = 2048
                elif v.startswith("yaw"):
                    g = gamma + float(v[3:])
                elif v.startswith("alt"):
                    cam = dataclasses.replace(cam0, alt=cam0.alt * (1 + float(v[3:]) / 100.0))
                sw.up = up
                sp.conf.max_num_keypoints = kp
                t0 = time.perf_counter()
                q = sw.prepare_query(rr, cam, g)
                vs = [sw.verify(q, x, y) for x, y in pts] if q is not None else []
                ms = (time.perf_counter() - t0) * 1000 / max(len(pts), 1)
                sw.up = 2.0
                sp.conf.max_num_keypoints = 1024
                if not vs:
                    continue
                t = vs[0]
                f = lambda z: None if z != z else round(z, 3)
                res[v] = dict(ti=int(t["inliers"]), tok=bool(t["geom_ok"]),
                              terr=round(math.hypot(t["x"] - d["gx"], t["y"] - d["gy"]), 2),
                              trot=f(t["rot"]), tscale=f(t["scale"]),
                              wi=[int(z["inliers"]) for z in vs[1:]], wok=[bool(z["geom_ok"]) for z in vs[1:]], ms=round(ms))
            d.update(results=res)
            fo.write(json.dumps(d) + "\n"); fo.flush()
            print(f"{i + 1:3d}/{len(todo)} {d['set']} {d['kind']:8s} {fn[:8]} {d['alt']:4.0f} m | " + " ".join(
                f"{k}:{r['ti']}{'' if r['tok'] else '!'}/{max([w for w, o in zip(r['wi'], r['wok']) if o] or [0])}"
                for k, r in res.items()), flush=True)


def accept(r, T=25, ratio=1.5):
    """production rule on the probe: truth fit geometry-OK, >= T inliers, >= ratio x the best geometry-OK wrong fit"""
    rival = max([w for w, o in zip(r["wi"], r["wok"]) if o] or [0])
    return r["tok"] and r["ti"] >= T and r["ti"] >= ratio * rival


def wrong_accept(r, T=25, ratio=1.5):
    """a wrong candidate would win: geometry-OK wrong fit with >= T and >= ratio x the truth fit"""
    best = max([w for w, o in zip(r["wi"], r["wok"]) if o] or [0])
    tr = r["ti"] if r["tok"] else 0
    return best >= T and best >= ratio * tr


def report(path):
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for S in ("A", "B"):
        for kind in ("declined", "ctrl"):
            rs = [r for r in recs if r["set"] == S and r["kind"] == kind and r.get("results")]
            if not rs:
                continue
            print(f"\n### Set {S}, {kind} ({len(rs)} frames){' - fit set' if S == 'A' else ' - confirmation'}\n")
            print("| Variant | truth inliers median | truth >= 25 & geom ok | accepted (rule) | wrong would win | ms / verification |")
            print("|---|---|---|---|---|---|")
            for v in VARIANTS + ["best-of(base,inv)", "best-of(base,yaw+-3)", "best-of(all)"]:
                acc = wr = n = 0; tis = []; ms = []
                for r in rs:
                    R = r["results"]
                    if v.startswith("best-of"):
                        names = {"best-of(base,inv)": ["base", "inv"], "best-of(base,yaw+-3)": ["base", "yaw-3", "yaw+3"],
                                 "best-of(all)": VARIANTS}[v]
                        cand = [R[k] for k in names if k in R]
                        if not cand:
                            continue
                        n += 1
                        acc += any(accept(c) for c in cand)
                        wr += any(wrong_accept(c) for c in cand)
                        tis.append(max(c["ti"] for c in cand)); ms.append(sum(c["ms"] for c in cand))
                    elif v in R:
                        n += 1; c = R[v]
                        acc += accept(c); wr += wrong_accept(c); tis.append(c["ti"]); ms.append(c["ms"])
                ok25 = sum(1 for r in rs for k in [v] if k in r["results"] and r["results"][k]["ti"] >= 25 and r["results"][k]["tok"])
                print(f"| {v} | {np.median(tis) if tis else float('nan'):.0f} | {ok25 if not v.startswith('best') else '-'} | "
                      f"{acc} / {n} | {wr} | {np.mean(ms) if ms else float('nan'):.0f} |")
    # geometry failures of strong truth fits
    print("\n### Truth fits with >= 25 inliers that fail the geometry check (base variant)\n")
    print("| Set | Kind | Frame | Alt | Inliers | Rotation (deg) | Scale | Best wrong |")
    print("|---|---|---|---|---|---|---|---|")
    for r in recs:
        b = r.get("results", {}).get("base")
        if b and b["ti"] >= 25 and not b["tok"]:
            print(f"| {r['set']} | {r['kind']} | {r['filename'][:8]} | {r['alt']:.0f} | {b['ti']} | {b['trot']} | {b['tscale']} | "
                  f"{max(b['wi'] or [0])} |")


if __name__ == "__main__":
    p = ROOT / sys.argv[1]
    if "--report" in sys.argv:
        report(p)
    else:
        run(p)
