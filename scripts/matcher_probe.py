"""
v5 step 1 (docs/V5_EXPERIMENTS.md): compare fine matchers inside the satwarp verifier, offline.

For each probed frame the satellite is rendered at the true candidate (the v4 run's candidate within
30 m of the truth) and at the run's three strongest wrong candidates (> 60 m from the truth), and
each matcher + the same similarity RANSAC is run on every render:

  sp_lg          SuperPoint + MINIMA-LightGlue, early exit on (v4)
  sp_lg_noexit   same, LightGlue early exit off (depth_confidence = -1)
  minima_loftr   LoFTR with MINIMA weights (src/geoloc/dense_match.py)
  minima_xoftr   XoFTR with MINIMA weights

Frame sets (from the v4 runs, dump/v4_B.partial.jsonl + dump/v4_final_c*.partial.jsonl; one entry
per image):
  declined   truth verified by satwarp but the frame not answered (the 89 of dump/jitter_upside_v4.jsonl)
  ctrl_low   < 200 m, answered correctly by satwarp (first 50 by filename)
  ctrl_high  >= 200 m, answered correctly by satwarp (first 20 by filename)

    python scripts/matcher_probe.py dump/v5/matcher_probe.jsonl      (resumable; all four matchers)
    python scripts/matcher_probe.py dump/v5/matcher_probe_dense.jsonl minima_loftr@1.0 minima_xoftr@1.0 ...
        (only the named dense matchers, ``kind@upscale``; the 2x upscale of the SuperPoint path breaks
        LoFTR / XoFTR, which expect images near their training resolution)
    python scripts/matcher_probe_report.py dump/v5/matcher_probe.jsonl
"""
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import OnlinePipeline  # noqa: E402
from src.geoloc.dense_match import DenseMatcher  # noqa: E402

logging.basicConfig(level=logging.WARNING)
RUNS = ["dump/v4_B.partial.jsonl"] + [f"dump/v4_final_c{i}.partial.jsonl" for i in range(4)]
N_LOW, N_HIGH = 50, 20


def frames():
    declined = {json.loads(l)["filename"] for l in open(ROOT / "dump/jitter_upside_v4.jsonl", encoding="utf-8") if l.strip()}
    recs = {}
    for p in RUNS:
        for line in open(ROOT / p, encoding="utf-8"):
            r = json.loads(line)
            fn = r["filename"]
            if fn in recs or r.get("gt_swcand_rank", -1) < 0 or r["gt_swcand_rank"] >= r.get("satwarp_n_verified", 0):
                continue
            ok = r["status"] == "match" and r.get("answered_by") == "satwarp" and (r.get("pts_if_answer") or 0) > 0
            if fn in declined and r["status"] == "no_match":
                kind = "declined"
            elif ok:
                kind = "ctrl_low" if r["alt"] < 200 else "ctrl_high"
            else:
                continue
            gx, gy = r["gt_x"], r["gt_y"]
            sc = json.loads(r["sw_cands"]) if isinstance(r["sw_cands"], str) else r["sw_cands"]
            fits = json.loads(r["sw_fits"]) if isinstance(r["sw_fits"], str) else r["sw_fits"]
            c = sc[r["gt_swcand_rank"]]
            far = sorted([f for f in fits if math.hypot(f[3] - gx, f[4] - gy) > 60], key=lambda f: -f[1])[:3]
            recs[fn] = dict(filename=fn, kind=kind, run=p, alt=r["alt"], gx=gx, gy=gy, cx=c[0], cy=c[1],
                            rank=r["gt_swcand_rank"], wrong=[(sc[f[0]][0], sc[f[0]][1], f[1]) for f in far])
    out = [v for v in recs.values() if v["kind"] == "declined"]
    out += sorted([v for v in recs.values() if v["kind"] == "ctrl_low"], key=lambda v: v["filename"])[:N_LOW]
    out += sorted([v for v in recs.values() if v["kind"] == "ctrl_high"], key=lambda v: v["filename"])[:N_HIGH]
    return out


def main():
    out_path = ROOT / sys.argv[1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    todo = frames()
    done = set()
    if out_path.exists():
        done = {json.loads(l)["filename"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"{len(todo)} frames ({sum(t['kind']=='declined' for t in todo)} declined, "
          f"{sum(t['kind']=='ctrl_low' for t in todo)} ctrl_low, {sum(t['kind']=='ctrl_high' for t in todo)} ctrl_high); "
          f"{len(done)} already done", flush=True)
    pipe = OnlinePipeline(ROOT / "configs/pipeline_config_v4.yaml")
    loc = pipe._impl.localizer
    sw = loc.satwarp
    lg = sw.engine.matcher
    names = sys.argv[2:] or ["sp_lg", "sp_lg_noexit", "minima_loftr@2.0", "minima_xoftr@2.0"]
    dms = {}
    for n in names:
        if "@" in n:
            kind, up = n.split("@")
            dms[n] = DenseMatcher(kind, str(ROOT / f"weights/v5/{kind}.ckpt"), upscale=float(up))
    meta_df = pd.read_csv(ROOT / "dataset/images/metadata.csv").set_index("filename")
    with open(out_path, "a", encoding="utf-8") as fo:
        for i, d in enumerate(todo):
            if d["filename"] in done:
                continue
            fn = d["filename"]
            row = meta_df.loc[fn]
            meta = row.to_dict(); meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
            cam = loc._camera(meta)
            raw = cv2.imread(str(ROOT / "dataset/images" / fn), cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3:
                raw = raw[:, :, 0]
            gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
            q = sw.prepare_query(raw, cam, gamma)
            if q is None:
                continue
            pts = [(d["cx"], d["cy"])] + [(x, y) for x, y, _ in d["wrong"]]
            res = {}
            for name in names:
                t0 = time.perf_counter()
                vs = []
                for x, y in pts:
                    if name.startswith("sp_lg"):
                        lg.conf.depth_confidence = -1 if name == "sp_lg_noexit" else 0.95
                        v = sw.verify(q, x, y)
                    else:
                        v = sw.verify_dense(q, x, y, dms[name])
                    vs.append(v)
                lg.conf.depth_confidence = 0.95
                ms = (time.perf_counter() - t0) * 1000 / len(pts)
                t = vs[0]
                res[name] = dict(truth_inliers=int(t["inliers"]), truth_matches=int(t["matches"]), truth_ok=bool(t["geom_ok"]),
                                 truth_err=round(math.hypot(t["x"] - d["gx"], t["y"] - d["gy"]), 2),
                                 truth_rot=None if t["rot"] != t["rot"] else round(t["rot"], 2),
                                 truth_scale=None if t["scale"] != t["scale"] else round(t["scale"], 4),
                                 wrong_inliers=[int(v["inliers"]) for v in vs[1:]],
                                 wrong_ok=[bool(v["geom_ok"]) for v in vs[1:]], ms=round(ms))
            d.update(results=res)
            fo.write(json.dumps(d) + "\n"); fo.flush()
            print(f"{i+1:3d}/{len(todo)} {d['kind']:9s} {fn[:8]} alt {d['alt']:5.0f} | " + " | ".join(
                f"{k}: {r['truth_inliers']:3d}{'' if r['truth_ok'] else '!'} vs {max(r['wrong_inliers'] or [0]):3d} {r['ms']}ms"
                for k, r in res.items()), flush=True)


if __name__ == "__main__":
    main()
