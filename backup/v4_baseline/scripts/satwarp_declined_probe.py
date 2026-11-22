"""DEV probe (docs/RETRIEVAL_STUDY.md section 5.3). Usage: python scripts/satwarp_declined_probe.py jitter <out.jsonl> [step_m]  |  python scripts/satwarp_declined_probe.py noexit <out.jsonl> (needs the jitter output at dump/jitter_upside_v4.jsonl)
For v4 frames where the truth was verified by satwarp but the frame was not answered: re-verify the
truth candidate at its position and at 8 jittered centres (+-4 m); record best inliers vs the run's rival."""
import sys, json, math, time, logging
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import OnlinePipeline
logging.basicConfig(level=logging.WARNING)


def jitter():
    out_path = Path(sys.argv[2]); step = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    paths = ["dump/v4_final_c%d.partial.jsonl" % i for i in range(4)] + ["dump/v4_B.partial.jsonl"]
    todo = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["status"] != "no_match" or r.get("gt_swcand_rank", -1) < 0: continue
            if r["gt_swcand_rank"] >= r.get("satwarp_n_verified", 0): continue
            if r["filename"] in todo: continue
            gx, gy = r["gt_x"], r["gt_y"]
            sc = json.loads(r["sw_cands"]) if isinstance(r["sw_cands"], str) else r["sw_cands"]
            fits = json.loads(r["sw_fits"]) if isinstance(r["sw_fits"], str) else r["sw_fits"]
            c = sc[r["gt_swcand_rank"]]
            rival = max([f[1] for f in fits if math.hypot(f[3] - gx, f[4] - gy) > 60] or [0])
            truth_fit = [f for f in fits if f[0] == r["gt_swcand_rank"]]
            todo[r["filename"]] = dict(run=p, alt=r["alt"], gx=gx, gy=gy, cx=c[0], cy=c[1], rank=r["gt_swcand_rank"],
                                       rival=rival, run_inliers=truth_fit[0][1] if truth_fit else None,
                                       run_matches=truth_fit[0][5] if truth_fit else None, pts_if_answer=r.get("pts_if_answer"))
    print(f"{len(todo)} frames (truth verified, not answered) to probe", flush=True)
    pipe = OnlinePipeline(Path("configs/pipeline_config_v4.yaml"))
    loc = pipe._impl.localizer; sw = loc.satwarp
    meta_df = pd.read_csv("dataset/images/metadata.csv").set_index("filename")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["filename"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    offs = [(0, 0)] + [(dx, dy) for dx in (-step, 0, step) for dy in (-step, 0, step) if (dx, dy) != (0, 0)]
    with open(out_path, "a", encoding="utf-8") as fo:
        for i, (fn, d) in enumerate(todo.items()):
            if fn in done: continue
            row = meta_df.loc[fn]; meta = row.to_dict(); meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
            cam = loc._camera(meta)
            raw = cv2.imread(str(Path("dataset/images") / fn), cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3: raw = raw[:, :, 0]
            gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
            t0 = time.perf_counter(); q = sw.prepare_query(raw, cam, gamma); tq = time.perf_counter() - t0
            res = []
            t0 = time.perf_counter()
            for dx, dy in offs:
                v = sw.verify(q, d["cx"] + dx, d["cy"] + dy)
                res.append(dict(dx=dx, dy=dy, inliers=v["inliers"], matches=v["matches"], geom_ok=bool(v["geom_ok"]),
                                err=round(math.hypot(v["x"] - d["gx"], v["y"] - d["gy"]), 2)))
            tv = (time.perf_counter() - t0) / len(offs)
            d.update(filename=fn, probes=res, t_query=round(tq, 3), t_verify=round(tv, 3))
            fo.write(json.dumps(d) + "\n"); fo.flush()
            best = max(res, key=lambda z: z["inliers"])
            print(f"{i+1:3d}/{len(todo)} {fn[:8]} alt {d['alt']:.0f} run {d['run_inliers']}/{d['run_matches']} rival {d['rival']} -> centre {res[0]['inliers']}/{res[0]['matches']} best {best['inliers']}/{best['matches']} at ({best['dx']:+.0f},{best['dy']:+.0f}) err {best['err']} m  n_ok(>=25) {sum(z['inliers']>=25 for z in res)}/9  {tv*1000:.0f} ms/verify", flush=True)


def noexit():
    """Early exit on vs off at the truth candidate and the run's three strongest wrong candidates."""
    out_path = Path(sys.argv[2])
    rows = [json.loads(l) for l in open("dump/jitter_upside_v4.jsonl", encoding="utf-8") if l.strip()]
    runs = {r["filename"]: r["run"] for r in rows}
    # wrong candidates: from the run record's sw_fits (rank, inliers, ok, x, y, matches) -> positions of the candidates (sw_cands[rank])
    wrong = {}
    for p in ["dump/v4_final_c%d.partial.jsonl" % i for i in range(4)] + ["dump/v4_B.partial.jsonl"]:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["filename"] in runs and runs[r["filename"]] == p:
                gx, gy = r["gt_x"], r["gt_y"]
                fits = json.loads(r["sw_fits"]); sc = json.loads(r["sw_cands"])
                far = sorted([f for f in fits if math.hypot(f[3] - gx, f[4] - gy) > 60], key=lambda f: -f[1])[:3]
                wrong[r["filename"]] = [(sc[f[0]][0], sc[f[0]][1], f[1]) for f in far]
    pipe = OnlinePipeline(Path("configs/pipeline_config_v4.yaml"))
    loc = pipe._impl.localizer; sw = loc.satwarp; m = sw.engine.matcher
    meta_df = pd.read_csv("dataset/images/metadata.csv").set_index("filename")
    with open(out_path, "w", encoding="utf-8") as fo:
        for i, d in enumerate(rows):
            fn = d["filename"]; row = meta_df.loc[fn]; meta = row.to_dict(); meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
            cam = loc._camera(meta)
            raw = cv2.imread(str(Path("dataset/images") / fn), cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3: raw = raw[:, :, 0]
            gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
            q = sw.prepare_query(raw, cam, gamma)
            rec = dict(filename=fn, alt=d["alt"], rival_run=d["rival"], run_inliers=d["run_inliers"])
            for tag, dc in (("exit_on", 0.95), ("exit_off", -1)):
                m.conf.depth_confidence = dc
                t0 = time.perf_counter()
                v = sw.verify(q, d["cx"], d["cy"])
                riv = [sw.verify(q, x, y)["inliers"] for x, y, _ in wrong.get(fn, [])]
                rec[tag] = dict(truth_inliers=v["inliers"], truth_matches=v["matches"], truth_err=round(math.hypot(v["x"] - d["gx"], v["y"] - d["gy"]), 2),
                                geom_ok=bool(v["geom_ok"]), rivals=riv, ms=round((time.perf_counter() - t0) * 1000 / (1 + len(riv))))
            m.conf.depth_confidence = 0.95
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            a, b = rec["exit_on"], rec["exit_off"]
            print(f"{i+1:3d}/{len(rows)} {fn[:8]} alt {d['alt']:.0f} run {d['run_inliers']} rival {d['rival']} | exit on: truth {a['truth_inliers']}/{a['truth_matches']} rivals {a['rivals']} | exit off: truth {b['truth_inliers']}/{b['truth_matches']} err {b['truth_err']} rivals {b['rivals']} {b['ms']} ms", flush=True)


if __name__ == "__main__":
    {"jitter": jitter, "noexit": noexit}[sys.argv[1]]()
