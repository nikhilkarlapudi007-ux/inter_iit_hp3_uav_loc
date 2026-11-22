"""
Development benchmark for the dense localiser.

The dev metadata has ``lat_sc == lat_gtruth`` (no offset), unlike the real
test where the approximate fix is up to 5 km away (uniform).  This script
simulates that by drawing a seeded random offset uniformly within the disc,
so dev numbers are representative of the blind test.

Writes a per-image CSV with errors, sigma ratio and all confidence features
(used by ``scripts/calibrate_confidence.py``).

Usage:
    python scripts/dev_benchmark.py --config configs/pipeline_config.yaml \
        --every 10 --out dump/bench.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import OnlinePipeline  # noqa: E402
from src.scoring import points_for, sigma_for, geodesic_m  # noqa: E402


def offset_point(lat, lon, radius_m, rng):
    r = radius_m * math.sqrt(rng.uniform())
    th = rng.uniform(0, 2 * math.pi)
    dn, de = r * math.cos(th), r * math.sin(th)
    return lat + dn / 111_320.0, lon + de / (111_320.0 * math.cos(math.radians(lat)))


def lg_truth_diagnostics(tiles, dg, gx, gy) -> dict:
    """Recall of the coarse tile list and fine-stage outcome w.r.t. the true nadir."""
    ranking = dg.get("coarse_ranking", []) or []
    hit = [i for i, g in enumerate(ranking) if tiles.contains(g, gx, gy)]
    kit = dg.get("kit", {}) or {}
    nom = dg.get("coarse_ranking_nominal") or []          # v5: the v4 (nominal CFOG) tile order, when replaced
    hit_n = [i for i, g in enumerate(nom) if tiles.contains(g, gx, gy)]
    out = dict(gt_tile_rank=hit[0] if hit else -1, n_ranked_tiles=len(ranking),
               gt_tile_rank_nominal=(hit_n[0] if hit_n else -1) if nom else None,
               t_coarse=dg.get("t_coarse", float("nan")), t_fine=dg.get("t_fine", float("nan")),
               t_mind=dg.get("t_mind", float("nan")),        # v5 step 10: MIND coarse search time (inside the satwarp cap)
               kit_exit=kit.get("exit_reason", dg.get("reason", "")), kit_status=kit.get("status", ""),
               kit_attempted=kit.get("attempted", 0), best_grid=kit.get("grid_id", ""),
               best_tile_has_truth=bool(kit.get("grid_id")) and tiles.contains(kit["grid_id"], gx, gy))
    for k in ("rectification_s", "query_features_s", "reference_load_s", "learned_proposals_s",
              "fft_proposals_s", "verification_s", "rescue_s"):
        out["t_" + k[:-2]] = kit.get(k, 0.0)
    return out


def branch_diagnostics(dg, r, sig, gx, gy) -> dict:
    """Hybrid mode: every branch's position error, gate output and features (prefixed by branch),
    and where the truth sits among the dense peaks / satwarp candidates.  Diagnostics only."""
    out = {}
    if "branches" not in dg:
        return out
    out["answered_by"] = dg.get("answered_by", "")
    out["sigma"] = sig
    for k, v in (dg.get("coarse_timing") or {}).items():     # where the coarse search spent its time
        out[f"coarse_{k}"] = v
    out["coarse_res"] = dg.get("coarse_res")
    for name, b in dg["branches"].items():
        out[f"{name}_ok"] = bool(b.get("ok"))
        out[f"{name}_accept"] = bool(b.get("accept"))
        out[f"{name}_conf"] = b.get("conf", float("nan"))
        out[f"t_{name}"] = b.get("t", float("nan"))
        out[f"{name}_reason"] = b.get("reason", "")
        if b.get("ok"):
            e = geodesic_m(r.lat_gtruth, r.lon_gtruth, b["lat"], b["lon"])
            out[f"{name}_err"], out[f"{name}_ratio"] = e, e / sig
            out[f"{name}_lat"], out[f"{name}_lon"] = b["lat"], b["lon"]
        for k, v in (b.get("feats") or {}).items():
            out[f"{name}__{k}"] = v
        for k in ("n_candidates", "n_verified", "budget_hit"):
            if k in b:
                out[f"{name}_{k}"] = b[k]
    out["gt_x"], out["gt_y"] = gx, gy
    if dg.get("sw_fits"):
        out["sw_fits"] = json.dumps(dg["sw_fits"])
    for key, col in (("peaks_xy", "gt_peak"), ("sw_cands_xy", "gt_swcand")):
        pts = dg.get(key) or []
        if pts:
            d = [math.hypot(p[0] - gx, p[1] - gy) for p in pts]
            near = [i for i, x in enumerate(d) if x <= 30.0]
            out[f"{col}_rank"] = near[0] if near else -1
            out[f"{col}_min_dist"] = min(d)
            if key == "sw_cands_xy":
                if near:
                    out["gt_swcand_source"] = pts[near[0]][2]
                # full candidate list (x, y, source, coarse score, swin sim, fused) for offline
                # re-ranking studies: scripts/analyze_candidates.py
                out["sw_cands"] = json.dumps([[round(float(p[0]), 1), round(float(p[1]), 1), p[2]]
                                              + [None if v is None or not math.isfinite(float(v)) else round(float(v), 4)
                                                 for v in p[3:]] for p in pts])
    return out


def _checkpoint(path: Path, row: dict) -> None:
    def conv(v):
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return v.item()
        return v
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({k: conv(v) for k, v in row.items()}) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/pipeline_config.yaml"))
    ap.add_argument("--images-dir", type=Path, default=Path("dataset/images"))
    ap.add_argument("--metadata", type=Path, default=Path("dataset/images/metadata.csv"))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("dump/bench.csv"))
    ap.add_argument("--max-alt", type=float, default=0.0, help="only frames below this altitude")
    ap.add_argument("--set", nargs="*", default=[],
                    help="overrides key=yaml_value (localizer keys, or lg.<key> for the LightGlue modes)")
    ap.add_argument("--mode", default=None, help="override online.mode (dense | swin_lg | dense_lg)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse rows already checkpointed in <out>.partial.jsonl (offsets stay identical)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    df = pd.read_csv(args.metadata)
    df = df.iloc[args.start::args.every]   # --max-alt is applied per row below (same frames and offsets as full runs)
    if args.limit:
        df = df.head(args.limit)
    config = args.config
    if args.set or args.mode:
        import tempfile
        import yaml
        cfg = yaml.safe_load(args.config.read_text())
        if args.mode:
            cfg["online"]["mode"] = args.mode
        for kv in args.set:
            k, v = kv.split("=", 1)
            path = k.split(".")
            if path[0] not in ("lg", "hybrid"):
                path = ["localizer"] + path
            node = cfg["online"]
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node[path[-1]] = yaml.safe_load(v)
        tmp = Path(tempfile.mkdtemp()) / "cfg.yaml"
        tmp.write_text(yaml.safe_dump(cfg))
        config = tmp
    pipe = OnlinePipeline(config)
    rng = np.random.default_rng(args.seed)
    rows = []
    # Per-row checkpoint so a crash (e.g. a GPU driver reset) loses at most one frame.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = args.out.with_suffix(".partial.jsonl")
    done = {}
    if args.resume and ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["filename"]] = d
    elif ckpt.exists():
        ckpt.unlink()
    for i, r in enumerate(df.itertuples(index=False)):
        lat_sc, lon_sc = offset_point(r.lat_gtruth, r.lon_gtruth, args.offset_m, rng)  # always drawn
        if args.max_alt and r.alt >= args.max_alt:
            continue
        if r.filename in done:
            rows.append(done[r.filename])
            continue
        meta = r._asdict()
        meta.update(lat=lat_sc, lon=lon_sc)
        t0 = time.perf_counter()
        res = pipe.run(args.images_dir / r.filename, meta, return_diag=True)
        dt = time.perf_counter() - t0
        sig = sigma_for(r.alt, r.cam_fx)
        row = dict(filename=r.filename, alt=r.alt, status=res["status"], time=dt,
                   confidence=res.get("confidence", 0.0))
        lat, lon = res.get("raw_lat", float("nan")), res.get("raw_lon", float("nan"))
        if not math.isnan(lat):
            err = geodesic_m(r.lat_gtruth, r.lon_gtruth, lat, lon)
            row.update(err=err, ratio=err / sig, pts_if_answer=points_for(err / sig))
        row.update(res.get("features", {}))
        # diagnostics (after the decision, never fed back): where was the truth?
        dg = res.get("diag", {}) or {}
        gx, gy = pipe._impl.localizer.map.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
        if pipe.mode.endswith("_lg") or pipe.mode == "hybrid":
            row.update(lg_truth_diagnostics(pipe._impl.localizer.tiles, dg, gx, gy))
            row.update(branch_diagnostics(dg, r, sig, gx, gy))
            rows.append(row)
            _checkpoint(ckpt, row)
            print(f"[{i+1}/{len(df)}] alt={r.alt:6.1f} err={row.get('err', float('nan')):8.1f}m "
                  f"ratio={row.get('ratio', float('nan')):6.2f} conf={row['confidence']:.3f} "
                  f"{res['status']:8s} {dt:5.1f}s gt_tile_rank={row['gt_tile_rank']} "
                  f"({dg.get('reason') or dg.get('kit', {}).get('exit_reason', '')})", flush=True)
            continue
        tol = 3 * dg.get("coarse_res", 2.0) + 10
        cr = [i for i, p in enumerate(dg.get("coarse", [])) if math.hypot(p["x"] - gx, p["y"] - gy) <= tol]
        row["gt_coarse_rank"] = cr[0] if cr else -1
        fg = [p for p in dg.get("fine", []) if math.hypot(p["x"] - gx, p["y"] - gy) <= tol]
        row["gt_fine_score"] = fg[0]["score"] if fg else float("nan")
        bf = (dg.get("fine") or [{}])[0]
        row["best_yaw_off"] = bf.get("yaw_off", float("nan"))
        row["best_alt_scale"] = bf.get("alt_scale", float("nan"))
        row["t_coarse"] = dg.get("t_coarse", float("nan"))
        rows.append(row)
        _checkpoint(ckpt, row)
        print(f"[{i+1}/{len(df)}] alt={r.alt:6.1f} err={row.get('err', float('nan')):8.1f}m "
              f"ratio={row.get('ratio', float('nan')):6.2f} conf={row['confidence']:.3f} "
              f"{res['status']:8s} {dt:5.1f}s gt_rank={row['gt_coarse_rank']}", flush=True)
    out = pd.DataFrame(rows)
    for c in ("err", "ratio", "pts_if_answer"):
        if c not in out:
            out[c] = float("nan")
    out.to_csv(args.out, index=False)
    ok = out["ratio"] <= 8
    print("\n=== summary ===")
    print(f"images: {len(out)}   answered(cond. on conf gate): {(out.status=='match').sum()}")
    print(f"oracle hit-rate within 1/2/4/8 sigma: "
          f"{(out.ratio<=1).mean():.2%} {(out.ratio<=2).mean():.2%} {(out.ratio<=4).mean():.2%} {ok.mean():.2%}")
    pts = np.where(out.status == "match", out.pts_if_answer.fillna(0), 0)
    print(f"points with current gate: {pts.sum():.0f} / {10*len(out)} ({100*pts.sum()/(10*len(out)):.1f} % of max)")
    print(f"time: mean {out.time.mean():.1f}s max {out.time.max():.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
