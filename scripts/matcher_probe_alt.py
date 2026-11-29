"""
DEV (docs/POKHRAN_ANALYSIS.md, experiment E2): which satwarp matcher setting finds the truth on the
frames v6b cannot match at altitude, without also matching wrong places?

For every selected frame and every variant, the verifier (SuperPoint + MINIMA-LightGlue, similarity
RANSAC) is run at: the TRUE nadir, a NEAR position (truth shifted by 3 % of the footprint, as a real
candidate would be), and up to 3 DECOYS (wrong places: the strongest wrong candidates of a previous
run when --run is given, else positions 1.5 footprints away).  Ground truth is used to place the
probes and to measure, never by the pipeline.

    python scripts/matcher_probe_alt.py --config configs/pipeline_config_v6b.yaml --reference-dir maps/pokhran \
        --metadata .../metadata.csv --images-dir .../images --run runs/X_A/bench.csv runs/X_B/bench.csv \
        --min-alt 600 --out runs/probe/probe.csv
    python scripts/matcher_probe_alt.py --report runs/probe/probe.csv          # tables only (CPU)

Output: one row per frame x variant x position (inliers, matches, geometry ok, fit error, pose-refined
error).  The report emulates the accept rule (>= 25 inliers and >= 1.5 x the best decoy).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# variant -> SatWarp attribute overrides ("invert" goes to prepare_query)
VARIANTS = {
    "base": {},
    "blur1": dict(render_blur_px=1.0), "blur2": dict(render_blur_px=2.0), "blur3": dict(render_blur_px=3.0),
    "up1": dict(up=1.0), "up3": dict(up=3.0),
    "src1": dict(src_px_per_px=1.0), "src1_blur1": dict(src_px_per_px=1.0, render_blur_px=1.0),
    "kp2048": dict(max_kp=2048),
    "inv": dict(invert=True),
    "plain": dict(thermal_prep="plain"),
    "up3_blur2": dict(up=3.0, render_blur_px=2.0),
    "kp2048_blur2": dict(max_kp=2048, render_blur_px=2.0),
    "plain_blur2": dict(thermal_prep="plain", render_blur_px=2.0),
    # camera corrected to what the Pokhran fits imply (yaw +2.86 deg, altitude x 0.976): does a correct
    # boresight give the matcher more inliers?  (cam_* keys change the camera, not the verifier)
    "cal": dict(cam_dyaw=2.86, cam_scale=0.976),
    "cal_blur2": dict(cam_dyaw=2.86, cam_scale=0.976, render_blur_px=2.0),
    # dense, detector-free matcher (src/geoloc/dense_match.py: MINIMA-RoMa) instead of SuperPoint + LightGlue
    "roma": dict(dense="minima_roma"),
    "roma_blur1": dict(dense="minima_roma", render_blur_px=1.0),
    # round 7: 1 px blur scaled by the satellite shrink factor (0 when the render is enlarged, full at >= 2x)
    "blur1_ramp": dict(render_blur_px=1.0, render_blur_ramp=(1.0, 2.0)),
    # round 13: local contrast before the 8-bit quantisation (src/geoloc/satwarp.thermal_local_contrast)
    "clahe16_blur1": dict(thermal_prep="clahe16", render_blur_px=1.0),
    "lcn_blur1": dict(thermal_prep="lcn", render_blur_px=1.0),
    "inv_blur1": dict(invert=True, render_blur_px=1.0),
    "lcn_inv_blur1": dict(thermal_prep="lcn", invert=True, render_blur_px=1.0),
}
BASE_ATTRS = dict(render_blur_px=0.0, src_px_per_px=2.0, thermal_prep="kit", render_blur_ramp=None)


def report(path: Path, min_inl: int = 25, min_ratio: float = 1.5) -> int:
    d = pd.read_csv(path)
    d["grp"] = np.where(d.th_range > 1100, "B", "A")
    piv = d.pivot_table(index=["filename", "variant"], columns="pos", values="inliers", aggfunc="max").reset_index()
    dec = [c for c in piv.columns if str(c).startswith("decoy")]
    piv["decoy"] = piv[dec].max(axis=1).fillna(0) if dec else 0
    piv["cand"] = piv[["truth", "near"]].max(axis=1)       # either probe position near the truth
    info = d.drop_duplicates("filename").set_index("filename")[["alt", "grp", "base_answered", "sigma"]]
    piv = piv.join(info, on="filename")
    piv["base_answered"] = piv.base_answered.fillna(False).astype(bool)
    piv["accept"] = (piv.near >= min_inl) & (piv.near >= min_ratio * piv.decoy)
    piv["fooled"] = (piv.decoy >= min_inl) & (piv.decoy * min_ratio > piv.near)
    # a stricter rule as well: a dense matcher produces many more matches, so its inlier scale differs
    piv["accept_strict"] = (piv.near >= 2 * min_inl) & (piv.near >= 3.0 * piv.decoy)
    err = d[d.pos == "near"].set_index(["filename", "variant"])[["fit_err", "pose_p1_w_err", "pose_free_w_err"]]
    piv = piv.join(err, on=["filename", "variant"])
    for c in ("fit_err", "pose_p1_w_err", "pose_free_w_err"):
        piv[c + "_sig"] = piv[c] / piv.sigma
    n = piv.filename.nunique()
    print(f"\n# Matcher probe: {n} frames, accept rule: near-truth inliers >= {min_inl} and >= {min_ratio} x best decoy\n")

    def table(sub, title):
        if not len(sub):
            return
        rows = []
        for v in VARIANTS:
            g = sub[sub.variant == v]
            if not len(g):
                continue
            ok = g[g.accept]
            rows.append({"variant": v, "frames": len(g), "accepted": int(g.accept.sum()),
                         "recovered (v6b had no answer)": int((g.accept & ~g.base_answered).sum()),
                         "lost (v6b answered)": int((~g.accept & g.base_answered).sum()),
                         "fooled by a decoy": int(g.fooled.sum()),
                         "accepted, strict rule (>= 50, >= 3x decoy)": int(g.accept_strict.sum()),
                         "median inliers near truth": g.near.median(), "median best decoy": g.decoy.median(),
                         "within 1 sigma, similarity %": 100 * (ok.fit_err_sig <= 1).mean() if len(ok) else np.nan,
                         "within 1 sigma, pose p1 %": 100 * (ok.pose_p1_w_err_sig <= 1).mean() if len(ok) else np.nan,
                         "within 1 sigma, pose free %": 100 * (ok.pose_free_w_err_sig <= 1).mean() if len(ok) else np.nan})
        t = pd.DataFrame(rows)
        print(f"## {title}\n")
        print(t.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print()

    table(piv, "all probed frames")
    table(piv[(piv.grp == "B") & (piv.alt >= 700)], "group B (thermal range > 1100), 700 m and above: the failing condition")
    table(piv[(piv.grp == "A") & (piv.alt >= 700)], "group A, 700 m and above")
    table(piv[piv.alt < 700], "below 700 m (must not get worse)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", type=Path, default=None, help="print the tables of an existing probe CSV and exit")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/pipeline_config_v6b.yaml")
    ap.add_argument("--reference-dir", type=Path, default=None)
    ap.add_argument("--mosaic", type=Path, default=None, help="satwarp mosaic (overrides the config / --reference-dir)")
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--images-dir", type=Path)
    ap.add_argument("--run", type=Path, nargs="*", default=[], help="benchmark CSV(s): decoys and the v6b outcome")
    ap.add_argument("--min-alt", type=float, default=600.0, help="probe every frame at or above this altitude ...")
    ap.add_argument("--low-sample", type=int, default=60, help="... plus this many frames below it (seeded sample)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames", type=Path, default=None, help="text file with one filename per line: probe only these")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=Path("dump/matcher_probe_alt.csv"))
    a = ap.parse_args()
    if a.report:
        return report(a.report)

    import yaml
    from scripts.config_paths import remap_reference
    from src.geoloc import lg_fine  # noqa: F401  (import paths, offline torch cache)
    from fine_engine import Engine
    from src.geoloc.geometry import CameraFrame
    from src.geoloc.lg_localizer import KIT_A
    from src.geoloc.pose_refine import record_variants
    from src.geoloc.refmap import ReferenceMap
    from src.geoloc.satwarp import SatWarp
    from src.scoring import sigma_for
    import torch

    cfg = yaml.safe_load(a.config.read_text())
    if a.reference_dir:
        remap_reference(cfg, a.reference_dir)
    on = cfg["online"]; hy = on["hybrid"]; s = hy["satwarp"]
    mosaic = str(a.mosaic or s["mosaic"])
    calib = dict(yaw_bias_deg=0.0, pitch_bias_deg=0.0, roll_bias_deg=0.0, alt_scale=1.0)
    cj = on["localizer"].get("camera_calibration")
    if cj and Path(cj).exists():
        calib.update({k: float(v) for k, v in json.loads(Path(cj).read_text()).items() if k in calib})
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    engine = Engine(on["lg"].get("weights", "weights/minima_lightglue.pth"), dev, KIT_A["extract_resize"],
                    KIT_A["tile_keypoints"], KIT_A["crop_keypoints"], True)
    if hy.get("lightglue_depth_confidence") is not None:
        engine.matcher.conf.depth_confidence = float(hy["lightglue_depth_confidence"])
    dms = {}
    for vn in a.variants:
        kind = VARIANTS[vn].get("dense")
        if kind and kind not in dms:
            from src.geoloc.dense_match import DenseMatcher
            dms[kind] = DenseMatcher(kind, str(ROOT / "weights" / "dense" / f"{kind}.pth"), device=dev, n_matches=2000)
            print(f"dense matcher {kind} loaded", flush=True)
    sw = SatWarp(mosaic, engine, pad=float(s["pad"]), upscale=float(s["upscale"]), max_keypoints=s.get("max_keypoints"),
                 dominant=s.get("dominant"), pose_record=True)
    base = dict(BASE_ATTRS, up=sw.up, max_kp=sw.max_kp)
    rmap = ReferenceMap(mosaic)
    print(f"device {dev}; mosaic {mosaic}; calibration {calib}", flush=True)

    md = pd.read_csv(a.metadata)
    runs = pd.concat([pd.read_csv(p, low_memory=False) for p in a.run], ignore_index=True) if a.run else None
    rj = runs.set_index("filename") if runs is not None else None
    hi = md[md.alt >= a.min_alt]
    lo = md[md.alt < a.min_alt]
    lo = lo.sample(min(a.low_sample, len(lo)), random_state=7)
    sel = pd.concat([hi, lo]).sort_values("alt")
    if a.frames:
        keep = {l.strip() for l in a.frames.read_text().splitlines() if l.strip()}
        sel = md[md.filename.isin(keep)].sort_values("alt")
    if a.limit:
        sel = sel.iloc[np.linspace(0, len(sel) - 1, min(a.limit, len(sel))).astype(int)]
    print(f"{len(sel)} frames x {len(a.variants)} variants", flush=True)

    rows = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for fi, r in enumerate(sel.itertuples(index=False)):
        meta = {k: v for k, v in r._asdict().items() if "gtruth" not in k}
        cam = CameraFrame.from_metadata(meta)
        cam.yaw += calib["yaw_bias_deg"]; cam.pitch += calib["pitch_bias_deg"]
        cam.roll += calib["roll_bias_deg"]; cam.alt *= calib["alt_scale"]
        raw = cv2.imread(str(a.images_dir / r.filename), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        gx, gy = rmap.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
        gamma = rmap.grid_convergence_deg(r.lon_gtruth, r.lat_gtruth)
        sig = sigma_for(r.alt, r.cam_fx)
        fp = 2.0 * cam.cx * cam.alt / cam.fx
        f32 = raw.astype(np.float32); p1, p99 = np.percentile(f32, (1, 99))
        # probe positions
        pos = [("truth", gx, gy), ("near", gx + 0.03 * fp * 0.707, gy - 0.03 * fp * 0.707)]
        far_r = max(0.6 * fp, 200.0)
        decoys = []
        base_answered = None
        if rj is not None and r.filename in rj.index:
            rr = rj.loc[r.filename]
            base_answered = bool(rr["status"] == "match")
            try:
                fits = json.loads(rr["sw_fits"]) if isinstance(rr.get("sw_fits"), str) else []
                cands = json.loads(rr["sw_cands"]) if isinstance(rr.get("sw_cands"), str) else []
            except ValueError:
                fits, cands = [], []
            inl = {f[0]: f[1] for f in fits}
            far = [(inl.get(i, -1), c[0], c[1]) for i, c in enumerate(cands) if math.hypot(c[0] - gx, c[1] - gy) > far_r]
            decoys = [(x, y) for _, x, y in sorted(far, key=lambda t: -t[0])[:3]]
        for ang in (30.0, 150.0, 270.0)[len(decoys):]:      # fill up with positions 1.5 footprints away
            decoys.append((gx + 1.5 * fp * math.cos(math.radians(ang)), gy + 1.5 * fp * math.sin(math.radians(ang))))
        pos += [(f"decoy{i}", x, y) for i, (x, y) in enumerate(decoys)]

        for vname in a.variants:
            vs = VARIANTS[vname]
            ov = dict(base, **{k: v for k, v in vs.items() if k not in ("invert", "dense") and not k.startswith("cam_")})
            for k, v in ov.items():
                setattr(sw, k, v)
            camv = cam
            if "cam_dyaw" in vs or "cam_scale" in vs:
                import copy
                camv = copy.copy(cam)
                camv.yaw = cam.yaw + float(vs.get("cam_dyaw", 0.0)); camv.alt = cam.alt * float(vs.get("cam_scale", 1.0))
            t0 = time.perf_counter()
            q = sw.prepare_query(raw, camv, gamma, invert=bool(vs.get("invert")))
            if q is None:
                continue
            for pname, x, y in pos:
                np.random.seed(7); cv2.setRNGSeed(7); torch.manual_seed(7)
                v = sw.verify_dense(q, x, y, dms[vs["dense"]]) if vs.get("dense") else sw.verify(q, x, y)
                row = dict(filename=r.filename, alt=r.alt, sigma=sig, th_range=float(p99 - p1), base_answered=base_answered,
                           variant=vname, pos=pname, inliers=v["inliers"], matches=v["matches"],
                           geom_ok=bool(v["geom_ok"]), n_kp=q["n_kp"], scale=v.get("scale"), rot=v.get("rot"),
                           fit_err=math.hypot(v["x"] - gx, v["y"] - gy) if v["inliers"] else np.nan)
                if pname in ("truth", "near") and "_m" in v and v["inliers"] >= 8:
                    try:
                        pa, g1, im, A, thr, cx, cy = v["_m"]
                        rec = record_variants(camv, gamma, pa, g1, im, A, thr, cx, cy)
                        for k in ("p1_w", "free_w", "p05_w", "p2_w"):
                            if f"{k}_x" in rec:
                                row[f"pose_{k}_err"] = math.hypot(rec[f"{k}_x"] - gx, rec[f"{k}_y"] - gy)
                        row["pose_free_w_dpitch"], row["pose_free_w_droll"] = rec.get("free_w_dpitch"), rec.get("free_w_droll")
                    except Exception as exc:    # noqa: BLE001
                        row["pose_error"] = repr(exc)[:60]
                rows.append(row)
            rows[-1]["t_variant"] = time.perf_counter() - t0
        for k, v in base.items():
            setattr(sw, k, v)
        if (fi + 1) % 10 == 0 or fi == len(sel) - 1:
            pd.DataFrame(rows).to_csv(a.out, index=False)
            print(f"[{fi + 1}/{len(sel)}] alt {r.alt:.0f} m, {time.perf_counter() - t_all:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    return report(a.out)


if __name__ == "__main__":
    sys.exit(main())
