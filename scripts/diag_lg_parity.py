"""
DEV-ONLY parity check: run our integrated fine stage (mosaic tiles, calibration)
on the kit demo queries with the kit's own ten-tile lists (ground-truth-assisted
DEV mapping), and compare with the kit's results.  Not used by inference.

    python scripts/diag_lg_parity.py [--no-calib]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--kit", type=Path, default=ROOT / "hp3_midterm_team")
    a = ap.parse_args()
    import cv2
    from src.geoloc.lg_localizer import KIT_A, CAMERA, _Row, LGLocalizer
    from src.scoring import geodesic_m, sigma_for, points_for
    from query import run_query
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/pipeline_config.yaml").read_text())["online"]
    cal = {} if a.no_calib else json.loads((ROOT / "weights/camera_calibration.json").read_text())
    loc = dict(cfg["localizer"]); [loc.pop(k) for k in ("confidence_model", "camera_calibration", "min_confidence")]
    lg = dict(cfg["lg"], coarse="dense", reference_map=cfg["reference_map"]); lg.pop("confidence_model")
    L = LGLocalizer(lg, loc, cal)
    inp = a.kit / "demo/input"
    meta = pd.read_csv(inp / "metadata.csv")
    mapping = pd.read_csv(inp / "tile_mapping_10.csv")
    truth = pd.read_csv(a.kit / "demo/truth_FOR_EVALUATION_ONLY.csv").set_index("filename")
    rows = []
    for r in meta.itertuples(index=False):
        args = SimpleNamespace(**KIT_A, images_dir=inp, alt_scale=L.calib["alt_scale"],
                               yaw_bias_deg=L.calib["yaw_bias_deg"], pitch_bias_deg=L.calib["pitch_bias_deg"],
                               roll_bias_deg=L.calib["roll_bias_deg"])
        row = _Row(filename=r.filename, **{k: float(getattr(r, k)) for k in CAMERA})
        cands = mapping[mapping.filename == r.filename][["grid_id"]].assign(tile_path=lambda d: d.grid_id)
        np.random.seed(7); cv2.setRNGSeed(7); L.engine.torch.manual_seed(7)
        d, *_ = run_query(row, cands.reset_index(drop=True), args, L.engine, L.tiles, L.crs)
        g = truth.loc[r.filename]
        err = geodesic_m(g.lat_gtruth, g.lon_gtruth, d["pred_lat"], d["pred_lon"]) if "pred_lat" in d else np.nan
        rows.append(dict(filename=r.filename, alt=r.alt, status=d["status"], exit=d["exit_reason"], err=err,
                         inliers=d.get("inliers"), t=d["wall_runtime_s"],
                         pts=points_for(err / sigma_for(r.alt, r.cam_fx)) if d["status"] == "MATCH" else 0))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    print(f"\nMATCH {int((df.status=='MATCH').sum())}/16  points {df.pts.sum():.0f}  "
          f"median err of MATCH {df.err[df.status=='MATCH'].median():.1f} m  max t {df.t.max():.1f}s")


if __name__ == "__main__":
    main()
