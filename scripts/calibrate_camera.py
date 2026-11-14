"""
Camera boresight / scale calibration from development flights.

The problem statement gives only the *nominal* camera mount: "the exact
boresight calibration and lever arm are not supplied".  Systematic errors in
heading (yaw), image scale (focal length / altitude reference) and a tilted
boresight all degrade correlation and bias the nadir projection.

For every dev image we search a small neighbourhood of the ground truth over
a dense (yaw offset x altitude scale) grid, keep confidently matched frames
(distinct peak), and report robust statistics of:
  * best yaw offset           -> ``yaw_bias_deg``
  * best altitude scale       -> ``alt_scale``
  * residual nadir offset in the body frame (forward, right) / altitude
    -> boresight tilt (``pitch_bias_deg``, ``roll_bias_deg``)

Writes ``weights/camera_calibration.json`` which the localiser applies.
Ground truth of the DEV set is used here only for this offline calibration.

Usage:
    python scripts/calibrate_camera.py --every 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.geoloc.geometry import CameraFrame, to_uint8_robust, undistort  # noqa: E402
from src.geoloc.localizer import DenseLocalizer, LocalizerConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--mosaic", default="dataset/reference/mosaic_1m.tif")
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--yaws", type=float, nargs=3, default=[-8, 6, 1.0])
    ap.add_argument("--scales", type=float, nargs=3, default=[0.90, 1.30, 0.025])
    ap.add_argument("--min-ratio", type=float, default=1.3, help="peak / second-peak to accept a frame")
    ap.add_argument("--apply", type=Path, default=None,
                    help="existing calibration to apply first (iterate)")
    ap.add_argument("--out", type=Path, default=Path("weights/camera_calibration.json"))
    ap.add_argument("--csv", type=Path, default=Path("dump/camera_calib.csv"))
    args = ap.parse_args()

    calib = json.loads(args.apply.read_text()) if args.apply else {}
    loc = DenseLocalizer(args.mosaic, LocalizerConfig())
    yaws = np.arange(args.yaws[0], args.yaws[1] + 1e-9, args.yaws[2])
    scales = np.arange(args.scales[0], args.scales[1] + 1e-9, args.scales[2])
    df = pd.read_csv("dataset/images/metadata.csv").iloc[args.start::args.every]
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        meta = r._asdict()
        cam = CameraFrame.from_metadata(meta)
        _apply(cam, calib)
        gx, gy = loc.map.lonlat_to_xy(r.lon_gtruth, r.lat_gtruth)
        gamma = loc.map.grid_convergence_deg(r.lon_gtruth, r.lat_gtruth)
        raw = cv2.imread(f"dataset/images/{r.filename}", cv2.IMREAD_UNCHANGED)
        img = undistort(to_uint8_robust(raw).astype(np.float32), cam)
        res = max(1.0, cam.gsd)
        temps = loc._templates(img, cam, res, gamma, yaws, scales, 9)
        # rank all hypotheses; also get a distinctness measure in the window
        peaks, _ = loc._search(temps, res, gx, gy, args.radius, 3, 9)
        if not peaks:
            continue
        b = peaks[0]
        s2 = max([p["score"] for p in peaks[1:] if math.hypot(p["x"] - b["x"], p["y"] - b["y"]) > 10] or [1e-3])
        dE, dN = gx - b["x"], gy - b["y"]          # truth minus estimate (map grid ~ E/N)
        yaw = math.radians(cam.yaw)
        fwd = dN * math.cos(yaw) + dE * math.sin(yaw)
        right = -dN * math.sin(yaw) + dE * math.cos(yaw)
        rows.append(dict(filename=r.filename, alt=r.alt, yaw=r.yaw, score=b["score"], ratio=b["score"] / s2,
                         yaw_off=b["yaw_off"], alt_scale=b["alt_scale"], dE=dE, dN=dN, fwd=fwd, right=right))
        print(f"[{i+1}/{len(df)}] alt={r.alt:6.1f} yaw_off={b['yaw_off']:+.1f} scale={b['alt_scale']:.3f} "
              f"score={b['score']:.3f} ratio={b['score']/s2:.2f} fwd={fwd:+6.1f} right={right:+6.1f}", flush=True)
    d = pd.DataFrame(rows)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.csv, index=False)
    good = d[d.ratio >= args.min_ratio]
    print(f"\nconfident frames: {len(good)} / {len(d)}")
    if len(good) < 10:
        print("too few confident frames; not writing calibration")
        return 1
    yaw_bias = float(np.median(good.yaw_off)) + calib.get("yaw_bias_deg", 0.0)
    alt_scale = float(np.median(good.alt_scale)) * calib.get("alt_scale", 1.0)
    # boresight tilt: residual offset proportional to altitude
    pitch_bias = math.degrees(math.atan(float(np.median(good.fwd / good.alt)))) + calib.get("pitch_bias_deg", 0.0)
    roll_bias = math.degrees(math.atan(float(np.median(good.right / good.alt)))) + calib.get("roll_bias_deg", 0.0)
    print(good[["yaw_off", "alt_scale", "fwd", "right"]].describe().round(3).to_string())
    print("fwd/alt vs alt corr:", np.corrcoef(good.alt, good.fwd)[0, 1].round(3),
          " right vs alt corr:", np.corrcoef(good.alt, good.right)[0, 1].round(3))
    out = {"yaw_bias_deg": yaw_bias, "alt_scale": alt_scale,
           "pitch_bias_deg": pitch_bias, "roll_bias_deg": roll_bias,
           "n_frames": int(len(good)), "source": "dev flights (scripts/calibrate_camera.py)"}
    print(json.dumps(out, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    return 0


def _apply(cam: CameraFrame, calib: dict) -> None:
    cam.yaw += calib.get("yaw_bias_deg", 0.0)
    cam.alt *= calib.get("alt_scale", 1.0)
    cam.pitch += calib.get("pitch_bias_deg", 0.0)
    cam.roll += calib.get("roll_bias_deg", 0.0)


if __name__ == "__main__":
    sys.exit(main())
