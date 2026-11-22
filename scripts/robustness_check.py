"""
DEV: edge-case run of the frozen online pipeline (no ground truth involved).

Real dev frames with modified metadata: very high altitudes (no real frames exist above
351 m, so only the code path, RAM and time are checked), extreme attitude, an unreadable
file and missing / NaN metadata fields.  Pass = no exception, every answer within 29 s.

    python scripts/robustness_check.py [--config configs/pipeline_config.yaml]
"""
import argparse
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/pipeline_config.yaml")
    a = ap.parse_args()
    from src.pipeline import OnlinePipeline
    pipe = OnlinePipeline(a.config)
    md = pd.read_csv(ROOT / "dataset/images/metadata.csv")
    base = md.iloc[0].to_dict()
    hi = md[md.alt > 300].iloc[0].to_dict()
    for m in (base, hi):                 # the pipeline reads the approximate fix from lat/lon
        m["lat"], m["lon"] = m["lat_sc"], m["lon_sc"]
    tmp = Path(tempfile.mkdtemp())
    bad = tmp / "corrupt.png"
    bad.write_bytes(b"not an image")
    cases = []
    for alt in (500.0, 700.0, 1000.0, 1500.0, 3000.0):
        cases.append((f"alt={alt:g}", ROOT / "dataset/images" / hi["filename"], dict(hi, alt=alt)))
    cases += [
        ("tilt 40deg", ROOT / "dataset/images" / base["filename"], dict(base, pitch=40.0)),
        ("roll 80deg", ROOT / "dataset/images" / base["filename"], dict(base, roll=80.0)),
        ("alt 0", ROOT / "dataset/images" / base["filename"], dict(base, alt=0.0)),
        ("yaw NaN", ROOT / "dataset/images" / base["filename"], dict(base, yaw=float("nan"))),
        ("no distortion", ROOT / "dataset/images" / base["filename"],
         {k: v for k, v in base.items() if not k.startswith("cam_k") and not k.startswith("cam_p")}),
        ("corrupt file", bad, dict(base)),
        ("missing file", tmp / "missing.png", dict(base)),
        ("far outside map", ROOT / "dataset/images" / base["filename"], dict(base, lat=base["lat"] + 1.0)),
    ]
    fails = 0
    for name, path, meta in cases:
        meta = {k: v for k, v in meta.items() if k not in ("lat_gtruth", "lon_gtruth")}
        t = time.perf_counter()
        try:
            res = pipe.run(path, meta, return_diag=True)
            dt = time.perf_counter() - t
            ok = dt <= 29.0
            dg = res.get("diag") or {}
            br = dg.get("branches") or {}
            extra = ""
            if dg.get("coarse_res"):
                extra += f" coarse {dg['coarse_res']:g} m/px, {dg.get('n_peaks', 0)} peaks"
            if "satwarp" in br:
                extra += f"; satwarp {br['satwarp'].get('n_verified', 0)} cands {br['satwarp'].get('t', 0):.1f}s"
            if dg.get("answered_by"):
                extra += f"; by {dg['answered_by']}"
            print(f"{'OK  ' if ok else 'SLOW'} {name:18s} {res.get('status'):9s} {dt:5.1f}s{extra}", flush=True)
            fails += not ok
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print(f"FAIL {name:18s} {type(exc).__name__}: {exc}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("robustness:", "PASS" if fails == 0 else f"{fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
