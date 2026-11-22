"""
DEV: write v3 copies of the calibrated gates with the fitted feature ranges attached.

The online gates (src/geoloc/localizer.py load_confidence_model, src/geoloc/lg_localizer.py
_logistic) clamp every raw feature to ``range`` and every standardised feature to ``z_clip``
standard deviations before applying the logistic model, so a frame outside the fitting data
(for example an altitude above the dev range) cannot push the logit beyond what the fitting
data ever produced.  The coefficients, means, stds and thresholds are unchanged.

    python scripts/add_feature_ranges.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    ("weights/confidence_model.json", "dump/bench_calib_A.csv", "weights/confidence_model_v3.json"),
    ("weights/confidence_model_dense_lg.json", "dump/bench_calib_A_dense_lg.csv",
     "weights/confidence_model_dense_lg_v3.json"),
]


def main() -> int:
    for src, bench, dst in JOBS:
        m = json.loads((ROOT / src).read_text())
        df = pd.read_csv(ROOT / bench)
        lo, hi = [], []
        for f in m["features"]:
            v = pd.to_numeric(df[f], errors="coerce").dropna() if f in df else pd.Series(dtype=float)
            if len(v) == 0:   # feature absent from the fitting CSV: fall back to mean +- 3 std
                i = m["features"].index(f)
                lo.append(m["mean"][i] - 3 * m["std"][i]); hi.append(m["mean"][i] + 3 * m["std"][i])
            else:
                lo.append(float(v.min())); hi.append(float(v.max()))
        m["range"] = [lo, hi]
        m["z_clip"] = 5.0
        m["note"] = (f"{src} with the feature ranges of {bench} (clamped online: no extrapolation beyond "
                     "the fitting data); coefficients and threshold unchanged")
        (ROOT / dst).write_text(json.dumps(m, indent=2))
        print(f"wrote {dst}: {len(m['features'])} features; e.g. log_alt range "
              f"[{lo[m['features'].index('log_alt')]:.2f}, {hi[m['features'].index('log_alt')]:.2f}] "
              f"= {np.exp(lo[m['features'].index('log_alt')]):.0f}-{np.exp(hi[m['features'].index('log_alt')]):.0f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
