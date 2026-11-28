"""v8 smoke test (docs/V8_EXPERIMENTS.md): run named frames with the exact benchmark prior offsets of a set
(dev_benchmark.py --start S --every 2 --seed 7), print the cascade outcome and the MIND-pass diagnostics.

    python scripts/v8_smoke.py --config configs/pipeline_config_v8.yaml --start 0 ad75bc09 3ed64e70 ...
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from dev_benchmark import offset_point  # noqa: E402
from src.pipeline import OnlinePipeline  # noqa: E402
from src.scoring import geodesic_m, points_for, sigma_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/pipeline_config_v8.yaml")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("frames", nargs="+")
a = ap.parse_args()

df = pd.read_csv(ROOT / "dataset/images/metadata.csv").iloc[a.start::2]
rng = np.random.default_rng(a.seed)
prior = {}
for r in df.itertuples(index=False):          # draw for every row, in order, as dev_benchmark does
    prior[r.filename] = offset_point(r.lat_gtruth, r.lon_gtruth, 5000.0, rng)
pipe = OnlinePipeline(ROOT / a.config)
for f in a.frames:
    r = next(x for x in df.itertuples(index=False) if x.filename.startswith(f))
    meta = {k: v for k, v in r._asdict().items() if "gtruth" not in k}
    meta.update(lat=prior[r.filename][0], lon=prior[r.filename][1])
    t = time.perf_counter()
    res = pipe.run(ROOT / "dataset/images" / r.filename, meta, return_diag=True)
    dt = time.perf_counter() - t
    sig = sigma_for(r.alt, r.cam_fx)
    dg = res.get("diag", {})
    br = dg.get("branches", {})
    mp = br.get("mindpass", {})
    err = geodesic_m(r.lat_gtruth, r.lon_gtruth, res["lat"], res["lon"]) if "lat" in res else float("nan")
    pts = points_for(err / sig) if res["status"] == "match" else 0
    mperr = geodesic_m(r.lat_gtruth, r.lon_gtruth, mp["lat"], mp["lon"]) / sig if mp.get("ok") else float("nan")
    ft = mp.get("feats", {})
    print(f"{f} alt {r.alt:5.0f}  {res['status']:8s} by {dg.get('answered_by', '-'):10s} pts {int(pts):+3d}  {dt:5.1f}s | "
          f"branches {list(br)} | mindpass: ran={bool(mp)} accept={mp.get('accept')} reason={mp.get('reason')} "
          f"inl={ft.get('mp_inliers')} rival={ft.get('mp_rival')} err={mperr:.2f}sig n={ft.get('mp_n_checked')} "
          f"t_search={ft.get('mp_t_search', float('nan')):.2f} t={mp.get('t', float('nan')):.2f} | "
          f"v2 {br.get('v2', {}).get('reason')} | mp timing " + " ".join(f"{k[3:]}={v:.2f}" for k, v in ft.items() if k.startswith("mp_t")), flush=True)
