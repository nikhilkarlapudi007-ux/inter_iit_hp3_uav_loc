"""DEV probe (docs/RETRIEVAL_STUDY.md section 5.3). Usage: python scripts/satwarp_probe.py <frame-prefix>[,<frame-prefix>...]
Is the checkerboard sensitivity of the satwarp fit caused by LightGlue's adaptive early exit / point pruning?
Grid of candidate centres around the truth under four matcher settings."""
import sys, json, math, time, logging
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import OnlinePipeline
logging.basicConfig(level=logging.WARNING)
frames = sys.argv[1].split(",")
pipe = OnlinePipeline(Path("configs/pipeline_config_v4.yaml"))
loc = pipe._impl.localizer; sw = loc.satwarp; m = sw.engine.matcher
print("matcher conf:", {k: getattr(m.conf, k) for k in ("depth_confidence", "width_confidence", "filter_threshold", "n_layers")})
meta_df = pd.read_csv("dataset/images/metadata.csv").set_index("filename")
variants = [("default (depth 0.95, width 0.99)", 0.95, 0.99), ("no early exit (depth -1)", -1, 0.99),
            ("no point pruning (width -1)", 0.95, -1), ("neither (-1, -1)", -1, -1)]
offs = (-8, -4, 0, 4, 8)
for f in frames:
    fn = [x for x in meta_df.index if x.startswith(f)][0]
    row = meta_df.loc[fn]; meta = row.to_dict(); meta.update(filename=fn, lat=row.lat_gtruth, lon=row.lon_gtruth)
    cam = loc._camera(meta)
    raw = cv2.imread(str(Path("dataset/images") / fn), cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3: raw = raw[:, :, 0]
    gx, gy = loc.map.lonlat_to_xy(row.lon_gtruth, row.lat_gtruth)
    gamma = loc.map.grid_convergence_deg(row.lon_gtruth, row.lat_gtruth)
    q = sw.prepare_query(raw, cam, gamma)
    print(f"\n######## {fn[:8]} alt {row.alt:.0f} m")
    for name, dc, wc in variants:
        m.conf.depth_confidence = dc; m.conf.width_confidence = wc
        t0 = time.perf_counter(); inl = np.zeros((5, 5), int); mt = np.zeros((5, 5), int)
        for i, dy in enumerate(offs[::-1]):
            for j, dx in enumerate(offs):
                v = sw.verify(q, gx + dx, gy + dy); inl[i, j] = v["inliers"]; mt[i, j] = v["matches"]
        dt = (time.perf_counter() - t0) / 25
        print(f"  {name:34s} {dt*1000:5.0f} ms/verify  inliers min/median/max {inl.min():3d}/{int(np.median(inl)):3d}/{inl.max():3d}  cells >=25: {(inl>=25).sum():2d}/25  matches median {int(np.median(mt))}")
        print("     " + "\n     ".join("  ".join(f"{a:3d}/{b:3d}" for a, b in zip(ri, rm)) for ri, rm in zip(inl, mt)))
    m.conf.depth_confidence = 0.95; m.conf.width_confidence = 0.99
