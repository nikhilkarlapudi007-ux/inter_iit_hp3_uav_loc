"""
DEV: add the similarity of another window index (tag) to the recorded coarse peaks.

Reads a scripts/record_coarse.py JSONL, computes the query descriptor of every frame from its
saved ortho crop (dump/coarse_crops/<stem>.png) with the given backbone, looks up the window
index ``<mosaic stem>_<tag>_<side>.npz`` and writes the same records with an extra per-peak list
``sims_<tag>`` (best window similarity within half a window side of each peak) and the top-k
windows ``windows_<tag>``.  scripts/retrieval_bench.py reads these extra columns.

    python scripts/score_peaks_with_index.py --records dump/coarse_A.jsonl --tag dinov2 \
        --model vit_small_patch14_dinov2 --weights weights/dinov2_vits14.pth --out dump/coarse_A.dinov2.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.geoloc.desc_retriever import DescriptorRetriever  # noqa: E402
from src.geoloc.swin_coarse import SIDES_M, _index_path  # noqa: E402
from src.geoloc.swin_retriever import SwinRetriever  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=None, help="timm model name (omit for the Swin retriever)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--mosaic", type=Path, default=ROOT / "dataset/reference/mosaic_1m.tif")
    ap.add_argument("--crops", type=Path, default=ROOT / "dump/coarse_crops")
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    retr = (SwinRetriever(weights_path=a.weights or "weights/swin_tiny_patch4_window7_224.pth") if a.model is None
            else DescriptorRetriever(a.model, a.weights, a.input_size))
    index = {}
    for side in SIDES_M:
        p = _index_path(a.mosaic, side, a.tag)
        with np.load(p) as d:
            index[side] = (d["centres"], d["desc"].astype(np.float32))
    radius = 5150.0
    import rasterio
    from pyproj import Transformer
    with rasterio.open(a.mosaic) as ds:
        to_utm = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
    recs = [json.loads(l) for l in a.records.read_text(encoding="utf-8").splitlines() if l.strip()]
    with a.out.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(recs):
            crop = cv2.imread(str(a.crops / (Path(r["filename"]).stem + ".png")), cv2.IMREAD_GRAYSCALE)
            q = retr.extract_descriptor(crop).astype(np.float32)
            side = min(index, key=lambda s: abs(math.log(s / max(r["side_m"], 1.0))))
            centres, desc = index[side]
            x0, y0 = to_utm.transform(r["lon"], r["lat"])          # the prior: centre of the search disc
            # the Swin query crop is centred on the footprint centroid; the window's implied nadir is its centre
            # shifted by the nadir offset, which record_coarse did not store -> use the window centre as the
            # candidate position (offset <= half a footprint, inside the half-side matching radius used below)
            inside = (centres[:, 0] - x0) ** 2 + (centres[:, 1] - y0) ** 2 <= radius ** 2
            nx, ny, sims = centres[inside, 0], centres[inside, 1], desc[inside] @ q
            rad2 = (0.5 * side) ** 2
            out_s = []
            for p in r["peaks"]:
                m = (nx - p[0]) ** 2 + (ny - p[1]) ** 2 <= rad2
                out_s.append(round(float(sims[m].max()), 4) if m.any() else None)
            order = np.argsort(-sims, kind="stable")
            win, nms = [], 0.2 * r["footprint_m"]
            for j in order:
                if all(math.hypot(nx[j] - w[0], ny[j] - w[1]) > nms for w in win):
                    win.append([round(float(nx[j]), 1), round(float(ny[j]), 1), round(float(sims[j]), 4)])
                    if len(win) >= a.k:
                        break
            r[f"sims_{a.tag}"] = out_s
            r[f"windows_{a.tag}"] = win
            fh.write(json.dumps(r) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(recs)}", flush=True)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
