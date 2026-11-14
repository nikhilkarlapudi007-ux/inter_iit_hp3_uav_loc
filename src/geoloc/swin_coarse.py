"""
Swin-Tiny coarse retrieval over the whole 5 km search disc.

Uses :class:`src.geoloc.swin_retriever.SwinRetriever` unchanged (grey -> CLAHE ->
224 px -> ImageNet norm -> L2-normalised 768-d descriptor, cosine similarity).

Integration choices (the reference script ranked satellite crops that were
re-rotated per query, which prevents pre-computation and used the v1 ``yaw-90``
rotation):

* the **query** is orthorectified north-up at 1 m/px with the full attitude and the
  camera calibration (same geometry as the dense localiser), so satellite window
  descriptors are pre-computed once, offline, for the whole mosaic;
* windows are square, at several footprint-matched sizes (``SIDES_M``) on a half-size
  stride; online, the size nearest the query footprint is used;
* each window votes for the 800 m kit tile that contains its implied nadir point
  (window centre + the query's nadir-to-footprint-centre offset); a tile's score is
  its best window; the top-``k`` usable tiles go to the fine stage.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SIDES_M = (150, 210, 300, 420, 590)   # covers 320x256 px frames at 100-350 m (side ~ 1.5 h)
MIN_WINDOW_VALID = 0.6


def _index_path(mosaic: Path, side: int) -> Path:
    return mosaic.with_name(f"{mosaic.stem}_swin_{side}.npz")


def _fill(win: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = win.copy()
    if (~valid).any() and valid.any():
        out[~valid] = np.uint8(np.median(win[valid]))
    return out


def build_swin_index(mosaic: Path | str, retriever, sides=SIDES_M) -> List[Path]:
    """Offline: descriptors of every mostly-valid square window of each size."""
    import rasterio
    from rasterio.windows import Window

    mosaic = Path(mosaic)
    out = []
    with rasterio.open(mosaic) as ds:
        L, T = ds.transform.c, ds.transform.f
        W, H = ds.width, ds.height
        for side in sides:
            path = _index_path(mosaic, side)
            if path.exists():
                out.append(path)
                continue
            stride = side // 2
            t0 = time.perf_counter()
            centres, descs, batch, bcent = [], [], [], []

            def flush():
                if batch:
                    descs.append(retriever.extract_batch_descriptors(batch).astype(np.float16))
                    centres.extend(bcent)
                    batch.clear(); bcent.clear()

            for r0 in range(0, H - side + 1, stride):
                strip = ds.read(1, window=Window(0, r0, W, side))
                v = strip > 0
                for c0 in range(0, W - side + 1, stride):
                    vv = v[:, c0:c0 + side]
                    if vv.mean() < MIN_WINDOW_VALID:
                        continue
                    batch.append(_fill(strip[:, c0:c0 + side], vv))
                    bcent.append((L + c0 + side / 2.0, T - r0 - side / 2.0))
                    if len(batch) >= 256:
                        flush()
            flush()
            np.savez(path, centres=np.asarray(centres, np.float64).reshape(-1, 2),
                     desc=np.vstack(descs) if descs else np.zeros((0, 768), np.float16), side=side)
            logger.info("Swin index side=%dm: %d windows in %.0fs", side, len(centres), time.perf_counter() - t0)
            out.append(path)
    return out


class SwinCoarse:
    def __init__(self, mosaic: Path | str, retriever, tiles, sides=SIDES_M) -> None:
        self.retriever, self.tiles = retriever, tiles
        self.index: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for side in sides:
            p = _index_path(Path(mosaic), side)
            if not p.exists():
                raise FileNotFoundError(f"{p} missing: run `geolocate.py prepare` (Swin index)")
            # descriptors as a read-only memmap (file-backed, not committed RAM); extracted once
            dpath = p.with_suffix(".desc.npy")
            with np.load(p) as d:
                centres = d["centres"]
                if not dpath.exists():
                    np.save(dpath, d["desc"])
            self.index[side] = (centres, np.load(dpath, mmap_mode="r"))   # float16, cast per query

    def query_image(self, ortho: np.ndarray, mask: np.ndarray, nadir_px) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Square, mostly-valid crop of the north-up ortho around the footprint centroid.
        Returns (uint8 crop, side_m, nadir offset (dx, dy) from crop centre in metres)."""
        valid = mask > 0                      # orthorectify() returns a 0/255 mask
        ys, xs = np.nonzero(valid)
        cy, cx = float(ys.mean()), float(xs.mean())
        side = int(round(math.sqrt(valid.sum())))
        r0 = int(round(cy - side / 2)); c0 = int(round(cx - side / 2))
        r0 = min(max(r0, 0), max(0, ortho.shape[0] - side)); c0 = min(max(c0, 0), max(0, ortho.shape[1] - side))
        crop = np.clip(ortho[r0:r0 + side, c0:c0 + side], 0, 255).astype(np.uint8)
        crop = _fill(crop, mask[r0:r0 + side, c0:c0 + side] > 0)
        ccx, ccy = c0 + crop.shape[1] / 2.0, r0 + crop.shape[0] / 2.0
        dx, dy = float(nadir_px[0]) - ccx, -(float(nadir_px[1]) - ccy)   # east, north (1 m/px)
        return crop, float(side), (dx, dy)

    def rank(self, ortho, mask, nadir_px, x0: float, y0: float, radius: float, k: int = 10) -> Dict:
        crop, side_m, (dx, dy) = self.query_image(ortho, mask, nadir_px)
        side = min(self.index, key=lambda s: abs(math.log(s / max(side_m, 1.0))))
        centres, desc = self.index[side]
        q = self.retriever.extract_descriptor(crop).astype(np.float32)
        nx, ny = centres[:, 0] + dx, centres[:, 1] + dy
        inside = (nx - x0) ** 2 + (ny - y0) ** 2 <= radius ** 2
        if not inside.any():
            return dict(tiles=[], scores=[], side=side, n_windows=0)
        sims = desc[inside].astype(np.float32) @ q
        nx, ny = nx[inside], ny[inside]
        T = self.tiles
        h = T.patch / 2.0
        cols = np.rint((nx - T.left0 - h) / T.stride).astype(np.int64)
        rows = np.rint((T.top0 - h - ny) / T.stride).astype(np.int64)
        key = rows * (T.n_cols + 1) + cols
        order = np.argsort(-sims, kind="stable")
        ranked, scores, seen = [], [], set()
        for i in order:   # full tile ranking (diagnostics: recall@k); first k go to the fine stage
            kk = int(key[i])
            if kk in seen:
                continue
            seen.add(kk)
            gid = T.grid_id(int(rows[i]), int(cols[i]))
            if T.usable(gid):
                ranked.append(gid); scores.append(float(sims[i]))
        return dict(tiles=ranked[:k], scores=scores[:k], ranking=ranked, side=side,
                    n_windows=int(inside.sum()))

    def rank_windows(self, ortho, mask, nadir_px, x0: float, y0: float, radius: float, k: int,
                     nms_m: float) -> List[Dict]:
        """Top-``k`` implied nadir positions (one per window, greedy NMS at ``nms_m``)."""
        crop, side_m, (dx, dy) = self.query_image(ortho, mask, nadir_px)
        side = min(self.index, key=lambda s: abs(math.log(s / max(side_m, 1.0))))
        centres, desc = self.index[side]
        nx, ny = centres[:, 0] + dx, centres[:, 1] + dy
        inside = (nx - x0) ** 2 + (ny - y0) ** 2 <= radius ** 2
        if not inside.any():
            return []
        q = self.retriever.extract_descriptor(crop).astype(np.float32)
        sims = desc[inside].astype(np.float32) @ q
        nx, ny = nx[inside], ny[inside]
        out: List[Dict] = []
        for i in np.argsort(-sims, kind="stable"):
            if all(math.hypot(nx[i] - o["x"], ny[i] - o["y"]) > nms_m for o in out):
                out.append(dict(x=float(nx[i]), y=float(ny[i]), score=float(sims[i]), source="swin"))
                if len(out) >= k:
                    break
        return out
