"""
Reference satellite mosaic.

Offline: every supplied satellite raster (any CRS, any band count) is
re-projected into one common metric CRS (UTM zone of the region) at a fixed
resolution (default 1.0 m/px), merged (first valid pixel wins), contrast
normalised and stored as a single uint8 GeoTIFF (tiled + compressed) together
with a small JSON sidecar.  This replaces the 6 351 per-tile GeoTIFFs and the
FAISS index: with altitude + attitude known, the search is a dense translation
search, so a seamless mosaic is what we need.

Online: ``ReferenceMap.read(cx, cy, half_w, half_h, res)`` returns a float32
window centred at UTM (cx, cy), resampled to ``res`` m/px, plus a validity
mask.  Windowed reads keep RAM constant regardless of region size.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int((lon + 180.0) // 6.0) + 1
    return (32600 if lat >= 0 else 32700) + zone


def build_mosaic(
    rasters: Sequence[Path | str],
    out_path: Path | str,
    resolution: float = 1.0,
    dst_epsg: Optional[int] = None,
    band: Optional[int] = None,
    block_px: int = 4096,
    bands: Optional[Sequence[int]] = None,
) -> Path:
    """
    Build the uint8 reference mosaic from one or more satellite rasters.

    ``band``: 1-based band to use.  ``None`` -> mean of the visible bands
    (all bands if <= 3, else bands 1-3) which approximates a panchromatic image.
    ``bands``: explicit 1-based bands to average (e.g. [4] = near-infrared of an Airbus Pleiades Neo product,
    whose order is R, G, B, NIR, red edge, deep blue); bands beyond a raster's count are skipped.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.transform import from_origin
    from rasterio.crs import CRS

    rasters = [Path(r) for r in rasters]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- common CRS + union bounds -------------------------------------
    if dst_epsg is None:
        with rasterio.open(rasters[0]) as s:
            b = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
        dst_epsg = utm_epsg_for((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    dst_crs = CRS.from_epsg(dst_epsg)
    L, B, R, T = math.inf, math.inf, -math.inf, -math.inf
    for r in rasters:
        with rasterio.open(r) as s:
            l, b, rr, t = transform_bounds(s.crs, dst_crs, *s.bounds)
        L, B, R, T = min(L, l), min(B, b), max(R, rr), max(T, t)
    L = math.floor(L / resolution) * resolution
    T = math.ceil(T / resolution) * resolution
    W = int(math.ceil((R - L) / resolution))
    H = int(math.ceil((T - B) / resolution))
    transform = from_origin(L, T, resolution, resolution)
    logger.info("Mosaic: %d x %d px @ %.2f m/px, EPSG:%d", W, H, resolution, dst_epsg)

    # ---- reproject each raster into a float32 memmap accumulator ----------
    tmp = out_path.with_suffix(".accum.f32")
    acc = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float32, shape=(H, W))
    acc[:] = np.nan
    for r in rasters:
        with rasterio.open(r) as s:
            if bands:
                use = [int(b) for b in bands if 1 <= int(b) <= s.count]
            elif band:
                use = [band]
            else:
                use = list(range(1, min(3, s.count) + 1))
            if not use:
                raise ValueError(f"{r}: none of bands {bands} exist (raster has {s.count})")
            logger.info("Mosaic: %s bands %s of %d", Path(r).name, use, s.count)
            nod = s.nodata if s.nodata is not None else 0
            for y0 in range(0, H, block_px):
                for x0 in range(0, W, block_px):
                    h = min(block_px, H - y0)
                    w = min(block_px, W - x0)
                    blk_tf = from_origin(L + x0 * resolution, T - y0 * resolution, resolution, resolution)
                    # quick reject: block outside source bounds
                    bl, bb, br, bt = transform_bounds(dst_crs, s.crs, L + x0 * resolution,
                                                      T - (y0 + h) * resolution,
                                                      L + (x0 + w) * resolution, T - y0 * resolution)
                    sb = s.bounds
                    if br < sb.left or bl > sb.right or bt < sb.bottom or bb > sb.top:
                        continue
                    accum = np.zeros((h, w), np.float32)
                    valid = np.ones((h, w), bool)
                    for bi in use:
                        dst = np.zeros((h, w), np.float32)
                        reproject(
                            source=rasterio.band(s, bi), destination=dst,
                            src_transform=s.transform, src_crs=s.crs, src_nodata=nod,
                            dst_transform=blk_tf, dst_crs=dst_crs, dst_nodata=0,
                            resampling=Resampling.average,
                        )
                        valid &= dst > 0
                        accum += dst
                    accum /= len(use)
                    view = acc[y0:y0 + h, x0:x0 + w]
                    fill = valid & np.isnan(view)
                    view[fill] = accum[fill]
            logger.info("Mosaic: merged %s", r)

    # ---- global robust contrast normalisation -> uint8 -------------------
    sample = acc[::16, ::16]
    sample = sample[np.isfinite(sample)]
    lo, hi = np.percentile(sample, [0.5, 99.5]) if sample.size else (0.0, 1.0)
    profile = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=dst_crs,
                   transform=transform, nodata=0, tiled=True, blockxsize=512, blockysize=512,
                   compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
    scale, lo32 = np.float32(254.0 / (hi - lo + 1e-9)), np.float32(lo)
    with rasterio.open(out_path, "w", **profile) as dst:
        for y0 in range(0, H, 1024):          # float32, 1024-row strips: bounded RAM at 0.5 m/px
            h = min(1024, H - y0)
            a = np.asarray(acc[y0:y0 + h], dtype=np.float32)
            v = np.isfinite(a)
            u8 = np.zeros(a.shape, np.uint8)
            u8[v] = np.clip((a[v] - lo32) * scale + 1.0, 1, 255).astype(np.uint8)
            dst.write(u8, 1, window=rasterio.windows.Window(0, y0, W, h))
    import gc
    del acc
    view = None  # noqa: F841  (drop the last memmap reference so Windows can delete the file)
    gc.collect()
    try:
        tmp.unlink()
    except OSError:
        pass
    meta = {"path": out_path.name, "epsg": dst_epsg, "resolution": resolution,
            "bounds": [L, T - H * resolution, L + W * resolution, T], "width": W, "height": H,
            "sources": [str(r) for r in rasters]}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.info("Mosaic written: %s", out_path)
    return out_path


class ReferenceMap:
    """Windowed reader over the uint8 reference mosaic."""

    def __init__(self, mosaic_path: Path | str) -> None:
        import rasterio
        from pyproj import Transformer

        self.path = Path(mosaic_path)
        self.ds = rasterio.open(self.path)
        self.res = float(self.ds.res[0])
        self.crs = self.ds.crs
        self.epsg = self.crs.to_epsg()
        self._to_utm = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self._to_wgs = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        # grid convergence helper: central meridian of a UTM zone
        self._cm = None
        if self.epsg and (32601 <= self.epsg <= 32660 or 32701 <= self.epsg <= 32760):
            self._cm = -183.0 + 6.0 * (self.epsg % 100)

    def lonlat_to_xy(self, lon: float, lat: float) -> Tuple[float, float]:
        return self._to_utm.transform(lon, lat)

    def xy_to_lonlat(self, x: float, y: float) -> Tuple[float, float]:
        return self._to_wgs.transform(x, y)

    def grid_convergence_deg(self, lon: float, lat: float) -> float:
        """Angle from true north to grid north (positive = grid north east of true north)."""
        if self._cm is None:
            return 0.0
        return math.degrees(math.atan(math.tan(math.radians(lon - self._cm)) * math.sin(math.radians(lat))))

    def read(self, cx: float, cy: float, half_w: float, half_h: float, res: float
             ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
        """
        Window centred at UTM (cx, cy) of size (2*half_w, 2*half_h) metres at
        ``res`` m/px.  Returns (image float32, valid mask bool, (x_left, y_top)).
        Pixels outside the mosaic are 0 / invalid.
        """
        from rasterio.enums import Resampling
        from rasterio.windows import Window

        out_w = max(1, int(round(2 * half_w / res)))
        out_h = max(1, int(round(2 * half_h / res)))
        x_left = cx - out_w * res / 2.0
        y_top = cy + out_h * res / 2.0
        inv = ~self.ds.transform
        col0, row0 = inv * (x_left, y_top)
        col1, row1 = inv * (x_left + out_w * res, y_top - out_h * res)
        win = Window(col0, row0, col1 - col0, row1 - row0)
        rs = Resampling.average if res > 1.5 * self.res else Resampling.bilinear
        a = self.ds.read(1, window=win, out_shape=(out_h, out_w), boundless=True, fill_value=0,
                         resampling=rs).astype(np.float32)
        return a, a > 0, (x_left, y_top)

    # ------------------------------------------------------------------
    # Pre-computed descriptor cache (built offline by build_feature_cache)
    # ------------------------------------------------------------------
    def _load_cache(self) -> None:
        if hasattr(self, "_cache"):
            return
        self._cache = {}
        # CFOG caches (*_cfog_*) and, v5, MIND caches (*_mind_*): keyed by (resolution, channels);
        # the channel count tells them apart (CFOG 9, MIND 6)
        for js in sorted(list(self.path.parent.glob(self.path.stem + "_cfog_*.json"))
                         + list(self.path.parent.glob(self.path.stem + "_mind_*.json"))):
            meta = json.loads(js.read_text())
            arr = np.load(js.with_suffix(".npy"), mmap_mode="r")
            self._cache[(round(meta["resolution"], 6), meta["n_orient"])] = (meta, arr)

    def has_features(self, res: float, n_orient: int) -> bool:
        self._load_cache()
        return (round(res, 6), n_orient) in self._cache

    def cache_resolutions(self, n_orient: int) -> list:
        """Resolutions (m/px) of the pre-computed descriptor caches with ``n_orient`` channels."""
        self._load_cache()
        return sorted(r for (r, k) in self._cache if k == n_orient)

    def read_features(self, cx: float, cy: float, half_w: float, half_h: float, res: float, n_orient: int):
        """
        Window of pre-computed CFOG descriptors, snapped to the cache grid.
        Returns (feat (K,h,w) float32, valid bool, (x_left, y_top)).
        """
        self._load_cache()
        meta, arr = self._cache[(round(res, 6), n_orient)]
        L, T = meta["origin"]
        K, H, W = arr.shape
        c0 = int(math.floor((cx - half_w - L) / res))
        r0 = int(math.floor((T - (cy + half_h)) / res))
        w = int(math.ceil(2 * half_w / res))
        h = int(math.ceil(2 * half_h / res))
        out = np.zeros((K, h, w), np.float32)
        rs0, rs1 = max(0, r0), min(H, r0 + h)
        cs0, cs1 = max(0, c0), min(W, c0 + w)
        valid = np.zeros((h, w), bool)
        if rs1 > rs0 and cs1 > cs0:
            blk = np.asarray(arr[:, rs0:rs1, cs0:cs1])
            out[:, rs0 - r0:rs1 - r0, cs0 - c0:cs1 - c0] = blk  # uint8 -> float32, no rescale
            valid[rs0 - r0:rs1 - r0, cs0 - c0:cs1 - c0] = blk.max(axis=0) > 0
        # NOTE: descriptors are left in [0, 255]; the NCC score is invariant to map scale.
        return out, valid, (L + c0 * res, T - r0 * res)

    def close(self) -> None:
        self.ds.close()


def build_overviews(mosaic_path: Path | str, factors=(2, 4, 8, 16, 32)) -> list:
    """Add internal overviews (average resampling) to a mosaic so that coarser reads
    (satwarp renders and descriptor caches at > 1 m/px, high altitude) do not decimate the
    full-resolution raster on the fly.  Idempotent; full-resolution reads are unchanged."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(mosaic_path, "r+") as ds:
        have = set(ds.overviews(1))
        if all(f in have for f in factors):
            return sorted(have)
        ds.build_overviews(sorted(have | set(factors)), Resampling.average)
        ds.update_tags(ns="rio_overview", resampling="average")
        return sorted(ds.overviews(1))


def build_feature_cache(mosaic_path: Path | str, res: float = 2.0, n_orient: int = 9,
                        block: int = 4096, overlap: int = 96, desc: str = "cfog") -> Path:
    """
    Pre-compute CFOG descriptors of the whole mosaic at ``res`` m/px and store
    them as a (K, H, W) uint8 ``.npy`` memmap next to the mosaic.  Removes the
    dominant online cost (map descriptor computation over the 10 km window).
    """
    from src.geoloc.features import dense_descriptor
    cfog = dense_descriptor(desc)                   # v5: desc = "mind" builds a MIND cache

    rm = ReferenceMap(mosaic_path)
    meta = json.loads(Path(mosaic_path).with_suffix(".json").read_text())
    L, B, R, T = meta["bounds"]
    W = int(math.ceil((R - L) / res))
    H = int(math.ceil((T - B) / res))
    stem = Path(mosaic_path).with_suffix("")
    tag = f"{res:g}m_{n_orient}"
    npy = Path(f"{stem}_{desc}_{tag}.npy")
    arr = np.lib.format.open_memmap(str(npy), mode="w+", dtype=np.uint8, shape=(n_orient, H, W))
    for r0 in range(0, H, block):
        for c0 in range(0, W, block):
            h = min(block, H - r0)
            w = min(block, W - c0)
            # read with overlap so local normalisation / blur see context
            cx = L + (c0 + w / 2) * res
            cy = T - (r0 + h / 2) * res
            hw = (w / 2 + overlap) * res
            hh = (h / 2 + overlap) * res
            img, valid, _ = rm.read(cx, cy, hw, hh, res)
            if not valid.any():
                continue
            f, v = cfog(img, valid.astype(np.uint8), n_orient=n_orient, erode_px=1)
            f = f[:, overlap:overlap + h, overlap:overlap + w]
            v = v[overlap:overlap + h, overlap:overlap + w]
            q = np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            # encode validity: a valid pixel never has an all-zero descriptor
            q[0][v & (q.max(axis=0) == 0)] = 1
            arr[:, r0:r0 + h, c0:c0 + w] = q
        logger.info("Feature cache %s: row %d / %d", tag, min(r0 + block, H), H)
    arr.flush()
    del arr
    Path(f"{stem}_{desc}_{tag}.json").write_text(json.dumps(
        {"resolution": res, "n_orient": n_orient, "origin": [L, T], "shape": [n_orient, H, W]}, indent=2))
    rm.close()
    return npy
