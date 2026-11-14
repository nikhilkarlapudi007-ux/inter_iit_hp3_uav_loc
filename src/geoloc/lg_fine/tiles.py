"""
Kit-compatible reference tiles cut from the 1 m/px mosaic on demand.

Replaces the kit's file-per-tile ``ReferenceCache`` (``tile_manifest.json`` +
``.fine_cache/*.npz``): same 800 m patches on a 400 m stride, same grid ids
(``r{row:06d}_c{col:06d}``, origin aligned to the stride), and the same tile dict
(``sat_u8, valid, transform, cache_key, fft, feats_full``) that ``run_query`` uses.
Tiles are built from reference data only and kept in a small LRU, exactly like
the kit's in-memory cache (``memory_tiles``).
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from affine import Affine

from fine_core import normalize_satellite, sat_fft
from fine_engine import extract_structural_channels

MIN_VALID = 0.35  # kit: tiles below 35 % valid coverage are not usable


class MosaicTiles:
    def __init__(self, refmap, engine, patch_m: float = 800.0, stride_m: float = 400.0,
                 memory_tiles: int = 16) -> None:
        self.map, self.engine = refmap, engine
        self.patch, self.stride = float(patch_m), float(stride_m)
        meta = json.loads(Path(refmap.path).with_suffix(".json").read_text())
        L, B, R, T = meta["bounds"]
        self.left0 = math.floor(L / self.stride) * self.stride
        self.top0 = math.ceil(T / self.stride) * self.stride
        self.n_cols = int(math.ceil((R - self.left0) / self.stride))
        self.n_rows = int(math.ceil((self.top0 - B) / self.stride))
        self.memory = OrderedDict()
        self.memory_tiles = memory_tiles
        self._valid = self._load_valid_fraction()

    # ------------------------------------------------------------------ grid
    def grid_id(self, r: int, c: int) -> str:
        return f"r{r:06d}_c{c:06d}"

    @staticmethod
    def parse(gid: str) -> Tuple[int, int]:
        r, c = gid.split("_")
        return int(r[1:]), int(c[1:])

    def bounds(self, gid: str) -> Tuple[float, float, float, float]:
        r, c = self.parse(gid)
        left = self.left0 + c * self.stride
        top = self.top0 - r * self.stride
        return left, top - self.patch, left + self.patch, top

    def center(self, gid: str) -> Tuple[float, float]:
        l, b, r, t = self.bounds(gid)
        return (l + r) / 2.0, (b + t) / 2.0

    def nearest(self, x: float, y: float) -> str:
        """Tile whose centre is nearest (x, y): the point lies in its central 400 m."""
        h = self.patch / 2.0
        c = int(round((x - self.left0 - h) / self.stride))
        r = int(round((self.top0 - h - y) / self.stride))
        return self.grid_id(r, c)

    def usable(self, gid: str) -> bool:
        r, c = self.parse(gid)
        return 0 <= r < self._valid.shape[0] and 0 <= c < self._valid.shape[1] and \
            self._valid[r, c] >= MIN_VALID

    def contains(self, gid: str, x: float, y: float) -> bool:
        l, b, r, t = self.bounds(gid)
        return l <= x <= r and b <= y <= t

    # ------------------------------------------------------ valid fraction
    def _load_valid_fraction(self) -> np.ndarray:
        """Per-tile valid fraction from a 1:16 overview (cached next to the mosaic)."""
        p = Path(self.map.path).with_name(Path(self.map.path).stem + f"_tiles_{int(self.patch)}_{int(self.stride)}.npy")
        if p.exists():
            return np.load(p)
        from rasterio.enums import Resampling
        ds = self.map.ds
        f = 16
        ov = ds.read(1, out_shape=(ds.height // f, ds.width // f), resampling=Resampling.nearest) > 0
        tr = ds.transform
        frac = np.zeros((self.n_rows, self.n_cols), np.float32)
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                l, b, rr, t = self.bounds(self.grid_id(r, c))
                c0 = int(math.floor((l - tr.c) / tr.a / f)); c1 = int(math.ceil((rr - tr.c) / tr.a / f))
                r0 = int(math.floor((tr.f - t) / -tr.e / f)); r1 = int(math.ceil((tr.f - b) / -tr.e / f))
                n = (r1 - r0) * (c1 - c0)
                blk = ov[max(0, r0):max(0, r1), max(0, c0):max(0, c1)]
                frac[r, c] = blk.sum() / n if n > 0 else 0.0
        np.save(p, frac)
        return frac

    # ---------------------------------------------------------------- tiles
    def get(self, gid: str) -> Dict:
        if gid in self.memory:
            self.memory.move_to_end(gid)
            return self.memory[gid]
        l, b, r, t = self.bounds(gid)
        lum, valid, _ = self.map.read((l + r) / 2, (b + t) / 2, self.patch / 2, self.patch / 2, 1.0)
        img, valid = normalize_satellite(lum, valid)
        sf = sat_fft(extract_structural_channels(img, valid), valid)
        feats = self.engine.extract(img, valid, full=True)
        self.engine.sync()
        tile = dict(sat_u8=img, valid=valid, transform=Affine(1.0, 0.0, l, 0.0, -1.0, t), cache_key=gid,
                    fft=dict(F=sf["F"], F2=sf["F2"], V=sf["V"], shape=tuple(sf["shape"]),
                             all_valid=bool(sf["all_valid"])),
                    feats_full=feats)
        self.memory[gid] = tile
        while len(self.memory) > self.memory_tiles:
            self.memory.popitem(last=False)
        return tile
