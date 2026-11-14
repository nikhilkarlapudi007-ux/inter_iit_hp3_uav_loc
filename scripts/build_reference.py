"""
Offline reference preparation (run inside the 24-48 h advance window).

Merges every satellite raster found under ``--reference-dir`` (or given
explicitly) into one uint8 metric mosaic used by the dense localiser.
Fully automatic: no manual steps, deterministic output.

Usage:
    python scripts/build_reference.py --reference-dir dataset \
        --out dataset/reference/mosaic_1m.tif --resolution 1.0
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.geoloc.refmap import build_mosaic  # noqa: E402


def find_rasters(root: Path) -> list[Path]:
    import rasterio

    out = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".tif", ".tiff", ".jp2", ".img", ".vrt"}:
            continue
        rel = p.relative_to(root).parts  # only skip our own derived folders *inside* root
        if any(part in {"reference", "processed_satellite", "tiles", "previews", "artefacts"} for part in rel):
            continue
        try:
            with rasterio.open(p) as s:
                if s.crs is None or s.width < 2000:
                    continue
        except Exception:
            continue
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--rasters", type=Path, nargs="*")
    ap.add_argument("--out", type=Path, default=Path("dataset/reference/mosaic_1m.tif"))
    ap.add_argument("--resolution", type=float, default=1.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    rasters = args.rasters or find_rasters(args.reference_dir)
    if not rasters:
        logging.error("No georeferenced rasters found under %s", args.reference_dir)
        return 1
    logging.info("Rasters: %s", [str(r) for r in rasters])
    t0 = time.time()
    build_mosaic(rasters, args.out, resolution=args.resolution)
    logging.info("Reference preprocessing wall-clock: %.1f s", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
