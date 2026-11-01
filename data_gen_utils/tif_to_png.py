"""Create viewable PNGs using a per-band percentile contrast stretch."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def percentile_stretch(data, valid, low=2.0, high=98.0):
    """Scale each band to uint8 using valid pixels; invalid pixels become black."""
    if not 0 <= low < high <= 100:
        raise ValueError("Require 0 <= low < high <= 100")
    valid = valid & np.isfinite(data).all(axis=0)
    if not valid.any():
        raise ValueError("No valid pixels available for stretching")
    result = np.zeros(data.shape, dtype=np.uint8)
    for i, band in enumerate(data):
        lo, hi = np.percentile(band[valid], [low, high])
        if hi <= lo:
            # Percentiles may coincide in sparse scenes; try the full valid range.
            lo, hi = band[valid].min(), band[valid].max()
        if hi > lo:
            scaled = (band[valid].astype(np.float64) - lo) / (hi - lo)
            result[i, valid] = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
        # Truly constant bands remain black because they have no contrast range.
    return result, valid


def convert_tif(source, destination, bands, low=2, high=98, max_size=2048,
                transparent=False):
    """Read selected TIFF bands, stretch them, and save a grayscale or RGB PNG.

    Downsample large rasters before stretching to bound memory usage. All selected
    bands must be valid at a pixel. Band numbers are 1-based; TIFFs are not modified.
    """
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(source) as src:
        if len(bands) not in (1, 3) or min(bands) < 1 or max(bands) > src.count:
            raise ValueError(f"Choose one or three bands in 1..{src.count}")
        scale = min(1.0, max_size / max(src.width, src.height))
        width = max(1, round(src.width * scale))
        height = max(1, round(src.height * scale))
        # Use floating point for display resampling even when the input is uint16.
        data = src.read(bands, out_shape=(len(bands), height, width),
                        out_dtype="float32", resampling=Resampling.bilinear)
        masks = src.read_masks(bands, out_shape=(len(bands), height, width),
                               resampling=Resampling.nearest)
        valid = (masks > 0).all(axis=0)
    stretched, valid = percentile_stretch(data, valid, low, high)
    pixels = stretched[0] if len(bands) == 1 else np.moveaxis(stretched, 0, -1)
    image = Image.fromarray(pixels)
    if transparent:
        image.putalpha(Image.fromarray(valid.astype(np.uint8) * 255))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return image.size


def main():
    """Convert one TIFF or recursively convert a folder, preserving subfolders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A TIFF file or folder of TIFFs")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--bands", type=int, nargs="+", required=True,
                        help="One band for grayscale or three in display RGB order")
    parser.add_argument("--low", type=float, default=2)
    parser.add_argument("--high", type=float, default=98)
    parser.add_argument("--max-size", type=int, default=2048,
                        help="Maximum output width/height; does not upscale")
    parser.add_argument("--transparent", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_size <= 0 or not 0 <= args.low < args.high <= 100:
        parser.error("Require max-size > 0 and 0 <= low < high <= 100")
    if len(args.bands) not in (1, 3) or min(args.bands) < 1:
        parser.error("--bands requires one or three positive band numbers")
    if args.input.is_file():
        sources, base = [args.input], args.input.parent
    elif args.input.is_dir():
        sources = sorted(p for p in args.input.rglob("*")
                         if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
        base = args.input
    else:
        parser.error("Input does not exist")
    if not sources:
        parser.error("No TIFF files found")
    failures = 0
    for source in sources:
        # Keep the TIFF extension to prevent foo.tif/foo.tiff name collisions.
        relative = source.relative_to(base)
        destination = args.output_dir / relative.parent / (relative.name + ".png")
        if destination.exists() and not args.overwrite:
            print(f"SKIP existing: {destination}")
            continue
        try:
            size = convert_tif(source, destination, args.bands, args.low, args.high,
                               args.max_size, args.transparent)
            print(f"SAVED {destination} ({size[0]} x {size[1]})")
        except Exception as exc:
            failures += 1
            print(f"FAILED {source}: {exc}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
