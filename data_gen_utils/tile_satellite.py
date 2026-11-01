"""Create overlapping metric satellite patches using lazy, windowed reprojection."""
import json
import math
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from shapely.geometry import box, mapping
from geo_utils import choose_utm, validate_metric_crs, make_transformers


def discover_sources(folder):
    """Find only actual TIFF rasters recursively; sidecars remain available to GDAL."""
    paths = sorted(p for p in Path(folder).rglob("*")
                   if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
    if not paths:
        raise ValueError(f"No TIFF rasters found in {folder}")
    return paths


def create_tiles(source_dir, output_dir, patch_m=800, stride_m=400, resolution_m=1,
                 target_crs=None, min_valid_fraction=0.05, preview_bands=None,
                 preview_size=384, source_nodata=None, max_tiles=10000):
    """Reproject sources onto one aligned grid and extract overlapping patches.

    Sources are opened through WarpedVRT, not loaded as a region-sized array.
    First valid source in sorted filename order wins in overlap areas. All bands
    are preserved; alpha is used only as a validity mask. Partial edge patches
    are padded and retained if they pass min_valid_fraction.
    """
    import rasterio
    from rasterio.enums import Resampling, ColorInterp
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, transform as window_transform, bounds as window_bounds
    from PIL import Image

    for value, name in [(patch_m, "patch"), (stride_m, "stride"), (resolution_m, "resolution")]:
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if stride_m > patch_m or not 0 <= min_valid_fraction <= 1:
        raise ValueError("Require stride <= patch and min-valid-fraction in [0,1]")
    patch_px, stride_px = round(patch_m/resolution_m), round(stride_m/resolution_m)
    if patch_px < 1 or stride_px < 1:
        raise ValueError("Patch/stride must be at least one output pixel")
    if any(abs(m/resolution_m-round(m/resolution_m)) > 1e-6 for m in [patch_m, stride_m]):
        raise ValueError("Patch and stride must be exact multiples of resolution")
    out = Path(output_dir)
    (out/"tiles").mkdir(parents=True, exist_ok=True)
    if preview_bands:
        (out/"previews").mkdir(exist_ok=True)
    paths = discover_sources(source_dir)
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in paths]
        for src in sources:
            if src.crs is None or src.transform == rasterio.Affine.identity():
                raise ValueError(f"{src.name}: needs affine georeferencing and CRS; RPC/GCP-only rasters require prior rectification")
        first = sources[0]
        lon0, lat0, lon1, lat1 = transform_bounds(first.crs, 4326, *first.bounds, densify_pts=41)
        crs = validate_metric_crs(target_crs or choose_utm((lon0+lon1)/2, (lat0+lat1)/2))
        to_map, to_geo = make_transformers(crs)
        band_count, dtype = first.count, first.dtypes[0]
        if any(ColorInterp.alpha in src.colorinterp for src in sources):
            raise ValueError("Input alpha bands detected: separate image bands and validity masks before running")
        if any(s.count != band_count or any(d != dtype for d in s.dtypes) for s in sources):
            raise ValueError("All input TIFFs must have matching band counts/order and dtype")
        if preview_bands and (len(preview_bands) != 3 or min(preview_bands) < 1 or max(preview_bands) > band_count):
            raise ValueError("--preview-bands needs three valid 1-based band indices")
        source_bounds = [transform_bounds(s.crs, crs, *s.bounds, densify_pts=41) for s in sources]
        left = math.floor(min(b[0] for b in source_bounds)/stride_m)*stride_m
        top = math.ceil(max(b[3] for b in source_bounds)/stride_m)*stride_m
        right, bottom = max(b[2] for b in source_bounds), min(b[1] for b in source_bounds)
        cols = max(1, math.ceil(max(0, right-left-patch_m)/stride_m)+1)
        rows = max(1, math.ceil(max(0, top-bottom-patch_m)/stride_m)+1)
        if rows*cols > max_tiles:
            raise ValueError(f"Planned {rows*cols} patches exceeds --max-tiles={max_tiles}")
        estimate_gb = rows*cols*patch_px**2*band_count*np.dtype(dtype).itemsize/1e9
        print(f"Planned {rows*cols} patches; uncompressed image data about {estimate_gb:.2f} GB", flush=True)
        width, height = (cols-1)*stride_px+patch_px, (rows-1)*stride_px+patch_px
        transform = from_origin(left, top, resolution_m, resolution_m)
        vrts = []
        for src in sources:
            kwargs = dict(crs=crs, transform=transform, width=width, height=height,
                          resampling=Resampling.bilinear, add_alpha=True, warp_mem_limit=128)
            if source_nodata is not None:
                kwargs["src_nodata"] = source_nodata
            vrts.append(stack.enter_context(WarpedVRT(src, **kwargs)))
        tiles = []
        for row in range(rows):
            for col in range(cols):
                window = Window(col*stride_px, row*stride_px, patch_px, patch_px)
                bounds = window_bounds(window, transform)
                rect = box(*bounds)
                data = np.zeros((band_count, patch_px, patch_px), dtype=dtype)
                valid = np.zeros((patch_px, patch_px), dtype=bool)
                contributing = []
                for path, vrt, sb in zip(paths, vrts, source_bounds):
                    if not rect.intersects(box(*sb)):
                        continue
                    chunk = vrt.read(indexes=list(range(1, band_count+1)), window=window)
                    source_valid = vrt.read(band_count+1, window=window) > 0
                    source_valid &= np.isfinite(chunk).all(axis=0)
                    take = source_valid & ~valid
                    if take.any():
                        data[:, take] = chunk[:, take]
                        valid |= take
                        contributing.append(str(path.resolve()))
                fraction = float(valid.mean())
                if not valid.any() or fraction < min_valid_fraction:
                    continue
                tile_id = f"r{row:06d}_c{col:06d}"
                relpath = f"tiles/{tile_id}.tif"
                tt = window_transform(window, transform)
                profile = dict(driver="GTiff", width=patch_px, height=patch_px,
                               count=band_count, dtype=dtype, crs=crs, transform=tt,
                               tiled=True, compress="deflate", BIGTIFF="IF_SAFER")
                # Explicit mask avoids treating valid zero-valued pixels as NoData.
                with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                    with rasterio.open(out/relpath, "w", **profile) as dst:
                        dst.write(data)
                        dst.write_mask(valid.astype("uint8")*255)
                        dst.descriptions = first.descriptions
                preview_path = ""
                if preview_bands:
                    rgb = np.zeros((patch_px, patch_px, 3), dtype=np.uint8)
                    for channel, band in enumerate(preview_bands):
                        values = data[band-1].astype(float)
                        lo, hi = np.percentile(values[valid], [2, 98])
                        if hi > lo:
                            rgb[:, :, channel] = (np.clip((values-lo)/(hi-lo), 0, 1)*255).astype("uint8")
                    rgb[~valid] = 0
                    preview_path = f"previews/{tile_id}.png"
                    Image.fromarray(rgb).resize((preview_size, preview_size), Image.Resampling.LANCZOS).save(out/preview_path)
                clon, clat = to_geo.transform((bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2)
                tiles.append(dict(grid_id=tile_id, tile_path=relpath, preview_path=preview_path,
                                  bounds=list(bounds), center_lat=clat, center_lon=clon,
                                  valid_fraction=fraction, source_files=contributing))
            print(f"Tile row {row+1}/{rows}; retained {len(tiles)} patches", flush=True)
        if not tiles:
            raise ValueError("No valid patches generated")
        manifest = dict(crs=crs.to_string(), resolution_m=resolution_m, patch_m=patch_m,
                        stride_m=stride_m, patch_pixels=patch_px, tiles=tiles,
                        source_priority="first valid source, sorted filenames",
                        source_files=[str(p.resolve()) for p in paths])
        (out/"tile_manifest.json").write_text(json.dumps(manifest, indent=2))
        geojson = dict(type="FeatureCollection", features=[
            dict(type="Feature", geometry=mapping(box(*t["bounds"])), properties=t) for t in tiles])
        # Deliberately projected, for inspection; canonical CRS is in the manifest.
        geojson["crs"] = {"type": "name", "properties": {"name": crs.to_string()}}
        (out/"tiles_projected.geojson").write_text(json.dumps(geojson))
        return manifest
