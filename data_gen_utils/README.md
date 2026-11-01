# Drone-to-satellite retrieval preparation

Complete Python scripts for overlapping satellite patches and three independent
CSV outputs. The original metadata and source rasters are never edited.
Requires Python 3.10+.

## Installation and first run

Extract the ZIP and run these commands from the extracted scripts directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline
python run_pipeline.py \
  --images-dir /path/to/dataset/images \
  --satellite-dir /path/to/dataset/small_sat_area \
  --output-dir /path/to/retrieval_run_01
```

Use a NEW output directory for every run. Failed runs may leave partial outputs;
inspect/remove that directory yourself or choose a different one before retrying.
The default metadata location is images-dir/metadata.csv; override with --metadata.
Only TIFF/TIFF files are enumerated as images. Keep auxiliary files beside their
TIFFs: GDAL may use sidecars when opening the raster. They are not separate patches.

## Files and responsibilities

- geo_utils.py: metadata validation, metric CRS selection, camera distortion
  inversion, camera/attitude projection, location noise, and spatial queries.
- tile_satellite.py: lazy reprojection, aligned sliding windows, cross-source
  compositing, NoData masks, GeoTIFF writing, and optional RGB previews.
- generate_csvs.py: independent functions for each requested CSV.
- run_pipeline.py: argument parsing and a single main() calling the full pipeline.
- test_pipeline.py: unit tests plus a synthetic raster integration test.
- requirements.txt: dependencies. No separate system GDAL CLI is required when
  using a compatible Rasterio wheel.

Functions have docstrings, and nonobvious conventions have inline comments.

## Default parameters

- Patch side: 800 metres.
- Stride: 400 metres (50% overlap in both directions).
- Output satellite pixel size: 1 metre. This intentionally resamples the imagery;
  it is NOT a claim about native reference resolution.
- Positive threshold: at least 50% of estimated drone footprint supported by valid
  pixels in a patch. This is an experiment parameter, not an organiser rule.
- Keep patches with at least 5% valid satellite pixels.
- Approximate-location noise: maximum 5000 m, seed 42.
- Candidate disk: 5000 m, no scene-context margin by default.
- Camera dimensions: 320 x 256; actual per-row intrinsics and altitude are used.
- Target CRS: local UTM chosen from the FIRST satellite source's centre, not from
  drone ground truth. For unusual regions, pass --crs with a suitable local metric
  projection. The automatic mode is for a compact, local reference region.
- Maximum planned patches: 10000; exceeding this fails before patch export.

## What is generated

```
retrieval_run_01/
  tiles/                    # All-band, georeferenced GeoTIFF patches + valid masks
  previews/                 # Only with --preview-bands
  ground_truth.csv
  approx_locations.csv
  candidate_grids.csv
  tile_manifest.json        # Grid geometry, paths, CRS, sources, configuration
  tiles_projected.geojson   # Patch rectangles, in manifest's projected CRS
  run_summary.json          # Counts, config, metadata checksum, warning statistics
```

Exactly three CSVs are created. The JSON/GeoJSON files are supporting catalogues
and diagnostics, not modifications of metadata.csv. File paths in CSVs and the
manifest are relative to the output directory. The projected GeoJSON includes a
legacy CRS member; use the manifest CRS when loading it in tools that ignore this.

### ground_truth.csv

Long format: one row per drone/patch pair intersecting its estimated footprint OR
containing the UAV ground-truth point. A drone can have multiple positive rows.

- filename, grid_id, tile_path: join keys and raster location.
- footprint_coverage: planar polygon intersection area / FULL estimated footprint.
  This rectangular coverage ignores NoData and is useful for geometry diagnostics.
- valid_footprint_coverage: approximate pixel-area fraction of the FULL footprint
  supported by valid satellite pixels. Rasterization uses pixel centres at output
  resolution; boundary accuracy is limited by that resolution.
- is_positive: valid_footprint_coverage >= --positive-threshold.
- is_primary: the patch with greatest positive-valued valid coverage, ties broken
  deterministically. It may NOT be an accepted positive if below the threshold.
- contains_uav_position: rectangle contains/touches the logged UAV location.
  This is independent of visual footprint coverage and not a scene-centre label.
  Boundary points can belong to multiple patches. It does not assert valid pixels
  at that UAV point.
- in_candidates: whether this grid survived approximate-location filtering. This
  column is an offline audit result, not an input to candidate generation.
- positive_count and candidate_positive_count: repeated per-image diagnostics.
- label_status and footprint_model: explicit success/limitation information.

Unbounded/invalid footprints do not receive fabricated positives. Position-only
rows are retained if available. Completely off-reference images get a sentinel row
with blank grid_id. A missing positive can mean scale mismatch, insufficient
reference coverage, or a footprint failure; it does NOT mean visually unmatchable.

For recall@K: among images with candidate_positive_count > 0, count success if any
retrieved top-K grid has is_positive=True. Also report how many of ALL queries have
candidate positives; do not hide queries lost to spatial filtering or coverage.
Use UAV-coordinate error separately to evaluate the final localisation system.

### approx_locations.csv

One row per image: filename, approx_lat, approx_lon, offset_m, bearing_deg, seed.
The true location is used ONLY for simulation and stays in original metadata.
A SHA-256-derived per-filename RNG makes offsets repeatable even if rows reorder.
Radius uses R*sqrt(U); angle is uniform. Distance/bearing is applied on WGS84 using
pyproj.Geod.fwd. This is uniform local planar disk-area sampling with geodesic
placement, not exact ellipsoidal-area-uniform sampling (difference tiny at 5 km).
offset_m/bearing_deg are simulation diagnostics: do not feed them to a model.

### candidate_grids.csv

Long format: filename, grid_id, tile_path, preview_path, center_distance_m,
search_radius_m, margin_m, candidate_count, status.
Only approximate coordinates, the reference catalogue and configured radius/margin
are used. Ground truth and footprint labels do not influence candidate selection.
Selection tests disk/RECTANGLE intersection, not centre distance. Thus a returned
patch centre can be more than 5 km away. Empty sets get an explicit sentinel row.
The disk boundary is approximated conservatively with 720 sides and ~1 m tolerance.

The 5 km bound constrains UAV position, not all visible terrain. Strict filtering
can omit useful scene patches for tilted/high-altitude frames near the boundary.
Use --candidate-margin-m for a fixed explicit context expansion; default is zero
as requested. No automatic truth-based enlargement is performed.

## Optional examples

Different patch geometry and output resolution:

```bash
python run_pipeline.py \
  --images-dir /path/to/dataset/images \
  --satellite-dir /path/to/dataset/small_sat_area \
  --output-dir /path/to/retrieval_1200m \
  --patch-m 1200 --stride-m 600 --resolution-m 0.5 \
  --positive-threshold 0.6 --seed 42
```

Patch size and stride must be exact multiples of output resolution. For 0.3 m
output pixels, use e.g. --patch-m 799.8 --stride-m 399.9 --resolution-m 0.3 rather
than 800/400, or choose a convenient resolution such as 0.5 m.

Optional ordinary RGB PNGs for embedding models:

```bash
python run_pipeline.py \
  --images-dir /path/to/dataset/images \
  --satellite-dir /path/to/dataset/small_sat_area \
  --output-dir /path/to/retrieval_with_previews \
  --preview-bands 3 2 1 --preview-size 384
```

The 3,2,1 order above is ONLY an example; verify actual band meanings first.
The script does not assume Airbus band order. Previews apply a per-channel 2-98th
percentile contrast stretch then resize; GeoTIFFs retain all bands and dtype.
Invalid pixels are black in PNGs; use GeoTIFF masks for mask-aware models.
IR images are neither changed nor normalized by this pipeline. Embedding model,
similarity search, thermal normalization and geometric verification are out of scope.

For multiple retrieval scales, run separate output directories with different
patch/stride values. Grid IDs are local to a run; prefix them with a scale/run ID
before combining catalogues. Fixed 800 m patches will not contain most 3 km-altitude
views completely; the script reports no-positive cases rather than forcing labels.

## Raster and geometry limitations

- Inputs require affine georeferencing and a known CRS. RPC/GCP-only inputs need
  a separate rectification step. Reprojection here is NOT terrain orthorectification.
- Inputs must have matching band counts, band order and dtype. Band order semantics
  cannot be inferred from filenames. Explicit alpha input bands are rejected rather
  than accidentally treated as spectral channels.
- Each source is lazily reprojected to the SAME aligned grid with bilinear sampling.
  First valid pixel in sorted-source order wins; no seam blending or date selection.
- NoData/masks follow GDAL WarpedVRT alpha semantics; masks are persisted explicitly
  in output TIFFs. Unknown black borders cannot be inferred. If needed, set a known
  --source-nodata value; do not assume zero is invalid without checking.
- Footprints invert Brown-Conrady lens distortion and rotate rays by the documented
  body-to-NED Rz(yaw)Ry(pitch)Rx(roll) and camera mount Rz(-90 degrees).
- Rays intersect a horizontal plane at takeoff elevation, so height equals row.alt.
  This is an approximation. The alt_takeoff_pt_dem field is not interpreted as AGL.
  Terrain variation, boresight/lever-arm error, yaw reference uncertainty and reference
  registration errors can shift labels. The footprints are not exact ground truth.
- Ray/plane intersection uses local NED offsets mapped geodesically to WGS84 and
  then into the target CRS; it is a local flat-scene model, not full terrain ray tracing.
- Overlapping patches reduce boundary problems; they do not guarantee complete
  containment for arbitrary footprint sizes, orientation or position.
- Runtime memory scales with patch pixels and band count, not full mosaic size.
  All input datasets are open during tiling; extremely many sources may hit file
  descriptor limits. Disk usage grows with overlap and resolution. The script logs
  an approximate uncompressed image-data size and caps planned patch count.
- This is a development-data preparation tool: ground-truth coordinates are required
  for labels and simulated priors. It is not the final blind-evaluation localizer.

## Validation performed in the authoring environment

- Python syntax checked for every script.
- Eight non-raster unit tests passed.
- One synthetic cross-TIFF raster/mask/label integration test is included but was
  skipped here because Rasterio is unavailable. Run it in your installed environment.
- Footprint geometry was exercised on all 500 uploaded metadata rows: all 500
  produced valid polygons; reported altitudes range from 100.0 to 350.700012 m.
- Real satellite TIFFs and drone pixel data were not available for end-to-end testing.
  These checks do not establish geospatial label accuracy against the actual imagery.
