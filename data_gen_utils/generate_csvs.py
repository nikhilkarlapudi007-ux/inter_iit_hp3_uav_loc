"""Create the three requested CSVs, leaving metadata.csv untouched."""
import csv
from pathlib import Path
import numpy as np
from shapely.geometry import Point, mapping
from geo_utils import (GEOD, TileIndex, candidate_indices, estimate_footprint,
                       make_transformers, noisy_location)


def generate_approx_locations(metadata, output_csv, seed=42, radius_m=5000):
    """Write one simulated approximate WGS84 location per drone image."""
    rows = []
    with Path(output_csv).open("w", newline="") as handle:
        fields = ["filename", "approx_lat", "approx_lon", "offset_m", "bearing_deg", "seed"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in metadata.itertuples(index=False):
            lon, lat, distance, bearing = noisy_location(row.lon_gtruth, row.lat_gtruth,
                                                        row.filename, seed, radius_m)
            record = dict(filename=row.filename, approx_lat=lat, approx_lon=lon,
                          offset_m=distance, bearing_deg=bearing, seed=seed)
            writer.writerow(record)
            rows.append(record)
    return rows


def generate_candidates(approx_rows, manifest, output_csv, radius_m=5000, margin_m=0):
    """Write long-format image/patch candidates using ONLY approximate locations.

    Keeps rectangles intersecting the search disk, rather than filtering centres.
    An empty candidate set gets one explicit sentinel row with blank grid_id.
    """
    to_map, _ = make_transformers(manifest["crs"])
    index = TileIndex(manifest["tiles"])
    by_image = {}
    with Path(output_csv).open("w", newline="") as handle:
        fields = ["filename", "grid_id", "tile_path", "preview_path", "center_distance_m",
                  "search_radius_m", "margin_m", "candidate_count", "status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in approx_rows:
            ids = candidate_indices(index, row["approx_lon"], row["approx_lat"],
                                    to_map, radius_m, margin_m)
            by_image[row["filename"]] = {manifest["tiles"][i]["grid_id"] for i in ids}
            base = dict(filename=row["filename"], search_radius_m=radius_m,
                        margin_m=margin_m, candidate_count=len(ids))
            if not ids:
                writer.writerow(dict(base, status="no_reference_candidates"))
            for i in ids:
                tile = manifest["tiles"][i]
                _, _, distance = GEOD.inv(row["approx_lon"], row["approx_lat"],
                                          tile["center_lon"], tile["center_lat"])
                writer.writerow(dict(base, grid_id=tile["grid_id"], tile_path=tile["tile_path"],
                                     preview_path=tile["preview_path"], center_distance_m=distance,
                                     status="ok"))
    return by_image


def valid_footprint_coverage(footprint, tile_path):
    """Approximate footprint fraction supported by valid satellite pixels.

    Rasterizes at the patch's output resolution using pixel-centre inclusion.
    Denominator is the FULL estimated query footprint, including off-map areas.
    Numerical values are approximate at pixel boundaries, especially for tiny views.
    """
    import rasterio
    from rasterio.features import geometry_mask
    with rasterio.open(tile_path) as src:
        inside = geometry_mask([mapping(footprint)], out_shape=(src.height, src.width),
                               transform=src.transform, invert=True, all_touched=False)
        valid = src.dataset_mask() > 0
        pixel_area = abs(src.transform.a*src.transform.e - src.transform.b*src.transform.d)
        return float(min(1, np.count_nonzero(inside & valid)*pixel_area/footprint.area))


def generate_ground_truth(metadata, manifest, output_dir, candidate_sets,
                          positive_threshold=0.5, width=320, height=256):
    """Write multi-positive retrieval labels and repeated UAV-position membership.

    One row per footprint-intersecting OR UAV-position-containing patch. A primary
    patch is the best valid-footprint coverage, even if below the positive threshold;
    is_positive is never forced to True. Invalid or off-map queries have status rows.
    """
    out = Path(output_dir)
    to_map, _ = make_transformers(manifest["crs"])
    index = TileIndex(manifest["tiles"])
    fields = ["filename", "grid_id", "tile_path", "footprint_coverage",
              "valid_footprint_coverage", "is_positive", "is_primary",
              "contains_uav_position", "in_candidates", "positive_count",
              "candidate_positive_count", "label_status", "footprint_model"]
    summary = dict(images=len(metadata), footprint_failures=0, images_without_positives=0,
                   images_without_candidate_positives=0, images_with_no_ground_truth_tiles=0)
    with (out/"ground_truth.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in metadata.itertuples(index=False):
            point = Point(*to_map.transform(row.lon_gtruth, row.lat_gtruth))
            point_ids = set(index.intersecting(point))
            try:
                footprint = estimate_footprint(row, to_map, width, height)
                ids = sorted(set(index.intersecting(footprint)) | point_ids)
                status = "ok"
            except ValueError as exc:
                footprint = None
                ids = sorted(point_ids)
                status = f"invalid_footprint: {exc}"
                summary["footprint_failures"] += 1
            records = []
            for i in ids:
                tile = manifest["tiles"][i]
                geometric = (footprint.intersection(index.geometries[i]).area / footprint.area
                             if footprint is not None else None)
                if geometric == 0 and i not in point_ids:
                    continue
                coverage = (valid_footprint_coverage(footprint, out/tile["tile_path"])
                            if footprint is not None and geometric > 0 else
                            (0.0 if footprint is not None else None))
                records.append(dict(filename=row.filename, grid_id=tile["grid_id"],
                                    tile_path=tile["tile_path"], footprint_coverage=geometric,
                                    valid_footprint_coverage=coverage,
                                    is_positive=coverage is not None and coverage >= positive_threshold,
                                    is_primary=False, contains_uav_position=i in point_ids,
                                    in_candidates=tile["grid_id"] in candidate_sets[row.filename]))
            eligible = [r for r in records if r["valid_footprint_coverage"] is not None
                        and r["valid_footprint_coverage"] > 0]
            if eligible:
                # Sorted input makes ties deterministic.
                max(eligible, key=lambda r: r["valid_footprint_coverage"])["is_primary"] = True
            positives = sum(r["is_positive"] for r in records)
            candidate_positives = sum(r["is_positive"] and r["in_candidates"] for r in records)
            summary["images_without_positives"] += int(positives == 0)
            summary["images_without_candidate_positives"] += int(candidate_positives == 0)
            if footprint is not None and positives == 0:
                status = "no_positive_at_threshold"
            if not records:
                records = [dict(filename=row.filename)]
                summary["images_with_no_ground_truth_tiles"] += 1
                if footprint is not None:
                    status = "outside_reference"
            for record in records:
                writer.writerow(dict(record, positive_count=positives,
                                     candidate_positive_count=candidate_positives,
                                     label_status=status,
                                     footprint_model="flat_ground_at_takeoff_elevation"))
    return summary
