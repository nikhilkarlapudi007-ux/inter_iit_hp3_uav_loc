"""Coordinate, camera-footprint, and spatial-index helpers. No raster I/O here."""
import hashlib
import math
import numpy as np
import pandas as pd
from pyproj import CRS, Geod, Transformer
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree

GEOD = Geod(ellps="WGS84")


def load_metadata(path):
    """Read and validate metadata without changing the original CSV or row order."""
    df = pd.read_csv(path)
    required = ["filename", "lat_gtruth", "lon_gtruth", "alt", "yaw", "pitch", "roll",
                "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2",
                "cam_k3", "cam_p1", "cam_p2"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    if df.empty or df.filename.isna().any() or df.filename.duplicated().any():
        raise ValueError("Metadata must have nonempty, unique filenames and at least one row")
    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Nonfinite values in {col}")
    if not df.lat_gtruth.between(-90, 90).all() or not df.lon_gtruth.between(-180, 180).all():
        raise ValueError("Ground-truth latitude/longitude out of range")
    if (df[["alt", "cam_fx", "cam_fy"]] <= 0).any().any():
        raise ValueError("Altitude and focal lengths must be positive")
    return df


def make_transformers(crs):
    """Return WGS84-to-map and map-to-WGS84 transformers with longitude first."""
    return (Transformer.from_crs(4326, crs, always_xy=True),
            Transformer.from_crs(crs, 4326, always_xy=True))


def choose_utm(lon, lat):
    """Choose a local metre-based UTM CRS from the reference-map centre."""
    if not -80 <= lat <= 84:
        raise ValueError("Automatic UTM only supports latitudes -80..84; set --crs")
    zone = min(60, max(1, int((lon + 180) // 6) + 1))
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def validate_metric_crs(crs):
    """Reject geographic and non-metre CRSs so patch dimensions remain metres."""
    crs = CRS.from_user_input(crs)
    if not crs.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-9
                                   for a in crs.axis_info[:2]):
        raise ValueError("Target CRS must be a locally suitable projected CRS in metres")
    return crs


def body_to_ned(yaw, pitch, roll):
    """Build aerospace Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in degrees."""
    y, p, r = np.deg2rad([yaw, pitch, roll])
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def undistort_normalized(points, row, iterations=40):
    """Invert Brown-Conrady distortion with vectorized Newton iterations.

    Input: pixel coordinates; output: normalized undistorted camera coordinates.
    Rejects a nonconvergent inversion rather than inventing footprint labels.
    """
    target = (np.asarray(points, float) - [row.cam_cx, row.cam_cy]) / [row.cam_fx, row.cam_fy]
    x, y = target[:, 0].copy(), target[:, 1].copy()
    k1, k2, k3, p1, p2 = (getattr(row, k) for k in
                           ["cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"])
    for _ in range(iterations):
        r2 = x*x + y*y
        radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
        ex = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x) - target[:, 0]
        ey = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y - target[:, 1]
        if np.max(np.hypot(ex, ey)) < 1e-10:
            return np.column_stack([x, y])
        dr = 2*(k1 + 2*k2*r2 + 3*k3*r2*r2)
        a = radial + x*x*dr + 2*p1*y + 6*p2*x
        b = x*y*dr + 2*p1*x + 2*p2*y
        d = radial + y*y*dr + 6*p1*y + 2*p2*x
        det = a*d - b*b
        if np.any(np.abs(det) < 1e-12):
            break
        x -= (d*ex - b*ey) / det
        y -= (a*ey - b*ex) / det
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            break
    raise ValueError("Lens-distortion inversion did not converge")


def estimate_footprint(row, to_map, width=320, height=256, edge_samples=25):
    """Estimate the visible footprint using intrinsics, distortion and attitude.

    Uses a horizontal ground plane with height below camera equal to row.alt.
    This is a flat-at-takeoff-elevation approximation, NOT a measured footprint.
    The alt_takeoff_pt_dem field is deliberately not interpreted as local AGL.
    Samples all image edges because distortion can make their projections curved.
    """
    xs, ys = np.linspace(0, width-1, edge_samples), np.linspace(0, height-1, edge_samples)
    pixels = np.vstack([np.column_stack([xs, np.zeros_like(xs)]),
                        np.column_stack([np.full_like(ys, width-1), ys]),
                        np.column_stack([xs[::-1], np.full_like(xs, height-1)]),
                        np.column_stack([np.zeros_like(ys), ys[::-1]])])
    normalized = undistort_normalized(pixels, row)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    # Camera right -> body left; camera down -> body front; optical axis -> body down.
    mount = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    ned = rays @ (body_to_ned(row.yaw, row.pitch, row.roll) @ mount).T
    if np.any(ned[:, 2] <= 1e-5):
        raise ValueError("Image includes rays at/above horizon; flat footprint is unbounded")
    offsets = ned[:, :2] * (row.alt / ned[:, 2, None])
    bearings = np.rad2deg(np.arctan2(offsets[:, 1], offsets[:, 0]))
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    lon, lat, _ = GEOD.fwd(np.full(len(rays), row.lon_gtruth),
                            np.full(len(rays), row.lat_gtruth), bearings, distances)
    x, y = to_map.transform(lon, lat)
    footprint = Polygon(np.column_stack([x, y]))
    if not footprint.is_valid or footprint.area <= 0:
        raise ValueError("Invalid projected footprint")
    return footprint


def noisy_location(lon, lat, filename, seed, radius_m=5000):
    """Sample a reproducible isotropic offset, uniform in local disk area.

    Each filename gets an independent deterministic random stream, so reordering
    metadata does not change its offset. Geod.fwd applies distance on WGS84.
    r=R*sqrt(U) is the local planar-area model used for a 5 km disk.
    """
    digest = hashlib.sha256(f"{seed}:{filename}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    radius, bearing = radius_m*np.sqrt(rng.random()), 360*rng.random()
    approx_lon, approx_lat, _ = GEOD.fwd(lon, lat, bearing, radius)
    return approx_lon, approx_lat, radius, bearing


class TileIndex:
    """Spatial index of full patch rectangles; tile rows retain their original order."""
    def __init__(self, tiles):
        """Create an STRtree from tile-manifest records (requires Shapely >=2)."""
        self.tiles = tiles
        self.geometries = [box(*t["bounds"]) for t in tiles]
        self.tree = STRtree(self.geometries)

    def intersecting(self, geometry):
        """Return deterministic indices of rectangles intersecting a geometry."""
        return sorted(map(int, self.tree.query(geometry, predicate="intersects")))


def candidate_indices(index, lon, lat, to_map, radius_m=5000, margin_m=0):
    """Find patches intersecting a geodesic search disk, without using truth.

    A circumscribed 720-sided polygon plus 1 m numerical tolerance avoids small
    boundary losses from approximating a circle. Distances are not centre filters.
    margin_m is a fixed optional scene-context expansion, zero by default.
    """
    n = 720
    radius = (radius_m + margin_m + 1.0) / math.cos(math.pi/n)
    angles = np.linspace(0, 360, n, endpoint=False)
    lons, lats, _ = GEOD.fwd(np.full(n, lon), np.full(n, lat), angles, np.full(n, radius))
    x, y = to_map.transform(lons, lats)
    return index.intersecting(Polygon(np.column_stack([x, y])))
