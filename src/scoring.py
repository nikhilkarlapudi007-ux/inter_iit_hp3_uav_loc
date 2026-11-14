"""Official scoring helpers (shared by evaluation, benchmarking and calibration)."""

from __future__ import annotations

import math

from pyproj import Geod

_GEOD = Geod(ellps="WGS84")


def geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    _, _, d = _GEOD.inv(lon1, lat1, lon2, lat2)
    return float(d)


def sigma_for(alt: float, fx: float) -> float:
    gsd = max(float(alt), 100.0) / float(fx)
    return math.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)


def points_for(ratio: float) -> float:
    """Points for an *answered* image given error / sigma (boundary takes the better range)."""
    if ratio != ratio:  # NaN
        return 0.0
    if ratio <= 1.0:
        return 10.0
    if ratio <= 2.0:
        return 6.0
    if ratio <= 4.0:
        return 3.0
    if ratio <= 8.0:
        return 0.0
    return -20.0
