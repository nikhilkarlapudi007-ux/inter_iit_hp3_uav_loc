"""
Camera / attitude geometry.

Conventions (from the problem statement)
----------------------------------------
* Attitude is body(FRD) -> world(NED), R = Rz(yaw) . Ry(pitch) . Rx(roll).
* Camera is nadir, rotated -90 deg about its optical axis:
  image right = UAV left (-y_body), image down = UAV front (+x_body),
  optical axis = body down (+z_body).
* Ground truth = UAV GPS position, i.e. the ground point straight below the
  UAV (the *nadir*), which in general is NOT the image centre.

We work in a local metric frame (E, N) centred on the UAV nadir point and
build a homography that maps undistorted image pixels to that ground frame,
assuming locally flat terrain at ``alt`` metres below the camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np

# Camera axes expressed in body (FRD) axes, as columns: x_c=-y_b, y_c=x_b, z_c=z_b
R_BODY_FROM_CAM = np.array([[0.0, 1.0, 0.0],
                            [-1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0]])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class CameraFrame:
    """All per-image metadata needed for the geometry."""

    alt: float
    yaw: float
    pitch: float
    roll: float
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray  # (k1, k2, p1, p2, k3)

    @classmethod
    def from_metadata(cls, m: Dict[str, Any], defaults: Dict[str, float] | None = None) -> "CameraFrame":
        d = dict(defaults or {})
        d.update({k: v for k, v in m.items() if v is not None})

        def g(*keys, default=0.0):
            for k in keys:
                if k in d:
                    try:
                        v = float(d[k])
                        if not math.isnan(v):
                            return v
                    except (TypeError, ValueError):
                        pass
            return default

        return cls(
            alt=g("alt", default=100.0),
            yaw=g("yaw"), pitch=g("pitch"), roll=g("roll"),
            fx=g("cam_fx", "fx", default=200.0),
            fy=g("cam_fy", "fy", default=200.0),
            cx=g("cam_cx", "cx", default=160.0),
            cy=g("cam_cy", "cy", default=128.0),
            dist=np.array([g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3")], dtype=np.float64),
        )

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def gsd(self) -> float:
        """Nominal GSD as used by the official scoring (h >= 100 m)."""
        return max(self.alt, 100.0) / self.fx


def pixel_to_ground_homography(
    cam: CameraFrame,
    yaw_offset_deg: float = 0.0,
    alt_scale: float = 1.0,
) -> np.ndarray:
    """
    3x3 homography mapping undistorted pixel (u, v, 1) -> ground (E, N, 1) in
    metres relative to the UAV nadir point (East right, North up).
    """
    R = (_rz(math.radians(cam.yaw + yaw_offset_deg))
         @ _ry(math.radians(cam.pitch))
         @ _rx(math.radians(cam.roll)))
    M = R @ R_BODY_FROM_CAM @ np.linalg.inv(cam.K)  # pixel -> NED ray
    h = max(cam.alt, 1.0) * alt_scale
    # NED ray (n, e, d) hits ground at t = h / d  ->  N = h n/d, E = h e/d
    return np.vstack([h * M[1], h * M[0], M[2]])


def nadir_ray_ok(cam: CameraFrame) -> bool:
    """True if all four image corners look below the horizon (sane attitude)."""
    Hg = pixel_to_ground_homography(cam)
    w, h = 2 * cam.cx, 2 * cam.cy
    for u, v in [(0, 0), (w, 0), (0, h), (w, h)]:
        p = Hg @ np.array([u, v, 1.0])
        if p[2] <= 1e-6:
            return False
    return True


def undistort(img: np.ndarray, cam: CameraFrame) -> np.ndarray:
    if not np.any(cam.dist):
        return img
    return cv2.undistort(img, cam.K, cam.dist)


def orthorectify(
    img: np.ndarray,
    cam: CameraFrame,
    gsd_out: float,
    yaw_offset_deg: float = 0.0,
    alt_scale: float = 1.0,
    rot_extra_deg: float = 0.0,
    max_extent_m: float = 1e9,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """
    Warp an (already undistorted) image to a north-up ground grid of
    ``gsd_out`` metres / pixel.

    ``rot_extra_deg`` rotates the *ground* frame (used for grid convergence of
    the map projection: positive = map grid north is clockwise of true north).

    Returns
    -------
    ortho : warped image (float32)
    mask  : uint8 validity mask (255 = valid)
    nadir_px : (col, row) of the UAV nadir point in ``ortho``
    """
    Hg = pixel_to_ground_homography(cam, yaw_offset_deg, alt_scale)
    if abs(rot_extra_deg) > 1e-9:
        a = math.radians(rot_extra_deg)
        # true (E,N) -> grid (E',N'): rotate by -a (grid north is rotated by +a clockwise)
        c, s = math.cos(a), math.sin(a)
        Rg = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Hg = Rg @ Hg
    h_img, w_img = img.shape[:2]
    corners = np.array([[0, 0, 1], [w_img, 0, 1], [0, h_img, 1], [w_img, h_img, 1]], dtype=np.float64).T
    g = Hg @ corners
    if np.any(g[2] <= 1e-6):
        raise ValueError("camera looks above horizon")
    E, N = g[0] / g[2], g[1] / g[2]
    lim = max_extent_m
    E = np.clip(E, -lim, lim)
    N = np.clip(N, -lim, lim)
    e0, e1, n0, n1 = E.min(), E.max(), N.min(), N.max()
    W = int(math.ceil((e1 - e0) / gsd_out)) + 1
    Ht = int(math.ceil((n1 - n0) / gsd_out)) + 1
    # ground -> out pixel: col = (E - e0)/g, row = (n1 - N)/g
    T = np.array([[1 / gsd_out, 0, -e0 / gsd_out], [0, -1 / gsd_out, n1 / gsd_out], [0, 0, 1]])
    H = T @ Hg
    src = img.astype(np.float32)
    interp = cv2.INTER_AREA if gsd_out > 1.5 * cam.gsd else cv2.INTER_LINEAR
    ortho = cv2.warpPerspective(src, H, (W, Ht), flags=interp | 0, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if interp == cv2.INTER_AREA:
        # warpPerspective ignores INTER_AREA for strong minification; pre-blur instead
        k = gsd_out / max(cam.gsd, 1e-6)
        if k > 1.5:
            blurred = cv2.GaussianBlur(src, (0, 0), 0.5 * k)
            ortho = cv2.warpPerspective(blurred, H, (W, Ht), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full((h_img, w_img), 255, np.uint8), H, (W, Ht),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    nadir_px = (-e0 / gsd_out, n1 / gsd_out)
    return ortho, mask, nadir_px


def to_uint8_robust(img: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """16-bit / float -> uint8 with percentile stretch."""
    if img.ndim == 3:
        img = img[..., 0] if img.shape[2] == 1 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = img.astype(np.float32)
    lo, hi = np.percentile(f, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros(f.shape, np.uint8)
    return np.clip((f - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
