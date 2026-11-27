"""
Camera pose from the verifier's matches (docs/POKHRAN_ANALYSIS.md, experiment E1).

satwarp's fit is a similarity in ground metres (translation, scale, rotation about the nadir): it
absorbs a yaw and an altitude error but trusts the metadata pitch and roll.  A tilt error d shifts
the nadir by about altitude * tan(d): 0.7 deg at 1250 m is 15 m.  Here the same matches are fitted
with the camera model itself, parameters (nadir E, nadir N, altitude scale, d_yaw, d_pitch, d_roll),
by robust least squares on the ground-plane residuals.  The tilt can be free or tied to the
metadata by a Gaussian prior (sigma_ang_deg); sigma_ang_deg -> 0 reproduces the similarity fit.

Uses one image's own matches only (no information from other images, no dataset constants).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional

import numpy as np

from src.geoloc.geometry import CameraFrame, pixel_to_ground_homography


def _grid_rotation(gamma_deg: float) -> np.ndarray:
    a = math.radians(gamma_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ground(cam: CameraFrame, gamma_deg: float, px: np.ndarray, d_yaw: float, d_pitch: float, d_roll: float,
            scale: float) -> np.ndarray:
    """Undistorted pixels -> grid (E, N) metres relative to the nadir, for a perturbed camera."""
    c = copy.copy(cam)
    c.yaw, c.pitch, c.roll = cam.yaw + d_yaw, cam.pitch + d_pitch, cam.roll + d_roll
    H = _grid_rotation(gamma_deg) @ pixel_to_ground_homography(c, alt_scale=scale)
    g = np.c_[px, np.ones(len(px))] @ H.T
    w = g[:, 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return g[:, :2] / w


def fit_pose(cam: CameraFrame, gamma_deg: float, px: np.ndarray, ground: np.ndarray,
             sigma_ang_deg: Optional[float] = None, sigma_px: float = 1.0,
             init: Optional[Dict[str, float]] = None) -> Optional[Dict[str, Any]]:
    """Fit the nadir position (relative to the origin of ``ground``) and the pose corrections.

    px      (N, 2) undistorted thermal pixels
    ground  (N, 2) matched ground points, grid (E, N) metres, any local origin
    sigma_ang_deg  None = pitch / roll free; a number = Gaussian prior on d_pitch, d_roll (deg);
                   0 = tilt fixed (the similarity model)
    sigma_px       matching noise in thermal pixels (sets the weight of the prior against the data)
    Returns dict(tE, tN, scale, d_yaw, d_pitch, d_roll, rmse_m, n) or None.
    """
    from scipy.optimize import least_squares

    px = np.asarray(px, float); ground = np.asarray(ground, float)
    n = len(px)
    fixed_tilt = sigma_ang_deg is not None and sigma_ang_deg <= 1e-9
    if n < (4 if fixed_tilt else 8):
        return None
    sig_g = max(sigma_px * max(cam.alt, 1.0) / cam.fx, 1e-3)        # one pixel on the ground (m)
    i0 = dict(tE=0.0, tN=0.0, scale=1.0, d_yaw=0.0)
    i0.update(init or {})

    def unpack(p):
        if fixed_tilt:
            return p[0], p[1], math.exp(p[2]), p[3], 0.0, 0.0
        return p[0], p[1], math.exp(p[2]), p[3], p[4], p[5]

    def res(p):
        tE, tN, s, dy, dp, dr = unpack(p)
        g = _ground(cam, gamma_deg, px, dy, dp, dr, s)
        r = ((g + (tE, tN)) - ground).ravel() / sig_g
        if not fixed_tilt and sigma_ang_deg is not None:
            r = np.r_[r, dp / sigma_ang_deg, dr / sigma_ang_deg]
        return r

    p0 = [i0["tE"], i0["tN"], math.log(max(i0["scale"], 1e-3)), i0["d_yaw"]] + ([] if fixed_tilt else [0.0, 0.0])
    xs = [sig_g * 5, sig_g * 5, 0.02, 1.0] + ([] if fixed_tilt else [0.5, 0.5])
    try:
        sol = least_squares(res, p0, loss="soft_l1", f_scale=2.0, x_scale=xs, max_nfev=60)
    except Exception:       # noqa: BLE001  (diagnostics must never break the localiser)
        return None
    tE, tN, s, dy, dp, dr = unpack(sol.x)
    g = _ground(cam, gamma_deg, px, dy, dp, dr, s) + (tE, tN)
    err = np.linalg.norm(g - ground, axis=1)
    if not np.all(np.isfinite([tE, tN, s, dy, dp, dr])):
        return None
    return dict(tE=float(tE), tN=float(tN), scale=float(s), d_yaw=float(dy), d_pitch=float(dp), d_roll=float(dr),
                rmse_m=float(np.sqrt(np.mean(err ** 2))), n=int(n))


# variants recorded by the verifier: name -> (which matches, tilt prior in degrees)
VARIANTS = {
    "sim_in": ("in", 0.0),        # tilt fixed on the RANSAC inliers: must agree with the current answer
    "free_in": ("in", None), "p2_in": ("in", 2.0), "p1_in": ("in", 1.0), "p05_in": ("in", 0.5),
    "free_w": ("wide", None), "p2_w": ("wide", 2.0), "p1_w": ("wide", 1.0), "p05_w": ("wide", 0.5),
}


def warm_up() -> None:
    """Import scipy.optimize and run one tiny fit at start-up, so the first frame does not pay ~3 s for it."""
    from scipy.optimize import least_squares  # noqa: F401
    cam = CameraFrame.from_metadata(dict(alt=300.0, cam_fx=200.0, cam_fy=200.0, cam_cx=160.0, cam_cy=128.0))
    px = np.array([[20, 20], [300, 20], [300, 230], [20, 230], [160, 128], [80, 60], [240, 60], [80, 200], [240, 200]], float)
    fit_pose(cam, 0.0, px, _ground(cam, 0.0, px, 0.0, 0.0, 0.0, 1.0), sigma_ang_deg=0.5)


def record_variants(cam: CameraFrame, gamma_deg: float, px: np.ndarray, ground: np.ndarray, inl: np.ndarray,
                    A: np.ndarray, thr_m: float, cx: float, cy: float, only=None) -> Dict[str, float]:
    """All VARIANTS for one fit. ``ground`` is relative to the candidate (cx, cy); ``A`` is the 2x3
    similarity found by RANSAC (ground_thermal -> ground_render); ``inl`` its inlier mask.
    'wide' = every match within 3 x the RANSAC threshold of that similarity (tilt-distorted true
    matches near the frame edge fall just outside the inlier band)."""
    out: Dict[str, float] = {}
    g0 = _ground(cam, gamma_deg, px, 0.0, 0.0, 0.0, 1.0)
    r = np.linalg.norm(g0 @ A[:, :2].T + A[:, 2] - ground, axis=1)
    wide = r <= 3.0 * thr_m
    s0 = float(math.hypot(A[0, 0], A[1, 0]))
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    init = dict(tE=float(A[0, 2]), tN=float(A[1, 2]), scale=s0, d_yaw=-rot)
    out["n_in"], out["n_wide"] = float(inl.sum()), float(wide.sum())
    for name, (which, sig) in VARIANTS.items():
        if only and name not in only:
            continue
        m = inl if which == "in" else wide
        f = fit_pose(cam, gamma_deg, px[m], ground[m], sigma_ang_deg=sig, init=init)
        if f is None:
            continue
        out[f"{name}_x"], out[f"{name}_y"] = cx + f["tE"], cy + f["tN"]
        if name in ("free_w", "p1_w", "free_in"):
            out[f"{name}_dpitch"], out[f"{name}_droll"] = f["d_pitch"], f["d_roll"]
            out[f"{name}_dyaw"], out[f"{name}_scale"], out[f"{name}_rmse"] = f["d_yaw"], f["scale"], f["rmse_m"]
    return out
