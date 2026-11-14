"""Unit tests for the dense geo-localisation core (no dataset required)."""

import math

import numpy as np

from src.geoloc.features import cfog
from src.geoloc.geometry import CameraFrame, orthorectify, pixel_to_ground_homography
from src.geoloc.matcher import MapSpectrum, correlate, fast_shape, peak_stats
from src.scoring import points_for, sigma_for


def _cam(**kw):
    base = dict(alt=100.0, yaw=0.0, pitch=0.0, roll=0.0, fx=200.0, fy=200.0, cx=160.0, cy=128.0,
                dist=np.zeros(5))
    base.update(kw)
    return CameraFrame(**base)


def _ground(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]  # (E, N)


def test_level_flight_principal_point_is_nadir():
    e, n = _ground(pixel_to_ground_homography(_cam()), 160, 128)
    assert abs(e) < 1e-9 and abs(n) < 1e-9


def test_mount_orientation_heading_north():
    # yaw=0 (north): image down = UAV front = north; image right = UAV left = west
    H = pixel_to_ground_homography(_cam())
    e, n = _ground(H, 160, 228)  # below centre
    assert n > 0 and abs(e) < 1e-6
    e, n = _ground(H, 260, 128)  # right of centre
    assert e < 0 and abs(n) < 1e-6


def test_mount_orientation_heading_east():
    # yaw=90 (east): image down -> east
    e, n = _ground(pixel_to_ground_homography(_cam(yaw=90.0)), 160, 228)
    assert e > 0 and abs(n) < 1e-6


def test_pitch_shifts_footprint_forward():
    # nose up 10 deg (pitch +10): the belly-mounted camera now looks forward (north)
    e, n = _ground(pixel_to_ground_homography(_cam(pitch=10.0)), 160, 128)
    assert n > 0 and abs(n - 100 * math.tan(math.radians(10))) < 1e-6


def test_ortho_nadir_pixel_and_scale():
    img = np.random.default_rng(0).random((256, 320)).astype(np.float32)
    o, m, nadir = orthorectify(img, _cam(), gsd_out=0.5)
    # heading north: image x (160 m) runs E-W, image y (128 m) runs N-S
    assert abs(o.shape[1] - 321) <= 2 and abs(o.shape[0] - 257) <= 2
    assert abs(nadir[0] - o.shape[1] / 2) < 2 and abs(nadir[1] - o.shape[0] / 2) < 2


def test_cfog_correlation_finds_shift_under_polarity_inversion():
    rng = np.random.default_rng(1)
    import cv2
    big = cv2.GaussianBlur(rng.random((300, 300)).astype(np.float32), (0, 0), 3)
    tpl = 1.0 - big[100:160, 120:200]  # inverted contrast, like thermal vs optical
    mf, mv = cfog(big, np.ones_like(big, np.uint8), erode_px=0)
    tf, tv = cfog(tpl, np.ones_like(tpl, np.uint8))
    ms = MapSpectrum(mf, mv, fast_shape(*mf.shape[1:]))
    cr = correlate(ms, tf, tv)
    r, c, *_ = peak_stats(cr.score, None, 5)
    assert (r, c) == (100, 120)


def test_scoring():
    s = sigma_for(1000, 100 / (17.0 / 3) * 10 / 10)  # arbitrary fx
    assert s > 8
    assert points_for(1.0) == 10 and points_for(1.5) == 6 and points_for(3) == 3
    assert points_for(8.0) == 0 and points_for(8.01) == -20
