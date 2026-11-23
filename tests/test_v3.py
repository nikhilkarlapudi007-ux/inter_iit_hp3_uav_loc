"""Unit tests for the final-phase (v3) additions: cache / pyramid level selection, Swin
re-ranking helpers, gate clamping and mosaic overviews.  No dataset or GPU required."""

import json
import math

import numpy as np
import pytest

from src.geoloc.localizer import load_confidence_model, pick_cache_resolution
from src.geoloc.lg_localizer import _logistic
from src.geoloc.satwarp import SatWarp, pyramid_factor
from src.geoloc.swin_coarse import SwinCoarse


def _find_peaks_reference(score, n, excl):
    """The original pairwise implementation (kept as the oracle for the raster version)."""
    import cv2
    s = np.where(np.isfinite(score), score, -1e9).astype(np.float32)
    k = 2 * max(1, excl) + 1
    mx = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cand = np.argwhere((s >= mx) & (s > -1e8))
    vals = s[cand[:, 0], cand[:, 1]]
    out = []
    for i in np.argsort(-vals, kind="stable"):
        r, c = int(cand[i, 0]), int(cand[i, 1])
        if all(max(abs(r - r2), abs(c - c2)) > excl for r2, c2, _ in out):
            out.append((r, c, float(vals[i])))
            if len(out) >= n:
                break
    return out


def test_find_peaks_matches_pairwise_reference_and_is_fast_on_plateaus():
    import time
    from src.geoloc.matcher import find_peaks
    rng = np.random.default_rng(3)
    score = rng.normal(size=(300, 300)).astype(np.float32)
    score[:, :60] = -np.inf                              # masked disc border
    score[200:, 200:] = 0.0                              # no-coverage plateau (every pixel a "maximum")
    for n, excl in ((5, 3), (60, 7), (300, 12)):
        got, ref = find_peaks(score, n, excl), _find_peaks_reference(score, n, excl)
        assert [(r, c) for r, c, _ in got] == [(r, c) for r, c, _ in ref]
        for i, a in enumerate(got):
            for b in got[i + 1:]:
                assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) > excl
    big = np.zeros((2800, 2800), np.float32)             # worst case: one flat plateau, 300 peaks wanted
    big[:50, :50] = rng.random((50, 50))
    t = time.perf_counter()
    assert len(find_peaks(big, 300, 60)) >= 1
    assert time.perf_counter() - t < 5.0


def _fit(rank, inliers, x, y, geom_ok=True):
    return dict(rank=rank, inliers=inliers, geom_ok=geom_ok, x=x, y=y, source="dense", scale=1.0, rot=0.0,
                rmse=1.0, spread=10.0, matches=inliers + 5)


def test_satwarp_decide_averages_agreeing_fits_and_finds_rival():
    sigma = 8.1
    fits = [_fit(0, 80, 1000.0, 2000.0), _fit(1, 60, 1004.0, 2003.0),     # agree (within 25 m)
            _fit(2, 30, 1500.0, 2000.0),                                   # rival, far away
            _fit(3, 90, 3000.0, 3000.0, geom_ok=False)]                    # ignored: bad geometry
    d = SatWarp._decide(fits, sigma)
    assert d["inliers"] == 80 and d["rival"] == 30 and d["n_agree"] == 2 and d["best_rank"] == 0
    assert abs(d["x"] - (80 * 1000.0 + 60 * 1004.0) / 140) < 1e-6
    assert SatWarp._decide([_fit(0, 50, 0.0, 0.0, geom_ok=False)], sigma) is None
    assert SatWarp._decide([], sigma) is None


def test_pick_cache_resolution_prefers_nearest_cache_within_tolerance():
    caches = [2.0, 4.0, 8.0, 16.0]
    assert pick_cache_resolution(2.0, caches) == 2.0          # 100-350 m: the 2 m cache (unchanged)
    assert pick_cache_resolution(2.4, caches) == 2.0          # template <= 25 % larger: still 2 m
    assert pick_cache_resolution(3.43, caches) == 4.0         # ~600 m: 4 m cache
    assert pick_cache_resolution(5.7, caches) in (4.0, 8.0)   # ~1000 m: nearest in log space
    assert pick_cache_resolution(17.0, caches) == 16.0        # ~3000 m
    assert pick_cache_resolution(40.0, caches) is None        # beyond the caches: compute on the fly
    assert pick_cache_resolution(1.0, caches) is None         # finer than every cache: compute
    assert pick_cache_resolution(2.0, []) is None


def test_pyramid_factor_keeps_two_source_pixels_per_thermal_pixel():
    res = 0.5
    for alt in (100, 200, 350):
        assert pyramid_factor(alt / 200.0, res) == 1
    assert pyramid_factor(1000 / 200.0, res) == 4        # 5 m GSD -> 2 m source
    assert pyramid_factor(3000 / 200.0, res) == 8        # 15 m GSD -> 4 m source
    for alt in (100, 600, 1000, 2000, 3000):
        f = pyramid_factor(alt / 200.0, res)
        assert res * f <= (alt / 200.0) / 2.0 or f == 1
        assert f & (f - 1) == 0                            # power of two (overview factors)


def _qs():
    g = np.arange(0.0, 1000.0, 75.0)
    nx, ny = np.meshgrid(g, g)
    nx, ny = nx.ravel(), ny.ravel()
    sims = np.exp(-((nx - 500) ** 2 + (ny - 500) ** 2) / (2 * 150.0 ** 2)).astype(np.float32)
    return dict(side=150, nx=nx, ny=ny, sims=sims)


def test_point_sims_takes_best_window_near_each_point():
    qs = _qs()
    s = SwinCoarse.point_sims(qs, [(500.0, 500.0), (0.0, 0.0), (5000.0, 5000.0)], 75.0)
    assert s[0] > 0.9 and s[1] < 0.01 and math.isnan(s[2])
    assert SwinCoarse.point_sims(dict(side=150, nx=np.zeros(0), ny=np.zeros(0), sims=np.zeros(0)),
                                 [(0.0, 0.0)], 75.0).tolist()[0] != 0.0   # NaN, not a fake score


def test_rank_windows_from_applies_nms_and_k():
    out = SwinCoarse.rank_windows_from(_qs(), 5, 200.0)
    assert len(out) == 5 and out[0]["source"] == "swin"
    assert abs(out[0]["x"] - 500) <= 40 and abs(out[0]["y"] - 500) <= 40
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            assert math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 200.0
    assert all(out[i]["score"] >= out[i + 1]["score"] for i in range(len(out) - 1))


def _gate_model():
    return {"features": ["a", "log_alt"], "coef": [1.0, 1.0], "intercept": 0.0, "mean": [0.0, 5.0],
            "std": [1.0, 0.5], "threshold": 0.5, "range": [[-1.0, 4.6], [1.0, 5.9]], "z_clip": 5.0}


def test_logistic_gate_clamps_features_to_fitted_range():
    m = _gate_model()
    inside = _logistic(m, {"a": 0.5, "log_alt": 5.9})
    above = _logistic(m, {"a": 0.5, "log_alt": math.log(3000.0)})   # 3000 m: outside the dev range
    assert above == pytest.approx(inside)                             # no extrapolation
    assert _logistic(m, {"a": 50.0, "log_alt": 5.0}) == pytest.approx(_logistic(m, {"a": 1.0, "log_alt": 5.0}))
    m.pop("range")
    # without a stored range only the z-clip applies (5 std): a = 100 is clamped to z = 5
    assert _logistic(m, {"a": 100.0, "log_alt": 5.0}) == pytest.approx(1 / (1 + math.exp(-5.0)))


def test_load_confidence_model_clamps(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(_gate_model()))
    fn = load_confidence_model(str(p))
    assert fn({"a": 0.0, "log_alt": 8.0}) == pytest.approx(fn({"a": 0.0, "log_alt": 5.9}))
    assert fn({"a": 0.0, "log_alt": 5.0}) == pytest.approx(0.5)


def test_build_overviews_and_decimated_read(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from src.geoloc.refmap import build_overviews

    rng = np.random.default_rng(0)
    a = rng.integers(1, 255, size=(256, 256), dtype=np.uint8)
    path = tmp_path / "m.tif"
    with rasterio.open(path, "w", driver="GTiff", width=256, height=256, count=1, dtype="uint8",
                       crs="EPSG:32643", transform=from_origin(0, 256, 1.0, 1.0), tiled=True,
                       blockxsize=128, blockysize=128) as ds:
        ds.write(a, 1)
    assert build_overviews(path, factors=(2, 4)) == [2, 4]
    assert build_overviews(path, factors=(2, 4)) == [2, 4]          # idempotent
    with rasterio.open(path) as ds:
        assert ds.overviews(1) == [2, 4]
        full = ds.read(1)
        dec = ds.read(1, out_shape=(64, 64), resampling=Resampling.average).astype(float)
    assert np.array_equal(full, a)                                   # full-resolution read unchanged
    ref = a.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    assert np.abs(dec - ref).max() <= 1.0                            # overview = block average (uint8)


def test_coarse_search_uses_low_yaw_offsets_only_below_low_footprint(monkeypatch):
    from types import SimpleNamespace
    from src.geoloc.localizer import DenseLocalizer, LocalizerConfig
    cfg = LocalizerConfig(coarse_yaw_offsets=(0.0,), coarse_yaw_offsets_low=(-2.0, 0.0, 2.0),
                          n_coarse_peaks=60, n_coarse_peaks_low=300, low_footprint_m=600.0)
    loc = DenseLocalizer(SimpleNamespace(), cfg)          # fake map: snapping is off, so it is never touched
    seen = {}
    monkeypatch.setattr(loc, "_templates", lambda img, cam, res, gamma, yaw, scales, n, desc="cfog": seen.update(yaw=tuple(yaw)) or [])
    monkeypatch.setattr(loc, "_search", lambda temps, cres, x0, y0, radius, n_peaks, n_orient, desc="cfog": seen.update(n=n_peaks) or ([], {}))
    cam_low = SimpleNamespace(cx=320.0, alt=150.0, fx=200.0)    # footprint 2 * 320 * 150 / 200 = 480 m
    loc.coarse_search(None, cam_low, 0.0, 0.0, 0.0)
    assert seen["yaw"] == (-2.0, 0.0, 2.0) and seen["n"] == 300
    cam_high = SimpleNamespace(cx=320.0, alt=300.0, fx=200.0)   # footprint 960 m: v3 behaviour
    loc.coarse_search(None, cam_high, 0.0, 0.0, 0.0)
    assert seen["yaw"] == (0.0,) and seen["n"] == 60
    # a separate, smaller footprint threshold for the yaw hypotheses: 480 m frame keeps 300 peaks but no yaw
    loc.cfg = LocalizerConfig(coarse_yaw_offsets=(0.0,), coarse_yaw_offsets_low=(-4.0, 0.0, 4.0),
                              n_coarse_peaks_low=300, low_footprint_m=600.0, coarse_yaw_footprint_m=320.0)
    loc.coarse_search(None, cam_low, 0.0, 0.0, 0.0)
    assert seen["yaw"] == (0.0,) and seen["n"] == 300
    loc.coarse_search(None, SimpleNamespace(cx=320.0, alt=90.0, fx=200.0), 0.0, 0.0, 0.0)   # 288 m
    assert seen["yaw"] == (-4.0, 0.0, 4.0) and seen["n"] == 300
    loc.cfg = LocalizerConfig(coarse_yaw_offsets=(0.0,), n_coarse_peaks_low=300)   # default: no low list -> fallback
    loc.coarse_search(None, cam_low, 0.0, 0.0, 0.0)
    assert seen["yaw"] == (0.0,) and seen["n"] == 300


def test_nms_peaks_and_nominal_subset():
    from src.geoloc.localizer import nms_peaks
    mk = lambda x, y, s, yaw=0.0: dict(x=x, y=y, score=s, yaw_off=yaw, alt_scale=1.0)
    peaks = sorted([mk(0, 0, 0.9, 4.0), mk(3, 0, 0.8), mk(100, 0, 0.7), mk(104, 0, 0.6, -4.0), mk(200, 0, 0.5)],
                   key=lambda d: -d["score"])
    merged = nms_peaks(peaks, sep=10.0, n=10)
    assert [p["score"] for p in merged] == [0.9, 0.7, 0.5]          # 0.8 and 0.6 suppressed by stronger neighbours
    nominal = nms_peaks([p for p in peaks if p["yaw_off"] == 0.0], sep=10.0, n=10)
    assert [p["score"] for p in nominal] == [0.8, 0.7, 0.5]         # what the single-template search gives
    assert len(nms_peaks(peaks, sep=10.0, n=2)) == 2
