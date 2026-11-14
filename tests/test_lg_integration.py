"""Light tests for the Swin / LightGlue integration (no torch, no GPU needed)."""

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.geoloc import lg_fine  # noqa: E402,F401  (kit import paths)
from src.geoloc.lg_fine.tiles import MosaicTiles  # noqa: E402


def _grid(left=285120.0, top=2130238.0, valid=1.0):
    t = MosaicTiles.__new__(MosaicTiles)
    t.patch, t.stride = 800.0, 400.0
    t.left0 = math.floor(left / 400) * 400
    t.top0 = math.ceil(top / 400) * 400
    t.n_rows, t.n_cols = 10, 10
    t._valid = np.full((10, 10), valid, np.float32)
    return t


def test_grid_matches_kit_ids_and_bounds():
    t = _grid()
    assert (t.left0, t.top0) == (284800.0, 2130400.0)           # kit demo grid origin
    assert t.bounds("r000005_c000027") == (295600.0, 2127600.0, 296400.0, 2128400.0)  # kit manifest


def test_nearest_tile_contains_point_centrally():
    t = _grid()
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = t.left0 + 400 + rng.uniform(0, 3000)
        y = t.top0 - 400 - rng.uniform(0, 3000)
        g = t.nearest(x, y)
        cx, cy = t.center(g)
        assert abs(x - cx) <= 200 + 1e-6 and abs(y - cy) <= 200 + 1e-6
        assert t.contains(g, x, y)


def test_unusable_tiles_rejected():
    t = _grid(valid=0.2)
    assert not t.usable("r000001_c000001")
    assert not _grid().usable("r000099_c000001")


@pytest.mark.parametrize("on", [1, 255])         # orthorectify() returns 0/255 masks
def test_swin_query_crop_and_nadir_offset_signs(on):
    from src.geoloc.swin_coarse import SwinCoarse
    sc = SwinCoarse.__new__(SwinCoarse)
    ortho = np.full((300, 400), 100.0, np.float32)
    mask = np.zeros((300, 400), np.uint8)
    mask[50:250, 100:300] = on                    # 200 x 200 valid, centroid (149.5, 199.5)
    nadir = (219.5, 129.5)                        # 20 px east, 20 px north of the centroid
    crop, side, (dx, dy) = sc.query_image(ortho, mask, nadir)
    assert side == 200 and crop.shape == (200, 200) and crop.dtype == np.uint8
    assert dx == pytest.approx(20.0, abs=0.6) and dy == pytest.approx(20.0, abs=0.6)


def test_calibrated_row_adds_biases():
    from query import calibrated
    import collections
    R = collections.namedtuple("R", "filename alt yaw pitch roll")
    r = R("a.png", 100.0, 10.0, 1.0, 2.0)
    args = SimpleNamespace(yaw_bias_deg=-1.0, pitch_bias_deg=0.5, roll_bias_deg=-0.25)
    c = calibrated(r, args)
    assert (c.yaw, c.pitch, c.roll, c.alt) == (9.0, 1.5, 1.75, 100.0)


def test_satwarp_render_homography_consistent_with_camera():
    from src.geoloc.satwarp import SatWarp, _apply
    from src.geoloc.geometry import CameraFrame
    sw = SatWarp.__new__(SatWarp)
    sw.pad, sw.up, sw.res = 1.5, 2.0, 0.5
    sw._features = lambda img, valid: {"keypoints": np.zeros((1, 0, 2))}
    cam = CameraFrame(alt=120.0, yaw=37.0, pitch=3.0, roll=-2.0, fx=200.0, fy=200.0, cx=160.0, cy=128.0,
                      dist=np.zeros(5))
    raw = (np.random.default_rng(0).random((256, 320)) * 4000 + 20000).astype(np.uint16)
    q = sw.prepare_query(raw, cam, gamma_deg=0.6)
    Wv, Hv = q["size"]
    dx, dy = (Wv - 320) / 2.0, (Hv - 256) / 2.0
    p = np.array([[10.0, 20.0], [160.0, 128.0], [300.0, 250.0]])
    assert np.allclose(_apply(q["H_r2g"], p + [dx, dy]), _apply(q["H_i2g"], p), atol=1e-6)
    gc = q["ground_corners"]                       # padded footprint surrounds the nadir (0, 0)
    assert gc[:, 0].min() < 0 < gc[:, 0].max() and gc[:, 1].min() < 0 < gc[:, 1].max()
    # footprint polygon area ~ pad x (320 x 256) px x GSD^2 (0.6 m) at this near-nadir attitude
    x, y = gc[:, 0], gc[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    assert 0.8 < area / (Wv * Hv * (120.0 / 200.0) ** 2) < 1.25


KIT = ROOT / "hp3_midterm_team" / "hp3_fine_search" / "evaluate_fine_search.py"


@pytest.mark.skipif(not KIT.exists(), reason="kit bundle not present")
def test_query_is_kit_run_query_except_marked_lines():
    kit = KIT.read_text()
    kit = kit[kit.index("@contextmanager\ndef timed"):kit.index("def main():")]
    ours = (ROOT / "src/geoloc/lg_fine/query.py").read_text()
    ours = ours[ours.index("@contextmanager\ndef timed"):]
    k_lines = [l for l in kit.strip().splitlines()]
    o_lines = [l for l in ours.strip().splitlines()]
    diff_o = [l for l in o_lines if l not in k_lines]
    diff_k = [l for l in k_lines if l not in o_lines]
    assert all("HP3-INTEGRATION" in l or "cache.center" in l for l in diff_o), diff_o
    assert len(diff_k) == 4, diff_k   # rasterio.open + bounds line, rectify call, cache.get line


@pytest.mark.skipif(not (ROOT / "hp3_midterm_team").exists(), reason="kit bundle not present")
def test_vendored_modules_unchanged_except_normalize_split():
    for name in ("fine_engine.py", "local_rescue.py", "windowed_fft.py", "checked_lightglue_loader.py"):
        a = (ROOT / "hp3_midterm_team/hp3_fine_search" / name).read_bytes().replace(b"\r\n", b"\n")
        b = (ROOT / "src/geoloc/lg_fine" / name).read_bytes().replace(b"\r\n", b"\n")
        assert a == b, name
