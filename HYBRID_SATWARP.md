# Hybrid matching: north-up UAV warp at high altitude, satellite-to-camera render at low altitude

**Author:** Praneeth · **Date:** 2026-11-09 · **Status:** dev-validated on 100 images (CartoSat-3 PAN, 300 m tiles); not yet validated on held-out data or with real retrieval.

## 1. TL;DR

The matcher (XoFTR) always compares **one thermal UAV image** with **one satellite window**. Before matching, the two images have to be brought into the same geometry. There are two ways to do that:

| mode | what is warped | what XoFTR sees | used when |
|---|---|---|---|
| **north-up** (old method) | the **UAV** image is undistorted and warped onto a north-up ground grid | north-up thermal canvas vs. north-up satellite window | `alt >= 200 m` |
| **satwarp** (new) | the **satellite** window is rendered into the UAV camera's view (same K, yaw/pitch/roll, altitude) | undistorted raw thermal frame (320×256) vs. satellite as the camera would see it | `alt < 200 m` |

Everything else is unchanged: tiles, sliding windows, RANSAC similarity fit, decision rule and thresholds. In satwarp mode the matched points are mapped back to the ground through the known homographies, so the downstream code receives exactly the same kind of output as before.

**Result** (same 100 dev images, same tiles, same thresholds): accuracy **0.426 → 0.556** (final score 25.6 → 33.4 / 60), answered 43 → 56, **0 wrong answers in both**. The whole gain is below 200 m. See §8.

## 2. Why it helps

- Below about 150 m, the north-up canvas is a rotated, resampled diamond surrounded by grey filler, and the thermal pixels get interpolated. XoFTR found few correct matches: median 12 inliers, and it picked the GT tile only 45% of the time.
- In satwarp mode the thermal frame stays **native, full-frame and unrotated**. The satellite, which is sharper and tolerates resampling better, is the image that gets warped. XoFTR was trained on visible/thermal pairs from ordinary cameras, so this looks more like its training data.
- Measured on 168 dev images below 200 m: inliers went up on 119 of 168 images, median 12 → 19, and the right tile was picked 120 times instead of 75.
- We also tested and **rejected** other fixes for low altitude: coarser matching resolution (GSD floors of 0.75, 1.0 and 1.5 m/px) and inverted thermal polarity. All of them made results worse (§8.3).

## 3. Conventions (must match exactly)

| item | convention |
|---|---|
| Attitude | `yaw, pitch, roll` in degrees, body FRD → NED, `R_body2ned = Rz(yaw) · Ry(pitch) · Rx(roll)` |
| Camera mount | nadir, rotated `Rz(-90°)`: image right = UAV **left**, image down = UAV **front**. `M_CAM2BODY = [[0,1,0],[-1,0,0],[0,0,1]]` |
| Camera → NED | `R = R_body2ned @ M_CAM2BODY` (columns = camera axes u-right, v-down, w-optical expressed in NED) |
| Intrinsics | per image from `metadata.csv`: `cam_fx, cam_fy, cam_cx, cam_cy`; distortion `cam_k1, cam_k2, cam_p1, cam_p2, cam_k3` (OpenCV order k1,k2,p1,p2,k3). Images are **not** undistorted on disk. |
| Height | `h = max(alt, 100)` metres. `alt` is above take-off (not above ground); flat ground at take-off height is assumed. |
| UAV position | the **nadir** (point straight below the UAV), not the principal point. They differ by `h·tan(tilt)`. |
| Ground grid | north-up, `g` metres/pixel, pixel x → east, pixel y → south. Pixel `(x, y)` ↔ `(north, east) = (g·(c_y − y), g·(x − c_x))` |
| Satellite tiles | single-band GeoTIFF in a metric UTM CRS (here EPSG:32643), 0.5 m/px, internal valid mask; tile 300 m with 150 m stride |
| Pixel centres | pixel `i` covers `[i, i+1)`. Its centre is `i + 0.5` in native corner-based coordinates (rasterio `transform * (col, row)`). |

## 4. Pipeline per image (both modes)

1. **Read the thermal image** with `cv2.IMREAD_UNCHANGED` (16-bit). Do not use cv2's default 8-bit read, which crushes the data. Apply a 1–99 percentile stretch to uint8, then CLAHE (clip 2.0, 8×8).
2. **Working GSD**: `g = max(h / cam_fx, tile_res, tile_side_m / MAX_TILE_PX)`, i.e. the UAV GSD, never finer than the 0.5 m reference. With 300 m tiles and `MAX_TILE_PX=800`, this is `max(h/fx, 0.5)`.
3. **North-up canvas** (computed in **both** modes): its side `S` sets the sliding-window size, and if the warp fails the image is answered "no match" (`warp_failed`).
4. **Load each candidate tile** at `g`: stretch band 2–98 percentile over valid pixels, fill NoData with the median, resize with `INTER_AREA` to sides that are multiples of 8. Keep `fx = W_new/W_native` and `fy`.
5. **Sliding windows** over the tile: window side `1x` = `S` pixels, 50% stride, last window pinned to the tile edge. A window as large as the tile becomes the whole tile.
6. **Match each window** using the mode for this altitude (§5 or §6), giving point pairs in **ground-pixel coordinates (nadir at origin) ↔ window pixels**.
7. **RANSAC similarity**: `cv2.estimateAffinePartial2D`, threshold 3 px (in `g` pixels), 5000 iterations, confidence 0.999, at least 6 points. Geometry is OK if scale is in [0.80, 1.25] and |rotation| ≤ 10°. Inlier count = evidence.
8. **Nadir → map**: push the nadir through the similarity, add the window offset, convert to native tile pixels `((nx+0.5)/fx, (ny+0.5)/fy)`, then apply the tile geotransform to get UTM, then WGS84.
9. **Decision**: take the best window by inliers among geometry-OK windows. Agreeing windows are those within `max(3σ, 25 m)` with at least half the best inlier count; average their positions weighted by inliers. The rival is the best inlier count at any position **farther** than that radius. **Accept** only if geometry is OK, inliers ≥ 25, best ≥ 1.5 × rival, and the position is within 5.3 km of the given approximate point. Otherwise answer "no match".

`σ = sqrt(8² + (3·GSD)²)` with `GSD = max(alt,100)/cam_fx`, the same σ the evaluator uses.

## 5. North-up mode (alt ≥ 200 m), the existing method

Homography from canvas pixel to undistorted image pixel:

```
A   = [[0, -g,  g·c],     canvas pixel (x, y, 1) -> (north, east, 1),  c = (S-1)/2  (nadir at canvas centre)
       [g,  0, -g·c],
       [0,  0,  1  ]]
Sm  = diag(1, 1, h)       (north, east, 1) -> NED vector (n, e, h) from the UAV to the ground point
H_c2i = K · Rᵀ · Sm · A
canvas = warpPerspective(undistorted, H_c2i, (S, S), flags=INTER_LINEAR | WARP_INVERSE_MAP)
```

`S` = the bounding box of the four image-corner rays intersected with the ground plane, divided by `g`, rounded up to a multiple of 8 and capped at 640. If any corner ray points above the horizon (`ray_z < 0.05`) or less than 25% of the canvas is valid, the result is `warp_failed`. Invalid canvas pixels are filled with the mean of the valid ones, so there are no black edges for XoFTR to latch onto. XoFTR then matches `canvas` against `window`, and the similarity maps canvas pixels to window pixels. The nadir is canvas pixel `(c, c)`.

## 6. Satwarp mode (alt < 200 m), the new method

### 6.1 Geometry

For a window of size `w × h_w` pixels at offset `(x0, y0)` in the resized tile, assume (only for rendering) that the UAV sits **above the window centre**:

```
c_x = (w-1)/2,  c_y = (h_w-1)/2
A_w  = [[0, -g,  g·c_y],      window pixel -> (north, east, 1) relative to the window centre
        [g,  0, -g·c_x],
        [0,  0,  1    ]]
```

The real UAV position is unknown and can be anywhere in the window, so the render uses a **virtual camera with twice the field of view**: same focal length, image size `PAD × (320, 256) = (640, 512)`, principal point shifted to the middle:

```
K_v = K with  cx += (W_v - 320)/2,  cy += (H_v - 256)/2
H_w2v = K_v · Rᵀ · Sm · A_w            window pixel -> virtual-camera pixel
sat_v = warpPerspective(window, H_w2v, (W_v, H_v), flags=INTER_AREA)       (forward map)
mask  = warpPerspective(ones,   H_w2v, (W_v, H_v), flags=INTER_NEAREST) > 0
```

- If `mask.mean() < 0.15`, skip the window ("render_empty").
- Fill pixels outside the mask with the mean of the rendered pixels.

The UAV image is undistorted with `cv2.undistort(gray, K, dist)`, and the pixels that undistortion leaves empty are filled with the mean.

### 6.2 Matching and mapping back

```
p0, p1 = XoFTR(undistorted_uav (256×320), sat_v (512×640))
g0 = H_i2g(p0)   where H_i2g = inv(K · Rᵀ · Sm · A0),  A0 = [[0,-g,0],[g,0,0],[0,0,1]]   (UAV pixel -> ground px, nadir = (0,0))
g1 = inv(H_w2v)(p1)                                                              (render pixel -> window pixel)
similarity, inliers = estimateAffinePartial2D(g0, g1, RANSAC, 3 px)
nadir in window pixels = similarity · (0, 0, 1) = similarity[:, 2]
nadir in tile pixels   = similarity[:, 2] + (x0, y0)
```

From there it's identical to north-up mode (step 8 onwards). The similarity is fitted between **two ground grids**, so if the attitude is right, the true transform is a pure translation (scale 1, rotation 0). That's why the same scale/rotation gates and RANSAC threshold apply unchanged. The "camera above the window centre" assumption affects only how the satellite is rendered, not the geometry: every point is mapped back exactly through the homography that rendered it.

### 6.3 Why PAD = 2

With the 1x window (≈ footprint size) and 50% stride, the true footprint can be offset by up to about half a window from the virtual camera position. Doubling the virtual field of view keeps the whole window inside the render. PAD = 2 is the only value tested.

## 7. Reference implementation (Python 3.9, drop-in)

Requirements: `numpy, opencv-python, rasterio, pyproj, torch` and the XoFTR repo (`src.xoftr.XoFTR`) with `weights/weights_xoftr_640.ckpt`.

What you plug in:
- `row`: one metadata row, a dict or pandas Series with `alt, yaw, pitch, roll, cam_fx, cam_fy, cam_cx, cam_cy, cam_k1, cam_k2, cam_p1, cam_p2, cam_k3`.
- `cand_rows`: the shortlist from **your retriever**, as a list of `(grid_id, absolute_tile_path)`.
- `approx_lat, approx_lon`: the approximate location given with each image.

```python
# hybrid_matcher.py : north-up UAV warp (alt >= ALT_SPLIT) / satellite-to-camera render (alt < ALT_SPLIT)
import math
from functools import lru_cache

import cv2
import numpy as np
import rasterio
from pyproj import Transformer

# ---------------- parameters (values used for the reported results) ----------------
ALT_SPLIT = 200.0           # alt >= ALT_SPLIT -> "northup", else "satwarp"
PAD = 2.0                   # satwarp virtual camera = PAD x real frame size
THERMAL_PCT = (1, 99)
USE_CLAHE = True
MAX_TILE_PX = 800
MAX_CANVAS_PX = 640
WINDOW_SPEC = "1x"          # window side = 1 x canvas side S
WINDOW_STRIDE = 0.5
MIN_TILE_PX = 160
RANSAC_PX = 3.0
SCALE_RANGE = (0.80, 1.25)
MAX_ROT_DEG = 10.0
MIN_INLIERS = 25
MIN_MARGIN = 1.5
PRIOR_RADIUS_M = 5300.0

M_CAM2BODY = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # Rz(-90): camera -> body FRD


def R_cam_to_ned(row):
    y, p, r = np.deg2rad([float(row["yaw"]), float(row["pitch"]), float(row["roll"])])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx @ M_CAM2BODY


def camera_from_row(row):
    K = np.array([[row["cam_fx"], 0, row["cam_cx"]], [0, row["cam_fy"], row["cam_cy"]], [0, 0, 1]], dtype=np.float64)
    dist = np.array([row["cam_k1"], row["cam_k2"], row["cam_p1"], row["cam_p2"], row["cam_k3"]], dtype=np.float64)
    return K, dist


def sigma_m(row):
    gsd = max(float(row["alt"]), 100.0) / float(row["cam_fx"])
    return math.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)


# ---------------- thermal image ----------------
def read_thermal_u8(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)            # keep 16 bit
    if im is None:
        raise RuntimeError("cannot read %s" % path)
    if im.ndim == 3:
        im = im[..., :3].astype(np.float32).mean(-1)
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, THERMAL_PCT)
    u8 = np.clip((im - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    if USE_CLAHE:
        u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    return u8


def uav_geometry(gray_u8, row, g, mode):
    """North-up canvas (always: gives S and the warp_failed check) + satwarp extras."""
    K, dist = camera_from_row(row)
    und = cv2.undistort(gray_u8, K, dist)
    und_valid = cv2.undistort(np.full(gray_u8.shape, 255, np.uint8), K, dist) > 250
    h = max(float(row["alt"]), 100.0)
    R = R_cam_to_ned(row)
    Hh, Ww = und.shape
    corners = np.array([[0, 0, 1], [Ww - 1, 0, 1], [Ww - 1, Hh - 1, 1], [0, Hh - 1, 1]], float).T
    ray = R @ np.linalg.inv(K) @ corners
    if np.any(ray[2] < 0.05):
        return None                                               # warp_failed: a corner ray misses the ground
    half = np.abs(ray[:2] * (h / ray[2])).max()
    S = min(int(np.ceil(2 * half / g / 8.0)) * 8, MAX_CANVAS_PX)
    if S < 64:
        return None
    c = (S - 1) / 2.0
    A = np.array([[0, -g, g * c], [g, 0, -g * c], [0, 0, 1.0]])
    Sm = np.diag([1.0, 1.0, h])
    H_c2i = K @ R.T @ Sm @ A
    fl = cv2.WARP_INVERSE_MAP
    canvas = cv2.warpPerspective(und, H_c2i, (S, S), flags=cv2.INTER_LINEAR | fl, borderValue=0)
    valid = cv2.warpPerspective(und_valid.astype(np.uint8) * 255, H_c2i, (S, S), flags=cv2.INTER_NEAREST | fl, borderValue=0) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if valid.mean() < 0.25:
        return None
    canvas[~valid] = int(canvas[valid].mean())
    info = dict(mode=mode, canvas=canvas, nadir=(c, c), S=S, g=g)
    if mode == "satwarp":
        und = und.copy()
        und[~und_valid] = int(und[und_valid].mean())
        A0 = np.array([[0, -g, 0], [g, 0, 0], [0, 0, 1.0]])
        info.update(und=und, K=K, R=R, Sm=Sm, H_i2g=np.linalg.inv(K @ R.T @ Sm @ A0))
    return info


# ---------------- satellite tile ----------------
@lru_cache(maxsize=256)
def load_tile(tile_path, g):
    with rasterio.open(tile_path) as ds:
        band = np.stack([ds.read(b) for b in range(1, ds.count + 1)]).astype(np.float32).mean(0)
        valid = ds.dataset_mask() > 0
        res, W, H, tf, crs = abs(ds.transform.a), ds.width, ds.height, ds.transform, ds.crs
    lo, hi = np.percentile(band[valid], [2, 98]) if valid.any() else (0.0, 1.0)
    u8 = np.clip((band - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    if valid.any():
        u8[~valid] = int(np.median(u8[valid]))
    w8, h8 = int(W * res / g // 8 * 8), int(H * res / g // 8 * 8)
    if w8 < 8 or h8 < 8:
        return u8[:8, :8], 1.0, 1.0, tf, str(crs)
    return cv2.resize(u8, (w8, h8), interpolation=cv2.INTER_AREA), w8 / W, h8 / H, tf, str(crs)


def tile_meta(tile_path):
    with rasterio.open(tile_path) as ds:
        return abs(ds.transform.a), ds.width, ds.height


def window_list(H, W, S, spec, stride_frac, g):
    if spec is None or spec == "whole":
        return [(0, 0, W, H)]
    if spec.endswith("x"):
        win = int(float(spec[:-1]) * S)
    elif spec.endswith("m"):
        win = int(float(spec[:-1]) / g)
    else:
        win = int(spec)
    win = max(win // 8 * 8, 64)
    if win >= min(H, W):
        return [(0, 0, W, H)]
    stride = max(8, int(win * stride_frac) // 8 * 8)
    xs = list(range(0, W - win + 1, stride))
    ys = list(range(0, H - win + 1, stride))
    if xs[-1] != W - win:
        xs.append(W - win)
    if ys[-1] != H - win:
        ys.append(H - win)
    return [(x, y, win, win) for y in ys for x in xs]


# ---------------- matching ----------------
def make_xoftr_match_fn(matcher, device):
    import torch

    def to_t(x):
        h, w = x.shape[0] // 8 * 8, x.shape[1] // 8 * 8
        return torch.from_numpy(x[:h, :w].astype(np.float32) / 255.0)[None, None].to(device)

    def match_fn(img0_u8, img1_u8):
        batch = {"image0": to_t(img0_u8), "image1": to_t(img1_u8)}
        with torch.no_grad():
            matcher(batch)
        f = lambda t: t.detach().cpu().numpy()
        return f(batch["mkpts0_f"]).astype(np.float32), f(batch["mkpts1_f"]).astype(np.float32), f(batch["mconf_f"])
    return match_fn


def fit_similarity(p0, p1):
    if len(p0) < 6:
        return None
    A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
                                         maxIters=5000, confidence=0.999)
    if A is None:
        return None
    inl = inl.ravel().astype(bool)
    return A, inl, float(np.hypot(A[0, 0], A[1, 0])), float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))


def _apply(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return (q[:, :2] / q[:, 2:3]).astype(np.float32)


def match_tile(info, tile_path, g, match_fn):
    """One candidate dict per window, position already in map (UTM) coordinates."""
    tile_u8, fx, fy, tf, crs = load_tile(str(tile_path), round(g, 4))
    base = dict(inliers=0, geom_ok=False, x_map=np.nan, y_map=np.nan, crs=crs)
    if min(tile_u8.shape) < MIN_TILE_PX:
        return [dict(base, reason="tile_too_small")]
    H, W = tile_u8.shape
    out = []
    if info["mode"] == "satwarp":
        und, K, R, Sm = info["und"], info["K"], info["R"], info["Sm"]
        hu, wu = und.shape
        Wv, Hv = int(wu * PAD) // 8 * 8, int(hu * PAD) // 8 * 8
        Kv = K.copy()
        Kv[0, 2] += (Wv - wu) / 2
        Kv[1, 2] += (Hv - hu) / 2
    for x0, y0, w, h in window_list(H, W, info["S"], WINDOW_SPEC, WINDOW_STRIDE, g):
        c = dict(base)
        win = tile_u8[y0:y0 + h, x0:x0 + w]
        if info["mode"] == "northup":
            p0, p1, _ = match_fn(info["canvas"], win)
            src_nadir = np.array([info["nadir"][0], info["nadir"][1], 1.0])
            g0, g1 = p0, p1
        else:
            Aw = np.array([[0, -g, g * (h - 1) / 2.0], [g, 0, -g * (w - 1) / 2.0], [0, 0, 1.0]])
            H_w2v = Kv @ R.T @ Sm @ Aw
            sat_v = cv2.warpPerspective(win, H_w2v, (Wv, Hv), flags=cv2.INTER_AREA)
            vmask = cv2.warpPerspective(np.full(win.shape, 255, np.uint8), H_w2v, (Wv, Hv), flags=cv2.INTER_NEAREST) > 0
            if vmask.mean() < 0.15:
                out.append(dict(c, reason="render_empty"))
                continue
            sat_v[~vmask] = int(sat_v[vmask].mean())
            p0, p1, _ = match_fn(und, sat_v)
            g0 = _apply(info["H_i2g"], p0) if len(p0) else p0
            g1 = _apply(np.linalg.inv(H_w2v), p1) if len(p1) else p1
            src_nadir = np.array([0.0, 0.0, 1.0])
        fit = fit_similarity(g0, g1)
        if fit is not None:
            A, inl, s, rot = fit
            nx, ny = A @ src_nadir
            x_map, y_map = tf * ((nx + x0 + 0.5) / fx, (ny + y0 + 0.5) / fy)
            c.update(inliers=int(inl.sum()), x_map=float(x_map), y_map=float(y_map),
                     geom_ok=bool(SCALE_RANGE[0] <= s <= SCALE_RANGE[1] and abs(rot) <= MAX_ROT_DEG))
        out.append(c)
    return out


# ---------------- decision ----------------
def decide(cands, approx_xy, sigma):
    out = dict(best_inliers=0, rival_inliers=0, geom_ok=False, prior_ok=False, x_map=np.nan, y_map=np.nan, best_grid_id=None)
    good = sorted([c for c in cands if c.get("geom_ok")], key=lambda c: -c["inliers"])
    if not good:
        return out
    best = good[0]
    Rad = max(3.0 * sigma, 25.0)
    dist = lambda c: math.hypot(c["x_map"] - best["x_map"], c["y_map"] - best["y_map"])
    agree = [c for c in good if dist(c) <= Rad and c["inliers"] >= 0.5 * best["inliers"]]
    rival = max([c["inliers"] for c in good if dist(c) > Rad], default=0)
    w = np.array([c["inliers"] for c in agree], float)
    x = float(np.dot(w, [c["x_map"] for c in agree]) / w.sum())
    y = float(np.dot(w, [c["y_map"] for c in agree]) / w.sum())
    prior_ok = math.hypot(x - approx_xy[0], y - approx_xy[1]) <= PRIOR_RADIUS_M
    out.update(best_inliers=best["inliers"], rival_inliers=rival, geom_ok=True, prior_ok=prior_ok,
               x_map=x, y_map=y, best_grid_id=best.get("grid_id"))
    return out


def localize(uav_path, row, approx_lat, approx_lon, cand_rows, match_fn):
    """cand_rows: [(grid_id, absolute_tile_path), ...] from the retriever. Returns a dict with status/lat/lon."""
    res = dict(status="no_match", lat=np.nan, lon=np.nan, mode=None, best_inliers=0, rival_inliers=0, reason="")
    if not cand_rows:
        res["reason"] = "no_candidates"
        return res
    alt = float(row["alt"])
    mode = "northup" if alt >= ALT_SPLIT else "satwarp"
    res0, tw, th = tile_meta(cand_rows[0][1])
    g = max(max(alt, 100.0) / float(row["cam_fx"]), res0, max(tw, th) * res0 / MAX_TILE_PX)
    info = uav_geometry(read_thermal_u8(uav_path), row, g, mode)
    res["mode"] = mode
    if info is None:
        res["reason"] = "warp_failed"
        return res
    cands = []
    for grid_id, tile_path in cand_rows:
        for c in match_tile(info, tile_path, g, match_fn):
            c["grid_id"] = grid_id
            cands.append(c)
    crs = cands[0]["crs"]
    approx_xy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(approx_lon, approx_lat)
    d = decide(cands, approx_xy, sigma_m(row))
    res.update(best_inliers=d["best_inliers"], rival_inliers=d["rival_inliers"], best_grid_id=d["best_grid_id"])
    if d["geom_ok"]:
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(d["x_map"], d["y_map"])
        res.update(pred_lat=float(lat), pred_lon=float(lon))   # kept for analysis even when rejected
        if d["prior_ok"] and d["best_inliers"] >= MIN_INLIERS and d["best_inliers"] >= MIN_MARGIN * d["rival_inliers"]:
            res.update(status="matched", lat=float(lat), lon=float(lon))
    return res
```

Usage:

```python
import torch, pandas as pd
from src.xoftr import XoFTR
from src.config.default import get_cfg_defaults
from src.utils.misc import lower_config
import hybrid_matcher as hm

cfg = lower_config(get_cfg_defaults(inference=True))
cfg["xoftr"]["match_coarse"]["thr"] = 0.3
cfg["xoftr"]["fine"]["thr"] = 0.1
cfg["xoftr"]["fine"]["denser"] = False
matcher = XoFTR(config=cfg["xoftr"])
matcher.load_state_dict(torch.load("weights/weights_xoftr_640.ckpt")["state_dict"], strict=True)
matcher = matcher.eval().cuda()
match_fn = hm.make_xoftr_match_fn(matcher, "cuda")

meta = pd.read_csv("images/metadata.csv").set_index("filename")
row = meta.loc["6bf712cf....png"]
cand_rows = my_retriever(...)          # [(grid_id, "/abs/path/tiles/r000018_c000020.tif"), ...]
print(hm.localize("images/6bf712cf....png", row, approx_lat, approx_lon, cand_rows, match_fn))
```

## 8. Results

All dev results use: CartoSat-3 PAN cropped to the dev area, 300 m tiles at 0.5 m/px with 150 m stride, and `tile_mapping_10.csv`. That mapping is **dev-only**: per image, 1 tile containing the GT + 6 nearby tiles + 3 random distractors, so the right tile is always a candidate.

### 8.1 Main comparison: Step 7 sample (100 images, `random.Random(0).sample`)

| | baseline (north-up for all) | **hybrid** (satwarp < 200 m) |
|---|---|---|
| answered / rejected | 43 / 57 | **56 / 44** |
| points | 426 | **556** |
| accuracy → final score | 0.426 → 25.6/60 | **0.556 → 33.4/60** |
| wrong (−20) | 0 | **0** |
| +10 / +6 | 42 / 1 | 55 / 1 |
| mean error (answered) | 5.0 m | 4.8 m |
| best tile = GT tile | 54 | **80** |
| time / image (RTX 3050 6 GB) | 2.5 s | 2.4 s |

| alt | n | baseline pts | hybrid pts |
|---|---|---|---|
| ≤125 m | 44 | 70 | **170** |
| 125–150 m | 16 | 50 | 40 |
| 150–200 m | 6 | 10 | **50** |
| 200–250 m | 5 | 50 | 50 |
| 250–400 m | 29 | 246 | 246 |

### 8.2 Satwarp vs. north-up on all 168 low-altitude images of the 250-image run

| | north-up | satwarp |
|---|---|---|
| answered | 37 | **60** |
| points / accuracy | 370 / 0.220 | **600 / 0.357** |
| wrong (−20) | 0 | 0 |
| best tile = GT tile | 75 | **120** |
| median inliers | 12 | **19** |

Per altitude: ≤125 m 190 → 360 points; 125–150 m 120 → 120 (no gain); 150–200 m 60 → 120.

### 8.3 Things that did NOT help (same 168 images)

| change | accuracy (baseline 0.220) |
|---|---|
| GSD floor 0.75 m/px | 0.196 |
| GSD floor 1.0 m/px | 0.101 |
| GSD floor 1.5 m/px | 0.083 |
| GSD floor 1.0 + inverted thermal | 0.101 |

### 8.4 High altitude (north-up, all 178 dev images ≥ 200 m)

0.873 accuracy, 159/178 answered, 0 wrong, mean error 6.0 m. 17 of the 19 rejections would have been correct; they were rejected only because inliers < 25 (§9).

### 8.5 Reliability of the inlier count (satwarp, low altitude, with margin ≥ 1.5)

| best inliers | n | right | wrong |
|---|---|---|---|
| < 10 | 5 | 0 | 5 |
| 10–15 | 8 | 2 | 6 |
| 15–20 | 11 | 9 | 2 |
| 20–25 | 18 | 14 | 4 |
| 25–40 | 22 | 22 | 0 |
| ≥ 40 | 38 | 38 | 0 |

**Keep MIN_INLIERS = 25 below 200 m.** A wrong answer costs −20 and a right one only earns +10.

## 9. Open points and caveats

- **Optimistic setup**: the GT tile is always among the 10 candidates. With a real retriever that sometimes misses, scores will drop, and the reject step matters even more. Run the "retrieval missed" test (candidates with zero footprint overlap) before trusting the thresholds.
- **Not held-out**: ALT_SPLIT = 200 and PAD = 2 were picked by hand and evaluated on the same dev images. 125–150 m shows no gain in either test, so a split near 125–150 m may be better. Check it on a held-out half.
- **High-altitude threshold**: above 200 m, 10–25 inliers were 16/16 correct, so `MIN_INLIERS ≈ 12` for alt ≥ 200 m would recover about 15 more images. That's in-sample; validate before using.
- **Dev altitudes are only 100–351 m.** The final set goes up to 3,000 m. Satwarp is only used below ALT_SPLIT, so higher altitudes use the existing north-up path, but very high altitude with small tiles will hit `MIN_TILE_PX` ("tile too small"). Tile size or multi-scale reference still needs work there.
- **Night, haze and other seasons** are not in the dev set. The reference imagery is CartoSat-3 PAN from 08-Feb-2025, mid-morning.
- **Timing** is on an RTX 3050 6 GB laptop GPU. The Jetson Orin NX at 15 W will be slower; budget for the 30 s limit with a watchdog.
- **Flat-ground assumption**: `h = alt above take-off`. With terrain relief, scale is off; the [0.80, 1.25] scale gate allows for this.

## 10. Checklist for porting

1. Same attitude convention and `M_CAM2BODY` (§3). If your positions are mirrored or rotated by 90°, this is the first thing to check.
2. Read thermal as 16-bit (`IMREAD_UNCHANGED`), stretch 1–99 %, CLAHE.
3. Undistort with the **per-image** K and distortion; fill empty pixels with the mean.
4. Compute the north-up canvas in both modes (gives `S` and `warp_failed`).
5. In satwarp: virtual camera `PAD = 2`, principal point re-centred, `warpPerspective(window, H_w2v)` as a **forward** map with `INTER_AREA`; skip if the render is less than 15% valid; fill the rest with the mean.
6. Map XoFTR points back: UAV side through `inv(K Rᵀ Sm A0)`, satellite side through `inv(H_w2v)`; fit the similarity **ground → window**; the nadir is `A[:, 2]`.
7. Native tile pixel = `(n + x0 + 0.5) / fx`; then the tile geotransform.
8. XoFTR inputs: float in [0, 1], shape `[1,1,H,W]`, sides multiples of 8 (320×256 and 640×512 already are).
9. Sanity test: on dev image `6bf712cf…` (alt 109 m) with its mapping tiles, satwarp should give **33 inliers, error ≈ 3.7 m**, against 9 inliers with north-up.
