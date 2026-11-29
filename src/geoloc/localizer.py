"""
Coarse-to-fine thermal -> satellite localiser.

Search space: the true position is within ``search_radius_m`` (5 km) of the
supplied approximate fix.  We therefore correlate the orthorectified thermal
frame against the *entire* disc (no learned retrieval step that could drop
the correct tile), at a coarse resolution (~2 m/px), keep the top-N distinct
peaks, and re-score each at fine resolution with small yaw / altitude-scale
perturbations (IMU heading and barometric altitude are not perfect).

The returned position is the UAV *nadir* (the ground truth is the UAV GPS
position), obtained by tracking where the nadir point lands in the
orthorectified template -- not the image centre.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.geoloc.features import cfog, dense_descriptor
from src.geoloc.geometry import CameraFrame, nadir_ray_ok, orthorectify, to_uint8_robust, undistort
from src.geoloc.matcher import MapSpectrum, correlate, fast_shape, find_peaks, release, robust_z, subpixel_peak
from src.geoloc.refmap import ReferenceMap

logger = logging.getLogger(__name__)


@dataclass
class LocalizerConfig:
    search_radius_m: float = 5000.0
    search_margin_m: float = 150.0
    # coarse stage
    coarse_template_px: float = 280.0      # template width cap (px); res grows only for high altitude
    coarse_min_res: float = 2.0
    coarse_max_res: float = 40.0
    coarse_yaw_offsets: Sequence[float] = (0.0,)
    coarse_alt_scales: Sequence[float] = (1.0,)
    # v7.5 candidate (round 12): the extra coarse_alt_scales only with the nominal yaw (yaw x scale grid -> a cross:
    # 3 yaw + 2 extra scales = 5 templates below 200 m instead of 9). False = full grid (round 11).
    coarse_scales_yaw0_only: bool = False
    # v7.5 candidate: v2's tier-2 refinement stops this long after the verification budget (time_budget_s) ran out,
    # after refining at least one peak. None = no check (v7.3: the refinement overran the frame deadline on slow clocks).
    refine_grace_s: Optional[float] = None
    n_coarse_peaks: int = 60
    n_coarse_peaks_low: int = 0            # > 0: deeper peak list when the footprint is < low_footprint_m
    low_footprint_m: float = 600.0
    coarse_yaw_offsets_low: Sequence[float] = ()   # non-empty: yaw hypotheses below coarse_yaw_footprint_m (else coarse_yaw_offsets)
    coarse_yaw_footprint_m: float = 0.0    # footprint below which coarse_yaw_offsets_low applies (0 = low_footprint_m)
    coarse_n_orient: int = 9
    coarse_descriptor: str = "cfog"      # v5: "mind" = MIND self-similarity (coarse_n_orient = 6 channels)
    coarse_snap_to_cache: bool = False     # hybrid enables it (see coarse_search)
    cache_snap_finer: float = 1.25         # use a finer cache if the template grows by at most this factor
    cache_snap_coarser: float = 1.6        # use a coarser cache if the template shrinks by at most this factor
    # fine stage
    fine_min_res: float = 1.0
    fine_gsd_factor: float = 1.0           # fine res = max(fine_min_res, factor * GSD)
    fine_search_m: float = 12.0            # +- search around each coarse peak (>= 2.5 coarse px)
    n_refine: int = 6                      # top verified peaks that get the full yaw x scale refinement
    refine_search_m: float = 6.0
    time_budget_s: float = 22.0            # stop verifying more peaks after this (30 s hard limit)
    fine_yaw_offsets: Sequence[float] = (-4.0, -2.0, 0.0, 2.0, 4.0)
    fine_alt_scales: Sequence[float] = (0.94, 1.0, 1.06)
    n_orient: int = 9
    max_fft_px: int = 3072                 # tile the coarse search so each FFT is <= this size (bounds RAM)
    # camera calibration (systematic boresight / scale bias, see scripts/calibrate_camera.py)
    yaw_bias_deg: float = 0.0
    pitch_bias_deg: float = 0.0
    roll_bias_deg: float = 0.0
    alt_scale: float = 1.0
    # decision
    min_confidence: float = 0.5
    max_valid_alt_m: float = 5000.0
    max_tilt_deg: float = 35.0


@dataclass
class LocalizationResult:
    status: str
    lat: float = float("nan")
    lon: float = float("nan")
    confidence: float = 0.0
    diag: Dict[str, Any] = field(default_factory=dict)


def nms_peaks(peaks: List[Dict[str, Any]], sep: float, n: int) -> List[Dict[str, Any]]:
    """Greedy NMS over score-sorted peak dicts: keep a peak when it is > sep from every kept one."""
    kept: List[Dict[str, Any]] = []
    for p in peaks:
        if all(math.hypot(p["x"] - q["x"], p["y"] - q["y"]) > sep for q in kept):
            kept.append(p)
        if len(kept) >= n:
            break
    return kept


class DenseLocalizer:
    def __init__(self, refmap: ReferenceMap | str, cfg: Optional[LocalizerConfig] = None,
                 confidence_fn=None) -> None:
        self.map = ReferenceMap(refmap) if isinstance(refmap, str) else refmap
        self.cfg = cfg or LocalizerConfig()
        self.confidence_fn = confidence_fn or default_confidence

    # ------------------------------------------------------------------
    def _templates(self, img, cam, res, gamma, yaw_offsets, alt_scales, n_orient, desc: str = "cfog",
                   scales_on_yaw0_only: bool = False):
        out = []
        for yo in yaw_offsets:
            for asc in alt_scales:
                if scales_on_yaw0_only and float(yo) != 0.0 and float(asc) != 1.0:
                    continue
                ortho, mask, nadir = orthorectify(img, cam, res, yaw_offset_deg=yo, alt_scale=asc,
                                                  rot_extra_deg=gamma,
                                                  max_extent_m=8.0 * max(cam.alt, 100.0))
                f, v = dense_descriptor(desc)(ortho, mask, n_orient=n_orient)
                if v.sum() < 50:
                    continue
                out.append(dict(yaw_off=yo, alt_scale=asc, feat=f, valid=v, nadir=nadir))
        return out

    def _search(self, temps, res, cx, cy, radius, n_peaks, n_orient, desc: str = "cfog"):
        """
        Correlate every template hypothesis against the map window that lets
        the nadir point move anywhere within ``radius`` of (cx, cy).
        Returns (peaks sorted by score, info).
        """
        nom_idx = next((i for i, t in enumerate(temps) if float(t["yaw_off"]) == 0.0 and float(t["alt_scale"]) == 1.0), 0)
        if not temps:
            return [], {}
        # window must contain the template for any nadir within radius
        ext = 0.0
        for t in temps:
            h, w = t["feat"].shape[1:]
            nx, ny = t["nadir"]
            ext = max(ext, nx * res, (w - nx) * res, ny * res, (h - ny) * res)
        # Split the disc of nadir positions into square tiles so that the FFT
        # size (and peak RAM) is bounded: each tile reads the map window that
        # contains every template placement whose nadir lies inside the tile.
        span = 2 * radius
        max_tile_m = self.cfg.max_fft_px * res - 2 * (ext + 2 * res)
        n_t = 1 if max_tile_m >= span else int(math.ceil(span / max(max_tile_m, 50 * res)))
        tile = span / n_t
        peaks = []
        z_samples: List[np.ndarray] = []
        any_valid = False
        timing = dict(t_read=0.0, t_fft=0.0, t_peaks=0.0, n_tiles=0)   # diagnostics: where the time goes
        for ti in range(n_t):
            for tj in range(n_t):
                tcx = cx - radius + (tj + 0.5) * tile
                tcy = cy + radius - (ti + 0.5) * tile
                # skip tiles entirely outside the disc
                dx = max(abs(tcx - cx) - tile / 2, 0.0)
                dy = max(abs(tcy - cy) - tile / 2, 0.0)
                if dx * dx + dy * dy > radius * radius:
                    continue
                half = tile / 2 + ext + 2 * res
                t_r = time.perf_counter()
                if self.map.has_features(res, n_orient):
                    mfeat, mv, (xl, yt) = self.map.read_features(tcx, tcy, half, half, res, n_orient)
                else:
                    mimg, mvalid, (xl, yt) = self.map.read(tcx, tcy, half, half, res)
                    mfeat, mv = (dense_descriptor(desc)(mimg, mvalid.astype(np.uint8), n_orient=n_orient, erode_px=1)
                                 if mvalid.mean() >= 0.02 else (None, mvalid))
                    del mimg
                timing["t_read"] += time.perf_counter() - t_r
                if mfeat is None or mv.mean() < 0.02:
                    continue
                any_valid = True
                timing["n_tiles"] += 1
                t_f = time.perf_counter()
                ms = MapSpectrum(mfeat, mv, fast_shape(mfeat.shape[1], mfeat.shape[2]))
                del mfeat, mv  # only the spectrum is needed from here on
                for hi, t in enumerate(temps):
                    f, v, (nx, ny) = t["feat"], t["valid"], t["nadir"]
                    if f.shape[1] >= ms.H or f.shape[2] >= ms.W:
                        continue
                    sc = correlate(ms, f, v).score
                    timing["t_fft"] += time.perf_counter() - t_f
                    t_f = time.perf_counter()
                    Hs, Ws = sc.shape
                    cols = xl + (np.arange(Ws) + nx + 0.5) * res
                    rows = yt - (np.arange(Hs) + ny + 0.5) * res
                    inside = ((np.abs(cols - tcx) <= tile / 2)[None, :] & (np.abs(rows - tcy) <= tile / 2)[:, None])
                    allowed = inside & (((cols[None, :] - cx) ** 2 + (rows[:, None] - cy) ** 2) <= radius ** 2)
                    sc = np.where(allowed, sc, -np.inf).astype(np.float32)
                    excl = max(2, int(round(0.25 * min(f.shape[1:]))))
                    for r, c, s in find_peaks(sc, n_peaks, excl):
                        rr, cc = subpixel_peak(sc, r, c)
                        peaks.append(dict(x=xl + (cc + nx + 0.5) * res, y=yt - (rr + ny + 0.5) * res,
                                          score=s, yaw_off=t["yaw_off"], alt_scale=t["alt_scale"], res=res))
                    if hi == nom_idx:
                        fin = sc[np.isfinite(sc)]
                        if fin.size:
                            z_samples.append(fin[:: max(1, fin.size // 50000)])
                    del sc, allowed, inside
                    timing["t_peaks"] += time.perf_counter() - t_f
                    t_f = time.perf_counter()
                del ms
        if not any_valid:
            return [], {"reason": "outside_map", "timing": timing}
        peaks.sort(key=lambda d: -d["score"])
        # NMS across hypotheses (same location found under several yaw/scale)
        sep = max(4 * res, 0.25 * ext)
        kept = nms_peaks(peaks, sep, n_peaks)
        info: Dict[str, Any] = {"timing": timing}
        if len(temps) > 1:
            # The list the nominal template alone would give (what the v2 gate and the LightGlue tile
            # ranking were fitted on); the merged list is for the candidate verifier.
            nom = temps[nom_idx]
            nominal = nms_peaks([p for p in peaks if p["yaw_off"] == nom["yaw_off"] and p["alt_scale"] == nom["alt_scale"]],
                                sep, n_peaks)
            info["nominal_peaks"] = nominal
        else:
            nominal = kept
        if z_samples:
            zs = np.concatenate(z_samples)
            if nominal:
                info["z"] = robust_z(zs, nominal[0]["score"])
            if kept:
                info["z_all"] = robust_z(zs, kept[0]["score"])
        return kept, info

    # ------------------------------------------------------------------
    def localize(self, raw_img: np.ndarray, meta: Dict[str, Any]) -> LocalizationResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        cam = CameraFrame.from_metadata(meta)
        cam.yaw += cfg.yaw_bias_deg
        cam.pitch += cfg.pitch_bias_deg
        cam.roll += cfg.roll_bias_deg
        cam.alt *= cfg.alt_scale
        if not (cam.alt > 5.0) or cam.alt > cfg.max_valid_alt_m:
            return LocalizationResult("no_match", diag={"reason": "bad_alt"})
        if _tilt_deg(cam) > cfg.max_tilt_deg or not nadir_ray_ok(cam):
            return LocalizationResult("no_match", diag={"reason": "attitude"})
        lat0, lon0 = float(meta["lat"]), float(meta["lon"])
        x0, y0 = self.map.lonlat_to_xy(lon0, lat0)
        gamma = self.map.grid_convergence_deg(lon0, lat0)

        img = undistort(to_uint8_robust(raw_img).astype(np.float32), cam)
        coarse, cres, cinfo = self.coarse_search(img, cam, x0, y0, gamma)
        diag: Dict[str, Any] = dict(coarse_res=cres, t_coarse=time.perf_counter() - t0)
        if not coarse:
            return LocalizationResult("no_match", diag={**diag, "reason": cinfo.get("reason", "no_coarse")})
        return self.refine(img, cam, gamma, coarse, cres, cinfo.get("z", 0.0), t0, diag)

    def coarse_search(self, img, cam, x0, y0, gamma):
        """Coarse stage over the whole search disc -> (peaks, coarse_res, info)."""
        cfg = self.cfg
        footprint = 2.0 * cam.cx * cam.alt / cam.fx
        cres = float(np.clip(footprint / cfg.coarse_template_px, cfg.coarse_min_res, cfg.coarse_max_res))
        # Snap to the nearest pre-computed descriptor cache (2 / 4 / 8 / 16 m ...) when the template
        # stays within [1/cache_snap_coarser, cache_snap_finer] of its nominal size: otherwise the
        # whole disc's descriptors are recomputed per image (~350 m: 2.1 m/px -> 2 m cache).
        if cfg.coarse_snap_to_cache:
            snap = pick_cache_resolution(cres, self.map.cache_resolutions(cfg.coarse_n_orient),
                                         cfg.cache_snap_finer, cfg.cache_snap_coarser)
            if snap is not None:
                cres = snap
        radius = cfg.search_radius_m + cfg.search_margin_m
        n_peaks = cfg.n_coarse_peaks
        if cfg.n_coarse_peaks_low > 0 and footprint < cfg.low_footprint_m:
            n_peaks = cfg.n_coarse_peaks_low
        yaw_offs = cfg.coarse_yaw_offsets
        if cfg.coarse_yaw_offsets_low and footprint < (cfg.coarse_yaw_footprint_m or cfg.low_footprint_m):
            yaw_offs = cfg.coarse_yaw_offsets_low
        t_t = time.perf_counter()
        temps = self._templates(img, cam, cres, gamma, yaw_offs, cfg.coarse_alt_scales,
                                cfg.coarse_n_orient, cfg.coarse_descriptor,
                                scales_on_yaw0_only=bool(cfg.coarse_scales_yaw0_only))
        t_t = time.perf_counter() - t_t
        coarse, cinfo = self._search(temps, cres, x0, y0, radius, n_peaks, cfg.coarse_n_orient,
                                     cfg.coarse_descriptor)
        cinfo.setdefault("timing", {})["t_templates"] = t_t
        release()        # the coarse FFT working set (~1 GB on GPU) is not needed after this
        return coarse, cres, cinfo

    def refine(self, img, cam, gamma, coarse, cres, coarse_z, t0, diag=None) -> LocalizationResult:
        """Fine stage (verify every coarse peak, refine the best few) + confidence gate.
        ``t0`` is the image's start time: the verification loop stops at ``time_budget_s``."""
        cfg = self.cfg
        diag = dict(diag or {})
        diag["coarse"] = coarse
        diag["coarse_z"] = coarse_z
        diag.setdefault("coarse_res", cres)

        # ---- fine: re-score each coarse peak ---------------------------
        fres = max(cfg.fine_min_res, cfg.fine_gsd_factor * cam.gsd)
        frad = max(cfg.fine_search_m, 2.5 * cres)
        # tier 1: cheap verification of every coarse peak with the nominal (calibrated) hypothesis
        verify_temps = self._templates(img, cam, fres, gamma, [0.0], [1.0], cfg.n_orient)
        verified = []
        for i, p in enumerate(coarse):
            vp, _ = self._search(verify_temps, fres, p["x"], p["y"], frad, 1, cfg.n_orient)
            if vp:
                v = dict(vp[0])
                v.update(coarse_rank=i, coarse_score=p["score"])
                verified.append(v)
            if time.perf_counter() - t0 > cfg.time_budget_s:
                diag["budget_hit"] = True
                break
        if not verified:
            return LocalizationResult("no_match", diag={**diag, "reason": "no_fine"})
        verified.sort(key=lambda d: -d["score"])
        diag["verified"] = verified
        # tier 2: full yaw x scale refinement of the best few
        fine_temps = self._templates(img, cam, fres, gamma, cfg.fine_yaw_offsets, cfg.fine_alt_scales,
                                     cfg.n_orient)
        fines = []
        for v in verified[: cfg.n_refine]:
            if (cfg.refine_grace_s is not None and fines
                    and time.perf_counter() - t0 > cfg.time_budget_s + float(cfg.refine_grace_s)):
                diag["refine_cut"] = True
                break
            fp, _ = self._search(fine_temps, fres, v["x"], v["y"], cfg.refine_search_m, 1, cfg.n_orient)
            if fp:
                b = dict(fp[0])
                p = coarse[v["coarse_rank"]]
                b.update(coarse_rank=v["coarse_rank"], coarse_score=p["score"], verify_score=v["score"],
                         coarse_shift_m=math.hypot(b["x"] - p["x"], b["y"] - p["y"]))
                fines.append(b)
        if not fines:
            return LocalizationResult("no_match", diag={**diag, "reason": "no_refine"})
        fines.sort(key=lambda d: -d["score"])
        best = fines[0]
        diag.update(fine=fines, fine_res=fres, t_total=time.perf_counter() - t0)
        lon, lat = self.map.xy_to_lonlat(best["x"], best["y"])
        diag["features"] = confidence_features(best, fines, coarse, diag, cam)
        conf = float(self.confidence_fn(diag["features"]))
        status = "match" if conf >= cfg.min_confidence else "no_match"
        return LocalizationResult(status, lat, lon, conf, diag)


def pick_cache_resolution(cres: float, available: Sequence[float], finer: float = 1.25,
                          coarser: float = 1.6) -> Optional[float]:
    """Pre-computed cache resolution to use for a nominal coarse resolution ``cres``: the nearest
    one in log space (ties -> finer) among those that keep the template within
    [1/coarser, finer] of its nominal size.  None when no cache qualifies (compute on the fly)."""
    ok = [r for r in available if cres / finer <= r <= cres * coarser]
    if not ok:
        return None
    return min(ok, key=lambda r: (abs(math.log(r / cres)), r))


def confidence_features(best, fines, coarse, diag, cam) -> Dict[str, float]:
    """Scalar features describing how distinctive / consistent the match is."""
    c1 = coarse[0]["score"]
    c2 = coarse[1]["score"] if len(coarse) > 1 else 0.0
    sep = 3 * diag.get("coarse_res", 2.0) + 5
    others = [f["score"] for f in fines[1:] if math.hypot(f["x"] - best["x"], f["y"] - best["y"]) > sep]
    f2 = max(others) if others else 0.0
    ver = diag.get("verified", [])
    v1 = ver[0]["score"] if ver else best["score"]
    vo = [v["score"] for v in ver[1:] if math.hypot(v["x"] - best["x"], v["y"] - best["y"]) > sep]
    v2 = max(vo) if vo else 1e-3
    return {
        "coarse_s1": c1,
        "coarse_margin": c1 - c2,
        "coarse_ratio": c1 / max(c2, 1e-3),
        "coarse_z": float(diag.get("coarse_z", 0.0)),
        "fine_s1": best["score"],
        "fine_margin": best["score"] - f2,
        "fine_ratio": best["score"] / max(f2, 1e-3),
        "verify_s1": v1,
        "verify_margin": v1 - v2,
        "verify_ratio": v1 / max(v2, 1e-3),
        "n_verified": float(len(ver)),
        "best_coarse_rank": float(best.get("coarse_rank", 0)),
        "best_coarse_score": float(best.get("coarse_score", c1)),
        "coarse_shift_m": float(best.get("coarse_shift_m", 0.0)),
        "abs_yaw_off": abs(float(best.get("yaw_off", 0.0))),
        "abs_log_scale": abs(math.log(float(best.get("alt_scale", 1.0)))),
        "log_alt": math.log(max(cam.alt, 1.0)),
        "tilt_deg": _tilt_deg(cam),
    }


def _tilt_deg(cam: CameraFrame) -> float:
    c = math.cos(math.radians(cam.pitch)) * math.cos(math.radians(cam.roll))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def default_confidence(f: Dict[str, float]) -> float:
    """Heuristic logistic confidence (used until a calibrated model exists)."""
    x = 8.0 * (f["fine_ratio"] - 1.0) + 4.0 * (f["coarse_ratio"] - 1.0) - 1.5
    return 1.0 / (1.0 + math.exp(-x))


def load_confidence_model(path: Optional[str]):
    """
    Load a calibrated logistic model ``{"features": [...], "coef": [...],
    "intercept": b, "mean": [...], "std": [...]}`` written by
    ``scripts/calibrate_confidence.py``.  Falls back to the heuristic.
    """
    import json
    from pathlib import Path

    if not path or not Path(path).exists():
        if path:
            logger.warning("Confidence model %s not found; using heuristic.", path)
        return default_confidence
    m = json.loads(Path(path).read_text())
    names = m["features"]
    coef = np.asarray(m["coef"], float)
    mean = np.asarray(m["mean"], float)
    std = np.asarray(m["std"], float)
    b = float(m["intercept"])
    # Guard against extrapolation outside the fitting data (for example altitude above the dev range):
    # raw features are clamped to the fitted range when the model stores one, and every standardised
    # feature is clamped to +-z_clip standard deviations.
    lo = np.asarray(m["range"][0], float) if m.get("range") else None
    hi = np.asarray(m["range"][1], float) if m.get("range") else None
    z_clip = float(m.get("z_clip", 5.0))

    def fn(f: Dict[str, float]) -> float:
        x = np.array([f.get(n, 0.0) for n in names], float)
        if lo is not None:
            x = np.clip(x, lo, hi)
        z = float(np.clip((x - mean) / std, -z_clip, z_clip) @ coef + b)
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

    return fn
