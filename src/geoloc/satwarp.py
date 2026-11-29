"""
Satellite-to-camera verification ("satwarp", after HYBRID_SATWARP.md).

Instead of warping the low-resolution thermal frame onto a north-up ground grid
(rotated diamond, filler, interpolation), the *satellite* around a candidate
nadir position is rendered into the UAV camera's own view (same K, attitude and
height; a virtual camera ``pad`` x larger than the frame so a few tens of metres
of coarse error stay inside the render).  The untouched (undistorted) thermal
frame is matched against each render with SuperPoint + MINIMA-LightGlue (the
kit's engine), both sides are mapped back to ground coordinates through the
known homographies, and a similarity is fitted ground -> ground.  With a correct
attitude the true transform is a pure translation; the nadir is
``candidate + A[:, 2]``.

Differences from the teammate's reference implementation (XoFTR, 300 m tiles,
sliding windows): renders are centred on our dense coarse peaks (no tiles, no
windows), the matcher is SuperPoint + MINIMA-LightGlue, and the geometry is this
repository's camera model (src/geoloc/geometry.py, incl. grid convergence and the
camera calibration), the same one the dense search uses.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.geoloc.geometry import CameraFrame, pixel_to_ground_homography


def _r(v, nd: int):
    """Rounded float for the per-fit diagnostics record; None when missing or not finite."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _grid_rotation(gamma_deg: float) -> np.ndarray:
    a = math.radians(gamma_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _apply(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3]


def thermal_local_contrast(raw: np.ndarray, mode: str) -> np.ndarray:
    """Round 13 experiment: 16-bit thermal -> 8 bit with the local contrast step *before* the 8-bit quantisation.
    The kit path stretches p1..p99 into 256 levels first; on wide-range frames (hot spots, th_range ~1500 counts) that
    leaves ~6 counts per level and the soft scene detail of high-altitude frames is lost before CLAHE sees it.
      clahe16: clip to p0.5..p99.5, spread over 16 bit, CLAHE on the 16-bit image (clip 2.8, 8x8), then 8 bit + bilateral
      lcn:     local contrast normalisation in float, (f - mean_30) / std_30, clipped to +-3 sigma, then 8 bit + bilateral
    Per image, no constants fitted to a dataset beyond the kit's own CLAHE / bilateral settings."""
    f = raw.astype(np.float32)
    if mode == "clahe16":
        lo, hi = np.percentile(f, (0.5, 99.5))
        u16 = (np.clip((f - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0) * 65535.0).astype(np.uint16)
        u16 = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(u16)
        u8 = (u16 // 257).astype(np.uint8)
    else:
        m = cv2.GaussianBlur(f, (0, 0), 30.0)
        d = f - m
        s = np.sqrt(np.maximum(cv2.GaussianBlur(d * d, (0, 0), 30.0), 1e-6))
        u8 = ((np.clip(d / s, -3.0, 3.0) + 3.0) / 6.0 * 255.0).astype(np.uint8)
    return cv2.bilateralFilter(u8, d=5, sigmaColor=25, sigmaSpace=25)


def pyramid_factor(gsd: float, res: float, src_px_per_thermal_px: float = 2.0) -> int:
    """Power-of-two decimation of the satellite mosaic (native ``res`` m/px) for a frame with ground
    sample distance ``gsd``: the coarsest level that still gives ``src_px_per_thermal_px`` source
    pixels per thermal pixel (0.5 m mosaic: 1 up to ~400 m, 2 at ~500 m, 4 at ~1000 m, 8 at ~3000 m)."""
    f = 1
    while res * f * 2 <= gsd / src_px_per_thermal_px:
        f *= 2
    return f


class SatWarp:
    def __init__(self, mosaic_path: str, engine, pad: float = 1.5, upscale: float = 2.0,
                 ransac_px: float = 3.0, scale_range=(0.80, 1.25), max_rot_deg: float = 10.0,
                 min_matches: int = 6, early_stop: Optional[Dict[str, Any]] = None,
                 max_keypoints: Optional[int] = None, dominant: Optional[Dict[str, Any]] = None,
                 pose_record: bool = False, render_blur_px: float = 0.0, src_px_per_px: float = 2.0,
                 pose_variants=None, render_blur_ramp=None, polarity_check=None) -> None:
        import rasterio
        self.ds = rasterio.open(mosaic_path)
        self.res = abs(self.ds.transform.a)
        self.L, self.T = self.ds.transform.c, self.ds.transform.f
        self.engine = engine
        self.pad, self.up = float(pad), float(upscale)
        self.ransac_px, self.scale_range, self.max_rot = ransac_px, scale_range, max_rot_deg
        self.min_matches = min_matches
        # optional early stopping of the candidate loop: after ``n_min`` candidates, stop as soon as the
        # running decision has >= ``min_inliers`` inliers and >= ``min_ratio`` x the best rival
        # (chosen offline from record-all runs: scripts/analyze_candidates.py).  None = verify all.
        self.early_stop = dict(early_stop) if early_stop else None
        # v6 (docs/V6_EXPERIMENTS.md): SuperPoint keypoints per side for this verifier (None = the engine's
        # setting, 1024), and the "dominant fit" rotation tolerance (None = off): a fit that fails only the
        # rotation limit, with |rot| <= max_rot_deg, >= min_inliers and >= ratio x every geometry-OK fit
        # farther than max(3 sigma, 25 m), counts as geometry-OK in the decision.
        self.max_kp = int(max_keypoints) if max_keypoints else None
        self.dominant = dict(dominant) if dominant else None
        # experiments (docs/POKHRAN_ANALYSIS.md), all off by default = v6b:
        # pose_record: keep each fit's matches and record the camera-pose variants of the winning fit
        #   (src/geoloc/pose_refine.py) next to the answer; the answer itself is unchanged.
        # render_blur_px: extra Gaussian blur (render pixels) of the satellite render, to bring its detail
        #   down to the thermal frame's at high altitude.  src_px_per_px: satellite source pixels read per
        #   thermal pixel (pyramid level; 2 = v6b).
        self.pose_record = bool(pose_record)
        self.pose_variants = list(pose_variants) if pose_variants else None     # None = all (record mode)
        if self.pose_record:
            from src.geoloc.pose_refine import warm_up
            warm_up()
        self.render_blur_px = float(render_blur_px)
        # v7.2 candidate (round 7): scale the render blur by how much the satellite is shrunk into the
        # render, r = frame GSD / satellite level res (source px per render px). Blur = 0 at r <= lo,
        # full at r >= hi, linear between. An enlarged render (low frame, r < 1) has no extra detail to
        # remove. None = constant blur (v7.1).
        self.render_blur_ramp = tuple(float(v) for v in render_blur_ramp) if render_blur_ramp else None
        # v7.7 candidate (round 15): per-image polarity choice. The top ``top`` candidates are verified with the frame
        # as received and inverted; the main pass uses the inverted frame when its best geometry-OK fit has
        # >= min_inliers and >= ratio x the as-received one. Variants' ``invert`` is then relative to that choice.
        # Night proxy probe: inverted frames give 421 vs 354 accepted (0 fooled). None = off (v7.6).
        # ``min_time_s``: skip the check when less of the pass's budget is left (slow hardware).
        self.polarity_check = dict(polarity_check) if polarity_check else None
        self._main_invert = False
        self.src_px_per_px = float(src_px_per_px)
        self._pose_ctx = None

    # ------------------------------------------------------------------
    def _features(self, img_u8: np.ndarray, valid: np.ndarray) -> Dict[str, Any]:
        """SuperPoint at ``upscale`` x (no further resize), keypoints kept inside the eroded mask.
        Keypoints are returned in the *original* (un-upscaled) pixel frame via ``self.up``."""
        e = self.engine
        torch = e.torch
        if self.up != 1.0:
            size = (int(round(img_u8.shape[1] * self.up)), int(round(img_u8.shape[0] * self.up)))
            img_u8 = cv2.resize(img_u8, size, interpolation=cv2.INTER_CUBIC)
            valid = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(img_u8)).float()[None, None].to(e.device) / 255.0
            conf = e.sp_crop.conf
            kp0 = conf.max_num_keypoints
            if self.max_kp:
                conf.max_num_keypoints = self.max_kp
            try:
                f = e.sp_crop.extract(t, resize=None)
            finally:
                conf.max_num_keypoints = kp0
            safe = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
            k = f["keypoints"][0].cpu().numpy()
            xs = np.clip(np.rint(k[:, 0]).astype(int), 0, safe.shape[1] - 1)
            ys = np.clip(np.rint(k[:, 1]).astype(int), 0, safe.shape[0] - 1)
            take = torch.from_numpy(safe[ys, xs]).to(e.device)
            return dict(keypoints=f["keypoints"][:, take, :], keypoint_scores=f["keypoint_scores"][:, take],
                        descriptors=f["descriptors"][:, take, :], image_size=f["image_size"])

    def prepare_query(self, raw: np.ndarray, cam: CameraFrame, gamma_deg: float,
                      invert: bool = False) -> Optional[Dict[str, Any]]:
        """Thermal side (once per image): kit normalisation, undistortion, features, homographies.
        ``invert`` (v6 variant pass): thermal intensities inverted before normalisation (hot <-> cold)."""
        from fine_engine import normalize_thermal_16bit
        if invert:
            raw = (int(raw.max()) + int(raw.min()) - raw.astype(np.int64)).astype(raw.dtype)
        prep = getattr(self, "thermal_prep", "kit")
        if prep == "plain":     # experiment: percentile stretch only (no bilateral / CLAHE)
            f32 = raw.astype(np.float32)
            p1, p99 = np.percentile(f32, (1.0, 99.0))
            u8 = (np.clip((f32 - p1) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * 255.0).astype(np.uint8)
        elif prep in ("clahe16", "lcn"):
            u8 = thermal_local_contrast(raw, prep)
        else:
            u8 = normalize_thermal_16bit(raw)
        und = cv2.undistort(u8, cam.K, cam.dist) if np.any(cam.dist) else u8
        valid = (cv2.undistort(np.full(u8.shape, 255, np.uint8), cam.K, cam.dist) > 250
                 if np.any(cam.dist) else np.ones(u8.shape, bool))
        if valid.mean() < 0.5:
            return None
        und = und.copy()
        und[~valid] = int(und[valid].mean())
        self._pose_ctx = (cam, gamma_deg)
        H_i2g = _grid_rotation(gamma_deg) @ pixel_to_ground_homography(cam)   # undistorted px -> grid (E,N) m
        h, w = und.shape
        Wv, Hv = int(round(w * self.pad)), int(round(h * self.pad))
        dx, dy = (Wv - w) / 2.0, (Hv - h) / 2.0
        S = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.0]])               # render px -> camera px
        H_r2g = H_i2g @ S
        corners = np.array([[0, 0], [Wv, 0], [Wv, Hv], [0, Hv]], float)
        g = np.c_[corners, np.ones(4)] @ H_r2g.T
        if np.any(g[:, 2] <= 1e-6):
            return None
        ground = g[:, :2] / g[:, 2:3]
        feats = self._features(und, valid)
        gsd = max(cam.alt, 1.0) / cam.fx
        return dict(feats=feats, H_i2g=H_i2g, H_r2g=H_r2g, size=(Wv, Hv), ground_corners=ground,
                    gsd=gsd, n_kp=int(feats["keypoints"].shape[1]), und=und, valid=valid)

    # ------------------------------------------------------------------
    def _render(self, q, cx: float, cy: float):
        """Satellite around candidate nadir (cx, cy) rendered into the (padded) camera view."""
        from rasterio.windows import Window
        from fine_core import normalize_satellite
        from rasterio.enums import Resampling
        gc = q["ground_corners"]
        # Pyramid level: read the satellite at the coarsest power-of-two multiple of the native
        # resolution that still gives >= 2 source pixels per thermal pixel.  With internal
        # overviews this is a cheap decimated read at any altitude (100 m: native 0.5 m;
        # 1000 m: 2 m; 3000 m: 4 m); without overviews rasterio decimates on the fly.
        f = pyramid_factor(q["gsd"], self.res, self.src_px_per_px)
        res = self.res * f
        margin = 4 * res
        x0, x1 = cx + gc[:, 0].min() - margin, cx + gc[:, 0].max() + margin
        y0, y1 = cy + gc[:, 1].min() - margin, cy + gc[:, 1].max() + margin
        c0 = int(math.floor((x0 - self.L) / res)); c1 = int(math.ceil((x1 - self.L) / res))
        r0 = int(math.floor((self.T - y1) / res)); r1 = int(math.ceil((self.T - y0) / res))
        if (c1 - c0) * (r1 - r0) > 16_000_000:    # bounded RAM (dev max is ~2 Mpx)
            return None
        if f == 1:
            win = self.ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=0)
        else:
            win = self.ds.read(1, window=Window(c0 * f, r0 * f, (c1 - c0) * f, (r1 - r0) * f),
                               out_shape=(r1 - r0, c1 - c0), boundless=True, fill_value=0,
                               resampling=Resampling.average)
        valid = win > 0
        if valid.mean() < 0.3:
            return None
        try:
            sat, _ = normalize_satellite(win.astype(np.float32), valid)
        except ValueError:
            return None
        # render px -> grid (E,N) rel. candidate -> window px
        T = np.array([[1 / res, 0, (cx - self.L) / res - c0],
                      [0, -1 / res, (self.T - cy) / res - r0], [0, 0, 1.0]])
        M = T @ q["H_r2g"]
        Wv, Hv = q["size"]
        ratio = q["gsd"] / res                    # render px per window px  (<1 => minification)
        src = sat
        if ratio > 1.5:                           # anti-alias before strong minification
            src = cv2.GaussianBlur(sat, (0, 0), 0.5 * ratio)
        render = cv2.warpPerspective(src, M, (Wv, Hv), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rmask = cv2.warpPerspective(valid.astype(np.uint8), M, (Wv, Hv),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        if rmask.mean() < 0.3:
            return None
        render[~rmask] = int(render[rmask].mean())
        sigma = self.render_blur_px
        if sigma > 0 and self.render_blur_ramp is not None:
            lo, hi = self.render_blur_ramp
            sigma *= min(max((ratio - lo) / max(hi - lo, 1e-6), 0.0), 1.0)
        if sigma > 0.05:
            render = cv2.GaussianBlur(render, (0, 0), sigma)
        return render, rmask

    def verify(self, q, cx: float, cy: float) -> Dict[str, Any]:
        out = dict(x=cx, y=cy, inliers=0, matches=0, geom_ok=False, scale=float("nan"), rot=float("nan"))
        r = self._render(q, cx, cy)
        if r is None:
            out["reason"] = "render_empty"
            return out
        render, rmask = r
        f = self._features(render, rmask)
        a, b = self.engine.matches(q["feats"], f)
        return self._fit(q, a / self.up, b / self.up, out)

    def verify_dense(self, q, cx: float, cy: float, dm) -> Dict[str, Any]:
        """v5: as ``verify`` but with a detector-free cross-modal matcher (src/geoloc/dense_match.py)
        on the undistorted thermal frame (padded to the render size) and the satellite render."""
        out = dict(x=cx, y=cy, inliers=0, matches=0, geom_ok=False, scale=float("nan"), rot=float("nan"))
        r = self._render(q, cx, cy)
        if r is None:
            out["reason"] = "render_empty"
            return out
        render, rmask = r
        a, b, _ = dm.match(q["und"], q["valid"], render, rmask)
        return self._fit(q, a, b, out)

    def _fit(self, q, a: np.ndarray, b: np.ndarray, out: Dict[str, Any]) -> Dict[str, Any]:
        """Similarity RANSAC in ground metres between thermal px ``a`` and render px ``b`` (original scale)."""
        cx, cy = out["x"], out["y"]
        out["matches"] = len(a)
        if len(a) < self.min_matches:
            return out
        g0 = _apply(q["H_i2g"], a)                # thermal -> ground rel. true nadir
        g1 = _apply(q["H_r2g"], b)                # render  -> ground rel. candidate
        thr = self.ransac_px * max(q["gsd"], self.res)
        A, inl = cv2.estimateAffinePartial2D(g0.astype(np.float32), g1.astype(np.float32), method=cv2.RANSAC,
                                             ransacReprojThreshold=thr, maxIters=5000, confidence=0.999)
        if A is None:
            return out
        inl = inl.ravel().astype(bool)
        s = float(math.hypot(A[0, 0], A[1, 0])); rot = float(math.degrees(math.atan2(A[1, 0], A[0, 0])))
        res = np.linalg.norm(g0[inl] @ A[:, :2].T + A[:, 2] - g1[inl], axis=1) if inl.any() else np.array([np.nan])
        scale_ok = bool(self.scale_range[0] <= s <= self.scale_range[1])
        out.update(inliers=int(inl.sum()), scale=s, rot=rot, x=cx + float(A[0, 2]), y=cy + float(A[1, 2]),
                   rmse=float(np.sqrt(np.mean(res ** 2))),
                   geom_ok=bool(scale_ok and abs(rot) <= self.max_rot))
        dom = self.dominant
        out["rot_loose"] = bool(dom and scale_ok and not out["geom_ok"]
                                and abs(rot) <= float(dom.get("max_rot_deg", 20.0))
                                and inl.sum() >= int(dom.get("min_inliers", 60)))
        if out["rot_loose"]:
            out["dom_ratio"] = float(dom.get("ratio", 4.0))
        if self.pose_record:   # kept for SatWarp._pose (never serialised: the fit records are explicit tuples)
            out["_m"] = (np.asarray(a, float), g1.astype(float), inl, A.astype(float), float(thr), float(cx), float(cy))
        if inl.sum() >= 3:   # spread of inliers (ground m): guards against clustered spurious matches
            out["spread"] = float(np.sqrt(np.prod(np.maximum(np.std(g0[inl], axis=0), 1e-3))))
        return out

    # ------------------------------------------------------------------
    def run(self, raw, cam: CameraFrame, gamma_deg: float, candidates: Sequence[Dict[str, Any]],
            sigma_m: float, deadline: float) -> Dict[str, Any]:
        """Verify candidate nadirs (in order) until ``deadline`` (perf_counter); decide like the
        teammate's ``decide``: best inliers among geometry-OK fits, agreeing fits within
        max(3 sigma, 25 m) averaged, rival = best inlier count farther away."""
        t0 = time.perf_counter()
        self._last = (None, [])       # a rescue must never see the previous frame's query
        self._main_invert = False
        q = self.prepare_query(raw, cam, gamma_deg)
        if q is None:
            return dict(ok=False, reason="warp_failed", n_verified=0, t=time.perf_counter() - t0)
        pre: Dict[int, Dict[str, Any]] = {}       # fits already computed by the polarity check (chosen polarity)
        pol: Dict[str, Any] = {}
        pc = self.polarity_check
        # round 16: the check runs only with >= min_time_s of this pass's budget left (a 6x slow clock lost 153
        # points to it: the extra query + verifies pushed frames past the deadline). Missing = always run.
        if pc and candidates and deadline - time.perf_counter() >= float(pc.get("min_time_s", 0.0)):
            qi = self.prepare_query(raw, cam, gamma_deg, invert=True)
            if qi is not None:
                k = min(int(pc.get("top", 3)), len(candidates))
                fa, fb = [], []
                for i in range(k):
                    if time.perf_counter() > deadline:
                        break
                    c = candidates[i]
                    fa.append(self.verify(q, c["x"], c["y"])); fb.append(self.verify(qi, c["x"], c["y"]))
                best = lambda fs: max([f["inliers"] for f in fs if f["geom_ok"]], default=0)
                ia, ib = best(fa), best(fb)
                inv = ib >= float(pc.get("min_inliers", 15)) and ib >= float(pc.get("ratio", 1.5)) * max(ia, 1)
                pol = dict(pol_inliers=float(ia), pol_inliers_inv=float(ib), pol_inv=float(inv))
                if inv:
                    q, self._main_invert = qi, True
                for i, f in enumerate(fb if inv else fa):
                    pre[i] = f
        fits: List[Dict[str, Any]] = []
        es = self.early_stop
        stopped_early = False
        for i, c in enumerate(candidates):
            if time.perf_counter() > deadline:
                break
            v = pre[i] if i in pre else self.verify(q, c["x"], c["y"])
            v.update(rank=i, source=c.get("source", "dense"))
            fits.append(v)
            if es and len(fits) >= int(es.get("n_min", 20)):
                dec = self._decide(fits, sigma_m)
                if (dec is not None and dec["inliers"] >= float(es.get("min_inliers", 40))
                        and dec["inliers"] >= float(es.get("min_ratio", 1.5)) * dec["rival"]):
                    stopped_early = True
                    break
        out: Dict[str, Any] = dict(ok=False, n_verified=len(fits), n_kp=q["n_kp"], t=time.perf_counter() - t0,
                                   early_stop=stopped_early, **pol,
                                   # per-candidate record (rank, inliers, geometry ok, x, y, matches) for
                                   # offline studies of list depth and early stopping
                                   fits=[(f["rank"], f["inliers"], bool(f["geom_ok"]), round(f["x"], 1),
                                          round(f["y"], 1), f["matches"], _r(f.get("scale"), 4), _r(f.get("rot"), 2)) for f in fits])
        self._last = (q, fits)        # v5: kept for an optional rescue pass (SatWarp.rescue)
        dec = self._decide(fits, sigma_m)
        if dec is None:
            out["reason"] = "no_valid_fit"
            return out
        out.update(ok=True, **dec)
        if self.pose_record:
            out["pose"] = self._pose(fits, dec)
        return out

    def _pose(self, fits: Sequence[Dict[str, Any]], dec: Dict[str, Any]) -> Dict[str, float]:
        """Record-only: camera-pose variants (pose_refine.VARIANTS) of the winning fit's matches."""
        try:
            from src.geoloc.pose_refine import record_variants
            best = next((f for f in fits if f.get("rank") == dec["best_rank"] and f.get("inliers") == dec["inliers"]
                         and f.get("source") == dec["best_source"] and "_m" in f), None)
            if best is None or self._pose_ctx is None:
                return {}
            t0 = time.perf_counter()
            a, g1, inl, A, thr, cx, cy = best["_m"]
            cam, gamma = self._pose_ctx
            rec = record_variants(cam, gamma, a, g1, inl, A, thr, cx, cy, only=self.pose_variants)
            rec["fit_x"], rec["fit_y"] = float(best["x"]), float(best["y"])      # this fit alone (before averaging)
            rec["t"] = time.perf_counter() - t0
            return rec
        except Exception as exc:       # noqa: BLE001  (diagnostics must never break the localiser)
            return {"error": 1.0}

    def rescue(self, candidates: Sequence[Dict[str, Any]], sigma_m: float, deadline: float,
               top: int = 3, step_m: float = 4.0, variants: Optional[Sequence[Dict[str, Any]]] = None,
               variant_top: int = 0, variant_deadline: Optional[float] = None,
               raw=None, cam: Optional[CameraFrame] = None, gamma_deg: float = 0.0) -> Dict[str, Any]:
        """v5 (off unless hybrid.satwarp.rescue is set): after a run that was not accepted, re-verify the
        top candidates by inliers at four centres shifted by +-step_m (diagonals) and decide again over
        all fits.  The verifier is bimodal in the render centre on hard frames (docs/RETRIEVAL_STUDY.md
        section 5.3), so a few metres can turn 5 inliers into 60."""
        t0 = time.perf_counter()
        q, fits = getattr(self, "_last", (None, []))
        out: Dict[str, Any] = dict(ok=False, n_extra=0, t=0.0)
        if q is None or not fits:
            return out
        base = sorted(fits, key=lambda f: -f["inliers"])[:int(top)]
        extra: List[Dict[str, Any]] = []
        for f in base:
            c = candidates[f["rank"]]
            for dx, dy in ((-step_m, -step_m), (-step_m, step_m), (step_m, -step_m), (step_m, step_m)):
                if time.perf_counter() > deadline:
                    break
                v = self.verify(q, c["x"] + dx, c["y"] + dy)
                v.update(rank=f["rank"], source=str(c.get("source", "dense")) + "_jit")
                extra.append(v)
        # v6 variant pass (off unless variants are given): the first ``variant_top`` candidates of the list
        # re-verified with other matcher inputs (thermal inversion, another upscale, another keypoint count).
        # On declined frames the truth is usually high in the list but weak in the main pass, and which input
        # recovers it varies from frame to frame (docs/V6_EXPERIMENTS.md step 2).
        n_var = 0
        if variants and variant_top > 0 and raw is not None and cam is not None:
            vdl = variant_deadline or deadline
            up0, kp0, bl0, sr0 = self.up, self.max_kp, self.render_blur_px, self.src_px_per_px
            tp0 = getattr(self, "thermal_prep", "kit")
            try:
                for spec in variants:
                    if time.perf_counter() > vdl:
                        break
                    # round 13: thermal 16 -> 8 bit conversion per variant ("lcn" / "clahe16"; missing = the main pass's)
                    self.thermal_prep = str(spec.get("prep", tp0))
                    self.up = float(spec.get("upscale", up0))
                    self.max_kp = int(spec["keypoints"]) if spec.get("keypoints") else kp0
                    # v7 round 4: render blur / satellite pyramid level per variant (missing = the main pass's)
                    self.render_blur_px = float(spec.get("blur", bl0))
                    self.src_px_per_px = float(spec.get("src", sr0))
                    qv = self.prepare_query(raw, cam, gamma_deg,
                                            invert=bool(spec.get("invert", False)) != bool(self._main_invert))
                    if qv is None:
                        continue
                    tag = str(spec.get("tag", "var"))
                    for i, c in enumerate(candidates[:int(variant_top)]):
                        if time.perf_counter() > vdl:
                            break
                        v = self.verify(qv, c["x"], c["y"])
                        v.update(rank=i, source=str(c.get("source", "dense")) + "_" + tag)
                        extra.append(v); n_var += 1
            finally:
                self.up, self.max_kp, self.render_blur_px, self.src_px_per_px = up0, kp0, bl0, sr0
                self.thermal_prep = tp0
        dec = self._decide(list(fits) + extra, sigma_m)
        out.update(n_extra=len(extra), n_variant=n_var, t=time.perf_counter() - t0,
                   extra_fits=[(f["rank"], f["inliers"], bool(f["geom_ok"]), round(f["x"], 1), round(f["y"], 1),
                                f["matches"], _r(f.get("scale"), 4), _r(f.get("rot"), 2)) for f in extra])
        if dec is not None:
            out.update(ok=True, **dec)
            if self.pose_record:
                out["pose"] = self._pose(list(fits) + extra, dec)
        return out

    def check_points(self, points: Sequence[Tuple[float, float]], deadline: float, step_m: float = 4.0,
                     variants: Optional[Sequence[Dict[str, Any]]] = None, raw=None,
                     cam: Optional[CameraFrame] = None, gamma_deg: float = 0.0) -> List[Dict[str, Any]]:
        """v8 (hybrid.mind_pass): verify extra nadir positions that are *not* in the candidate list, without
        touching the main run's state.  Most useful checks first, so a deadline cut drops the least useful:
        (1) the base query at every point, (2) every variant input (rescue spec: invert / upscale / keypoints) at
        every point, (3) the base query at the four +-step_m diagonal shifts of every point.  Stops at ``deadline``.
        Uses the main run's base query when there is one.  Fits get rank = point index and source
        mind / mind_<tag> / mind_jit."""
        out: List[Dict[str, Any]] = []
        q = (getattr(self, "_last", (None, [])) or (None, []))[0]
        if q is None and raw is not None and cam is not None:
            q = self.prepare_query(raw, cam, gamma_deg)
        if q is None:
            return out

        def check(qq, x, y, src, k):
            v = self.verify(qq, x, y)
            v.update(rank=k, source=src)
            out.append(v)

        for k, (x, y) in enumerate(points):
            if time.perf_counter() > deadline:
                return out
            check(q, x, y, "mind", k)
        if variants and raw is not None and cam is not None:
            up0, kp0 = self.up, self.max_kp
            try:
                for spec in variants:
                    if time.perf_counter() > deadline:
                        return out
                    self.up = float(spec.get("upscale", up0))
                    self.max_kp = int(spec["keypoints"]) if spec.get("keypoints") else kp0
                    qv = self.prepare_query(raw, cam, gamma_deg, invert=bool(spec.get("invert", False)))
                    if qv is None:
                        continue
                    for k, (x, y) in enumerate(points):
                        if time.perf_counter() > deadline:
                            return out
                        check(qv, x, y, "mind_" + str(spec.get("tag", "var")), k)
            finally:
                self.up, self.max_kp = up0, kp0
        if step_m > 0:
            for k, (x, y) in enumerate(points):
                for dx, dy in ((-step_m, -step_m), (-step_m, step_m), (step_m, -step_m), (step_m, step_m)):
                    if time.perf_counter() > deadline:
                        return out
                    check(q, x + dx, y + dy, "mind_jit", k)
        return out

    @staticmethod
    def _decide(fits: Sequence[Dict[str, Any]], sigma_m: float) -> Optional[Dict[str, Any]]:
        """Best inliers among geometry-OK fits; agreeing fits within max(3 sigma, 25 m) averaged
        (inlier-weighted); rival = best inlier count farther away.  None without a valid fit."""
        R = max(3.0 * sigma_m, 25.0)
        good = [f for f in fits if f["geom_ok"]]
        # v6 dominant fits (SatWarp.dominant): rotation outside the limit but far stronger than any
        # geometry-OK fit elsewhere -> treated as geometry-OK (off: no fit carries rot_loose)
        loose = [f for f in fits if f.get("rot_loose")]
        if loose:
            for f in loose:
                far = max([g["inliers"] for g in good if math.hypot(g["x"] - f["x"], g["y"] - f["y"]) > R], default=0)
                if f["inliers"] >= f.get("dom_ratio", 4.0) * far:
                    good.append(f)
        good = sorted(good, key=lambda f: -f["inliers"])
        if not good:
            return None
        best = good[0]
        d = lambda f: math.hypot(f["x"] - best["x"], f["y"] - best["y"])
        agree = [f for f in good if d(f) <= R and f["inliers"] >= 0.5 * best["inliers"]]
        rival = max([f["inliers"] for f in good if d(f) > R], default=0)
        w = np.array([f["inliers"] for f in agree], float)
        return dict(x=float(np.dot(w, [f["x"] for f in agree]) / w.sum()),
                    y=float(np.dot(w, [f["y"] for f in agree]) / w.sum()),
                    inliers=best["inliers"], rival=rival, n_agree=len(agree), best_rank=best["rank"],
                    best_source=best["source"], scale=best["scale"], rot=best["rot"],
                    dominant=bool(best.get("rot_loose", False)),
                    rmse=best.get("rmse", float("nan")), spread=best.get("spread", 0.0),
                    matches=best["matches"])
