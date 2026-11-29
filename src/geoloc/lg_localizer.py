"""
Two-stage localiser: coarse candidates -> SuperPoint + MINIMA-LightGlue verification.

    coarse = "swin"  : Swin-Tiny global descriptors over the 5 km disc (src/geoloc/swin_coarse.py)
    coarse = "dense" : CFOG/FFT coarse peaks of the dense localiser, mapped to kit tiles
    fine             : the kit's frozen "A" fine search (src/geoloc/lg_fine/query.py) on the
                       top-10 800 m tiles, exactly the kit's ten-tile contract
    gate             : calibrated logistic model on fine-search features
                       (scripts/calibrate_confidence.py); falls back to the kit's review gate

``hybrid`` (dense coarse only) adds two more branches on the *same* coarse peaks:

    satwarp : satellite rendered into the camera view at each candidate nadir (dense peaks
              interleaved with Swin windows), SuperPoint + MINIMA-LightGlue (src/geoloc/satwarp.py)
    v2      : the dense localiser's CFOG verification / refinement and its calibrated gate

and answers with the first branch, in an altitude-dependent order, whose gate accepts,
under one wall-clock deadline.  ``record_all`` (development only) runs every branch with
its own default budget and records all of them, so decision rules can be fitted offline.

Search never reads ground truth; reference tiles are built from the mosaic only.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.geoloc import lg_fine  # noqa: F401  (sets up kit import paths / TORCH_HOME)
from src.geoloc.geometry import CameraFrame, nadir_ray_ok, orthorectify, to_uint8_robust, undistort
from src.geoloc.localizer import DenseLocalizer, LocalizerConfig, _tilt_deg, load_confidence_model
from src.geoloc.matcher import release
from src.geoloc.refmap import ReferenceMap
from src.scoring import sigma_for

logger = logging.getLogger(__name__)

CAMERA = ["alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
          "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]
_Row = collections.namedtuple("_Row", ["filename"] + CAMERA)

# Frozen "A" profile from hp3_midterm_team/runtime.py (unchanged).
UNLIMITED_S = 1e9            # "no time limit" (online.time_limit false): a deadline that is never reached
KIT_A = dict(fine_budget_s=20.0, margin_s=1., verification_reserve_s=6., extract_resize=1024,
             tile_keypoints=2048, crop_keypoints=1024, memory_tiles=16, sat_bands=None,
             share_query_features=False, clip_origins=False, source="both", fft_window_size_m=0,
             learned_budget=10, fft_budget=10, learned_first=False, window_size_m=0,
             max_rotation_deg=15., hypothesis_radius_m=45., gate="review", min_inliers=9,
             local_rescue=True, rescue_query_window=512, rescue_seeds=2,
             rescue_seed_scale_range=[.75, 1.30], rescue_satellite_window_m=0, extra_verifications=0)

LG_FEATURES = ["lg_inliers", "lg_inlier_frac", "lg_cluster", "lg_minor_std", "lg_rmse",
               "lg_abs_log_scale", "lg_rot", "lg_coverage", "lg_extrap", "lg_ratio",
               "lg_alternatives", "lg_two_sources", "lg_rescue", "kit_accept",
               "coarse_tile_rank", "coarse_tile_s1", "coarse_tile_ratio", "log_alt", "tilt_deg"]
SW_FEATURES = ["sw_inliers", "sw_rival", "sw_ratio", "sw_agree", "sw_rank", "sw_from_swin", "sw_abs_log_scale",
               "sw_rot", "sw_rmse", "sw_spread", "sw_matches", "sw_inlier_frac", "sw_n_verified",
               "log_alt", "tilt_deg"]

HYBRID_DEFAULTS = dict(order_low=["satwarp", "lg", "v2"], order_high=["lg", "v2"], alt_split_m=200.0,
                       total_budget_s=25.0, record_all=False,
                       v2_confidence_model="weights/confidence_model.json",
                       # v2 may answer *alone* only up to this altitude (the range its gate was fitted on);
                       # above it, v2 needs another branch to agree.  null = no limit (midterm behaviour).
                       v2_alone_max_alt_m=None,
                       # v2 alone is vetoed when satwarp found a geometry-valid fit with at least this many
                       # inliers somewhere else (> max(3 sigma, 25 m) away).  0 = off (midterm behaviour).
                       contradiction_min_inliers=0,
                       satwarp=dict(mosaic="dataset/reference/mosaic_0p5m.tif", pad=1.5, upscale=2.0,
                                    max_candidates=40, nms_frac=0.2, swin_k=10,
                                    # below alt_split_m: candidate cap (null = max_candidates) and the weight
                                    # of the Swin window similarity in the fused re-ranking score (0 = off:
                                    # dense peaks stay in coarse-score order)
                                    max_candidates_low=None, rerank_swin_w=0.0,
                                    # optional learned re-ranking (scripts/retrieval_bench.py --save-model):
                                    # a logistic model on per-peak features [z_cfog, z_swin, z_local, log_rank];
                                    # local_top = peaks re-scored with the 1 m CFOG verify tier (~40 ms each)
                                    rerank_model=None, local_top=0,
                                    # Swin windows get one slot every window_every candidates (2 = 1:1 interleave)
                                    window_every=2,
                                    # extra window-descriptor indexes used as re-ranking features (z_<tag> in the
                                    # model): [{tag, model, weights, input_size}], built by `prepare`
                                    extra_desc=[],
                                    confidence_model="weights/confidence_model_satwarp.json",
                                    min_inliers=25, min_ratio=1.5))
_MIN_TIME = dict(lg=KIT_A["margin_s"] + KIT_A["verification_reserve_s"] + 1.0, satwarp=1.5, v2=1.5)


def _logistic(m: Dict[str, Any], f: Dict[str, float]) -> float:
    x = np.array([f.get(n, 0.0) for n in m["features"]], float)
    if m.get("range"):      # clamp raw features to the fitted range (no extrapolation, e.g. altitude)
        x = np.clip(x, np.asarray(m["range"][0], float), np.asarray(m["range"][1], float))
    zc = float(m.get("z_clip", 5.0))
    zs = np.clip((x - np.asarray(m["mean"])) / np.asarray(m["std"]), -zc, zc)
    z = float(zs @ np.asarray(m["coef"]) + m["intercept"])
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


def _load_gate(path: Optional[str], override: Optional[float] = None):
    if path and Path(path).exists():
        m = json.loads(Path(path).read_text())
        return m, float(override if override is not None else m["threshold"])
    return None, None


class LGLocalizer:
    def __init__(self, cfg: Dict[str, Any], dense_cfg: Dict[str, Any], calib: Dict[str, float],
                 confidence_model: Optional[str] = None) -> None:
        import torch
        from fine_engine import Engine
        from src.geoloc.lg_fine.tiles import MosaicTiles

        lg_fine.block_downloads()
        self.cfg = cfg
        self.coarse_kind = cfg.get("coarse", "swin")
        dev = cfg.get("device", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
        self.map = ReferenceMap(cfg["reference_map"])
        from pyproj import CRS
        self.crs = CRS.from_epsg(self.map.epsg)   # kit code expects a pyproj CRS
        self.calib = {k: float(calib.get(k, d)) for k, d in
                      (("yaw_bias_deg", 0.), ("pitch_bias_deg", 0.), ("roll_bias_deg", 0.), ("alt_scale", 1.))}
        self.engine = Engine(cfg.get("weights", "weights/minima_lightglue.pth"), self.device,
                             KIT_A["extract_resize"], KIT_A["tile_keypoints"], KIT_A["crop_keypoints"], True)
        self.tiles = MosaicTiles(self.map, self.engine, memory_tiles=KIT_A["memory_tiles"])
        self.k = int(cfg.get("n_tiles", 10))
        self.total_budget_s = float(cfg.get("total_budget_s", 25.0))
        # dense localiser config is reused for the shared limits and (dense coarse) the coarse search
        self.dense = DenseLocalizer(self.map, LocalizerConfig(**{**dense_cfg, **self.calib}))
        self.gate, self.threshold = _load_gate(confidence_model, cfg.get("min_confidence"))
        if confidence_model and self.gate is None:
            logger.warning("Confidence model %s not found: using the kit's review gate.", confidence_model)

        # ---- hybrid branches (dense coarse only) -----------------------
        hy = cfg.get("hybrid") or {}
        self.hybrid = bool(hy) and self.coarse_kind == "dense"
        self.hy = {**HYBRID_DEFAULTS, **hy, "satwarp": {**HYBRID_DEFAULTS["satwarp"], **hy.get("satwarp", {})}}
        need_swin = self.coarse_kind == "swin" or (self.hybrid and int(self.hy["satwarp"]["swin_k"]) > 0)
        if need_swin:
            from src.geoloc.swin_coarse import SwinCoarse
            from src.geoloc.swin_retriever import SwinRetriever
            self.retriever = SwinRetriever(device=self.device, batch_size=int(cfg.get("swin_batch_size", 64)),
                                           weights_path=cfg.get("swin_weights", "weights/swin_tiny_patch4_window7_224.pth"))
            self.swin = SwinCoarse(self.map.path, self.retriever, self.tiles, sides=self._window_sides())
        if self.hybrid:
            from src.geoloc.satwarp import SatWarp
            self.dense.cfg.coarse_snap_to_cache = True
            # the tile LRU only helps nearby consecutive queries; 10 = one query's tiles (RAM, not results)
            self.tiles.memory_tiles = min(getattr(self.tiles, "memory_tiles", 16), self.k)
            s = self.hy["satwarp"]
            self.satwarp = SatWarp(s["mosaic"], self.engine, pad=float(s["pad"]), upscale=float(s["upscale"]),
                                   early_stop=s.get("early_stop"),
                                   max_keypoints=s.get("max_keypoints"),     # v6: None = engine default (1024)
                                   dominant=s.get("dominant"),               # v6: None = off
                                   # experiments, off unless set (docs/POKHRAN_ANALYSIS.md)
                                   pose_record=bool(s.get("pose_record", False) or s.get("pose_answer")),
                                   # answer only (no record): fit just the variant that is used
                                   pose_variants=None if s.get("pose_record") else
                                   ([s["pose_answer"]] if s.get("pose_answer") else None),
                                   render_blur_px=float(s.get("render_blur_px") or 0.0),
                                   render_blur_ramp=s.get("render_blur_ramp"),   # v7.2 candidate
                                   polarity_check=s.get("polarity_check"),       # v7.7 candidate
                                   src_px_per_px=float(s.get("src_px_per_px") or 2.0))
            self.sw_gate, self.sw_threshold = _load_gate(s.get("confidence_model"))
            # v5: LightGlue adaptive early exit (library default depth_confidence 0.95; -1 = off).  The
            # matcher is shared by satwarp and the kit LightGlue branch.  None = library default (v4).
            if self.hy.get("lightglue_depth_confidence") is not None:
                self.engine.matcher.conf.depth_confidence = float(self.hy["lightglue_depth_confidence"])
            # v5 step 10: MIND coarse peaks interleaved into the satwarp list below alt_split_m (off unless
            # hybrid.mind_coarse is set).  The MIND cache is registered on the map by (resolution, channels):
            # it must be on the same grid as the CFOG cache (checked here).
            # v8: hybrid.mind_pass (a separate MIND verification pass, see _branch_mind) uses the same cache.
            mc = self.hy.get("mind_coarse") or self.hy.get("mind_pass")
            if mc:
                js = Path(mc["cache"])
                meta = json.loads(js.read_text())
                self.map._load_cache()
                ref = next((m for (r, k), (m, _) in self.map._cache.items() if abs(r - meta["resolution"]) < 1e-6), None)
                if ref is None or list(ref["origin"]) != list(meta["origin"]) or list(ref["shape"][1:]) != list(meta["shape"][1:]):
                    raise ValueError(f"MIND cache {js} is not on the CFOG cache grid")
                self.map._cache[(round(meta["resolution"], 6), int(meta["n_orient"]))] = (
                    meta, np.load(js.with_suffix(".npy"), mmap_mode="r"))
                self.mind_n = int(meta["n_orient"]); self.mind_res = float(meta["resolution"])
            self.rerank_model = None
            if s.get("rerank_model") and Path(s["rerank_model"]).exists():
                self.rerank_model = json.loads(Path(s["rerank_model"]).read_text())
            elif s.get("rerank_model"):
                logger.warning("Re-ranking model %s not found: using the fused score.", s["rerank_model"])
            # extra window-descriptor streams (e.g. DINOv2) for the re-ranking features z_<tag>
            self.extra_desc: Dict[str, Any] = {}
            for e in (s.get("extra_desc") or []):
                from src.geoloc.desc_retriever import DescriptorRetriever
                from src.geoloc.swin_coarse import SwinCoarse
                retr = DescriptorRetriever(e["model"], e.get("weights"), int(e.get("input_size", 224)),
                                           device=self.device)
                self.extra_desc[e["tag"]] = SwinCoarse(self.map.path, retr, self.tiles, tag=e["tag"],
                                                       sides=self._window_sides())
            # development A/B: a second satwarp on another mosaic, recorded as branch "satwarp_alt"
            self.satwarp_alt = (SatWarp(self.hy["satwarp_alt_mosaic"], self.engine, pad=float(s["pad"]),
                                        upscale=float(s["upscale"]), early_stop=s.get("early_stop"))
                                if self.hy.get("satwarp_alt_mosaic") else None)
            self.total_budget_s = float(self.hy["total_budget_s"])
            v2_gate, v2_th = _load_gate(self.hy["v2_confidence_model"])
            self.dense.confidence_fn = load_confidence_model(self.hy["v2_confidence_model"])
            if v2_th is not None:
                self.dense.cfg.min_confidence = v2_th
        # online.time_limit (29 Nov 2026): False / missing = NO time limit, every stage and candidate runs to
        # the end; True = the 30 s plan (total_budget_s, branch caps, v2 / LightGlue budgets) as before.
        self.time_limit = bool(cfg.get("time_limit", False))
        if not self.time_limit:
            self.total_budget_s = UNLIMITED_S
            self.dense.cfg.time_budget_s = UNLIMITED_S

    def _window_sides(self):
        """Window-index sizes (m) used at query time. Default = the v6b sizes (150-590 m); a config can add
        the high-altitude sizes (swin_coarse.SIDES_M_HIGH) via hybrid.satwarp.window_sides."""
        from src.geoloc.swin_coarse import SIDES_M
        ws = ((self.hy or {}).get("satwarp") or {}).get("window_sides") if getattr(self, "hy", None) else None
        return tuple(int(v) for v in ws) if ws else SIDES_M

    # ------------------------------------------------------------------
    def _camera(self, meta) -> CameraFrame:
        cam = CameraFrame.from_metadata(meta)
        cam.yaw += self.calib["yaw_bias_deg"]; cam.pitch += self.calib["pitch_bias_deg"]
        cam.roll += self.calib["roll_bias_deg"]; cam.alt *= self.calib["alt_scale"]
        return cam

    def _radius(self) -> float:
        dc = self.dense.cfg
        return dc.search_radius_m + dc.search_margin_m

    def _coarse(self, img, cam, x0, y0, gamma) -> Dict[str, Any]:
        if self.coarse_kind == "swin":
            ortho, mask, nadir = orthorectify(img, cam, 1.0, rot_extra_deg=gamma,
                                              max_extent_m=8.0 * max(cam.alt, 100.0))
            return self.swin.rank(ortho, mask, nadir, x0, y0, self._radius(), self.k)
        # dense: CFOG/FFT peaks (same settings as the dense localiser's coarse stage)
        peaks_all, cres, cinfo = self.dense.coarse_search(img, cam, x0, y0, gamma)
        # With yaw hypotheses the merged list feeds the candidate verifier only; the tile ranking,
        # v2 and the gates keep the nominal-template list and z they were fitted on.
        peaks = cinfo.get("nominal_peaks") or peaks_all
        ranked, scores, seen = [], [], set()
        for p in peaks:
            gid = self.tiles.nearest(p["x"], p["y"])
            if gid not in seen and self.tiles.usable(gid):
                seen.add(gid); ranked.append(gid); scores.append(float(p["score"]))
        return dict(tiles=ranked[:self.k], scores=scores[:self.k], ranking=ranked,
                    peaks=peaks, peaks_all=peaks_all, cres=cres, z=cinfo.get("z", 0.0),
                    timing=cinfo.get("timing", {}))

    # ------------------------------------------------------------------
    def localize(self, image_path: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
        import cv2

        t0 = time.perf_counter()
        cam = self._camera(meta)
        dc = self.dense.cfg
        if not (cam.alt > 5.0) or cam.alt > dc.max_valid_alt_m:
            return dict(status="no_match", diag={"reason": "bad_alt"})
        if _tilt_deg(cam) > dc.max_tilt_deg or not nadir_ray_ok(cam):
            return dict(status="no_match", diag={"reason": "attitude"})
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return dict(status="no_match", diag={"reason": "unreadable"})
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        lat0, lon0 = float(meta["lat"]), float(meta["lon"])
        x0, y0 = self.map.lonlat_to_xy(lon0, lat0)
        gamma = self.map.grid_convergence_deg(lon0, lat0)
        img = undistort(to_uint8_robust(raw).astype(np.float32), cam)

        coarse = self._coarse(img, cam, x0, y0, gamma)
        t_coarse = time.perf_counter() - t0
        diag: Dict[str, Any] = dict(t_coarse=t_coarse, coarse_tiles=coarse["tiles"],
                                    coarse_scores=coarse["scores"], coarse_ranking=coarse.get("ranking", []),
                                    coarse_res=coarse.get("cres"), n_peaks=len(coarse.get("peaks_all") or coarse.get("peaks", [])),
                                    coarse_timing=coarse.get("timing", {}))
        if not coarse["tiles"] and not coarse.get("peaks"):
            return dict(status="no_match", diag={**diag, "reason": "outside_map"})
        if not self.hybrid:
            fb = KIT_A["fine_budget_s"] if self.time_limit else UNLIMITED_S
            b = self._branch_lg(image_path, meta, coarse, cam, min(fb, self.total_budget_s - t_coarse))
            diag.update(kit=b.get("kit", {}), t_fine=b.get("t"), t_total=time.perf_counter() - t0,
                        features=b.get("feats", {}))
            if not b.get("ok"):
                return dict(status="no_match", diag={**diag, "reason": b.get("reason", "no_fit")})
            return dict(status="match" if b["accept"] else "no_match", lat=b["lat"], lon=b["lon"],
                        confidence=b["conf"], diag=diag)
        try:
            return self._hybrid(image_path, meta, raw, img, cam, gamma, x0, y0, coarse, t0, diag)
        finally:
            if self.device == "cuda":   # keep the caching allocator from growing past VRAM (WDDM spill)
                self.engine.torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    def _hybrid(self, image_path, meta, raw, img, cam, gamma, x0, y0, coarse, t0, diag):
        hy = self.hy
        record = bool(hy.get("record_all"))
        low = cam.alt < float(hy["alt_split_m"])
        order = list(hy["order_low"] if low else hy["order_high"])
        deadline = t0 + self.total_budget_s
        t_coarse = diag["t_coarse"]
        branches: Dict[str, Dict[str, Any]] = {}
        self._sw_pending = None          # never carry a deferred rescue over from the previous frame
        self._sw_extra = []              # v8: the rescue's extra fits (rivals for the MIND pass)
        # v6: hybrid.v2_min_time_s raises v2's reserved minimum (v5b 1.5 s; v2 needs ~1.4 s after its loop stops)
        min_t = dict(_MIN_TIME, v2=float(hy.get("v2_min_time_s") or _MIN_TIME["v2"]))
        # v6c: v2 is skipped only below hybrid.v2_skip_time_s (default: its reserve). In v6b the reserve and the skip
        # threshold were both 2.5 s, so a rescue ending a little late made v2 skip (9 of the 500 held-out frames)
        skip_t = dict(min_t, v2=float(hy.get("v2_skip_time_s") or min_t["v2"]))
        # v8: hybrid.mind_pass (off when missing = v6b).  Below max_alt_m, after the satwarp rescue and before v2, on
        # frames nothing has accepted yet: one MIND search, then satwarp on its top peaks (docs/V8_MIND_DEM_FEASIBILITY.md).
        # The rescue then stops reserve_s (instead of v2's minimum) before the deadline; v2 keeps whatever is left.
        mp = hy.get("mind_pass")
        mp_on = bool(mp) and not record and "satwarp" in order and getattr(self, "mind_res", None) is not None \
            and cam.alt < float(mp.get("max_alt_m", hy["alt_split_m"])) \
            and abs(float(coarse.get("cres") or 0.0) - self.mind_res) < 1e-6
        tail = max(min_t["v2"], float(mp.get("reserve_s", 3.5))) if mp_on else min_t["v2"]
        if mp_on:
            order.insert(order.index("v2") if "v2" in order else len(order), "mindpass")
            skip_t["mindpass"] = float(mp.get("min_time_s", 1.0))
            if mp.get("prefetch", True):
                self._mind_prefetch(x0, y0)
        # with hybrid.mind_coarse the satwarp cap counts from here, so it covers the candidate list (incl. the
        # MIND search) as in v4, where the list was built inside the satwarp branch
        t_sw_anchor = time.perf_counter() if hy.get("mind_coarse") else None
        if hy.get("lg_tile_source", "nominal") == "verifier_order":
            # v5: rank the LightGlue tiles from the list the satwarp verifier sees (re-ranked, yaw-merged)
            # instead of the nominal CFOG order (docs/V5_EXPERIMENTS.md, step 4)
            if "_sw_cands" not in coarse:
                coarse["_sw_cands"] = self._sw_candidates(img, cam, gamma, x0, y0, coarse)
            self._retile_from_candidates(coarse)
            diag.update(coarse_ranking=coarse["ranking"], coarse_scores=coarse["scores"],
                        coarse_ranking_nominal=coarse.get("ranking_nominal", []))
        run_order = ["lg", "satwarp", "v2"] if record else list(order)
        rescue_after = str((hy["satwarp"].get("rescue") or {}).get("after", "satwarp"))
        defer = (not record and rescue_after == "lg" and "satwarp" in run_order and "lg" in run_order
                 and run_order.index("satwarp") < run_order.index("lg"))
        if defer:       # v5 step 7b: satwarp -> lg -> satwarp rescue -> v2
            run_order.insert(run_order.index("lg") + 1, "sw_rescue")
        if record and self.satwarp_alt is not None:
            run_order.append("satwarp_alt")
        if record and hy.get("record_branches"):          # dev: record a subset only
            run_order = [n for n in run_order if n in hy["record_branches"]]
        for name in run_order:
            now = time.perf_counter()
            if not record:
                if any(branches.get(n, {}).get("accept") for n in order):
                    break
                if name == "sw_rescue":
                    # needs a pending rescue and time for it before v2's minimum (v8: or the MIND pass reserve)
                    rdl = deadline - tail
                    if rdl - now > 0.3:
                        b = self._branch_sw_rescue(rdl)
                        if b is not None:
                            b["rescue_after_lg"] = True
                            branches["satwarp"] = b
                    else:
                        self._sw_pending = None
                        diag["sw_rescue_no_time"] = True
                    continue
                if deadline - now < skip_t[name]:
                    branches[name] = dict(ok=False, accept=False, reason="no_time", t=0.0)
                    continue
            if name == "lg":
                fb = KIT_A["fine_budget_s"] if self.time_limit else UNLIMITED_S
                budget = KIT_A["fine_budget_s"] if record else min(fb, deadline - now)
                b = self._branch_lg(image_path, meta, coarse, cam, budget) if coarse["tiles"] else \
                    dict(ok=False, accept=False, reason="no_tiles", t=0.0)
            elif name in ("satwarp", "satwarp_alt"):
                sw = self.satwarp if name == "satwarp" else self.satwarp_alt
                # optional per-branch cap (satwarp.max_time_s) so the later branches keep their minimum time
                sw_dl = deadline
                if not record and self.time_limit and hy["satwarp"].get("max_time_s"):
                    sw_dl = min(deadline, (t_sw_anchor or now) + float(hy["satwarp"]["max_time_s"]))
                b = self._branch_sw(raw, img, cam, gamma, x0, y0, coarse,
                                    (now + 30.0) if record else sw_dl, sw,
                                    rescue_deadline=(now + 60.0) if record else deadline - tail,
                                    defer_rescue=defer and name == "satwarp")
            elif name == "mindpass":
                b = self._branch_mind(raw, img, cam, gamma, x0, y0, branches.get("satwarp") or {},
                                      deadline - float(mp.get("end_margin_s", 0.3)))
            else:
                # v2's verification loop stops at time_budget_s after the t0 it is given
                # v6: hybrid.v2_end_margin_s ends v2's loop that much before the deadline (its post-processing
                # overran 25 s by up to 0.3 s in v5b); 0 / missing = v5b
                t0_v2 = (now - t_coarse) if record else (deadline - self.dense.cfg.time_budget_s
                                                         - float(hy.get("v2_end_margin_s") or 0.0))
                b = self._branch_v2(img, cam, gamma, coarse, t0_v2)
            branches[name] = b
        final = next((dict(b, name=n) for n in order for b in [branches.get(n)] if b and b.get("accept")), None)
        sig = sigma_for(cam.alt / max(self.calib["alt_scale"], 1e-6), cam.fx)
        R_agree = max(3.0 * sig, 25.0)
        if final is not None and final["name"] == "v2":
            # v2 alone: only inside the altitude range its gate was validated on, and not when the
            # render-and-match verifier found a solid fit somewhere else (the agreement rule below
            # can still answer with v2 if another branch lands at the same place)
            demote = hy.get("v2_alone_max_alt_m") is not None and cam.alt > float(hy["v2_alone_max_alt_m"])
            cmin = int(hy.get("contradiction_min_inliers") or 0)
            swb = branches.get("satwarp", {})
            if cmin > 0 and swb.get("ok") and float(swb.get("feats", {}).get("sw_inliers", 0.0)) >= cmin:
                xa, ya = self.map.lonlat_to_xy(final["lon"], final["lat"])
                xb, yb = self.map.lonlat_to_xy(swb["lon"], swb["lat"])
                if math.hypot(xa - xb, ya - yb) > R_agree:
                    demote = True
            if demote:
                diag["v2_demoted"] = True
                final = None
        if final is None and hy.get("agree"):
            # no gate accepted: two branches whose positions agree within max(3 sigma, 25 m)
            # answer with the higher-priority one (independent methods agreeing)
            # v8: the MIND pass answers only through its own rule, never through the agreement rule
            okb = [n for n in order if branches.get(n, {}).get("ok") and n != "mindpass"]
            for i, a_ in enumerate(okb):
                xa, ya = self.map.lonlat_to_xy(branches[a_]["lon"], branches[a_]["lat"])
                for b_ in okb[i + 1:]:
                    xb, yb = self.map.lonlat_to_xy(branches[b_]["lon"], branches[b_]["lat"])
                    if math.hypot(xa - xb, ya - yb) <= R_agree:
                        final = dict(branches[a_], name=f"{a_}+{b_}")
                        break
                if final is not None:
                    break
        # v7.5 candidate (round 12): any answer that rests on v2 (v2 alone or an agreement with v2) needs the
        # render-and-match verifier's best fit to have >= hybrid.v2_min_sw_inliers inliers. Under altitude errors
        # (terrain) v2's gate is fooled; every such wrong answer had 5-11 inliers (missing key = no check).
        kmin = hy.get("v2_min_sw_inliers")
        if final is not None and kmin is not None and "v2" in str(final["name"]).split("+"):
            swf = branches.get("satwarp", {}).get("feats") or {}
            if "sw_inliers" in swf and float(swf["sw_inliers"]) < float(kmin):
                diag["v2_weak_demoted"] = True
                final = None
        lg = branches.get("lg", {})
        if "t_mind" in coarse:
            diag["t_mind"] = coarse["t_mind"]
        diag.update(kit=lg.get("kit", {}), t_fine=lg.get("t"), t_total=time.perf_counter() - t0,
                    features=lg.get("feats", {}), low_alt=low,
                    peaks_xy=[(p["x"], p["y"]) for p in (coarse.get("peaks_all") or coarse.get("peaks", []))],
                    sw_cands_xy=branches.get("satwarp", {}).get("cands_xy", []),
                    sw_fits=branches.get("satwarp", {}).get("fits", []),
                    branches={n: {k: v for k, v in b.items() if k not in ("kit", "cands_xy", "fits")}
                              for n, b in branches.items()})
        if final is not None:
            diag["answered_by"] = final["name"]
            return dict(status="match", lat=final["lat"], lon=final["lon"], confidence=final["conf"], diag=diag)
        first = next((branches[n] for n in order if branches.get(n, {}).get("ok")), None)
        if first is None:
            return dict(status="no_match", diag={**diag, "reason": "no_branch_fit"})
        return dict(status="no_match", lat=first["lat"], lon=first["lon"], confidence=first["conf"], diag=diag)

    def _retile_from_candidates(self, coarse) -> None:
        """Tiles in the order of the verifier's candidate list (first candidate's tile first).  Tile score =
        the candidate's CFOG score; window candidates (no CFOG score) get the lowest dense score."""
        cands = coarse.get("_sw_cands") or []
        dense_sc = [float(c["score"]) for c in cands if c.get("source", "dense") == "dense" and c.get("score") is not None]
        floor = min(dense_sc) if dense_sc else 0.0
        ranked, scores, seen = [], [], set()
        for c in cands:
            if c.get("source") == "mind":
                continue        # v5 step 10: MIND candidates feed satwarp only (the LightGlue gate was fitted without them)
            gid = self.tiles.nearest(c["x"], c["y"])
            if gid not in seen and self.tiles.usable(gid):
                seen.add(gid); ranked.append(gid)
                ok = c.get("source", "dense") == "dense" and c.get("score") is not None
                scores.append(float(c["score"]) if ok else floor)
        if ranked:
            coarse["ranking_nominal"] = coarse.get("ranking", [])
            coarse.update(tiles=ranked[:self.k], scores=scores[:self.k], ranking=ranked)

    # ------------------------------------------------------------------
    def _branch_lg(self, image_path, meta, coarse, cam, budget) -> Dict[str, Any]:
        import cv2
        import pandas as pd
        from query import run_query

        if budget <= _MIN_TIME["lg"]:
            return dict(ok=False, accept=False, reason="no_time_for_fine", t=0.0)
        args = SimpleNamespace(**{**KIT_A, "fine_budget_s": budget}, images_dir=Path(image_path).parent,
                               alt_scale=self.calib["alt_scale"], yaw_bias_deg=self.calib["yaw_bias_deg"],
                               pitch_bias_deg=self.calib["pitch_bias_deg"], roll_bias_deg=self.calib["roll_bias_deg"])
        row = _Row(filename=Path(image_path).name, **{k: float(meta[k]) for k in CAMERA})
        cands = pd.DataFrame(dict(grid_id=coarse["tiles"], tile_path=coarse["tiles"]))
        # per-query RNG seed (RANSAC): results do not depend on the order of queries
        np.random.seed(7); cv2.setRNGSeed(7); self.engine.torch.manual_seed(7)
        d, verified, props, allocated = run_query(row, cands, args, self.engine, self.tiles, self.crs)
        out = dict(kit=d, t=d.get("wall_runtime_s", 0.0))
        if "pred_lat" not in d:
            return dict(out, ok=False, accept=False, reason=d.get("exit_reason", "no_fit"))
        f = self.features(d, coarse, cam)
        if self.gate is not None:
            conf = _logistic(self.gate, f)
            ok = conf >= self.threshold
        else:
            conf = float(d["status"] == "MATCH")
            ok = d["status"] == "MATCH"
        ok = ok and not d.get("hard_timeout", False)
        return dict(out, ok=True, accept=bool(ok), lat=float(d["pred_lat"]), lon=float(d["pred_lon"]),
                    conf=float(conf), feats=f, reason=d.get("exit_reason", ""))

    def _sw_candidates(self, img, cam, gamma, x0, y0, coarse) -> List[Dict[str, Any]]:
        s = self.hy["satwarp"]
        short = 2.0 * min(cam.cx, cam.cy) * max(cam.alt, 1.0) / cam.fx
        nms = float(s["nms_frac"]) * short
        low = cam.alt < float(self.hy["alt_split_m"])
        dense = [dict(x=p["x"], y=p["y"], score=p["score"], source="dense")
                 for p in (coarse.get("peaks_all") or coarse.get("peaks", []))]
        sw: List[Dict[str, Any]] = []
        w = float(s.get("rerank_swin_w") or 0.0) if low else 0.0
        model = getattr(self, "rerank_model", None) if low else None
        if int(s["swin_k"]) > 0 or w > 0 or model is not None:
            ortho, mask, nadir = orthorectify(img, cam, 1.0, rot_extra_deg=gamma,
                                              max_extent_m=8.0 * max(cam.alt, 100.0))
            qs = self.swin.query_sims(ortho, mask, nadir, x0, y0, self._radius())
            if int(s["swin_k"]) > 0:
                sw = self.swin.rank_windows_from(qs, int(s["swin_k"]), nms)
            if (w > 0 or model is not None) and dense:
                # re-rank the dense peaks with independent evidence: the Swin similarity of the window at
                # that place (pre-computed offline) and, optionally, the 1 m CFOG re-score of the top peaks
                sims = self.swin.point_sims(qs, [(d["x"], d["y"]) for d in dense], 0.5 * float(qs["side"]))
                fill = float(np.nanmin(sims)) if np.isfinite(sims).any() else 0.0
                sims = np.where(np.isfinite(sims), sims, fill)
                cf = np.array([d["score"] for d in dense], float)
                zf = lambda v: (v - v.mean()) / (v.std() + 1e-9)
                if model is None:
                    fused = zf(cf) + w * zf(sims)
                else:
                    loc = np.full(len(dense), np.nan)
                    n_loc = min(int(s.get("local_top") or 0), len(dense))
                    if n_loc > 0:
                        for j, sc in enumerate(self._local_rescore(img, cam, gamma, dense[:n_loc], coarse["cres"])):
                            loc[j] = sc
                    loc_f = np.where(np.isfinite(loc), loc, np.nanmin(loc) if np.isfinite(loc).any() else 0.0)
                    feats = {"z_cfog": zf(cf), "z_swin": zf(sims), "z_local": zf(loc_f),
                             "log_rank": np.log1p(np.arange(len(dense), dtype=float)),
                             "has_local": np.isfinite(loc).astype(float)}
                    for tag, sc_ in getattr(self, "extra_desc", {}).items():       # z_<tag>: another descriptor's view
                        q2 = sc_.query_sims(ortho, mask, nadir, x0, y0, self._radius())
                        s2 = sc_.point_sims(q2, [(d["x"], d["y"]) for d in dense], 0.5 * float(q2["side"]))
                        s2 = np.where(np.isfinite(s2), s2, np.nanmin(s2) if np.isfinite(s2).any() else 0.0)
                        feats[f"z_{tag}"] = zf(s2)
                    X = np.stack([feats[n] for n in model["features"]], axis=1)
                    fused = ((X - np.asarray(model["mean"])) / np.asarray(model["std"])) @ np.asarray(model["w"]) + model["b"]
                    for d, lsc in zip(dense, loc):
                        if np.isfinite(lsc):
                            d["local_score"] = float(lsc)
                for d, si, fu in zip(dense, sims, fused):
                    d["swin_sim"] = float(si); d["fused"] = float(fu)
                dense.sort(key=lambda d: -d["fused"])
        merged: List[Dict[str, Any]] = []
        every = max(2, int(s.get("window_every") or 2))   # one Swin window every `every` slots (2 = d0 s0 d1 s1 ...)
        pi = wi = 0
        while pi < len(dense) or wi < len(sw):
            take_window = wi < len(sw) and (pi >= len(dense) or (len(merged) + 1) % every == 0)
            c = sw[wi] if take_window else dense[pi]
            if take_window:
                wi += 1
            else:
                pi += 1
            if all(math.hypot(c["x"] - m["x"], c["y"] - m["y"]) > nms for m in merged):
                merged.append(c)
        cap = int(s["max_candidates"])
        if low and s.get("max_candidates_low"):
            cap = int(s["max_candidates_low"])
        merged = merged[:cap]
        mc = self.hy.get("mind_coarse")
        if mc and low and abs(float(coarse["cres"]) - self.mind_res) < 1e-6:
            # v5 step 10: MIND nominal-template peaks, interleaved 1:1 with the list above (MIND first),
            # same NMS, same length cap (rule chosen on Set A: scripts/mind_merge_study.py)
            t = time.perf_counter()
            temps = self.dense._templates(img, cam, self.mind_res, gamma, [0.0], [1.0], self.mind_n, "mind")
            mp, _ = self.dense._search(temps, self.mind_res, x0, y0, self._radius(), int(mc.get("n_peaks", 300)),
                                       self.mind_n, "mind")
            release()
            mind = [dict(x=p["x"], y=p["y"], score=None, mind_score=float(p["score"]), source="mind") for p in mp]
            out: List[Dict[str, Any]] = []
            lists, pos = (mind, merged), [0, 0]
            while len(out) < cap and any(pos[k] < len(lists[k]) for k in (0, 1)):
                for k in (0, 1):                      # one new candidate from each list per round, MIND first
                    while pos[k] < len(lists[k]):
                        c = lists[k][pos[k]]; pos[k] += 1
                        if all(math.hypot(c["x"] - m["x"], c["y"] - m["y"]) > nms for m in out):
                            out.append(c); break
            merged = out[:cap]
            coarse["t_mind"] = time.perf_counter() - t
        return merged

    def _local_rescore(self, img, cam, gamma, cands, cres) -> List[float]:
        """1 m/px CFOG re-score of each candidate position (the v2 verify tier, one small FFT each)."""
        dc = self.dense.cfg
        fres = max(dc.fine_min_res, dc.fine_gsd_factor * cam.gsd)
        temps = self.dense._templates(img, cam, fres, gamma, [0.0], [1.0], dc.n_orient)
        frad = max(dc.fine_search_m, 2.5 * cres)
        out = []
        for c in cands:
            vp, _ = self.dense._search(temps, fres, c["x"], c["y"], frad, 1, dc.n_orient)
            out.append(float(vp[0]["score"]) if vp else float("nan"))
        return out

    def _branch_sw(self, raw, img, cam, gamma, x0, y0, coarse, deadline, sw=None,
                   rescue_deadline: Optional[float] = None, defer_rescue: bool = False) -> Dict[str, Any]:
        t = time.perf_counter()
        sw = sw or self.satwarp
        if "_sw_cands" not in coarse:          # shared by satwarp / satwarp_alt
            coarse["_sw_cands"] = self._sw_candidates(img, cam, gamma, x0, y0, coarse)
        cands = coarse["_sw_cands"]
        sig = sigma_for(cam.alt / max(self.calib["alt_scale"], 1e-6), cam.fx)
        np.random.seed(7)
        import cv2
        cv2.setRNGSeed(7)
        r = sw.run(raw, cam, gamma, cands, sig, deadline)
        s = self.hy["satwarp"]
        pre = dict(r)
        rs = s.get("rescue")
        rescued = None
        self._sw_pending = None
        if rs and self.sw_gate is None and not self._sw_rule(r):
            if defer_rescue:
                # v5: the rescue runs later in the cascade (hybrid.satwarp.rescue.after = "lg"), see _branch_sw_rescue
                self._sw_pending = dict(sw=sw, cands=cands, sig=sig, pre=pre, cam=cam, t=time.perf_counter() - t,
                                        raw=raw, gamma=gamma)
            else:
                # v5: re-verify the strongest candidates at shifted centres (SatWarp.rescue), own time cap
                rescued = self._rescue(sw, cands, sig, rescue_deadline or deadline, raw, cam, gamma)
        return self._sw_finish(pre, rescued, cands, cam, time.perf_counter() - t)

    def _sw_rule(self, d) -> bool:
        s = self.hy["satwarp"]
        return bool(d.get("ok")) and d["inliers"] >= s["min_inliers"] and d["inliers"] >= s["min_ratio"] * d["rival"]

    def _branch_sw_rescue(self, deadline: float) -> Optional[Dict[str, Any]]:
        """v5 (hybrid.satwarp.rescue.after = "lg"): the satwarp rescue pass after the LightGlue branch, so the
        rescue does not take LightGlue's minimum time (docs/V5_EXPERIMENTS.md, step 7b).  Returns the new satwarp
        branch result, or None when no rescue is pending."""
        p = getattr(self, "_sw_pending", None)
        if not p:
            return None
        self._sw_pending = None
        t = time.perf_counter()
        rescued = self._rescue(p["sw"], p["cands"], p["sig"], deadline, p.get("raw"), p["cam"], p.get("gamma", 0.0))
        return self._sw_finish(p["pre"], rescued, p["cands"], p["cam"], p["t"] + time.perf_counter() - t)

    def _rescue(self, sw, cands, sig, deadline, raw, cam, gamma):
        """SatWarp.rescue with the config's caps: the jitter pass gets rescue.max_time_s; the v6 variant pass
        (rescue.variants, off when missing) runs on the first rescue.variant_top candidates until
        rescue.max_time_s + rescue.variant_max_time_s, never past ``deadline``."""
        rs = self.hy["satwarp"]["rescue"]
        t = time.perf_counter()
        rdl = min(deadline, t + float(rs.get("max_time_s", 2.5)))
        vdl = min(deadline, t + float(rs.get("max_time_s", 2.5)) + float(rs.get("variant_max_time_s", 0.0)))
        if not self.time_limit:          # no time limit: the rescue and its variant pass run to the end
            rdl = vdl = deadline
        # v6c: rescue.variant_max_alt_m limits the variant pass to low altitude (missing = every altitude, as v6b)
        vmax = rs.get("variant_max_alt_m")
        variants = rs.get("variants") if vmax is None or cam is None or cam.alt < float(vmax) else None
        out = sw.rescue(cands, sig, rdl, top=int(rs.get("top", 3)), step_m=float(rs.get("step_m", 4.0)),
                        variants=variants, variant_top=int(rs.get("variant_top", 0)) if variants else 0,
                        variant_deadline=vdl, raw=raw, cam=cam, gamma_deg=gamma)
        self._sw_extra = list(out.get("extra_fits") or [])      # v8: rivals for the MIND pass
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def mind_decide(mind_fits: Sequence[Dict[str, Any]], pool: Sequence[Tuple[float, bool, float, float]],
                    sigma_m: float, min_inliers: float, min_ratio: float) -> Optional[Dict[str, Any]]:
        """v8 MIND-pass rule.  ``mind_fits``: satwarp fits at the MIND peaks (dicts with inliers, geom_ok, x, y);
        ``pool``: every other fit of the frame as (inliers, geom_ok, x, y).  The best geometry-OK MIND fit is accepted
        when it has >= min_inliers and >= min_ratio x the best geometry-OK fit (any source) farther than
        max(3 sigma, 25 m).  None without a geometry-OK MIND fit."""
        good = [f for f in mind_fits if f["geom_ok"]]
        if not good:
            return None
        best = max(good, key=lambda f: f["inliers"])
        R = max(3.0 * sigma_m, 25.0)
        others = [(float(f["inliers"]), True, float(f["x"]), float(f["y"])) for f in good] + list(pool)
        rival = max([i for i, ok, x, y in others if ok and math.hypot(x - best["x"], y - best["y"]) > R], default=0.0)
        accept = best["inliers"] >= min_inliers and best["inliers"] >= min_ratio * rival
        return dict(best=best, rival=float(rival), accept=bool(accept))

    def _mind_prefetch(self, x0, y0) -> None:
        """v8: page the MIND cache window of this frame's search disc into the OS file cache in a background thread
        (CPU / disk only, no GPU), so the MIND pass at the end of the cascade does not wait for a cold read.  By then
        the CFOG cache, the tiles and the 0.5 m mosaic have usually pushed it out (cold read 2.2 s vs 0.8 s warm)."""
        import threading
        th = getattr(self, "_mp_thread", None)
        if th is not None and th.is_alive():
            return
        meta, arr = self.map._cache[(round(self.mind_res, 6), self.mind_n)]
        L, T = meta["origin"]
        res = float(meta["resolution"])
        half = self._radius() + 400.0                      # the disc plus the template extent
        K, H, W = arr.shape
        c0, c1 = max(0, int((x0 - half - L) / res)), min(W, int((x0 + half - L) / res) + 1)
        r0, r1 = max(0, int((T - y0 - half) / res)), min(H, int((T - y0 + half) / res) + 1)

        def touch():
            try:
                for r in range(r0, r1, 256):
                    np.asarray(arr[:, r:min(r + 256, r1), c0:c1]).max()
            except Exception:                              # best effort only
                pass

        self._mp_thread = threading.Thread(target=touch, daemon=True)
        self._mp_thread.start()

    def _branch_mind(self, raw, img, cam, gamma, x0, y0, swb, deadline) -> Dict[str, Any]:
        """v8 (hybrid.mind_pass): MIND nominal-template search over the whole disc, then satwarp at its top_k peaks
        (base input at the peak and at +-step_m diagonal shifts, then the rescue's variant inputs at the peak), decided
        with mind_decide against every satwarp / rescue fit of the frame.  MIND's peaks never enter satwarp's list."""
        mp = self.hy["mind_pass"]
        t = time.perf_counter()
        sig = sigma_for(cam.alt / max(self.calib["alt_scale"], 1e-6), cam.fx)
        temps = self.dense._templates(img, cam, self.mind_res, gamma, [0.0], [1.0], self.mind_n, "mind")
        t_tm = time.perf_counter() - t
        peaks, info = self.dense._search(temps, self.mind_res, x0, y0, self._radius(), int(mp.get("n_peaks", 20)),
                                         self.mind_n, "mind")
        release()
        t_search = time.perf_counter() - t
        feats: Dict[str, float] = {"mp_t_search": t_search, "mp_n_peaks": float(len(peaks)), "mp_t_templates": t_tm}
        for k, v in ((info or {}).get("timing") or {}).items():
            feats[f"mp_{k}"] = float(v)
        if peaks:
            feats.update(mp_px=float(peaks[0]["x"]), mp_py=float(peaks[0]["y"]))
        top = [(p["x"], p["y"]) for p in peaks[:int(mp.get("top_k", 1))]]
        variants = mp.get("variants")
        if variants is None:
            variants = (self.hy["satwarp"].get("rescue") or {}).get("variants") or []
        fits = self.satwarp.check_points(top, deadline, step_m=float(mp.get("step_m", 4.0)), variants=variants,
                                         raw=raw, cam=cam, gamma_deg=gamma) if top else []
        pool = [(float(f[1]), bool(f[2]), float(f[3]), float(f[4])) for f in (swb.get("fits") or [])]
        pool += [(float(f[1]), bool(f[2]), float(f[3]), float(f[4])) for f in (self._sw_extra or [])]
        dec = self.mind_decide(fits, pool, sig, float(mp.get("min_inliers", 30)), float(mp.get("min_ratio", 2.0)))
        feats.update(mp_n_checked=float(len(fits)), mp_t=time.perf_counter() - t)
        out = dict(t=time.perf_counter() - t, feats=feats,
                   fits=[(f["rank"], f["inliers"], bool(f["geom_ok"]), round(f["x"], 1), round(f["y"], 1),
                          f["source"]) for f in fits])
        if dec is None:
            return dict(out, ok=False, accept=False, reason="no_valid_fit" if top else "no_peaks")
        b = dec["best"]
        feats.update(mp_inliers=float(b["inliers"]), mp_rival=dec["rival"], mp_rank=float(b["rank"]),
                     mp_var=float({"mind": 0, "mind_jit": 1}.get(b["source"], 2)))
        lon, lat = self.map.xy_to_lonlat(b["x"], b["y"])
        return dict(out, ok=True, accept=dec["accept"], lat=float(lat), lon=float(lon), conf=float(dec["accept"]),
                    reason="accepted" if dec["accept"] else "rule")

    def _sw_finish(self, pre, rescued, cands, cam, t_used) -> Dict[str, Any]:
        s = self.hy["satwarp"]
        rule = self._sw_rule
        r = dict(pre)
        if rescued is not None and rescued.get("ok"):
            r = dict(r, **{k: v for k, v in rescued.items() if k not in ("t", "n_extra", "extra_fits")})
            r["ok"] = True
        out = dict(t=t_used, n_candidates=len(cands), n_verified=r.get("n_verified", 0),
                   early_stop=bool(r.get("early_stop", False)),
                   cands_xy=[(c["x"], c["y"], c.get("source", "dense"), c.get("score"), c.get("swin_sim"),
                              c.get("fused")) for c in cands],
                   fits=r.get("fits", []))
        if not r.get("ok"):
            return dict(out, ok=False, accept=False, reason=r.get("reason", "no_fit"))
        # v7 (hybrid.satwarp.pose_answer, e.g. "p05_in"; docs/POKHRAN_ANALYSIS.md E1): the position comes from the
        # camera-pose fit of the winning matches instead of the similarity fit, unless the two disagree by more
        # than max(3 sigma, 25 m) (a pose fit that ran away).  Missing / None = v6b.
        x_ans, y_ans, pose_used = r["x"], r["y"], 0.0
        pv = s.get("pose_answer")
        pz = r.get("pose") or {}
        if pv and f"{pv}_x" in pz and math.isfinite(pz[f"{pv}_x"]) and math.isfinite(pz[f"{pv}_y"]):
            sig = sigma_for(cam.alt / max(self.calib["alt_scale"], 1e-6), cam.fx)
            if math.hypot(pz[f"{pv}_x"] - r["x"], pz[f"{pv}_y"] - r["y"]) <= max(3.0 * sig, 25.0):
                x_ans, y_ans, pose_used = pz[f"{pv}_x"], pz[f"{pv}_y"], 1.0
        lon, lat = self.map.xy_to_lonlat(x_ans, y_ans)
        f = {"sw_inliers": float(r["inliers"]), "sw_rival": float(r["rival"]),
             "sw_ratio": float(r["inliers"]) / max(float(r["rival"]), 1.0), "sw_agree": float(r["n_agree"]),
             "sw_rank": float(r["best_rank"]), "sw_from_swin": float(r["best_source"] == "swin"),
             "sw_abs_log_scale": abs(math.log(max(r["scale"], 1e-3))), "sw_rot": abs(r["rot"]),
             "sw_rmse": float(r["rmse"]) if math.isfinite(r["rmse"]) else 99.0, "sw_spread": float(r["spread"]),
             "sw_matches": float(r["matches"]), "sw_inlier_frac": float(r["inliers"]) / max(float(r["matches"]), 1.0),
             "sw_n_verified": float(r["n_verified"]), "sw_dominant": float(bool(r.get("dominant", False))),
             "log_alt": math.log(max(cam.alt, 1.0)), "tilt_deg": _tilt_deg(cam),
             # diagnostics only (signed; not in any gate's feature list): a systematic offset over correct
             # answers means the camera calibration (yaw bias / altitude scale) does not fit this dataset
             "sw_scale": float(r["scale"]), "sw_rot_signed": float(r["rot"]), "sw_pose_used": pose_used}
        for k, v in (r.get("pose") or {}).items():      # record-only pose variants (grid x / y, corrections)
            f[f"pose_{k}"] = float(v)
        for k in ("pol_inliers", "pol_inliers_inv", "pol_inv"):     # v7.7 candidate: polarity check record
            if k in r:
                f[f"sw_{k}"] = float(r[k])
        if rescued is not None:     # the decision before the rescue pass, for offline on/off comparisons
            f.update(sw_rescue_ran=1.0, sw_rescue_n=float(rescued.get("n_extra", 0)),
                     sw_rescue_t=float(rescued.get("t", 0.0)), sw_rescue_nvar=float(rescued.get("n_variant", 0)),
                     sw_best_var=float(any(str(r.get("best_source", "")).endswith("_" + str(v.get("tag", "var")))
                                           for v in (s.get("rescue") or {}).get("variants") or [])),
                     sw_pre_ok=float(bool(pre.get("ok"))), sw_pre_accept=float(rule(pre)),
                     sw_pre_inliers=float(pre.get("inliers", 0)), sw_pre_rival=float(pre.get("rival", 0)))
            if pre.get("ok"):
                f["sw_pre_lon"], f["sw_pre_lat"] = self.map.xy_to_lonlat(pre["x"], pre["y"])
        if self.sw_gate is not None:
            conf = _logistic(self.sw_gate, f)
            ok = conf >= self.sw_threshold
        else:   # teammate's rule (HYBRID_SATWARP.md section 4 step 9)
            ok = r["inliers"] >= s["min_inliers"] and r["inliers"] >= s["min_ratio"] * r["rival"]
            conf = float(ok)
        return dict(out, ok=True, accept=bool(ok), lat=float(lat), lon=float(lon), conf=float(conf), feats=f)

    def _branch_v2(self, img, cam, gamma, coarse, t0_v2) -> Dict[str, Any]:
        t = time.perf_counter()
        if not coarse.get("peaks"):
            return dict(ok=False, accept=False, reason="no_peaks", t=0.0)
        # v2 sees the same list length its gate was fitted on (the deeper low-altitude list is for satwarp)
        peaks = coarse["peaks"][: int(self.dense.cfg.n_coarse_peaks)]
        res = self.dense.refine(img, cam, gamma, peaks, coarse["cres"], coarse["z"], t0_v2)
        out = dict(t=time.perf_counter() - t)
        if not math.isfinite(res.lat):
            return dict(out, ok=False, accept=False, reason=res.diag.get("reason", "no_fit"))
        return dict(out, ok=True, accept=res.status == "match", lat=float(res.lat), lon=float(res.lon),
                    conf=float(res.confidence), feats=res.diag.get("features", {}),
                    budget_hit=bool(res.diag.get("budget_hit", False)))

    # ------------------------------------------------------------------
    @staticmethod
    def features(d: Dict[str, Any], coarse: Dict[str, Any], cam: CameraFrame) -> Dict[str, float]:
        def num(k, default=0.0):
            v = d.get(k)
            return float(v) if isinstance(v, (int, float)) and v is not None and math.isfinite(float(v)) else default
        scale = num("scale", 1.0)
        tiles, scores = coarse["tiles"], coarse["scores"]
        rank = tiles.index(d["grid_id"]) if d.get("grid_id") in tiles else len(tiles)
        srcs = str(d.get("sources", ""))
        return {
            "lg_inliers": num("inliers"), "lg_inlier_frac": num("inlier_frac"), "lg_cluster": num("cluster"),
            "lg_minor_std": num("minor_std_px"), "lg_rmse": num("rmse"),
            "lg_abs_log_scale": abs(math.log(max(scale, 1e-3))), "lg_rot": abs(num("rot_deg")),
            "lg_coverage": num("coverage"), "lg_extrap": num("extrapolation"),
            "lg_ratio": min(num("ratio"), 50.0), "lg_alternatives": num("valid_alternatives"),
            "lg_two_sources": float("learned" in srcs and "fft" in srcs),
            "lg_rescue": float("local_rescue" in srcs),
            "kit_accept": float(d.get("exit_reason") == "accepted"),
            "coarse_tile_rank": float(rank),
            "coarse_tile_s1": float(scores[0]) if scores else 0.0,
            "coarse_tile_ratio": float(scores[0] / max(scores[1], 1e-6)) if len(scores) > 1 else 1.0,
            "log_alt": math.log(max(cam.alt, 1.0)), "tilt_deg": _tilt_deg(cam),
        }

    def _logistic(self, f: Dict[str, float]) -> float:
        return _logistic(self.gate, f)
