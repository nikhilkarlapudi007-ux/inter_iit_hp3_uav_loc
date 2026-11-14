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
from typing import Any, Dict, List, Optional

import numpy as np

from src.geoloc import lg_fine  # noqa: F401  (sets up kit import paths / TORCH_HOME)
from src.geoloc.geometry import CameraFrame, nadir_ray_ok, orthorectify, to_uint8_robust, undistort
from src.geoloc.localizer import DenseLocalizer, LocalizerConfig, _tilt_deg, load_confidence_model
from src.geoloc.refmap import ReferenceMap
from src.scoring import sigma_for

logger = logging.getLogger(__name__)

CAMERA = ["alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
          "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]
_Row = collections.namedtuple("_Row", ["filename"] + CAMERA)

# Frozen "A" profile from hp3_midterm_team/runtime.py (unchanged).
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
                       satwarp=dict(mosaic="dataset/reference/mosaic_0p5m.tif", pad=1.5, upscale=2.0,
                                    max_candidates=40, nms_frac=0.2, swin_k=10,
                                    confidence_model="weights/confidence_model_satwarp.json",
                                    min_inliers=25, min_ratio=1.5))
_MIN_TIME = dict(lg=KIT_A["margin_s"] + KIT_A["verification_reserve_s"] + 1.0, satwarp=1.5, v2=1.5)


def _logistic(m: Dict[str, Any], f: Dict[str, float]) -> float:
    x = np.array([f.get(n, 0.0) for n in m["features"]], float)
    z = float(((x - np.asarray(m["mean"])) / np.asarray(m["std"])) @ np.asarray(m["coef"]) + m["intercept"])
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
            self.swin = SwinCoarse(self.map.path, self.retriever, self.tiles)
        if self.hybrid:
            from src.geoloc.satwarp import SatWarp
            self.dense.cfg.coarse_snap_to_cache = True
            # the tile LRU only helps nearby consecutive queries; 10 = one query's tiles (RAM, not results)
            self.tiles.memory_tiles = min(getattr(self.tiles, "memory_tiles", 16), self.k)
            s = self.hy["satwarp"]
            self.satwarp = SatWarp(s["mosaic"], self.engine, pad=float(s["pad"]), upscale=float(s["upscale"]))
            self.sw_gate, self.sw_threshold = _load_gate(s.get("confidence_model"))
            # development A/B: a second satwarp on another mosaic, recorded as branch "satwarp_alt"
            self.satwarp_alt = (SatWarp(self.hy["satwarp_alt_mosaic"], self.engine, pad=float(s["pad"]),
                                        upscale=float(s["upscale"])) if self.hy.get("satwarp_alt_mosaic") else None)
            self.total_budget_s = float(self.hy["total_budget_s"])
            v2_gate, v2_th = _load_gate(self.hy["v2_confidence_model"])
            self.dense.confidence_fn = load_confidence_model(self.hy["v2_confidence_model"])
            if v2_th is not None:
                self.dense.cfg.min_confidence = v2_th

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
        peaks, cres, cinfo = self.dense.coarse_search(img, cam, x0, y0, gamma)
        ranked, scores, seen = [], [], set()
        for p in peaks:
            gid = self.tiles.nearest(p["x"], p["y"])
            if gid not in seen and self.tiles.usable(gid):
                seen.add(gid); ranked.append(gid); scores.append(float(p["score"]))
        return dict(tiles=ranked[:self.k], scores=scores[:self.k], ranking=ranked,
                    peaks=peaks, cres=cres, z=cinfo.get("z", 0.0))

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
                                    coarse_scores=coarse["scores"], coarse_ranking=coarse.get("ranking", []))
        if not coarse["tiles"] and not coarse.get("peaks"):
            return dict(status="no_match", diag={**diag, "reason": "outside_map"})
        if not self.hybrid:
            b = self._branch_lg(image_path, meta, coarse, cam, min(KIT_A["fine_budget_s"], self.total_budget_s - t_coarse))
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
        run_order = ["lg", "satwarp", "v2"] if record else order
        if record and self.satwarp_alt is not None:
            run_order.append("satwarp_alt")
        if record and hy.get("record_branches"):          # dev: record a subset only
            run_order = [n for n in run_order if n in hy["record_branches"]]
        for name in run_order:
            now = time.perf_counter()
            if not record:
                if any(branches.get(n, {}).get("accept") for n in order):
                    break
                if deadline - now < _MIN_TIME[name]:
                    branches[name] = dict(ok=False, accept=False, reason="no_time", t=0.0)
                    continue
            if name == "lg":
                budget = KIT_A["fine_budget_s"] if record else min(KIT_A["fine_budget_s"], deadline - now)
                b = self._branch_lg(image_path, meta, coarse, cam, budget) if coarse["tiles"] else \
                    dict(ok=False, accept=False, reason="no_tiles", t=0.0)
            elif name in ("satwarp", "satwarp_alt"):
                sw = self.satwarp if name == "satwarp" else self.satwarp_alt
                b = self._branch_sw(raw, img, cam, gamma, x0, y0, coarse,
                                    (now + 30.0) if record else deadline, sw)
            else:
                # v2's verification loop stops at time_budget_s after the t0 it is given
                t0_v2 = (now - t_coarse) if record else (deadline - self.dense.cfg.time_budget_s)
                b = self._branch_v2(img, cam, gamma, coarse, t0_v2)
            branches[name] = b
        final = next((dict(b, name=n) for n in order for b in [branches.get(n)] if b and b.get("accept")), None)
        if final is None and hy.get("agree"):
            # no gate accepted: two branches whose positions agree within max(3 sigma, 25 m)
            # answer with the higher-priority one (independent methods agreeing)
            sig = sigma_for(cam.alt / max(self.calib["alt_scale"], 1e-6), cam.fx)
            okb = [n for n in order if branches.get(n, {}).get("ok")]
            for i, a_ in enumerate(okb):
                xa, ya = self.map.lonlat_to_xy(branches[a_]["lon"], branches[a_]["lat"])
                for b_ in okb[i + 1:]:
                    xb, yb = self.map.lonlat_to_xy(branches[b_]["lon"], branches[b_]["lat"])
                    if math.hypot(xa - xb, ya - yb) <= max(3.0 * sig, 25.0):
                        final = dict(branches[a_], name=f"{a_}+{b_}")
                        break
                if final is not None:
                    break
        lg = branches.get("lg", {})
        diag.update(kit=lg.get("kit", {}), t_fine=lg.get("t"), t_total=time.perf_counter() - t0,
                    features=lg.get("feats", {}), low_alt=low,
                    peaks_xy=[(p["x"], p["y"]) for p in coarse.get("peaks", [])],
                    sw_cands_xy=branches.get("satwarp", {}).get("cands_xy", []),
                    branches={n: {k: v for k, v in b.items() if k not in ("kit", "cands_xy")}
                              for n, b in branches.items()})
        if final is not None:
            diag["answered_by"] = final["name"]
            return dict(status="match", lat=final["lat"], lon=final["lon"], confidence=final["conf"], diag=diag)
        first = next((branches[n] for n in order if branches.get(n, {}).get("ok")), None)
        if first is None:
            return dict(status="no_match", diag={**diag, "reason": "no_branch_fit"})
        return dict(status="no_match", lat=first["lat"], lon=first["lon"], confidence=first["conf"], diag=diag)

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
        dense = [dict(x=p["x"], y=p["y"], score=p["score"], source="dense") for p in coarse.get("peaks", [])]
        sw: List[Dict[str, Any]] = []
        if int(s["swin_k"]) > 0:
            ortho, mask, nadir = orthorectify(img, cam, 1.0, rot_extra_deg=gamma,
                                              max_extent_m=8.0 * max(cam.alt, 100.0))
            sw = self.swin.rank_windows(ortho, mask, nadir, x0, y0, self._radius(), int(s["swin_k"]), nms)
        merged: List[Dict[str, Any]] = []
        for i in range(max(len(dense), len(sw))):          # interleave: d0 s0 d1 s1 ...
            for src in (dense, sw):
                if i < len(src) and all(math.hypot(src[i]["x"] - m["x"], src[i]["y"] - m["y"]) > nms
                                        for m in merged):
                    merged.append(src[i])
        return merged[: int(s["max_candidates"])]

    def _branch_sw(self, raw, img, cam, gamma, x0, y0, coarse, deadline, sw=None) -> Dict[str, Any]:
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
        out = dict(t=time.perf_counter() - t, n_candidates=len(cands), n_verified=r.get("n_verified", 0),
                   cands_xy=[(c["x"], c["y"], c.get("source", "dense")) for c in cands])
        if not r.get("ok"):
            return dict(out, ok=False, accept=False, reason=r.get("reason", "no_fit"))
        lon, lat = self.map.xy_to_lonlat(r["x"], r["y"])
        f = {"sw_inliers": float(r["inliers"]), "sw_rival": float(r["rival"]),
             "sw_ratio": float(r["inliers"]) / max(float(r["rival"]), 1.0), "sw_agree": float(r["n_agree"]),
             "sw_rank": float(r["best_rank"]), "sw_from_swin": float(r["best_source"] == "swin"),
             "sw_abs_log_scale": abs(math.log(max(r["scale"], 1e-3))), "sw_rot": abs(r["rot"]),
             "sw_rmse": float(r["rmse"]) if math.isfinite(r["rmse"]) else 99.0, "sw_spread": float(r["spread"]),
             "sw_matches": float(r["matches"]), "sw_inlier_frac": float(r["inliers"]) / max(float(r["matches"]), 1.0),
             "sw_n_verified": float(r["n_verified"]),
             "log_alt": math.log(max(cam.alt, 1.0)), "tilt_deg": _tilt_deg(cam)}
        s = self.hy["satwarp"]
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
        res = self.dense.refine(img, cam, gamma, coarse["peaks"], coarse["cres"], coarse["z"], t0_v2)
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
