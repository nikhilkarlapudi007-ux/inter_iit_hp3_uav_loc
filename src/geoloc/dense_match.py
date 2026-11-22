"""
v5: detector-free cross-modal matchers for the satwarp verifier (thermal frame vs satellite render).

    dm = DenseMatcher("minima_loftr", "weights/v5/minima_loftr.ckpt", device="cuda")
    a, b, conf = dm.match(thermal_u8, thermal_valid, render_u8, render_valid)   # (N,2) px each

``a`` are pixel positions in the thermal (undistorted) frame, ``b`` in the render; both in the
*original* (un-upscaled) pixel frames, ready for SatWarp._fit.  Kinds:

* ``minima_loftr``: LoFTR (kornia implementation) with the MINIMA multimodal weights
  (https://github.com/LSXI7/MINIMA, ``minima_loftr.ckpt``).
* ``minima_xoftr``: XoFTR (https://github.com/OnderT/XoFTR, cloned to ``third_party/XoFTR``) with the
  MINIMA weights (``minima_xoftr.ckpt``).  XoFTR is trained with image0 = visible, image1 = thermal.

Nothing here is used unless a config enables it (``hybrid.satwarp.dense_matcher``); v4 is unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _strip(sd, prefix="matcher."):
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}


def _load_xoftr(weights: str):
    """Import XoFTR from third_party/XoFTR/src without clashing with this project's ``src`` package."""
    xroot = ROOT / "third_party" / "XoFTR" / "src"
    if not xroot.exists():
        raise FileNotFoundError(f"{xroot} missing: git clone https://github.com/OnderT/XoFTR third_party/XoFTR")
    if str(xroot) not in sys.path:
        sys.path.insert(0, str(xroot))
    from xoftr import XoFTR                       # package third_party/XoFTR/src/xoftr
    spec = importlib.util.spec_from_file_location("xoftr_cfg_default", xroot / "config" / "default.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.get_cfg_defaults(inference=True)

    def lower(c):
        return {k.lower(): lower(v) if hasattr(v, "items") else v for k, v in c.items()}
    model = XoFTR(config=lower(cfg)["xoftr"])
    import torch
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(_strip(sd.get("state_dict", sd)), strict=False)
    if missing:
        raise RuntimeError(f"XoFTR weights: missing keys {missing[:5]}")
    return model


def _load_loftr(weights: str):
    import torch
    from kornia.feature import LoFTR
    model = LoFTR(pretrained=None)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(_strip(sd.get("state_dict", sd)), strict=False)
    if missing:
        raise RuntimeError(f"LoFTR weights: missing keys {missing[:5]}")
    return model


class DenseMatcher:
    def __init__(self, kind: str, weights: str, device: str = "cuda", upscale: float = 2.0,
                 min_conf: float = 0.0, max_side: int = 1280, erode_px: int = 7) -> None:
        import torch
        self.torch = torch
        self.kind, self.up, self.min_conf, self.max_side, self.erode = kind, float(upscale), float(min_conf), int(max_side), int(erode_px)
        self.device = device
        if kind == "minima_loftr":
            self.model = _load_loftr(weights)
        elif kind == "minima_xoftr":
            self.model = _load_xoftr(weights)
        else:
            raise ValueError(f"unknown dense matcher {kind!r}")
        self.model = self.model.eval().to(device)

    def _prep(self, img: np.ndarray, up: float) -> Tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        s = min(up, self.max_side / max(h, w))
        H, W = int(round(h * s / 8)) * 8, int(round(w * s / 8)) * 8      # multiple of 8 (coarse 1/8)
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA), (W / w, H / h)

    def match(self, thermal: np.ndarray, t_valid: np.ndarray, render: np.ndarray, r_valid: np.ndarray):
        torch = self.torch
        t_img, (tsx, tsy) = self._prep(thermal, self.up)
        r_img, (rsx, rsy) = self._prep(render, self.up)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()[None, None].to(self.device) / 255.0
        with torch.inference_mode():
            if self.kind == "minima_xoftr":      # image0 = visible (render), image1 = thermal
                data = {"image0": to_t(r_img), "image1": to_t(t_img)}
                self.model(data)
                kr, kt = data["mkpts0_f"], data["mkpts1_f"]
                conf = data.get("mconf_f", data.get("mconf", torch.ones(len(kr), device=kr.device)))
            else:                                # LoFTR (kornia): image0 = thermal, image1 = render
                out = self.model({"image0": to_t(t_img), "image1": to_t(r_img)})
                kt, kr, conf = out["keypoints0"], out["keypoints1"], out["confidence"]
        kt = kt.float().cpu().numpy(); kr = kr.float().cpu().numpy(); conf = conf.float().cpu().numpy()
        if len(conf) != len(kt):
            conf = np.ones(len(kt), np.float32)
        a = kt / np.array([tsx, tsy]); b = kr / np.array([rsx, rsy])
        # keep matches well inside both valid regions (as the SuperPoint path does)
        k = np.ones((self.erode, self.erode), np.uint8)
        tv = cv2.erode(t_valid.astype(np.uint8), k) > 0
        rv = cv2.erode(r_valid.astype(np.uint8), k) > 0
        ia = np.clip(np.rint(a).astype(int), 0, [tv.shape[1] - 1, tv.shape[0] - 1])
        ib = np.clip(np.rint(b).astype(int), 0, [rv.shape[1] - 1, rv.shape[0] - 1])
        keep = tv[ia[:, 1], ia[:, 0]] & rv[ib[:, 1], ib[:, 0]] & (conf >= self.min_conf)
        return a[keep], b[keep], conf[keep]
