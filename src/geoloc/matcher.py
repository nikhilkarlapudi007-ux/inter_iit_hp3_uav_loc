"""
FFT-based dense template search over multi-channel descriptors.

score(s) = sum_k sum_p  m(p) * (T_k(p) - mu_k) * M_k(p + s)  /  (||T - mu||_m * sqrt(E(s)))

with E(s) = sum_p m(p) * sum_k M_k(p+s)^2  (local map energy under the
template footprint).  A masked normalised cross-correlation in which the
local map mean is absorbed by the zero-mean template.  All channels share a
single inverse FFT.

Backends: torch (CUDA, e.g. Jetson Orin) when available, else scipy.fft
(multi-threaded), else numpy.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import scipy.fft as _sfft
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

_TORCH = None
_BACKEND = os.environ.get("GEOLOC_FFT_BACKEND", "auto")
# "auto": use torch only where a CUDA device node exists (Jetson / Linux GPU box).
# Importing torch alongside MKL-scipy on Windows conda triggers an OpenMP clash.
_GPU_NODE = any(os.path.exists(p) for p in ("/dev/nvhost-ctrl", "/dev/nvidia0", "/dev/nvhost-ctrl-gpu"))
if _BACKEND == "torch" or (_BACKEND == "auto" and _GPU_NODE):
    try:  # only use torch when a GPU is present; CPU torch is slower than scipy here
        import torch as _torch_mod
        if _torch_mod.cuda.is_available() or os.environ.get("GEOLOC_FFT_BACKEND") == "torch":
            _TORCH = _torch_mod
    except Exception:
        _TORCH = None


def backend_name() -> str:
    if _TORCH is not None:
        return "torch-cuda" if _TORCH.cuda.is_available() else "torch-cpu"
    return "scipy" if _HAS_SCIPY else "numpy"


def release() -> None:
    """Return cached GPU memory after a large search.  On Windows (WDDM) memory held by the
    torch caching allocator beyond the card's VRAM spills into shared *host* RAM."""
    if _TORCH is not None and _TORCH.cuda.is_available():
        _TORCH.cuda.empty_cache()


def _dev():
    return "cuda" if _TORCH.cuda.is_available() else "cpu"


def fast_shape(h: int, w: int) -> Tuple[int, int]:
    if _HAS_SCIPY:
        return _sfft.next_fast_len(h, real=True), _sfft.next_fast_len(w, real=True)
    return h, w


def _rfft2(a: np.ndarray, shape):
    if _TORCH is not None:
        t = _TORCH.from_numpy(np.ascontiguousarray(a)).to(_dev())
        return _TORCH.fft.rfft2(t, s=shape)
    if _HAS_SCIPY:
        return _sfft.rfft2(a, s=shape, axes=(-2, -1), workers=-1)
    return np.fft.rfft2(a, s=shape, axes=(-2, -1))


def _irfft2(a, shape) -> np.ndarray:
    if _TORCH is not None:
        return _TORCH.fft.irfft2(a, s=shape).cpu().numpy()
    if _HAS_SCIPY:
        return _sfft.irfft2(a, s=shape, axes=(-2, -1), workers=-1)
    return np.fft.irfft2(a, s=shape, axes=(-2, -1))


def _conj(a):
    return a.conj() if _TORCH is not None else np.conj(a)


def _rfft2_small(t: np.ndarray, shape):
    """
    rfft2 of a small array zero-padded to ``shape``: transform only the h
    non-zero rows along x, then pad along y (about 2x cheaper than a full
    padded 2-D transform for small templates).
    """
    if _TORCH is not None or not _HAS_SCIPY:
        return _rfft2(t, shape)
    X = _sfft.rfft(t, n=shape[1], axis=-1, workers=-1)
    return _sfft.fft(X, n=shape[0], axis=-2, workers=-1, overwrite_x=True)


class MapSpectrum:
    """Pre-computed spectra of a map descriptor stack (shared across hypotheses)."""

    def __init__(self, feat: np.ndarray, valid: np.ndarray, pad_to: Tuple[int, int]) -> None:
        self.K, self.H, self.W = feat.shape
        self.shape = tuple(pad_to)
        energy = np.einsum("khw,khw->hw", feat, feat) * valid
        if _TORCH is not None:
            self.F = _rfft2(feat, self.shape)
        else:
            # per-channel transform into one preallocated complex64 array (no float64 temporaries)
            self.F = np.empty((self.K, self.shape[0], self.shape[1] // 2 + 1), np.complex64)
            for k in range(self.K):
                self.F[k] = _rfft2(feat[k], self.shape)
        both = np.stack([energy.astype(np.float32), valid.astype(np.float32)])
        self.FEV = _rfft2(both, self.shape)                  # (2, h, w//2+1)


@dataclass
class CorrResult:
    score: np.ndarray        # (H-h+1, W-w+1) normalised score for top-left placements
    coverage: np.ndarray     # fraction of template-valid pixels landing on valid map


def correlate(ms: MapSpectrum, tfeat: np.ndarray, tvalid: np.ndarray, min_coverage: float = 0.85) -> CorrResult:
    """Masked NCC of template descriptors (K,h,w) against the map for all integer shifts."""
    K, h, w = tfeat.shape
    m = tvalid.astype(np.float32)
    n = max(float(m.sum()), 1.0)
    mu = (tfeat * m).sum(axis=(1, 2)) / n
    t = (tfeat - mu[:, None, None]) * m
    tnorm = float(np.sqrt((t * t).sum())) + 1e-9
    t = t.astype(np.float32)
    if _TORCH is not None:
        # one channel at a time (same sum): avoids a K-channel spectrum temporary, so the
        # 3072^2 search fits a 4 GB GPU without spilling into shared host memory (Windows WDDM)
        acc = None
        for k in range(K):
            term = ms.F[k] * _rfft2(t[k], ms.shape).conj()
            acc = term if acc is None else acc.add_(term)
            del term
        Fm = _rfft2(m, ms.shape).conj()
        ev = _irfft2(ms.FEV * Fm[None], ms.shape)
    else:
        # accumulate sum_k F_k * conj(T_k) one channel at a time (peak memory = 2 spectra, not K)
        acc = None
        tmp = None
        for k in range(K):
            Ftk = _rfft2_small(t[k], ms.shape)
            np.conjugate(Ftk, out=Ftk)
            if acc is None:
                acc = np.multiply(ms.F[0], Ftk)
                tmp = np.empty_like(acc)
            else:
                np.multiply(ms.F[k], Ftk, out=tmp)
                acc += tmp
            del Ftk
        del tmp
        Fm = np.conjugate(_rfft2_small(m, ms.shape))
        ev = _irfft2(ms.FEV * Fm[None], ms.shape)
        del Fm
    num = _irfft2(acc, ms.shape)
    Hv, Wv = ms.H - h + 1, ms.W - w + 1
    num = num[:Hv, :Wv]
    en = np.maximum(ev[0, :Hv, :Wv], 1e-6)
    cov = np.clip(ev[1, :Hv, :Wv] / n, 0.0, 1.0)
    score = num / (tnorm * np.sqrt(en))
    score = np.where(cov > min_coverage, score, -1.0)
    return CorrResult(score=score.astype(np.float32), coverage=cov.astype(np.float32))


def subpixel_peak(score: np.ndarray, r: int, c: int) -> Tuple[float, float]:
    """Quadratic (parabola) refinement of an integer peak."""
    H, W = score.shape
    dr = dc = 0.0
    if 0 < r < H - 1:
        a, b, cc = score[r - 1, c], score[r, c], score[r + 1, c]
        d = a - 2 * b + cc
        if d < 0 and np.isfinite(d):
            dr = float(np.clip(0.5 * (a - cc) / d, -0.5, 0.5))
    if 0 < c < W - 1:
        a, b, cc = score[r, c - 1], score[r, c], score[r, c + 1]
        d = a - 2 * b + cc
        if d < 0 and np.isfinite(d):
            dc = float(np.clip(0.5 * (a - cc) / d, -0.5, 0.5))
    return r + dr, c + dc


def robust_z(score: np.ndarray, value: float) -> float:
    vals = score[np.isfinite(score)]
    if vals.size < 100:
        return 0.0
    vals = vals[:: max(1, vals.size // 200000)]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-9
    return (value - med) / mad


def find_peaks(score: np.ndarray, n: int, excl: int) -> list[Tuple[int, int, float]]:
    """Top-``n`` local maxima separated by at least ``excl`` pixels (greedy NMS)."""
    import cv2

    s = np.where(np.isfinite(score), score, -1e9).astype(np.float32)
    k = 2 * max(1, excl) + 1
    mx = cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cand = np.argwhere((s >= mx) & (s > -1e8))
    if cand.size == 0:
        return []
    vals = s[cand[:, 0], cand[:, 1]]
    order = np.argsort(-vals, kind="stable")
    # Greedy NMS with a suppression raster: a candidate is rejected iff a kept peak lies within
    # Chebyshev distance ``excl`` (the same rule as comparing against every kept peak, but O(1) per
    # candidate).  Flat regions of the score map (no map coverage) make every pixel a "local
    # maximum"; with the pairwise check those plateaus cost O(candidates x n) Python operations,
    # up to minutes for n = 300.
    H, W = s.shape
    taken = np.zeros((H, W), bool)
    out: list[Tuple[int, int, float]] = []
    for i in order:
        r, c = int(cand[i, 0]), int(cand[i, 1])
        if taken[r, c]:
            continue
        out.append((r, c, float(vals[i])))
        if len(out) >= n:
            break
        taken[max(0, r - excl):r + excl + 1, max(0, c - excl):c + excl + 1] = True
    return out


def peak_stats(score: np.ndarray, allowed: Optional[np.ndarray], excl_radius: int):
    """Best peak, second best peak outside ``excl_radius`` and robust z-score."""
    s = score if allowed is None else np.where(allowed, score, -np.inf)
    pk = find_peaks(s, 2, excl_radius)
    if not pk:
        return 0, 0, -np.inf, -np.inf, 0.0
    r, c, s1 = pk[0]
    s2 = pk[1][2] if len(pk) > 1 else -1.0
    return r, c, s1, s2, robust_z(s, s1)
