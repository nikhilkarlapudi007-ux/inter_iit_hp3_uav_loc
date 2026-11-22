"""
Modality-invariant dense structural descriptors.

CFOG (Channel Features of Orientated Gradients, Ye et al., IEEE TGRS 2019) is
a standard descriptor for multi-modal remote-sensing registration
(optical / SAR / thermal).  Each pixel gets an ``n_orient``-vector of
*unsigned* directional gradient magnitudes, smoothed in space and across
orientation, then normalised.  Taking the absolute value of the directional
derivative makes it invariant to contrast polarity (a road can be hot or cold
in LWIR but dark or bright in optical) which is exactly what breaks ORB /
intensity matching across modalities.

Layout is channel-first ``(K, H, W)`` float32 (FFT friendly).
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _smooth_large(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast large-sigma Gaussian via downsample -> blur -> upsample."""
    H, W = img.shape
    f = 1
    while sigma / (2 * f) >= 2.0 and min(H, W) // (2 * f) >= 16:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def _fill_invalid(img: np.ndarray, m: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Replace invalid pixels by a smooth extrapolation so borders create no fake edges."""
    num = _smooth_large(img * m, sigma)
    den = _smooth_large(m, sigma)
    mean = float(img[m > 0].mean()) if (m > 0).any() else 0.0
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), mean)
    return np.where(m > 0, img, fill).astype(np.float32)


def cfog(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    n_orient: int = 9,
    pre_sigma: float = 0.8,
    spatial_sigma: float = 1.5,
    eps_rel: float = 0.5,
    erode_px: int = 3,
    norm_sigma: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute CFOG descriptors.

    Returns
    -------
    feat  : (K, H, W) float32, zero where invalid
    valid : (H, W) bool validity (eroded)
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    H, W = img.shape
    m = np.ones((H, W), np.float32) if mask is None else (mask > 0).astype(np.float32)
    if m.min() == 0:
        img = _fill_invalid(img, m)
    # local contrast normalisation (removes slow thermal gradients / vignetting / exposure)
    mu = _smooth_large(img, norm_sigma)
    d = img - mu
    sd = np.sqrt(np.maximum(_smooth_large(d * d, norm_sigma), 1e-6))
    img = d / (sd + 0.1 * float(np.median(sd[::4, ::4])) + 1e-6)
    if pre_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), pre_sigma)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    chans = []
    for k in range(n_orient):
        t = math.pi * k / n_orient
        ch = cv2.addWeighted(gx, math.cos(t), gy, math.sin(t), 0.0)
        np.abs(ch, out=ch)
        chans.append(cv2.GaussianBlur(ch, (0, 0), spatial_sigma))
    feat = np.empty((n_orient, H, W), np.float32)
    nsq = np.zeros((H, W), np.float32)
    for k in range(n_orient):
        a, b, c = chans[k - 1], chans[k], chans[(k + 1) % n_orient]
        v = cv2.addWeighted(a, 0.25, c, 0.25, 0.0)
        cv2.scaleAdd(b, 0.5, v, dst=feat[k])
        nsq += feat[k] * feat[k]
    valid_src = m > 0
    med = float(np.median(np.sqrt(nsq[::4, ::4][valid_src[::4, ::4]]))) if valid_src.any() else 1.0
    inv = 1.0 / (np.sqrt(nsq + (eps_rel * med) ** 2) + 1e-9)
    if erode_px > 0 and m.min() == 0:
        valid = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
    else:
        valid = valid_src
    inv[~valid] = 0.0
    feat *= inv[None]
    return feat, valid


_MIND_OFFSETS = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 2), (2, -2)]


def mind(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    n_orient: int = 6,
    spatial_sigma: float = 1.0,
    erode_px: int = 3,
    norm_sigma: float = 12.0,
    **_unused,
) -> tuple[np.ndarray, np.ndarray]:
    """
    v5: MIND (modality independent neighbourhood descriptor, Heinrich et al. 2012), a self-similarity
    descriptor for multimodal registration.  Channel k = exp(-D_k / V): D_k = Gaussian-weighted squared
    difference between the image and itself shifted by offset k, V = mean of D_k over the channels
    (local variance estimate).  Same interface and output convention as ``cfog`` (K x H x W float32,
    per-pixel L2-normalised, zero where invalid; ``n_orient`` = number of offsets, <= 8).
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    H, W = img.shape
    m = np.ones((H, W), np.float32) if mask is None else (mask > 0).astype(np.float32)
    if m.min() == 0:
        img = _fill_invalid(img, m)
    mu = _smooth_large(img, norm_sigma)                      # same local contrast normalisation as cfog
    d = img - mu
    sd = np.sqrt(np.maximum(_smooth_large(d * d, norm_sigma), 1e-6))
    img = d / (sd + 0.1 * float(np.median(sd[::4, ::4])) + 1e-6)
    pad = 2
    P = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    K = int(n_orient)
    D = np.empty((K, H, W), np.float32)
    for k, (dx, dy) in enumerate(_MIND_OFFSETS[:K]):
        sh = P[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
        diff = (img - sh) ** 2
        D[k] = cv2.GaussianBlur(diff, (0, 0), spatial_sigma)
    V = D.mean(axis=0)
    V = V + 0.1 * float(np.median(V[::4, ::4])) + 1e-6
    feat = np.exp(-D / V[None])
    feat /= feat.max(axis=0, keepdims=True) + 1e-9
    nrm = np.sqrt((feat * feat).sum(axis=0)) + 1e-9
    feat /= nrm[None]
    if erode_px > 0 and m.min() == 0:
        valid = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
    else:
        valid = m > 0
    feat[:, ~valid] = 0.0
    return feat.astype(np.float32), valid


def dense_descriptor(name: str):
    """v5: descriptor function by name ('cfog' default, 'mind')."""
    return {"cfog": cfog, "mind": mind}[name]
