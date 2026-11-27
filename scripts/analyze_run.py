"""
Deep analysis of one benchmark run (scripts/dev_benchmark.py CSV, optional --trace-dir JSONs):
WHERE each frame was lost, WHY, and WHAT the failures have in common.  CPU only, read-only.

    python scripts/analyze_run.py --run runs/pokhran_v6b_s7/bench.csv \
        --metadata /path/metadata.csv --images-dir /path/images \
        --mosaic data/pokhran_ref/mosaic_1m.tif --trace-dir runs/pokhran_v6b_s7/trace \
        --out runs/pokhran_v6b_s7/analysis

Writes into --out:
  report.md          every table below, in plain words
  per_frame.csv      one row per frame: outcome label, points, stage ranks, image / terrain stats
  charts/*.png       points lost per cause, error CDF, success by altitude, ...
  cases/<label>/*.png  per-frame panels: thermal | satellite rendered at the truth | at the answer |
                     north-up map with both footprints | search map (prior, peaks, candidates, fits) | facts

Outcome labels (one per frame, first that applies):
  SKIP_<reason>        the pipeline refused the frame (bad_alt, attitude, unreadable, outside_map, crash)
  OK_1SIG / OK_2SIG / OK_4SIG   answered, +10 / +6 / +3
  IMPRECISE            answered within 4-8 sigma (0 points)
  WRONG                answered beyond 8 sigma (-20)
  -- not answered:
  MISS_COARSE          truth not among the dense CFOG peaks (coarse retrieval failure)
  MISS_RERANK          truth among the peaks but not in the verifier's candidate list
  MISS_NOT_REACHED     truth in the list but past the last candidate verified (time cap / early stop)
  MATCH_FAIL           truth verified, best fit near the truth < 5 inliers (matcher sees nothing)
  MATCH_WEAK           truth verified, 5-14 inliers near the truth
  DECLINED_GOOD        truth verified with >= 15 inliers near the truth, but no branch accepted
  DECLINED_CORRECT     (overrides the three above) some branch HAD the right place (<= 4 sigma) but was not accepted
  NO_DIAG              not answered and no stage information (non-hybrid mode or missing columns)

Ground truth is used here only AFTER the run, to explain it.  Tuning anything on the frames you
report as your final result is leakage: fit on one split, confirm on another.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PTS_COLORS = {10: "OK_1SIG", 6: "OK_2SIG", 3: "OK_4SIG", 0: "IMPRECISE", -20: "WRONG"}
LABEL_ORDER = ["OK_1SIG", "OK_2SIG", "OK_4SIG", "IMPRECISE", "WRONG", "DECLINED_CORRECT", "DECLINED_GOOD",
               "MATCH_WEAK", "MATCH_FAIL", "MISS_NOT_REACHED", "MISS_RERANK", "MISS_COARSE", "NO_DIAG"]
EXPLAIN = {
    "OK_1SIG": "answered within 1 sigma (+10)",
    "OK_2SIG": "answered within 2 sigma (+6)",
    "OK_4SIG": "answered within 4 sigma (+3)",
    "IMPRECISE": "answered at 4-8 sigma (0): right area, poor pinpointing",
    "WRONG": "answered > 8 sigma away (-20): a false match was accepted",
    "DECLINED_CORRECT": "a branch found the right place but no gate accepted it (gates too strict here)",
    "DECLINED_GOOD": "truth checked, >= 15 inliers there, still declined (rival fit / rule)",
    "MATCH_WEAK": "truth checked, only 5-14 inliers there (matcher struggles)",
    "MATCH_FAIL": "truth checked, < 5 inliers there (thermal and satellite look too different)",
    "MISS_NOT_REACHED": "truth in the candidate list but never checked (ran out of time / early stop)",
    "MISS_RERANK": "truth among coarse peaks but dropped from the candidate list (re-ranker)",
    "MISS_COARSE": "truth not among the coarse peaks at all (coarse search failed)",
    "NO_DIAG": "not answered, no stage information",
}
NEAR_M = 30.0          # same 30 m 'truth found' radius as dev_benchmark.py / stage_report.py


# ----------------------------------------------------------------------------- loading
def _js(v):
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return None
    return None


def load_run(paths, metadata: Path | None, gt_lat: str, gt_lon: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if metadata is not None and metadata.exists():
        md = pd.read_csv(metadata)
        if gt_lat in md and gt_lat != "lat_gtruth":
            md["lat_gtruth"], md["lon_gtruth"] = md[gt_lat], md[gt_lon]
        keep = [c for c in md.columns if c not in df.columns or c == "filename"]
        df = df.merge(md[keep], on="filename", how="left")
    for c, d in (("gt_peak_rank", -1), ("gt_swcand_rank", -1), ("satwarp_n_verified", 0),
                 ("pts_if_answer", np.nan), ("answered_by", ""), ("reason", "")):
        if c not in df:
            df[c] = d
    df["gt_peak_rank"] = df["gt_peak_rank"].fillna(-1)
    df["gt_swcand_rank"] = df["gt_swcand_rank"].fillna(-1)
    df["satwarp_n_verified"] = df["satwarp_n_verified"].fillna(0)
    df["answered_by"] = df["answered_by"].fillna("").astype(str)
    df["reason"] = df["reason"].fillna("").astype(str)
    df["pts"] = np.where(df["status"] == "match", df["pts_if_answer"].fillna(0), 0.0)
    if "sigma" not in df or df["sigma"].isna().all():
        from src.scoring import sigma_for
        df["sigma"] = [sigma_for(a, f) for a, f in zip(df["alt"], df.get("cam_fx", pd.Series(200.0, index=df.index)))]
    return df


# ----------------------------------------------------------------------------- per-frame facts
def fit_facts(r) -> dict:
    """From the satwarp fit list: best inliers near the truth vs best elsewhere (the 'rival')."""
    fits = _js(r.get("sw_fits"))
    out = dict(truth_fit_inliers=np.nan, rival_inliers=np.nan, truth_margin=np.nan,
               truth_fit_scale=np.nan, truth_fit_rot=np.nan, n_fits=0, cand_rank=np.nan, cand_dist=np.nan,
               near_radius=np.nan)
    if not np.isfinite(r.get("gt_x", np.nan)):
        return out
    gx, gy = float(r["gt_x"]), float(r["gt_y"])
    # "the truth is in the list" = a candidate within 5 % of the footprint (at least 30 m): the verifier
    # renders 1.5 x the frame around a candidate, so such a candidate shows the true scene almost centred.
    # (dev_benchmark's gt_*_rank use a fixed 30 m, too strict when the coarse grid is 8-16 m at altitude.)
    try:
        fp = 2.0 * float(r.get("cam_cx", 160.0)) * float(r["alt"]) / float(r.get("cam_fx", 200.0))
    except (TypeError, ValueError):
        fp = 0.0
    near_r = max(NEAR_M, 0.05 * fp if np.isfinite(fp) else 0.0)
    out["near_radius"] = near_r
    cands = _js(r.get("sw_cands"))
    if cands:
        dc = [math.hypot(c[0] - gx, c[1] - gy) for c in cands]
        hit = [i for i, x in enumerate(dc) if x <= near_r]
        out["cand_rank"] = hit[0] if hit else -1
        out["cand_dist"] = min(dc)
    if not fits:
        return out
    rad = max(NEAR_M, 3.0 * float(r.get("sigma", 10.0)))
    near, far = [], []
    for f in fits:
        d = math.hypot(f[3] - gx, f[4] - gy)
        (near if d <= rad else far).append(f)
    # the candidate placed at the truth counts too, even if its fit slid away
    rank = int(out["cand_rank"]) if np.isfinite(out["cand_rank"]) else int(r.get("gt_swcand_rank", -1))
    near += [f for f in fits if f[0] == rank and f not in near]
    out["n_fits"] = len(fits)
    if near:
        b = max(near, key=lambda f: f[1])
        out["truth_fit_inliers"] = b[1]
        if len(b) >= 8:
            out["truth_fit_scale"], out["truth_fit_rot"] = b[6], b[7]
    out["rival_inliers"] = max([f[1] for f in far if f[2]] or [0])
    if near:
        out["truth_margin"] = out["truth_fit_inliers"] - out["rival_inliers"]
    return out


def correct_branch_declined(r) -> str:
    """Name of a branch whose own answer was within 4 sigma but which was not accepted."""
    for b in ("satwarp", "lg", "v2"):
        ok, acc, ratio = r.get(f"{b}_ok"), r.get(f"{b}_accept"), r.get(f"{b}_ratio", np.nan)
        if ok is True or ok == 1 or str(ok) == "True":
            if not (acc is True or acc == 1 or str(acc) == "True") and np.isfinite(ratio) and ratio <= 4:
                return b
    return ""


def label(r) -> str:
    reason = str(r.get("reason", ""))
    if reason in ("bad_alt", "attitude", "unreadable", "outside_map", "crash"):
        return f"SKIP_{reason}"
    if r["status"] == "match":
        return PTS_COLORS.get(int(r["pts"]), "WRONG" if r["pts"] < 0 else "IMPRECISE")
    if correct_branch_declined(r):
        return "DECLINED_CORRECT"
    if "gt_swcand_rank" not in r or ("sw_fits" not in r and r.get("gt_peak_rank", -1) < 0
                                     and not np.isfinite(r.get("gt_peak_min_dist", np.nan))):
        return "NO_DIAG"
    nv = int(r["satwarp_n_verified"])
    cr = r.get("cand_rank", np.nan)
    sr = int(cr) if np.isfinite(cr) else int(r["gt_swcand_rank"])
    near_r = r.get("near_radius", NEAR_M) if np.isfinite(r.get("near_radius", np.nan)) else NEAR_M
    pd_ = r.get("gt_peak_min_dist", np.nan)
    in_peaks = (np.isfinite(pd_) and pd_ <= near_r) or int(r["gt_peak_rank"]) >= 0
    if sr < 0:
        return "MISS_RERANK" if in_peaks else "MISS_COARSE"
    if sr >= nv:
        return "MISS_NOT_REACHED"
    ti = r.get("truth_fit_inliers", np.nan)
    if not np.isfinite(ti) or ti < 5:
        return "MATCH_FAIL"
    if ti < 15:
        return "MATCH_WEAK"
    return "DECLINED_GOOD"


# ----------------------------------------------------------------------------- image / terrain statistics
def _entropy(u8, mask=None):
    v = u8[mask] if mask is not None else u8.ravel()
    if v.size == 0:
        return np.nan
    h = np.bincount(v, minlength=256).astype(float)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def _n_corners(u8, mask=None) -> int:
    """Shi-Tomasi corners (max 500): a cheap 'is there anything to match' count."""
    c = cv2.goodFeaturesToTrack(u8, 500, 0.01, 5, mask=None if mask is None else mask.astype(np.uint8))
    return 0 if c is None else int(len(c))


def thermal_stats(path: Path) -> dict:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return {}
    if raw.ndim == 3:
        raw = raw[..., 0]
    f = raw.astype(np.float32)
    p1, p50, p99 = np.percentile(f, (1, 50, 99))
    u8 = np.clip((f - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8)
    gx, gy = cv2.Sobel(u8, cv2.CV_32F, 1, 0), cv2.Sobel(u8, cv2.CV_32F, 0, 1)
    g = np.hypot(gx, gy)
    return dict(th_bitdepth=int(raw.dtype.itemsize * 8), th_median=float(p50), th_range=float(p99 - p1),
                th_std=float(f.std()), th_sat_frac=float((raw >= raw.max()).mean() if raw.max() > 0 else 0),
                th_entropy=_entropy(u8), th_sharpness=float(cv2.Laplacian(u8, cv2.CV_32F).var()),
                th_grad_mean=float(g.mean()), th_flat_frac=float((g < 20).mean()),
                th_corners=_n_corners(u8))


class Mosaic:
    """Minimal read-only reference mosaic access (the 1 m mosaic built by geolocate.py prepare)."""

    def __init__(self, path: Path):
        import rasterio
        from pyproj import Transformer
        self.ds = rasterio.open(path)
        t = self.ds.transform
        self.res, self.L, self.T = float(t.a), float(t.c), float(t.f)
        self.to_xy = Transformer.from_crs("EPSG:4326", self.ds.crs, always_xy=True)
        self.to_ll = Transformer.from_crs(self.ds.crs, "EPSG:4326", always_xy=True)
        epsg = self.ds.crs.to_epsg() or 0
        self.cm = (-183.0 + 6.0 * (epsg % 100)) if (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760) else None

    def xy(self, lon, lat):
        return self.to_xy.transform(lon, lat)

    def gamma(self, lon, lat):
        if self.cm is None:
            return 0.0
        return math.degrees(math.atan(math.tan(math.radians(lon - self.cm)) * math.sin(math.radians(lat))))

    def window(self, x0, y0, x1, y1, out_res=None):
        """Grid box (metres) -> (uint8 image, valid mask, (left, top, res))."""
        from rasterio.windows import Window
        from rasterio.enums import Resampling
        res = out_res or self.res
        c0, c1 = int(math.floor((x0 - self.L) / self.res)), int(math.ceil((x1 - self.L) / self.res))
        r0, r1 = int(math.floor((self.T - y1) / self.res)), int(math.ceil((self.T - y0) / self.res))
        W, H = max(1, int(round((c1 - c0) * self.res / res))), max(1, int(round((r1 - r0) * self.res / res)))
        if W * H > 25_000_000:
            return None
        a = self.ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=(H, W), boundless=True,
                         fill_value=0, resampling=Resampling.average).astype(np.float32)
        valid = a > 0
        if valid.mean() < 0.05:
            return None
        lo, hi = np.percentile(a[valid], (1, 99))
        u8 = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        u8[~valid] = 0
        return u8, valid, (self.L + c0 * self.res, self.T - r0 * self.res, (c1 - c0) * self.res / W)


def load_calib(path: Path | None) -> dict:
    d = dict(yaw_bias_deg=0.0, pitch_bias_deg=0.0, roll_bias_deg=0.0, alt_scale=1.0)
    if path and Path(path).exists():
        d.update({k: v for k, v in json.loads(Path(path).read_text()).items() if k in d})
    return d


def camera(row, calib):
    from src.geoloc.geometry import CameraFrame
    cam = CameraFrame.from_metadata({k: row.get(k) for k in row.index if not k.endswith("gtruth")})
    cam.yaw += calib["yaw_bias_deg"]; cam.pitch += calib["pitch_bias_deg"]
    cam.roll += calib["roll_bias_deg"]; cam.alt *= calib["alt_scale"]
    return cam


def ground_homography(cam, gamma):
    from src.geoloc.geometry import pixel_to_ground_homography
    a = math.radians(gamma)
    c, s = math.cos(a), math.sin(a)
    Rg = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])     # same as satwarp._grid_rotation
    return Rg @ pixel_to_ground_homography(cam)


def footprint(H, w, h):
    pts = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ H.T
    if np.any(pts[:, 2] <= 1e-6):
        return None
    return pts[:, :2] / pts[:, 2:3]


def render_at(mos: Mosaic, H, w, h, cx, cy):
    """Satellite as the camera would see it with its nadir at grid (cx, cy): what satwarp matches against."""
    fp = footprint(H, w, h)
    if fp is None:
        return None
    gsd = max(np.ptp(fp[:, 0]), np.ptp(fp[:, 1])) / max(w, h)
    win = mos.window(cx + fp[:, 0].min() - 5, cy + fp[:, 1].min() - 5, cx + fp[:, 0].max() + 5,
                     cy + fp[:, 1].max() + 5, out_res=max(mos.res, gsd / 2))
    if win is None:
        return None
    img, valid, (left, top, res) = win
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    g = np.stack([u, v, np.ones_like(u)], -1) @ H.T
    E, N = g[..., 0] / g[..., 2], g[..., 1] / g[..., 2]
    mx = ((cx + E - left) / res).astype(np.float32)
    my = ((top - (cy + N)) / res).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=0)


def terrain_stats(mos: Mosaic, H, w, h, gx, gy) -> dict:
    """Texture of the satellite under the true footprint: low gradient / entropy = featureless (sand, water)."""
    r = render_at(mos, H, w, h, gx, gy)
    if r is None:
        return {}
    m = r > 0
    if m.mean() < 0.3:
        return dict(sat_coverage=float(m.mean()))
    g = np.hypot(cv2.Sobel(r, cv2.CV_32F, 1, 0), cv2.Sobel(r, cv2.CV_32F, 0, 1))
    return dict(sat_coverage=float(m.mean()), sat_entropy=_entropy(r, m), sat_grad_mean=float(g[m].mean()),
                sat_flat_frac=float((g[m] < 20).mean()), sat_std=float(r[m].std()),
                sat_corners=_n_corners(r, m))


def thermal_u8(path: Path, cam):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    f = raw.astype(np.float32)
    p1, p99 = np.percentile(f, (1, 99))
    u8 = np.clip((f - p1) / max(p99 - p1, 1e-6) * 255, 0, 255).astype(np.uint8)
    u8 = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(u8)     # as the matcher sees it
    if np.any(cam.dist):
        u8 = cv2.undistort(u8, cam.K, cam.dist)
    return u8


# ----------------------------------------------------------------------------- tables
def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else
                             (str(int(v)) if float(v).is_integer() and abs(v) < 1e9 else floatfmt.format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def outcome_table(df):
    n = len(df)
    g = df.groupby("label").agg(frames=("pts", "size"), points=("pts", "sum")).reindex(
        [l for l in LABEL_ORDER if l in set(df.label)] + sorted(l for l in set(df.label) if l not in LABEL_ORDER))
    g["share_%"] = 100 * g.frames / n
    g["points_lost"] = 10 * g.frames - g.points
    g["what_it_means"] = [EXPLAIN.get(l, "pipeline refused the frame") for l in g.index]
    return g.reset_index()


def binned(df, col, bins, labels=None):
    if col not in df or df[col].notna().sum() == 0:
        return None
    b = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(b, observed=True).agg(frames=("pts", "size"), points=("pts", "sum"),
                                         correct=("pts", lambda s: (s > 0).sum()),
                                         wrong=("pts", lambda s: (s < 0).sum()),
                                         miss_coarse=("label", lambda s: (s == "MISS_COARSE").sum()),
                                         match_fail=("label", lambda s: s.isin(["MATCH_FAIL", "MATCH_WEAK"]).sum()),
                                         declined=("label", lambda s: s.isin(["DECLINED_GOOD", "DECLINED_CORRECT"]).sum()),
                                         mean_time=("time", "mean"))
    g["points_%"] = 100 * g.points / (10 * g.frames).replace(0, np.nan)
    return g.reset_index().rename(columns={col: f"{col} bin"})


def auc(x, y):
    """P(x of a success > x of a failure): 0.5 = no signal; far from 0.5 = this feature predicts failure."""
    m = np.isfinite(x)
    x, y = x[m], y[m]
    pos, neg = x[y], x[~y]
    if len(pos) < 3 or len(neg) < 3:
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ----------------------------------------------------------------------------- charts
def charts(df, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    ot = outcome_table(df)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(ot["label"][::-1], ot["points_lost"][::-1], color="#c0504d")
    ax.set_xlabel("points lost (10 per frame is the maximum)")
    ax.set_title("Where the points went")
    fig.tight_layout(); fig.savefig(out / "points_lost_by_cause.png", dpi=110); plt.close(fig)

    if "ratio" in df and df.ratio.notna().any():
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, sub in (("answered", df[df.status == "match"]), ("best guess, all frames", df)):
            r = np.sort(sub.ratio.dropna().values)
            if len(r):
                ax.plot(r, np.arange(1, len(r) + 1) / len(df), label=name)
        for s in (1, 2, 4, 8):
            ax.axvline(s, color="grey", lw=0.6, ls="--")
        ax.set_xscale("log"); ax.set_xlabel("error / sigma"); ax.set_ylabel("fraction of all frames")
        ax.legend(); ax.set_title("Error distribution (dashed: 1 / 2 / 4 / 8 sigma)")
        fig.tight_layout(); fig.savefig(out / "error_cdf.png", dpi=110); plt.close(fig)

    if "alt" in df:
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = {"OK": "#4f9a4f", "IMPRECISE": "#d9a400", "WRONG": "#c0504d"}
        for l, sub in df.groupby("label"):
            c = colors.get(l.split("_")[0], "#888888")
            ax.scatter(sub.alt, np.random.default_rng(0).uniform(-0.3, 0.3, len(sub)) + LABEL_ORDER.index(l)
                       if l in LABEL_ORDER else np.zeros(len(sub)) - 1, s=10, color=c, label=None)
        ax.set_yticks(range(len(LABEL_ORDER))); ax.set_yticklabels(LABEL_ORDER, fontsize=7)
        ax.set_xlabel("altitude (m)"); ax.set_title("Outcome of every frame vs altitude")
        fig.tight_layout(); fig.savefig(out / "outcome_vs_altitude.png", dpi=110); plt.close(fig)

    if "time" in df:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(df.time.dropna(), bins=40, color="#4f81bd")
        ax.axvline(25, color="k", ls="--", lw=0.8); ax.axvline(30, color="r", lw=0.8)
        ax.set_xlabel("seconds per frame (dashed: 25 s budget, red: 30 s limit)")
        fig.tight_layout(); fig.savefig(out / "time_hist.png", dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- per-frame panels
def panel(r, out_png: Path, images_dir: Path, mos: Mosaic | None, calib: dict, trace: dict | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cam = camera(r, calib)
    w, h = int(round(2 * cam.cx)), int(round(2 * cam.cy))
    th = thermal_u8(images_dir / r["filename"], cam)
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    axs = axs.ravel()
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    if th is not None:
        axs[0].imshow(th, cmap="gray"); axs[0].set_title("thermal (undistorted, as matched)")
    gx, gy = r.get("gt_x", np.nan), r.get("gt_y", np.nan)
    ans = None
    if r["status"] == "match" or np.isfinite(r.get("err", np.nan)):
        b = str(r.get("answered_by", "")).split("+")[0] or next(
            (n for n in ("satwarp", "lg", "v2") if np.isfinite(r.get(f"{n}_lat", np.nan))), "")
        if b and np.isfinite(r.get(f"{b}_lat", np.nan)) and mos is not None:
            ans = mos.xy(r[f"{b}_lon"], r[f"{b}_lat"])
    if mos is not None and np.isfinite(gx):
        lon, lat = r.get("lon_gtruth"), r.get("lat_gtruth")
        H = ground_homography(cam, mos.gamma(lon, lat))
        rt = render_at(mos, H, w, h, gx, gy)
        if rt is not None:
            axs[1].imshow(rt, cmap="gray"); axs[1].set_title("satellite rendered at the TRUTH\n(what the matcher should find)")
        if ans is not None:
            ra = render_at(mos, H, w, h, *ans)
            if ra is not None:
                axs[2].imshow(ra, cmap="gray")
                axs[2].set_title(f"satellite rendered at the ANSWER\n({r.get('err', np.nan):.0f} m from truth)")
        else:
            axs[2].set_title("no answer")
        fp = footprint(H, w, h)
        if fp is not None:
            ext = max(np.abs(fp).max() * 1.6, 150.0)
            if ans is not None:
                ext = max(ext, min(abs(ans[0] - gx) + abs(fp).max(), 3000), min(abs(ans[1] - gy) + abs(fp).max(), 3000))
            win = mos.window(gx - ext, gy - ext, gx + ext, gy + ext, out_res=max(mos.res, ext / 600))
            if win is not None:
                img, _, (left, top, res) = win
                axs[3].imshow(img, cmap="gray", extent=(left - gx, left - gx + img.shape[1] * res,
                                                        top - gy - img.shape[0] * res, top - gy))
                p = np.vstack([fp, fp[:1]])
                axs[3].plot(p[:, 0], p[:, 1], "g-", lw=1.5, label="true footprint")
                if ans is not None:
                    axs[3].plot(p[:, 0] + ans[0] - gx, p[:, 1] + ans[1] - gy, "r-", lw=1.2, label="answer footprint")
                axs[3].legend(fontsize=7, loc="lower right"); axs[3].set_title("north-up satellite (m from truth)")
                axs[3].set_xticks(np.linspace(-ext, ext, 5)); axs[3].set_yticks(np.linspace(-ext, ext, 5))
                axs[3].tick_params(labelsize=7)
    # search map: where were the prior, peaks, candidates and fits relative to the truth
    a = axs[4]
    a.set_xticks(np.linspace(-6000, 6000, 7)); a.set_yticks(np.linspace(-6000, 6000, 7)); a.tick_params(labelsize=7)
    if np.isfinite(gx):
        if trace and trace.get("diag", {}).get("peaks_xy"):
            pk = np.array([p[:2] for p in trace["diag"]["peaks_xy"]], float)
            a.scatter(pk[:, 0] - gx, pk[:, 1] - gy, s=4, c="#bbbbbb", label=f"coarse peaks ({len(pk)})")
        cands = _js(r.get("sw_cands"))
        if cands:
            cc = np.array([c[:2] for c in cands], float)
            nv = int(r.get("satwarp_n_verified", 0))
            a.scatter(cc[nv:, 0] - gx, cc[nv:, 1] - gy, s=8, c="#f0c080", label="candidates not checked")
            a.scatter(cc[:nv, 0] - gx, cc[:nv, 1] - gy, s=10, c="#e07b00", label=f"candidates checked ({nv})")
        fits = _js(r.get("sw_fits"))
        if fits:
            ff = np.array([[f[3], f[4], f[1]] for f in fits], float)
            a.scatter(ff[:, 0] - gx, ff[:, 1] - gy, s=4 + ff[:, 2], facecolors="none", edgecolors="purple",
                      label="satwarp fits (size = inliers)")
        if np.isfinite(r.get("prior_lat", np.nan)) and mos is not None:
            px, py = mos.xy(r["prior_lon"], r["prior_lat"])
            a.scatter([px - gx], [py - gy], marker="x", s=80, c="blue", label="prior (5 km circle)")
            a.add_patch(plt.Circle((px - gx, py - gy), 5000, fill=False, color="blue", lw=0.5))
        if ans is not None:
            a.scatter([ans[0] - gx], [ans[1] - gy], marker="o", s=60, c="red", label="answer")
        a.scatter([0], [0], marker="*", s=150, c="green", label="truth")
        a.set_aspect("equal"); a.legend(fontsize=6, loc="upper right"); a.set_title("search map (m from truth)")
    # facts
    keys = ["filename", "label", "alt", "yaw", "pitch", "roll", "status", "answered_by", "err", "ratio", "pts",
            "sigma", "time", "t_coarse", "t_satwarp", "t_lg", "t_v2", "gt_peak_rank", "gt_peak_min_dist",
            "gt_swcand_rank", "satwarp_n_verified", "truth_fit_inliers", "rival_inliers", "truth_fit_scale",
            "truth_fit_rot", "satwarp_reason", "satwarp__sw_inliers", "lg_reason", "lg_inliers", "v2_reason",
            "v2_conf", "satwarp_err", "lg_err", "v2_err", "prior_offset_m", "th_range", "th_entropy",
            "th_flat_frac", "sat_entropy", "sat_flat_frac"]
    txt = []
    for k in keys:
        if k in r.index:
            v = r[k]
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    continue
                v = f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
            txt.append(f"{k}: {v}")
    axs[5].text(0.0, 1.0, "\n".join(txt), va="top", family="monospace", fontsize=7.5)
    axs[5].axis("off")
    fig.suptitle(f"{r['label']}  -  {EXPLAIN.get(r['label'], '')}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=90); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", type=Path, required=True, help="benchmark CSV(s) (same pipeline)")
    ap.add_argument("--metadata", type=Path, default=None)
    ap.add_argument("--images-dir", type=Path, default=None)
    ap.add_argument("--mosaic", type=Path, default=None, help="mosaic_1m.tif of this map (renders, terrain stats)")
    ap.add_argument("--trace-dir", type=Path, nargs="*", default=[])
    ap.add_argument("--calibration", type=Path, default=ROOT / "weights/camera_calibration.json")
    ap.add_argument("--gt-lat-col", default="lat_gtruth")
    ap.add_argument("--gt-lon-col", default="lon_gtruth")
    ap.add_argument("--cases-per-label", type=int, default=8, help="panels per outcome label (WRONG: all)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    df = load_run(a.run, a.metadata, a.gt_lat_col, a.gt_lon_col)
    calib = load_calib(a.calibration)
    mos = Mosaic(a.mosaic) if a.mosaic and a.mosaic.exists() else None

    ff = pd.DataFrame([fit_facts(r) for _, r in df.iterrows()], index=df.index)
    df = pd.concat([df, ff], axis=1)
    df["declined_branch"] = [correct_branch_declined(r) for _, r in df.iterrows()]
    df["label"] = [label(r) for _, r in df.iterrows()]
    if "yaw" in df:
        df["yaw360"] = df["yaw"] % 360
    if {"pitch", "roll"} <= set(df.columns):
        p = (df.pitch + 180) % 360 - 180; q = (df.roll + 180) % 360 - 180
        df["tilt_deg"] = np.degrees(np.arccos(np.clip(np.cos(np.radians(p)) * np.cos(np.radians(q)), -1, 1)))

    # image and terrain statistics (what do failing frames look like?)
    if a.images_dir is not None:
        rows = []
        for _, r in df.iterrows():
            s = thermal_stats(a.images_dir / r["filename"])
            if mos is not None and np.isfinite(r.get("gt_x", np.nan)):
                try:
                    cam = camera(r, calib)
                    H = ground_homography(cam, mos.gamma(r["lon_gtruth"], r["lat_gtruth"]))
                    s.update(terrain_stats(mos, H, int(round(2 * cam.cx)), int(round(2 * cam.cy)), r["gt_x"], r["gt_y"]))
                except Exception as exc:     # noqa: BLE001  (diagnostics must not stop the report)
                    s["terrain_error"] = repr(exc)[:80]
            rows.append(s)
        df = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)

    df.to_csv(out / "per_frame.csv", index=False)
    traces = {}
    for td in a.trace_dir:
        for p in (td.glob("*.json") if td.exists() else []):
            traces[p.stem] = p

    n = len(df)
    R = []
    R.append(f"# Run analysis\n\nRun file(s): {', '.join(str(p) for p in a.run)}  \nFrames: **{n}**\n")
    tot = df.pts.sum()
    R.append(f"## 1. Score\n\n**{tot:.0f} / {10 * n} points ({100 * tot / max(10 * n, 1):.1f} %)** = "
              f"**{60 * tot / max(10 * n, 1):.1f} / 60** on the organisers' scale.  "
              f"Answered {int((df.status == 'match').sum())} frames, correct (> 0 pts) {int((df.pts > 0).sum())}, "
              f"wrong (-20) **{int((df.pts < 0).sum())}**.  "
              f"Time: mean {df.time.mean():.1f} s, 95th pct {df.time.quantile(0.95):.1f} s, max {df.time.max():.1f} s, "
              f"over 25 s: {int((df.time > 25).sum())}, over 29 s: {int((df.time > 29).sum())}.\n")
    # the organisers' report: accuracy, availability, points per answer, error, per altitude band
    bands = [("all", 0, 1e9), ("0-300 m", 0, 300), ("300-1000 m", 300, 1000), ("1000-2000 m", 1000, 2000),
             ("2000 m and above", 2000, 1e9)]
    rows = []
    for name, lo, hi in bands:
        g = df[(df.alt >= lo) & (df.alt < hi)]
        if not len(g):
            continue
        ans = g[g.status == "match"]
        rows.append({"altitude band": name, "frames": len(g), "accuracy %": 100 * g.pts.sum() / (10 * len(g)),
                     "availability %": 100 * len(ans) / len(g),
                     "points per answer": ans.pts.mean() if len(ans) else np.nan,
                     "wrong": int((g.pts < 0).sum()),
                     "median err m (answered)": ans.err.median() if len(ans) else np.nan,
                     "p90 err m (answered)": ans.err.quantile(0.9) if len(ans) else np.nan,
                     "sigma m": g.sigma.median(), "mean time s": g.time.mean()})
    R.append("### By the organisers' altitude bands\n\n" + md_table(pd.DataFrame(rows)))
    R.append("Note: the HPC GPU is much faster than the competition Jetson Orin NX, so the 25 s budget lets the "
             "pipeline check more candidates here than it can there. Treat the score as an upper bound for timing.\n")

    R.append("## 2. Where every frame ended (one label per frame, in pipeline order)\n")
    R.append(md_table(outcome_table(df)))
    R.append("\nRead it as a funnel: MISS_* = the right place was never checked (search problem); MATCH_* = it was "
             "checked but the thermal / satellite matching failed (matcher problem); DECLINED_* = the matcher "
             "found it but the decision rules said no (gate problem); WRONG = the rules accepted a false match.\n")

    # coarse retrieval
    R.append("## 3. Coarse search and candidate list (is the truth found at all?)\n")
    rows = []
    for k in (1, 5, 10, 20, 40, 100, 300):
        rows.append(dict(k=k, truth_in_top_k_peaks_pct=100 * ((df.gt_peak_rank >= 0) & (df.gt_peak_rank < k)).mean(),
                         truth_in_top_k_candidates_pct=100 * ((df.gt_swcand_rank >= 0) & (df.gt_swcand_rank < k)).mean(),
                         truth_in_top_k_candidates_footprint_radius_pct=100 * ((df.cand_rank >= 0) & (df.cand_rank < k)).mean()))
    R.append(md_table(pd.DataFrame(rows)))
    cr = df.cand_rank.where(df.cand_rank.notna(), df.gt_swcand_rank)
    tv = (cr >= 0) & (cr < df.satwarp_n_verified)
    R.append(f"\nTruth actually checked by satwarp: **{100 * tv.mean():.1f} %** of frames. "
             f"Median candidates checked per frame: {df.satwarp_n_verified.median():.0f}.\n")
    if "gt_peak_min_dist" in df:
        miss = df[df.label == "MISS_COARSE"]
        if len(miss):
            R.append(f"For MISS_COARSE frames the nearest coarse peak was a median **{miss.gt_peak_min_dist.median():.0f} m** "
                     f"from the truth (small = peaks land near but not within 30 m; large = coarse search looked elsewhere).\n")

    # matcher
    R.append("## 4. Matcher strength at the truth (frames where the truth was checked)\n")
    sub = df[tv & df.truth_fit_inliers.notna()]
    if len(sub):
        q = sub.truth_fit_inliers.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        R.append(f"Inliers at the truth: 10/25/50/75/90 % = {q.values.round(0).tolist()}; best fit elsewhere "
                 f"(rival): median {sub.rival_inliers.median():.0f}. Frames where the truth beats every rival: "
                 f"{100 * (sub.truth_margin > 0).mean():.1f} %.\n")
    else:
        R.append("_no satwarp fit records_\n")

    # branches
    R.append("## 5. Each branch on its own\n")
    br = []
    for b in ("satwarp", "lg", "v2"):
        if f"{b}_ok" not in df:
            continue
        ok = df[f"{b}_ok"].astype(str) == "True"
        acc = df[f"{b}_accept"].astype(str) == "True"
        ratio = df.get(f"{b}_ratio", pd.Series(np.nan, index=df.index))
        reason = df.get(f"{b}_reason", pd.Series("", index=df.index)).fillna("")
        br.append(dict(branch=b, ran=int(df[f"{b}_ok"].notna().sum()), gave_a_position=int(ok.sum()),
                       position_correct_4sig=int((ok & (ratio <= 4)).sum()), accepted=int(acc.sum()),
                       accepted_correct=int((acc & (ratio <= 4)).sum()), accepted_wrong=int((acc & (ratio > 8)).sum()),
                       correct_but_declined=int((ok & ~acc & (ratio <= 4)).sum()),
                       no_time=int((reason == "no_time").sum()),
                       mean_time_s=float(df.get(f"t_{b}", pd.Series(np.nan)).mean())))
    R.append(md_table(pd.DataFrame(br)))
    if "answered_by" in df:
        g = df[df.status == "match"].groupby("answered_by").agg(answers=("pts", "size"),
                                                               correct=("pts", lambda s: (s > 0).sum()),
                                                               wrong=("pts", lambda s: (s < 0).sum()),
                                                               points=("pts", "sum"))
        R.append("\nWho gave the final answer:\n\n" + md_table(g.reset_index()))

    # gate what-if (satwarp's fixed rule)
    if {"satwarp__sw_inliers", "satwarp__sw_ratio", "satwarp_ratio"} <= set(df.columns):
        R.append("## 6. What-if: satwarp accept rule (satwarp alone, ignores the rest of the cascade)\n")
        s = df[df.satwarp_ok.astype(str) == "True"]
        from src.scoring import points_for
        rows = []
        for mi in (10, 15, 20, 25, 30, 40):
            for mr in (1.2, 1.5, 2.0):
                acc = (s.satwarp__sw_inliers >= mi) & (s.satwarp__sw_ratio >= mr)
                p = sum(points_for(x) for x in s.satwarp_ratio[acc])
                rows.append(dict(min_inliers=mi, min_ratio=mr, accepted=int(acc.sum()), points=p,
                                 wrong=int((s.satwarp_ratio[acc] > 8).sum())))
        R.append("Current rule: min_inliers 25, min_ratio 1.5. **Do not tune on the frames you report** "
                 "(use a separate split).\n\n" + md_table(pd.DataFrame(rows)))

    # calibration
    R.append("## 7. Camera calibration check (is the Dahisar calibration right for this data?)\n")
    good = df[(df.get("satwarp_ratio", pd.Series(np.nan, index=df.index)) <= 2)]
    if "satwarp__sw_scale" in df and len(good) >= 5:
        sc, ro = good["satwarp__sw_scale"].dropna(), good["satwarp__sw_rot_signed"].dropna()
        R.append(f"From {len(good)} frames where satwarp's own fit was within 2 sigma:\n\n"
                 f"- fit scale: median **{sc.median():.3f}** (IQR {sc.quantile(.25):.3f}-{sc.quantile(.75):.3f}). "
                 f"1.000 = altitude right. Suggested alt_scale = {calib['alt_scale']:.3f} x {sc.median():.3f} = "
                 f"**{calib['alt_scale'] * sc.median():.3f}** (now {calib['alt_scale']:.3f}).\n"
                 f"- fit rotation: median **{ro.median():+.2f} deg** (IQR {ro.quantile(.25):+.2f} to {ro.quantile(.75):+.2f}). "
                 f"0 = yaw right. Suggested yaw_bias_deg = {calib['yaw_bias_deg']:+.2f} - ({ro.median():+.2f}) = "
                 f"**{calib['yaw_bias_deg'] - ro.median():+.2f}**.\n"
                 "- A median scale outside 0.97-1.03 or a rotation beyond +-1 deg is worth an A/B run with the new "
                 "values (fit them on one split, confirm on another).\n")
    elif len(good) >= 5:
        R.append("_this run predates the signed scale / rotation columns (sw_scale, sw_rot_signed)._\n")
    else:
        R.append("_fewer than 5 good satwarp fits: cannot estimate._\n")
    if {"lat_gtruth", "yaw"} <= set(df.columns):
        ev = []
        for _, r in df[(df.pts > 0)].iterrows():
            b = str(r.answered_by).split("+")[0]
            if not np.isfinite(r.get(f"{b}_lat", np.nan)):
                continue
            dN = (r[f"{b}_lat"] - r.lat_gtruth) * 110_540.0
            dE = (r[f"{b}_lon"] - r.lon_gtruth) * 111_320.0 * math.cos(math.radians(r.lat_gtruth))
            yw = math.radians(r.yaw)
            ev.append(dict(along=dN * math.cos(yw) + dE * math.sin(yw), cross=-dN * math.sin(yw) + dE * math.cos(yw),
                           alt=r.alt, err=math.hypot(dN, dE)))
        if len(ev) >= 5:
            ev = pd.DataFrame(ev)
            R.append(f"\nPosition error of the {len(ev)} correct answers in the drone's frame: along-track mean "
                     f"**{ev.along.mean():+.1f} m**, cross-track mean **{ev.cross.mean():+.1f} m** (median abs error "
                     f"{ev.err.median():.1f} m). A mean far from 0 that grows with altitude points at a pitch / roll "
                     f"bias of about {math.degrees(math.atan2(ev.along.mean(), ev.alt.mean())):+.2f} / "
                     f"{math.degrees(math.atan2(ev.cross.mean(), ev.alt.mean())):+.2f} deg.\n")

    # breakdowns
    R.append("## 8. Breakdowns (which kind of frame fails?)\n")
    specs = [("alt", [0, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000]), ("tilt_deg", [0, 2, 5, 10, 20, 90]),
             ("yaw360", list(range(0, 361, 45))), ("prior_offset_m", [0, 1000, 2000, 3000, 4000, 5100]),
             ("th_range", None), ("th_entropy", None), ("th_flat_frac", None), ("sat_entropy", None),
             ("sat_flat_frac", None), ("th_median", None)]
    for col, bins in specs:
        if col not in df or df[col].notna().sum() < 8:
            continue
        if bins is None:
            bins = np.unique(df[col].quantile([0, .25, .5, .75, 1]).values)
            if len(bins) < 3:
                continue
        t = binned(df, col, bins)
        if t is not None and len(t):
            R.append(f"\n### by {col}\n\n" + md_table(t))
    for col in ("time_of_day", "timestamp", "flight", "flight_id", "sequence"):
        if col in df and df[col].nunique() < 30:
            g = df.groupby(col).agg(frames=("pts", "size"), points=("pts", "sum"),
                                    wrong=("pts", lambda s: (s < 0).sum()))
            R.append(f"\n### by {col}\n\n" + md_table(g.reset_index()))

    # predictors
    R.append("## 9. Which numbers predict failure? (AUC: 0.5 = no signal, < 0.4 or > 0.6 = strong)\n")
    succ = (df.pts > 0).values
    cand_cols = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in
                 ("pts", "pts_if_answer", "err", "ratio", "confidence", "gt_x", "gt_y", "lat_gtruth", "lon_gtruth",
                  "lat_sc", "lon_sc", "prior_lat", "prior_lon") and not c.endswith(("_err", "_ratio", "_lat", "_lon"))
                 and not c.startswith(("gt_", "truth_", "rival_"))]
    pr = [dict(feature=c, auc=auc(df[c].values.astype(float), succ), n=int(df[c].notna().sum())) for c in cand_cols]
    pr = pd.DataFrame(pr).dropna()
    if len(pr):
        pr["strength"] = (pr.auc - 0.5).abs()
        pr = pr.sort_values("strength", ascending=False).head(20)
        R.append("Inputs and image / terrain statistics only (no truth-derived columns). AUC > 0.5: higher value "
                 "= more likely correct.\n\n" + md_table(pr[["feature", "auc", "n"]], "{:.3f}"))

    # wrong answers
    w = df[df.pts < 0]
    R.append(f"## 10. Wrong answers ({len(w)}) - each one costs 20 points\n")
    if len(w):
        cols = [c for c in ("filename", "alt", "answered_by", "err", "confidence", "satwarp__sw_inliers",
                            "satwarp__sw_ratio", "lg_inliers", "v2_conf", "gt_swcand_rank", "truth_fit_inliers")
                if c in w]
        R.append(md_table(w[cols]))

    # timing
    R.append("## 11. Time per stage (s)\n")
    tcols = [c for c in ("time", "t_coarse", "t_satwarp", "t_lg", "t_v2", "satwarp__sw_rescue_t") if c in df]
    if tcols:
        t = df[tcols].describe(percentiles=[.5, .95]).T[["mean", "50%", "95%", "max"]].reset_index()
        R.append(md_table(t.rename(columns={"index": "stage"}), "{:.2f}"))

    # cases
    R.append("## 12. Case panels\n")
    if a.images_dir is not None:
        made = 0
        for l, g in df.groupby("label"):
            pick = g if l == "WRONG" else g.sort_values("alt").iloc[np.linspace(0, len(g) - 1, min(len(g), a.cases_per_label)).astype(int)]
            for _, r in pick.iterrows():
                tr = None
                p = traces.get(Path(r["filename"]).stem)
                if p is not None:
                    try:
                        tr = json.loads(p.read_text())
                    except ValueError:
                        tr = None
                try:
                    panel(r, out / "cases" / l / (Path(r["filename"]).stem + ".png"), a.images_dir, mos, calib, tr)
                    made += 1
                except Exception as exc:   # noqa: BLE001
                    print(f"panel failed for {r['filename']}: {exc!r}")
        R.append(f"{made} panels in `cases/<label>/`. Each shows: the thermal frame, the satellite rendered at the "
                 f"truth (could a person match these two?), the satellite at the answer, both footprints on a "
                 f"north-up map, the search map (prior, peaks, candidates, fits) and every number for that frame.\n")
    else:
        R.append("_no --images-dir given_\n")

    charts(df, out / "charts")
    R.append("\n## Charts\n\n![](charts/points_lost_by_cause.png)\n\n![](charts/error_cdf.png)\n\n"
             "![](charts/outcome_vs_altitude.png)\n\n![](charts/time_hist.png)\n")
    (out / "report.md").write_text("\n".join(R), encoding="utf-8")

    # short console summary for the SLURM log
    print(f"\n=== analysis: {tot:.0f} / {10 * n} points, {int((df.pts < 0).sum())} wrong ===")
    print(outcome_table(df)[["label", "frames", "points_lost"]].to_string(index=False))
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
