"""
Gallery of the frames the pipeline did NOT answer: the UAV (thermal) frame next to the satellite rendered at
each of the top candidates the pipeline retrieved, plus the satellite at the truth for reference.
CPU only, read-only.  Needs the map mosaic, so it runs on the HPC (slurm/workers/no_answer_gallery.sbatch).

    python scripts/no_answer_gallery.py --run runs/X_A/bench.csv runs/X_B/bench.csv \
        --metadata /path/metadata.csv --images-dir /path/images \
        --mosaic maps/pokhran/mosaic_1m.tif --top-k 8 --out runs/X_no_answer

Writes into --out:
  panels/<frame>.jpg   UAV | candidate 1..K (as the camera would see it there) | truth
  candidates.json      per frame: altitude, sigma, truth rank, and for each candidate its rank, source,
                       score, distance to the truth, checked or not, best satwarp inliers there
Then on the laptop: python scripts/make_no_answer_notebook.py <out dir>  ->  notebooks/no_answer_gallery.ipynb
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_run import (Mosaic, _js, camera, fit_facts, ground_homography, load_calib,  # noqa: E402
                         load_run, render_at, thermal_u8)


def candidate_rows(r, top_k: int) -> list[dict]:
    """Top-k candidates in the verifier's order, with distance to the truth and the best fit found there."""
    cands = _js(r.get("sw_cands")) or []
    fits = _js(r.get("sw_fits")) or []
    nv = int(r.get("satwarp_n_verified", 0) or 0)
    gx, gy = float(r.get("gt_x", np.nan)), float(r.get("gt_y", np.nan))
    best = {}
    for f in fits:                       # [cand rank, inliers, accepted, x, y, ...]
        best[int(f[0])] = max(best.get(int(f[0]), 0), int(f[1] or 0))
    rows = []
    for i, c in enumerate(cands[:top_k]):
        rows.append(dict(rank=i + 1, x=float(c[0]), y=float(c[1]), source=str(c[2]) if len(c) > 2 else "",
                         score=None if len(c) < 4 or c[3] is None else float(c[3]),
                         dist_to_truth_m=float(math.hypot(c[0] - gx, c[1] - gy)) if np.isfinite(gx) else None,
                         checked=i < nv, inliers=best.get(i)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--mosaic", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=ROOT / "weights/camera_calibration.json")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_run(a.run, a.metadata, "lat_gtruth", "lon_gtruth")
    df = df[df.status != "match"].sort_values("alt").reset_index(drop=True)
    calib = load_calib(a.calibration)
    mos = Mosaic(a.mosaic)
    (a.out / "panels").mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} frames without an answer")

    meta = []
    for n, (_, r) in enumerate(df.iterrows()):
        stem = Path(r["filename"]).stem
        rows = candidate_rows(r, a.top_k)
        ff = fit_facts(r)
        item = dict(filename=r["filename"], alt=float(r["alt"]), sigma=float(r.get("sigma", np.nan)),
                    status=str(r["status"]), reason=str(r.get("reason", "")),
                    satwarp_reason=str(r.get("satwarp_reason", "") if isinstance(r.get("satwarp_reason"), str) else ""),
                    n_candidates=len(_js(r.get("sw_cands")) or []), n_checked=int(r.get("satwarp_n_verified", 0) or 0),
                    truth_cand_rank=None if not np.isfinite(ff["cand_rank"]) or ff["cand_rank"] < 0 else int(ff["cand_rank"]) + 1,
                    nearest_cand_m=None if not np.isfinite(ff["cand_dist"]) else float(ff["cand_dist"]),
                    truth_fit_inliers=None if not np.isfinite(ff["truth_fit_inliers"]) else int(ff["truth_fit_inliers"]),
                    rival_inliers=None if not np.isfinite(ff["rival_inliers"]) else int(ff["rival_inliers"]),
                    candidates=rows, panel=f"panels/{stem}.jpg")
        try:
            cam = camera(r, calib)
            w, h = int(round(2 * cam.cx)), int(round(2 * cam.cy))
            H = ground_homography(cam, mos.gamma(r["lon_gtruth"], r["lat_gtruth"]))
            th = thermal_u8(a.images_dir / r["filename"], cam)
            tiles = [("UAV (thermal)", th, "#1f77b4")]
            for c in rows:
                d = "" if c["dist_to_truth_m"] is None else f"{c['dist_to_truth_m']:.0f} m from truth"
                inl = "not checked" if not c["checked"] else f"{c['inliers'] or 0} inliers"
                near = c["dist_to_truth_m"] is not None and c["dist_to_truth_m"] <= ff["near_radius"]
                tiles.append((f"#{c['rank']} {c['source']}  |  {inl}\n{d}", render_at(mos, H, w, h, c["x"], c["y"]),
                              "green" if near else "black"))
            if np.isfinite(r.get("gt_x", np.nan)):
                tiles.append(("TRUTH (reference)", render_at(mos, H, w, h, r["gt_x"], r["gt_y"]), "green"))
            cols = 5
            rws = math.ceil(len(tiles) / cols)
            fig, axs = plt.subplots(rws, cols, figsize=(3.4 * cols, 3.4 * rws))
            for ax in np.ravel(axs):
                ax.axis("off")
            for ax, (title, img, col) in zip(np.ravel(axs), tiles):
                if img is not None:
                    ax.imshow(img, cmap="gray")
                else:
                    ax.text(0.5, 0.5, "outside map", ha="center", va="center")
                ax.set_title(title, fontsize=8, color=col)
            fig.suptitle(f"{r['filename']}   alt {r['alt']:.0f} m   (green = within {ff['near_radius']:.0f} m of truth)",
                         fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(a.out / item["panel"], dpi=80, pil_kwargs={"quality": 85})
            plt.close(fig)
        except Exception as exc:     # noqa: BLE001  (one bad frame must not stop the gallery)
            item["panel"] = None
            item["error"] = repr(exc)[:200]
        meta.append(item)
        print(f"[{n + 1}/{len(df)}] {stem} alt {r['alt']:.0f}  {'ok' if item['panel'] else item['error']}")

    (a.out / "candidates.json").write_text(json.dumps(dict(runs=[str(p) for p in a.run], frames=meta), indent=1))
    print(f"GALLERY FINISHED: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
