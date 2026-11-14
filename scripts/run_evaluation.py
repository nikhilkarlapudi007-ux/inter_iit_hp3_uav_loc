#!/usr/bin/env python3
"""
run_evaluation.py
=================
Batch evaluation script using the modular UAV geo-localisation pipeline.

For each drone image in ``metadata.csv``:
1. Executes online localisation (with hard timeout guard).
2. Computes the official ideaForge / Inter-IIT competition score and metric breakdowns:
   - Total images evaluated
   - Total matches and match rate (%)
   - % of images within 1σ (+10 pts)
   - % of images within 2σ (+6 pts)
   - % of images within 4σ (+3 pts)
   - % of images within 8σ (0 pts)
   - % of images > 8σ (-20 pts penalty)
   - % of images returned as "no_match" (0 pts)
   - Official Competition Accuracy Score (0.0 to 1.0)
   - Official Final Evaluation Dataset Score (out of 60 points)
   - Latency statistics (average, max, violations > 30s)
3. Saves full predictions to ``predictions.csv``.

Usage
-----
    python scripts/run_evaluation.py \\
        --config configs/pipeline_config.yaml \\
        --images-dir dataset/images \\
        --metadata dataset/images/metadata.csv \\
        --out predictions.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from pyproj import Geod

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline import OnlinePipeline


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def compute_geodesic_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate geodesic distance in metres on WGS-84 ellipsoid."""
    geod = Geod(ellps="WGS84")
    _, _, dist = geod.inv(lon1, lat1, lon2, lat2)
    return float(abs(dist))


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], List[float]]:
    """
    Computes exact evaluation metrics according to the official ideaForge specification:
      - GSD = max(alt, 100.0) / cam_fx
      - sigma = sqrt(8^2 + (3 * GSD)^2) metres
      - ratio = error / sigma
      - ratio <= 1.0 -> +10 pts
      - 1.0 < ratio <= 2.0 -> +6 pts
      - 2.0 < ratio <= 4.0 -> +3 pts
      - 4.0 < ratio <= 8.0 -> 0 pts
      - ratio > 8.0 -> -20 pts
      - no_match -> 0 pts
      - accuracy_score = max(0.0, total_points / (10 * N))
      - final_score_60 = 60.0 * accuracy_score
    """
    merged = predictions_df.merge(metadata_df, on="filename", how="left")
    total_images = len(merged)
    points_list: List[float] = []

    matched_count = 0
    no_match_count = 0

    count_1sigma = 0      # ratio <= 1
    count_2sigma_band = 0 # 1 < ratio <= 2
    count_4sigma_band = 0 # 2 < ratio <= 4
    count_8sigma_band = 0 # 4 < ratio <= 8
    count_over_8sigma = 0 # ratio > 8

    pts_10_count = 0
    pts_6_count = 0
    pts_3_count = 0
    pts_0_count = 0
    pts_neg20_count = 0

    errors_m: List[float] = []

    for _, row in merged.iterrows():
        is_matched = (str(row.get("status", "")).strip().lower() == "matched")
        pred_lat = row.get("pred_lat")
        pred_lon = row.get("pred_lon")

        if not is_matched or pd.isna(pred_lat) or pd.isna(pred_lon):
            no_match_count += 1
            pts_0_count += 1
            points_list.append(0.0)
            continue

        matched_count += 1
        gt_lat = float(row["lat_gtruth"])
        gt_lon = float(row["lon_gtruth"])
        p_lat = float(pred_lat)
        p_lon = float(pred_lon)

        err = compute_geodesic_distance(gt_lat, gt_lon, p_lat, p_lon)
        errors_m.append(err)

        alt = float(row.get("alt", 100.0))
        cam_fx = float(row.get("cam_fx", 200.0))
        gsd = max(alt, 100.0) / cam_fx
        sigma = math.sqrt(8.0**2 + (3.0 * gsd)**2)
        ratio = err / (sigma + 1e-9)

        if ratio <= 1.0:
            p = 10.0
            count_1sigma += 1
            pts_10_count += 1
        elif ratio <= 2.0:
            p = 6.0
            count_2sigma_band += 1
            pts_6_count += 1
        elif ratio <= 4.0:
            p = 3.0
            count_4sigma_band += 1
            pts_3_count += 1
        elif ratio <= 8.0:
            p = 0.0
            count_8sigma_band += 1
            pts_0_count += 1
        else:
            p = -20.0
            count_over_8sigma += 1
            pts_neg20_count += 1

        points_list.append(p)

    total_points = sum(points_list)
    max_possible = 10.0 * total_images if total_images > 0 else 1.0
    accuracy_score = max(0.0, total_points / max_possible)
    final_score_60 = 60.0 * accuracy_score

    # Cumulative counts for 1sigma, 2sigma, 4sigma, 8sigma
    cum_within_1sigma = count_1sigma
    cum_within_2sigma = count_1sigma + count_2sigma_band
    cum_within_4sigma = cum_within_2sigma + count_4sigma_band
    cum_within_8sigma = cum_within_4sigma + count_8sigma_band

    metrics = {
        "total_images": total_images,
        "matched_count": matched_count,
        "match_rate_pct": (matched_count / total_images * 100.0) if total_images > 0 else 0.0,
        "no_match_count": no_match_count,
        "no_match_pct": (no_match_count / total_images * 100.0) if total_images > 0 else 0.0,
        # Exact requested sigma brackets
        "within_1sigma_count": cum_within_1sigma,
        "within_1sigma_pct": (cum_within_1sigma / total_images * 100.0) if total_images > 0 else 0.0,
        "within_2sigma_count": cum_within_2sigma,
        "within_2sigma_pct": (cum_within_2sigma / total_images * 100.0) if total_images > 0 else 0.0,
        "within_4sigma_count": cum_within_4sigma,
        "within_4sigma_pct": (cum_within_4sigma / total_images * 100.0) if total_images > 0 else 0.0,
        "within_8sigma_count": cum_within_8sigma,
        "within_8sigma_pct": (cum_within_8sigma / total_images * 100.0) if total_images > 0 else 0.0,
        "over_8sigma_count": count_over_8sigma,
        "over_8sigma_pct": (count_over_8sigma / total_images * 100.0) if total_images > 0 else 0.0,
        # Points breakdown
        "pts_10_count": pts_10_count,
        "pts_6_count": pts_6_count,
        "pts_3_count": pts_3_count,
        "pts_0_count": pts_0_count,
        "pts_neg20_count": pts_neg20_count,
        "total_points": total_points,
        "max_possible_points": max_possible,
        # Official Scores
        "accuracy_score": accuracy_score,
        "final_evaluation_dataset_score_out_of_60": final_score_60,
        "mean_error_m": float(np.mean(errors_m)) if errors_m else float("nan"),
        "median_error_m": float(np.median(errors_m)) if errors_m else float("nan"),
    }
    return metrics, points_list


def _offset_point(lat: float, lon: float, radius_m: float, rng) -> Tuple[float, float]:
    """Uniform random point in a disc (matches the PS: offset sampled uniformly within 5 km)."""
    r = radius_m * math.sqrt(rng.uniform())
    th = rng.uniform(0, 2 * math.pi)
    return (lat + r * math.cos(th) / 111_320.0,
            lon + r * math.sin(th) / (111_320.0 * math.cos(math.radians(lat))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch evaluation with modular UAV pipeline.")
    p.add_argument("--config", type=Path, default=Path("configs") / "pipeline_config.yaml")
    p.add_argument("--images-dir", type=Path, required=True, help="Directory of drone images.")
    p.add_argument("--metadata", type=Path, required=True, help="Path to metadata.csv.")
    p.add_argument("--out", type=Path, default=Path("predictions.csv"))
    p.add_argument("--timeout", type=float, default=28.0)
    p.add_argument("--limit", type=int, default=None, help="Evaluate only first N images.")
    p.add_argument("--simulate-offset-m", type=float, default=0.0,
                   help="DEV ONLY: replace lat_sc/lon_sc by a random point within this radius of the "
                        "ground truth (the dev metadata has lat_sc == lat_gtruth, the blind test does not).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("run_evaluation")

    config_path = args.config.resolve()
    images_dir = args.images_dir.resolve()
    meta_path = args.metadata.resolve()

    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        return 1
    if not images_dir.exists():
        logger.error("Images directory not found: %s", images_dir)
        return 1
    if not meta_path.exists():
        logger.error("Metadata not found: %s", meta_path)
        return 1

    meta_df = pd.read_csv(meta_path)
    if args.limit:
        meta_df = meta_df.head(args.limit)
        logger.info("Evaluating subset of first %d images.", args.limit)

    total = len(meta_df)
    logger.info("=" * 60)
    logger.info("UAV GeoLocalisation — ONLINE EVALUATION")
    logger.info("Total images to process : %d", total)
    logger.info("Hard Timeout per image  : %.1f s", args.timeout)
    logger.info("Config file             : %s", config_path)
    logger.info("=" * 60)

    # Initialize OnlinePipeline once in memory for ultra-fast, zero-overhead inference
    logger.info("Initializing OnlinePipeline...")
    t_init0 = time.perf_counter()
    pipeline = OnlinePipeline(config_path)
    t_init = time.perf_counter() - t_init0
    logger.info("OnlinePipeline initialized in %.2f s", t_init)

    results: List[Dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        for i, row in enumerate(meta_df.itertuples(index=False), 1):
            fname = row.filename
            image_path = images_dir / fname

            # pass EVERY metadata column (incl. distortion k1,k2,k3,p1,p2) to the pipeline;
            # ground-truth columns are stripped so they can never leak into inference.
            metadata = {k: v for k, v in row._asdict().items() if "gtruth" not in k}
            metadata["lat"] = float(row.lat_sc)
            metadata["lon"] = float(row.lon_sc)
            if args.simulate_offset_m > 0:
                metadata["lat"], metadata["lon"] = _offset_point(
                    float(row.lat_gtruth), float(row.lon_gtruth), args.simulate_offset_m, rng)

            t0 = time.perf_counter()
            future = executor.submit(pipeline.run, image_path, metadata)
            try:
                result = future.result(timeout=args.timeout)
            except concurrent.futures.TimeoutError:
                logger.warning("[%d/%d] %s TIMEOUT (> %.1fs) → no_match", i, total, fname, args.timeout)
                result = {"status": "no_match"}
            except Exception as exc:
                logger.error("[%d/%d] %s EXCEPTION: %s → no_match", i, total, fname, exc)
                result = {"status": "no_match"}

            elapsed = time.perf_counter() - t0
            status = result.get("status", "no_match")
            pred_lat = result.get("lat", float("nan"))
            pred_lon = result.get("lon", float("nan"))
            confidence = result.get("confidence", 0.0)

            results.append({
                "filename": fname,
                "status": "matched" if status == "match" else "no_match",
                "pred_lat": pred_lat,
                "pred_lon": pred_lon,
                "confidence": confidence,
                "time_taken_sec": elapsed,
            })
            logger.info("[%d/%d] %s → %s (%.2f s, conf=%.3f)", i, total, fname, status, elapsed, confidence)

    pred_df = pd.DataFrame(results)
    pred_df.to_csv(args.out, index=False)
    logger.info("Predictions saved to %s", args.out.resolve())

    # Official scoring computation
    if "lat_gtruth" not in meta_df.columns:
        logger.info("No ground truth in metadata (blind run): predictions written to %s", args.out)
        return 0
    if args.simulate_offset_m <= 0 and np.allclose(meta_df["lat_sc"], meta_df["lat_gtruth"]):
        logger.warning("lat_sc == lat_gtruth for all rows: scores are only representative of the blind "
                       "test when run with --simulate-offset-m 5000.")
    metrics, _ = evaluate_predictions(pred_df, meta_df)
    times = pred_df["time_taken_sec"].values

    print("\n" + "=" * 65)
    print("                 OFFICIAL COMPETITION EVALUATION REPORT")
    print("=" * 65)
    print(f"Total Images Evaluated       : {metrics['total_images']}")
    print(f"Total Images Matched         : {metrics['matched_count']} / {metrics['total_images']} ({metrics['match_rate_pct']:.2f}%)")
    print(f"Images Declined (no_match)   : {metrics['no_match_count']} / {metrics['total_images']} ({metrics['no_match_pct']:.2f}%)")
    print("-" * 65)
    print("ACCURACY BRACKET BREAKDOWN:")
    print(f"  • Within 1σ (+10 pts)      : {metrics['within_1sigma_count']:>4d}  ({metrics['within_1sigma_pct']:6.2f}%)")
    print(f"  • Within 2σ (+6 pts)       : {metrics['within_2sigma_count']:>4d}  ({metrics['within_2sigma_pct']:6.2f}%)")
    print(f"  • Within 4σ (+3 pts)       : {metrics['within_4sigma_count']:>4d}  ({metrics['within_4sigma_pct']:6.2f}%)")
    print(f"  • Within 8σ (0 pts)        : {metrics['within_8sigma_count']:>4d}  ({metrics['within_8sigma_pct']:6.2f}%)")
    print(f"  • Over 8σ   (-20 penalty)  : {metrics['over_8sigma_count']:>4d}  ({metrics['over_8sigma_pct']:6.2f}%)")
    print("-" * 65)
    print("POINTS SUMMARY:")
    print(f"  • +10 points matches       : {metrics['pts_10_count']}")
    print(f"  • +6  points matches       : {metrics['pts_6_count']}")
    print(f"  • +3  points matches       : {metrics['pts_3_count']}")
    print(f"  •  0  points (4-8σ / decl) : {metrics['pts_0_count']}")
    print(f"  • -20 points penalty       : {metrics['pts_neg20_count']}")
    print(f"  Total Score Points         : {metrics['total_points']:.1f} / {metrics['max_possible_points']:.1f}")
    print("-" * 65)
    print("OFFICIAL SCORES:")
    print(f"  ★ Normalized Accuracy Score: {metrics['accuracy_score']:.4f}  (Range 0.0 - 1.0)")
    print(f"  ★ FINAL PS SCORE (OUT OF 60): {metrics['final_evaluation_dataset_score_out_of_60']:.2f} / 60.0")
    print("-" * 65)
    print("LATENCY & COMPLIANCE STATS:")
    print(f"  • Average Inference Time   : {np.mean(times):.3f} s / image")
    print(f"  • Maximum Inference Time   : {np.max(times):.3f} s")
    print(f"  • Images Exceeding 30s     : {int(np.sum(times > 30.0))} (Hard limit = 30s)")
    if not math.isnan(metrics['mean_error_m']):
        print(f"  • Mean Error on Matches    : {metrics['mean_error_m']:.2f} m")
        print(f"  • Median Error on Matches  : {metrics['median_error_m']:.2f} m")
    print("=" * 65 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
