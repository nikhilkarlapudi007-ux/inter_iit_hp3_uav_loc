#!/usr/bin/env python3
"""
run_online.py
=============
Online (inference) script — runs on the NVIDIA Jetson Orin NX 16GB.

Reads the pipeline config, processes a single thermal drone image, and
outputs a JSON result to stdout.

**Hard constraints enforced here**
- 28-second wall-clock timeout (2 s buffer before the 30 s competition limit).
- On timeout or any unhandled exception: outputs ``{"status": "no_match"}``.
- Cross-platform: uses ``multiprocessing`` timeout (works on both Linux and
  Windows), *not* ``signal.alarm`` which is POSIX-only.

Usage
-----
    python scripts/run_online.py \\
        --config configs/pipeline_config.yaml \\
        --image dataset/images/some_image.png \\
        --lat 19.124 --lon 73.084 --alt 105 --yaw 84.8 --pitch 352.4 --roll 1.7

Output (stdout, JSON)::

    {"status": "match", "lat": 19.1241, "lon": 73.0841, "confidence": 0.72}
    {"status": "no_match"}
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_NO_MATCH: Dict[str, Any] = {"status": "no_match"}


# ---------------------------------------------------------------------------
# Worker function (runs in a separate process for hard timeout enforcement)
# ---------------------------------------------------------------------------

def _inference_worker(
    config_path: str,
    image_path: str,
    metadata: Dict[str, Any],
    result_queue: "multiprocessing.Queue[Dict[str, Any]]",
) -> None:
    """
    Executed in a child process.  Puts the result into *result_queue*.
    If anything raises, puts ``{"status": "no_match"}`` instead.
    """
    # Re-add project root to path in subprocess (Windows does not inherit)
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

    try:
        from src.pipeline import OnlinePipeline
        pipeline = OnlinePipeline(config_path)
        result = pipeline.run(image_path, metadata)
        result_queue.put(result)
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        result_queue.put({"status": "no_match", "_error": str(exc)})


# ---------------------------------------------------------------------------
# Timeout-aware runner
# ---------------------------------------------------------------------------

def run_with_timeout(
    config_path: str,
    image_path: str,
    metadata: Dict[str, Any],
    timeout_s: float = 28.0,
) -> Dict[str, Any]:
    """
    Run the online pipeline in a child process, killing it after *timeout_s*
    seconds.

    Returns
    -------
    Dict[str, Any]
        Pipeline result, or ``{"status": "no_match"}`` on timeout / error.
    """
    ctx = multiprocessing.get_context("spawn")
    result_queue: multiprocessing.Queue = ctx.Queue()

    proc = ctx.Process(
        target=_inference_worker,
        args=(config_path, image_path, metadata, result_queue),
        daemon=True,
    )
    proc.start()
    proc.join(timeout=timeout_s)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
        logging.getLogger("run_online").warning(
            "Inference exceeded %.0f s timeout → no_match", timeout_s
        )
        return _NO_MATCH

    if not result_queue.empty():
        result = result_queue.get_nowait()
        # Strip internal debug keys before returning
        result.pop("_error", None)
        return result

    return _NO_MATCH


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,   # keep stdout clean for JSON output
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Online inference: localise a thermal drone image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs") / "pipeline_config.yaml",
        help="Path to the pipeline YAML / JSON config file.",
    )
    p.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the thermal drone image (PNG / TIFF).",
    )
    # Approximate GPS (from autopilot / GNSS when available)
    p.add_argument("--lat",   type=float, default=0.0, help="Approximate latitude  (degrees).")
    p.add_argument("--lon",   type=float, default=0.0, help="Approximate longitude (degrees).")
    p.add_argument("--alt",   type=float, default=100.0, help="Altitude AGL (metres).")
    # IMU angles
    p.add_argument("--yaw",   type=float, default=0.0,  help="Drone yaw   (degrees).")
    p.add_argument("--pitch", type=float, default=0.0,  help="Drone pitch (degrees).")
    p.add_argument("--roll",  type=float, default=0.0,  help="Drone roll  (degrees).")
    # Camera intrinsics (optional; used by Pinpointer)
    p.add_argument("--cam_fx", type=float, default=200.27, help="Camera focal length fx.")
    p.add_argument("--cam_fy", type=float, default=200.20, help="Camera focal length fy.")
    p.add_argument("--cam_cx", type=float, default=158.88, help="Camera principal point cx.")
    p.add_argument("--cam_cy", type=float, default=131.69, help="Camera principal point cy.")
    # Lens distortion (Brown-Conrady).  The lens has strong barrel distortion (k1 ~ -0.26); ignoring it
    # bends straight roads and biases the ground projection, so the defaults are the supplied values.
    p.add_argument("--cam_k1", type=float, default=-0.256979108)
    p.add_argument("--cam_k2", type=float, default=0.048323553)
    p.add_argument("--cam_k3", type=float, default=0.0)
    p.add_argument("--cam_p1", type=float, default=0.00012196)
    p.add_argument("--cam_p2", type=float, default=0.001473685)
    # Control
    p.add_argument("--timeout", type=float, default=28.0, help="Wall-clock timeout in seconds (default 28).")
    p.add_argument("--verbose", "-v", action="store_true", help="Enable DEBUG logging (to stderr).")
    p.add_argument("--metadata-json", type=str, default=None,
                   help="JSON string of additional metadata key-value pairs.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("run_online")

    config_path = args.config.resolve()
    image_path  = args.image.resolve()

    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        print(json.dumps(_NO_MATCH))
        return 1
    if not image_path.exists():
        logger.error("Image not found: %s", image_path)
        print(json.dumps(_NO_MATCH))
        return 1

    # Build metadata dict
    metadata: Dict[str, Any] = {
        "lat":    args.lat,
        "lon":    args.lon,
        "alt":    args.alt,
        "yaw":    args.yaw,
        "pitch":  args.pitch,
        "roll":   args.roll,
        "cam_fx": args.cam_fx,
        "cam_fy": args.cam_fy,
        "cam_cx": args.cam_cx,
        "cam_cy": args.cam_cy,
        "cam_k1": args.cam_k1,
        "cam_k2": args.cam_k2,
        "cam_k3": args.cam_k3,
        "cam_p1": args.cam_p1,
        "cam_p2": args.cam_p2,
    }
    if args.metadata_json:
        try:
            extra = json.loads(args.metadata_json)
            metadata.update(extra)
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse --metadata-json: %s", exc)

    logger.info("=" * 60)
    logger.info("UAV GeoLocalisation — ONLINE PHASE")
    logger.info("Config  : %s", config_path)
    logger.info("Image   : %s", image_path)
    logger.info("GPS     : (%.4f, %.4f) alt=%.1f m", args.lat, args.lon, args.alt)
    logger.info("IMU     : yaw=%.1f pitch=%.1f roll=%.1f", args.yaw, args.pitch, args.roll)
    logger.info("Timeout : %.0f s", args.timeout)
    logger.info("=" * 60)

    t0 = time.perf_counter()
    result = run_with_timeout(
        config_path=str(config_path),
        image_path=str(image_path),
        metadata=metadata,
        timeout_s=args.timeout,
    )
    elapsed = time.perf_counter() - t0
    logger.info("Completed in %.2f s → %s", elapsed, result.get("status"))

    # Output the result as JSON to stdout
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    # Freeze support required for multiprocessing on Windows
    multiprocessing.freeze_support()
    sys.exit(main())
