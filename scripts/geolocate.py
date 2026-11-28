"""
Single competition entry point.

    # advance window (24-48 h before the blind run): automatic reference preprocessing
    python scripts/geolocate.py prepare --reference-dir /data/reference --work-dir /artefacts

    # blind evaluation: one image at a time, in the listed order
    python scripts/geolocate.py run --reference-dir /data/reference --input-dir /data/input \
        --output /out/predictions.csv --work-dir /artefacts

``run`` prepares the artefacts itself if they are missing.

Input folder: thermal images + a metadata CSV (``metadata.csv`` or the only
``*.csv`` in the folder).  Required columns: filename, lat_sc, lon_sc, alt,
yaw, pitch, roll, cam_fx, cam_fy, cam_cx, cam_cy (+ optional distortion
cam_k1, cam_k2, cam_k3, cam_p1, cam_p2).  Any ground-truth columns are
ignored.

Output CSV: filename, status (match / no_match), latitude, longitude,
confidence.  Rows are flushed after each image, so a crash never loses
earlier answers; any image that exceeds the per-image budget is written as
``no_match``.

Each image is answered on its own: no state is shared between images other
than the static reference artefacts.
"""

from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = logging.getLogger("geolocate")


# ---------------------------------------------------------------------------
def prepare(reference_dir: Path, work_dir: Path, config: Path | None = None, resolution: float = 1.0,
            feat_res: float = 2.0, n_orient: int = 9, feat_res_extra=(4.0, 8.0, 16.0),
            overview_factors=(2, 4, 8, 16, 32), no_index: bool = False, bands=None) -> Path:
    from scripts.build_reference import find_rasters
    from src.geoloc.refmap import build_feature_cache, build_mosaic, build_overviews

    work_dir.mkdir(parents=True, exist_ok=True)
    mosaic = work_dir / f"mosaic_{resolution:g}m.tif"
    t0 = time.time()
    if not mosaic.exists():
        rasters = find_rasters(reference_dir)
        if not rasters:
            raise SystemExit(f"no georeferenced rasters under {reference_dir}")
        logger.info("Building mosaic from %d raster(s)", len(rasters))
        build_mosaic(rasters, mosaic, resolution=resolution, bands=bands)
    # internal overview pyramid: coarse reads (descriptor caches > 1 m, high-altitude renders) are cheap
    logger.info("Overviews of %s: %s", mosaic.name, build_overviews(mosaic, overview_factors))
    # descriptor caches at the coarse-search resolution and its multiples: the coarse search snaps to
    # the cache nearest the frame's footprint (2 m up to ~500 m altitude, 4 / 8 / 16 m above)
    for fr in (feat_res, *feat_res_extra):
        cache = work_dir / f"{mosaic.stem}_cfog_{fr:g}m_{n_orient}.json"
        if not cache.exists():
            logger.info("Building %.1f m descriptor cache", fr)
            build_feature_cache(mosaic, res=fr, n_orient=n_orient)
    cfg = _load_online(config)
    hybrid = cfg.get("mode") == "hybrid"
    if hybrid:   # satwarp renders from a 0.5 m/px mosaic of the same rasters
        fine = work_dir / "mosaic_0.5m.tif"
        if not fine.exists() and not (work_dir / "mosaic_0p5m.tif").exists():
            logger.info("Building 0.5 m mosaic (satwarp)")
            build_mosaic(find_rasters(reference_dir), fine, resolution=0.5, bands=bands)
        for f_ in (fine, work_dir / "mosaic_0p5m.tif"):
            if f_.exists():
                logger.info("Overviews of %s: %s", f_.name, build_overviews(f_, overview_factors))
    # v7.4: the MIND pass (hybrid.mind_pass, teammate's v8) searches a 6-channel MIND cache at 2 m
    if hybrid and (cfg.get("hybrid") or {}).get("mind_pass"):
        mcache = work_dir / f"{mosaic.stem}_mind_2m_6.json"
        if not mcache.exists():
            logger.info("Building 2 m MIND cache (MIND pass)")
            build_feature_cache(mosaic, res=2.0, n_orient=6, desc="mind")
    swin_k = int(((cfg.get("hybrid") or {}).get("satwarp") or {}).get("swin_k", 10)) if hybrid else 0
    if no_index:     # CPU-only stage (mosaics, overviews, CFOG caches); the window indices need a GPU
        logger.info("Skipping the window indices (--no-index). Wall-clock: %.1f s", time.time() - t0)
        return mosaic
    if cfg.get("mode") == "swin_lg" or swin_k > 0:   # Swin-Tiny descriptors of every reference window
        from src.geoloc.swin_coarse import build_swin_index
        from src.geoloc.swin_retriever import SwinRetriever
        import torch
        lg = cfg.get("lg", {})
        dev = lg.get("device", "auto")
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
        retr = SwinRetriever(device=dev, batch_size=int(lg.get("swin_batch_size", 64)),
                             weights_path=str(_abs(lg.get("swin_weights", "weights/swin_tiny_patch4_window7_224.pth"))))
        from src.geoloc.swin_coarse import SIDES_M, SIDES_M_HIGH
        all_sides = tuple(SIDES_M) + tuple(SIDES_M_HIGH)     # high sizes: for frames above ~500 m
        build_swin_index(mosaic, retr, sides=all_sides)
        del retr
        # extra window-descriptor indexes for the candidate re-ranking (hybrid.satwarp.extra_desc)
        for e in (((cfg.get("hybrid") or {}).get("satwarp") or {}).get("extra_desc") or []):
            from src.geoloc.desc_retriever import DescriptorRetriever
            logger.info("Building %s window index (%s)", e["tag"], e["model"])
            r2 = DescriptorRetriever(e["model"], _abs(e.get("weights")), int(e.get("input_size", 224)), device=dev,
                                     batch_size=int(lg.get("swin_batch_size", 64)))
            build_swin_index(mosaic, r2, sides=all_sides, tag=e["tag"])
            del r2
    logger.info("Reference preprocessing wall-clock: %.1f s", time.time() - t0)
    return mosaic


# ---------------------------------------------------------------------------
def _abs(v):
    return v if (not v or Path(v).is_absolute()) else str(_ROOT / v)


def _load_online(config: Path | None) -> dict:
    import yaml
    if config is None or not Path(config).exists():
        return {}
    return yaml.safe_load(Path(config).read_text()).get("online", {})


def _worker(config_path: str, mosaic: str, conn, time_limit: bool = False) -> None:
    import yaml

    from src.pipeline import OnlinePipeline

    cfg = yaml.safe_load(Path(config_path).read_text())
    cfg["online"]["reference_map"] = mosaic
    cfg["online"]["time_limit"] = bool(time_limit)
    for key in ("confidence_model", "camera_calibration"):
        cfg["online"]["localizer"][key] = _abs(cfg["online"]["localizer"].get(key))
    for key in ("weights", "swin_weights", "confidence_model"):
        if key in cfg["online"].get("lg", {}):
            cfg["online"]["lg"][key] = _abs(cfg["online"]["lg"][key])
    hy = cfg["online"].get("hybrid")
    if hy:
        hy["v2_confidence_model"] = _abs(hy.get("v2_confidence_model", "weights/confidence_model.json"))
        sw = hy.setdefault("satwarp", {})
        sw["mosaic"] = str(Path(mosaic).with_name("mosaic_0.5m.tif"))
        if sw.get("confidence_model"):
            sw["confidence_model"] = _abs(sw["confidence_model"])
    tmp = Path(mosaic).with_suffix(".runtime_config.yaml")
    tmp.write_text(yaml.safe_dump(cfg))
    pipe = OnlinePipeline(tmp)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        image_path, meta = msg
        try:
            conn.send(pipe.run(image_path, meta))
        except Exception as exc:  # never let one image kill the run
            conn.send({"status": "no_match", "_error": repr(exc)})


class _Runner:
    def __init__(self, config: Path, mosaic: Path, time_limit: bool = False) -> None:
        self.config, self.mosaic, self.time_limit = str(config), str(mosaic), bool(time_limit)
        self._start()

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(self.config, self.mosaic, child, self.time_limit), daemon=True)
        self.proc.start()
        if not self.conn.poll(600) or self.conn.recv() != "ready":
            raise RuntimeError("worker failed to start")

    def run(self, image_path: str, meta: dict, timeout: float) -> dict:
        self.conn.send((image_path, meta))
        if self.conn.poll(timeout):          # timeout None: wait as long as the frame takes
            return self.conn.recv()
        logger.warning("timeout on %s -> no_match; restarting worker", image_path)
        self.proc.kill()
        self.proc.join(5)
        self._start()
        return {"status": "no_match"}

    def close(self) -> None:
        try:
            self.conn.send(None)
            self.proc.join(5)
        except Exception:
            pass
        if self.proc.is_alive():
            self.proc.kill()


def _find_metadata(input_dir: Path) -> Path:
    m = input_dir / "metadata.csv"
    if m.exists():
        return m
    csvs = sorted(input_dir.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0]
    raise SystemExit(f"cannot find the metadata CSV in {input_dir}")


def _config_time_limit(config: Path) -> bool:
    import yaml
    return bool((yaml.safe_load(Path(config).read_text()).get("online") or {}).get("time_limit", False))


def run(reference_dir: Path, input_dir: Path, output: Path, work_dir: Path, config: Path,
        timeout, time_limit: bool = False) -> int:
    """``timeout`` None = no per-image kill (no time limit)."""
    import pandas as pd

    mosaic = prepare(reference_dir, work_dir, config)
    meta_df = pd.read_csv(_find_metadata(input_dir))
    runner = _Runner(config, mosaic, time_limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    n_match = 0
    t_all = time.time()
    with output.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "status", "latitude", "longitude", "confidence"])
        for i, row in enumerate(meta_df.to_dict("records"), 1):
            meta = {k: v for k, v in row.items() if "gtruth" not in str(k)}
            meta["lat"], meta["lon"] = float(row["lat_sc"]), float(row["lon_sc"])
            img = input_dir / str(row["filename"])
            t0 = time.time()
            res = runner.run(str(img), meta, timeout) if img.exists() else {"status": "no_match"}
            ok = res.get("status") == "match"
            n_match += ok
            w.writerow([row["filename"], "match" if ok else "no_match",
                        f"{res['lat']:.8f}" if ok else "", f"{res['lon']:.8f}" if ok else "",
                        f"{res.get('confidence', 0.0):.4f}"])
            fh.flush()
            logger.info("[%d/%d] %s -> %s (%.1f s)", i, len(meta_df), row["filename"],
                        res.get("status"), time.time() - t0)
    runner.close()
    logger.info("Done: %d / %d matched, total latency %.1f s", n_match, len(meta_df), time.time() - t_all)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("artefacts"))
    p.add_argument("--config", type=Path, default=_ROOT / "configs" / "pipeline_config.yaml")
    p.add_argument("--bands", default=None,
                   help="comma-separated 1-based bands to average (default: 1-3 for multi-band rasters)")
    p.add_argument("--no-index", action="store_true",
                   help="build only the CPU artefacts (mosaics, overviews, caches); a later run adds the indices")
    r = sub.add_parser("run")
    r.add_argument("--reference-dir", type=Path, required=True)
    r.add_argument("--input-dir", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--work-dir", type=Path, default=Path("artefacts"))
    r.add_argument("--config", type=Path, default=_ROOT / "configs" / "pipeline_config.yaml")
    r.add_argument("--time-limit", action="store_true",
                   help="turn the 30 s plan on (online.time_limit) and kill a frame after --timeout s; "
                        "default: no time limit, every frame runs to the end")
    r.add_argument("--timeout", type=float, default=29.0, help="hard per-image limit with --time-limit (PS: 30 s)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if args.cmd == "prepare":
        bands = [int(b) for b in args.bands.split(",")] if args.bands else None
        prepare(args.reference_dir, args.work_dir, args.config, no_index=args.no_index, bands=bands)
        return 0
    limit = args.time_limit or _config_time_limit(args.config)
    return run(args.reference_dir, args.input_dir, args.output, args.work_dir, args.config,
               args.timeout if limit else None, time_limit=limit)


if __name__ == "__main__":
    sys.exit(main())
