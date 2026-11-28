"""
pipeline.py
===========
Core pipeline orchestrator.

Online (per-image) entry used by scripts/geolocate.py, run_evaluation.py and
dev_benchmark.py; ``online.mode`` selects the localiser.  Heavy imports (torch,
LightGlue, timm) happen only inside the selected implementation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def _load_config(config_path: Path) -> Dict[str, Any]:
    """Load a YAML or JSON config file."""
    suffix = config_path.suffix.lower()
    with config_path.open("r", encoding="utf-8") as fh:
        if suffix in {".yaml", ".yml"}:
            return yaml.safe_load(fh)
        elif suffix == ".json":
            return json.load(fh)
        else:
            raise ValueError(f"Unsupported config format: {suffix}")


class OnlinePipeline:
    """
    Online (inference) phase for a single drone image.

    ``online.mode`` selects the implementation:

    * ``"dense"`` (default) -- :class:`src.geoloc.localizer.DenseLocalizer`:
      orthorectification from altitude + full attitude, CFOG descriptors,
      FFT correlation over the full 5 km search disc, coarse-to-fine
      refinement, nadir projection and a calibrated confidence gate.
    * ``"swin_lg"`` -- Swin-Tiny coarse tile retrieval, then SuperPoint +
      MINIMA-LightGlue fine search (src.geoloc.lg_localizer).
    * ``"dense_lg"`` -- dense CFOG/FFT coarse peaks, then the same LightGlue fine search.

    The v1 embed / FAISS / ORB pipeline is archived in archive/legacy_v1/.
    """

    def __init__(self, config_path: Path | str) -> None:
        cfg = _load_config(Path(config_path))
        self.mode = cfg["online"].get("mode", "dense")
        if self.mode == "dense":
            self._impl = _DenseOnline(cfg["online"])
        elif self.mode in ("swin_lg", "dense_lg"):
            self._impl = _LGOnline(cfg["online"], coarse=self.mode.split("_")[0])
        elif self.mode == "hybrid":
            self._impl = _LGOnline(cfg["online"], coarse="dense", hybrid=cfg["online"].get("hybrid") or {})
        else:
            raise ValueError(f"Unknown online.mode {self.mode!r} (dense | swin_lg | dense_lg | hybrid)")

    def run(self, image_path: Path | str, metadata: Dict[str, Any], return_diag: bool = False) -> Dict[str, Any]:
        return self._impl.run(image_path, metadata, return_diag=return_diag)


def _split_localizer_cfg(cfg: Dict[str, Any]):
    """Localizer kwargs, camera calibration dict and confidence-model path from online cfg."""
    loc_cfg = dict(cfg.get("localizer", {}))
    model_path = loc_cfg.pop("confidence_model", None)
    calib_path = loc_cfg.pop("camera_calibration", None)
    cal: Dict[str, float] = {}
    if calib_path and Path(calib_path).exists():
        raw = json.loads(Path(calib_path).read_text())
        cal = {k: float(raw[k]) for k in ("yaw_bias_deg", "pitch_bias_deg", "roll_bias_deg", "alt_scale")
               if k in raw and k not in loc_cfg}
        logger.info("Camera calibration applied: %s", cal)
    return loc_cfg, cal, model_path


class _LGOnline:
    """Coarse tile retrieval (Swin-Tiny or dense CFOG) -> SuperPoint + MINIMA-LightGlue fine search."""

    def __init__(self, cfg: Dict[str, Any], coarse: str, hybrid: Dict[str, Any] | None = None) -> None:
        from src.geoloc.lg_localizer import LGLocalizer

        loc_cfg, cal, _ = _split_localizer_cfg(cfg)
        loc_cfg.pop("min_confidence", None)
        lg = dict(cfg.get("lg", {}))
        lg.update(coarse=coarse, reference_map=cfg["reference_map"], time_limit=bool(cfg.get("time_limit", False)))
        if hybrid is not None:
            lg["hybrid"] = dict(hybrid, _enabled=True)
        model = lg.pop("confidence_model", None)
        if model:
            model = model.format(coarse=coarse)
        self.localizer = LGLocalizer(lg, loc_cfg, cal, confidence_model=model)

    def run(self, image_path: Path | str, metadata: Dict[str, Any], return_diag: bool = False) -> Dict[str, Any]:
        res = self.localizer.localize(Path(image_path), metadata)
        out: Dict[str, Any] = {"status": res["status"], "confidence": res.get("confidence", 0.0)}
        if res["status"] == "match":
            out.update(lat=res["lat"], lon=res["lon"])
        if return_diag:
            out.update(raw_lat=res.get("lat", float("nan")), raw_lon=res.get("lon", float("nan")),
                       features=res.get("diag", {}).get("features", {}), diag=res.get("diag", {}))
        return out


class _DenseOnline:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        from src.geoloc.localizer import DenseLocalizer, LocalizerConfig, load_confidence_model

        loc_cfg, cal, model_path = _split_localizer_cfg(cfg)
        loc_cfg.update(cal)
        if not cfg.get("time_limit", False):     # online.time_limit false / missing: no time limit
            loc_cfg["time_budget_s"] = 1e9
        if model_path and Path(model_path).exists():
            th = json.loads(Path(model_path).read_text()).get("threshold")
            if th is not None and loc_cfg.get("min_confidence") is None:
                loc_cfg["min_confidence"] = float(th)
        if loc_cfg.get("min_confidence") is None:
            loc_cfg.pop("min_confidence", None)
        self.localizer = DenseLocalizer(
            cfg["reference_map"],
            LocalizerConfig(**loc_cfg),
            confidence_fn=load_confidence_model(model_path),
        )

    def run(self, image_path: Path | str, metadata: Dict[str, Any], return_diag: bool = False) -> Dict[str, Any]:
        import cv2

        img = cv2.imread(str(Path(image_path)), cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.error("Could not read image: %s", image_path)
            return {"status": "no_match"}
        res = self.localizer.localize(img, metadata)
        out: Dict[str, Any] = {"status": res.status, "confidence": res.confidence}
        if res.status == "match":
            out.update(lat=res.lat, lon=res.lon)
        if return_diag:
            out.update(raw_lat=res.lat, raw_lon=res.lon, features=res.diag.get("features", {}),
                       diag=res.diag)
        return out
