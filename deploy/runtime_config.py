"""Runtime config: the frozen pipeline config with every path pointed at /data/models and /data/preprocess."""
from pathlib import Path

import yaml

MOSAIC = "mosaic_1m.tif"          # names written by code/preprocess (scripts/geolocate.prepare)
FINE_MOSAIC = "mosaic_0.5m.tif"


def build_config(src: Path, models: Path, preprocess: Path, out: Path) -> Path:
    cfg = yaml.safe_load(Path(src).read_text())
    on = cfg["online"]
    m = lambda name: str(Path(models) / name)
    on["reference_map"] = str(Path(preprocess) / MOSAIC)
    loc = on["localizer"]
    loc["confidence_model"] = m("confidence_model.json")
    loc["camera_calibration"] = m("camera_calibration.json")
    lg = on["lg"]
    lg["weights"] = m("minima_lightglue.pth")
    lg["swin_weights"] = m("swin_tiny_patch4_window7_224.pth")
    lg["confidence_model"] = m("confidence_model_{coarse}_lg.json")
    hy = on["hybrid"]
    hy["v2_confidence_model"] = m("confidence_model.json")
    sw = hy["satwarp"]
    sw["mosaic"] = str(Path(preprocess) / FINE_MOSAIC)
    sw["confidence_model"] = m("confidence_model_satwarp.json")   # absent -> teammate rule (frozen choice)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg))
    return out
