"""Runtime config for the container: the frozen pipeline config with every file path pointed at /data/models and
/data/preprocess, and the 30 s plan switched on.

Generic since 29 Nov 2026 (v7.x): every path that starts with ``weights/`` becomes ``<models>/<file name>`` and every
path that starts with ``dataset/reference/`` becomes ``<preprocess>/<file name>`` (``mosaic_0p5m.tif`` ->
``mosaic_0.5m.tif``, the name ``scripts/geolocate.prepare`` writes). So any pipeline config works without a list of
file names here. ``online.time_limit`` is forced to True: the branch default is "no time limit", which the final must
never use (30 s per image on the Jetson).
"""
from pathlib import Path

import yaml

MOSAIC = "mosaic_1m.tif"          # names written by code/preprocess (scripts/geolocate.prepare)
FINE_MOSAIC = "mosaic_0.5m.tif"
WEIGHTS_PREFIX = "weights/"
MAP_PREFIX = "dataset/reference/"


def _walk(node, fn, path=()):
    if isinstance(node, dict):
        return {k: _walk(v, fn, path + (k,)) for k, v in node.items()}
    if isinstance(node, list):
        return [_walk(v, fn, path + (i,)) for i, v in enumerate(node)]
    return fn(path, node) if isinstance(node, str) else node


def remap(cfg: dict, models: Path, preprocess: Path) -> dict:
    def fn(path, v):
        s = v[2:] if v.startswith("./") else v
        if s.startswith(WEIGHTS_PREFIX):
            return str(Path(models) / Path(s).name)
        if s.startswith(MAP_PREFIX):
            name = Path(s).name
            return str(Path(preprocess) / (FINE_MOSAIC if name == "mosaic_0p5m.tif" else name))
        return v
    return _walk(cfg, fn)


def build_config(src: Path, models: Path, preprocess: Path, out: Path) -> Path:
    cfg = remap(yaml.safe_load(Path(src).read_text()), models, preprocess)
    on = cfg["online"]
    on["reference_map"] = str(Path(preprocess) / MOSAIC)
    if on.get("hybrid", {}).get("satwarp") is not None:
        on["hybrid"]["satwarp"]["mosaic"] = str(Path(preprocess) / FINE_MOSAIC)
    on["time_limit"] = True                 # the final: 30 s per image (never the "no time limit" default)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg))
    return out
