"""
Map switching and pre-flight checks for pipeline configs (used by dev_benchmark.py; no heavy imports).

remap_reference(cfg, ref): every string in the config that points into the dev map folder
  ("dataset/reference/...") is moved to the map folder ``ref`` (as built by geolocate.py prepare).
  geolocate.py names the 0.5 m mosaic mosaic_0.5m.tif; the dev folder used mosaic_0p5m.tif.
preflight(cfg, root): lists every file the config needs and whether it exists, including the
  per-map artefacts derived from the mosaic paths (CFOG caches, window indices).  Returns the
  list of missing required files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

DEV_PREFIX = "dataset/reference/"
OPTIONAL = {"confidence_model_satwarp.json"}       # intentionally absent: satwarp uses its fixed rule


def _walk(node: Any, fn, path=()):
    """Apply fn(path, str) -> str to every string value, in place."""
    if isinstance(node, dict):
        for k in list(node):
            v = node[k]
            if isinstance(v, str):
                node[k] = fn(path + (k,), v)
            else:
                _walk(v, fn, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            if isinstance(v, str):
                node[i] = fn(path + (i,), v)
            else:
                _walk(v, fn, path + (i,))


def remap_reference(cfg: dict, ref: Path) -> List[Tuple[str, str, str]]:
    """Point every dev-map path to ``ref``. Returns (config key, old, new) for each change."""
    ref = Path(ref).resolve()
    changes = []

    def fn(path, v):
        if v.startswith(DEV_PREFIX) or v.startswith("./" + DEV_PREFIX):
            name = v.split(DEV_PREFIX, 1)[1]
            if name == "mosaic_0p5m.tif" and not (ref / name).exists():
                name = "mosaic_0.5m.tif"
            new = str(ref / name)
            changes.append((".".join(map(str, path)), v, new))
            return new
        return v

    _walk(cfg, fn)
    return changes


def _looks_like_file(v: str) -> bool:
    return ("/" in v and "{" not in v and "://" not in v
            and Path(v).suffix.lower() in {".tif", ".tiff", ".json", ".pth", ".pt", ".safetensors", ".npz", ".npy",
                                           ".yaml", ".ckpt"})


def preflight(cfg: dict, root: Path) -> Tuple[List[Tuple[str, str, bool]], List[str]]:
    """(rows of (key, path, exists), missing required paths). Relative paths resolve against ``root``."""
    from src.geoloc.swin_coarse import SIDES_M   # light module-level constant (numpy only at import)
    root = Path(root)
    rows: List[Tuple[str, str, bool]] = []

    def exists(p: str) -> bool:
        q = Path(p) if Path(p).is_absolute() else root / p
        if q.exists():
            return True
        if q.suffix == ".pth" and q.with_suffix(".safetensors").exists():   # Swin: public safetensors fallback
            return True
        return False

    def fn(path, v):
        if _looks_like_file(v):
            rows.append((".".join(map(str, path)), v, exists(v)))
        return v

    _walk(cfg, fn)
    on = cfg.get("online", {})
    hy = on.get("hybrid") or {}
    sw = hy.get("satwarp") or {}
    m1 = on.get("reference_map")
    if m1 and on.get("mode") == "hybrid":
        mos = Path(m1) if Path(m1).is_absolute() else root / m1
        stem = mos.with_suffix("")
        # CFOG caches the coarse search snaps to, and the window indices used at query time
        for fr in (2, 4, 8, 16):
            p = f"{stem}_cfog_{fr}m_9.npy"
            rows.append((f"(map) CFOG cache {fr} m", p, Path(p).exists()))
        sides = sw.get("window_sides") or SIDES_M
        tags = ["swin"] + [e["tag"] for e in (sw.get("extra_desc") or [])]
        if int(sw.get("swin_k", 0) or 0) > 0:
            for tag in tags:
                for s in sides:
                    p = f"{stem}_{tag}_{int(s)}.npz"
                    rows.append((f"(map) {tag} index {int(s)} m", p, Path(p).exists()))
    missing = [p for k, p, ok in rows if not ok and Path(p).name not in OPTIONAL]
    return rows, missing
