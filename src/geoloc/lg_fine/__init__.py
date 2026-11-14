"""
SuperPoint + MINIMA-LightGlue fine search, vendored from ``hp3_midterm_team``
(frozen "A" profile: review gate + local rescue).  See UPSTREAM_SHA256.txt for
the kit files these were copied from; the only edits are marked HP3-INTEGRATION
(query.py) and the split-out ``normalize_satellite`` (fine_core.py).

The kit modules use flat imports (``from fine_core import ...``), so this package
directory is put on ``sys.path``; LightGlue is the kit's vendored copy
(third_party/lightglue, cvg/LightGlue @ 5a650c4).  Pretrained SuperPoint /
LightGlue files are read from weights/torch_cache; downloads are blocked.
"""

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for p in (str(_HERE), str(_ROOT / "third_party")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("TORCH_HOME", str(_ROOT / "weights" / "torch_cache"))


def block_downloads() -> None:
    import torch

    def blocked(*args, **kwargs):
        raise RuntimeError("Offline run: a pretrained file is missing from weights/torch_cache.")
    torch.hub.download_url_to_file = blocked
