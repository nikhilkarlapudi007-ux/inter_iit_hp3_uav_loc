"""
DEV / offline: build a window-descriptor index of the reference mosaic for another backbone,
next to the existing Swin index (files ``<mosaic stem>_<tag>_<side>.npz``, sides 150-590 m).

    python scripts/build_desc_index.py --tag dinov2 --model vit_small_patch14_dinov2 --weights weights/dinov2_vits14.pth
    python scripts/build_desc_index.py --tag convnext --model convnext_tiny --weights weights/convnext_tiny_timm.pth
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.geoloc.desc_retriever import DescriptorRetriever  # noqa: E402
from src.geoloc.swin_coarse import SIDES_M, build_swin_index  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--mosaic", type=Path, default=ROOT / "dataset/reference/mosaic_1m.tif")
    ap.add_argument("--sides", type=int, nargs="*", default=list(SIDES_M))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.perf_counter()
    retr = DescriptorRetriever(a.model, a.weights, a.input_size, batch_size=a.batch_size)
    paths = build_swin_index(a.mosaic, retr, sides=a.sides, tag=a.tag)
    print(f"{a.tag}: {len(paths)} index files in {time.perf_counter() - t0:.0f} s:", *[p.name for p in paths])
    return 0


if __name__ == "__main__":
    sys.exit(main())
