"""
scripts
=======
Command-line entry points for the UAV geo-localisation pipeline:

- run_offline.py: Offline satellite tiling, embedding generation, and FAISS indexing.
- run_online.py: Real-time single image inference with strict 28s timeout.
- run_evaluation.py: Batch evaluation with ideaForge competition scoring metrics.
- tile_satellite.py: Standalone satellite GeoTIFF windowed tiler.
"""

from __future__ import annotations
