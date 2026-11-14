"""
src
===
Top-level package for the UAV visual geo-localisation pipeline.

Exports
-------
- OfflinePipeline: Orchestrator for satellite tile processing, embedding, and FAISS indexing.
- OnlinePipeline: Orchestrator for real-time thermal drone image localisation on NVIDIA Jetson.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

if TYPE_CHECKING:
    from src.pipeline import OfflinePipeline, OnlinePipeline

__all__ = [
    "OfflinePipeline",
    "OnlinePipeline",
    "__version__",
]


def __getattr__(name: str) -> Any:
    """Lazy import of pipeline classes to prevent unnecessary eager imports."""
    if name in {"OfflinePipeline", "OnlinePipeline"}:
        from src.pipeline import OfflinePipeline as _Offline, OnlinePipeline as _Online
        registry = {"OfflinePipeline": _Offline, "OnlinePipeline": _Online}
        return registry[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
