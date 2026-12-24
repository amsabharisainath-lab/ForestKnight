"""Member 2 Standalone Entry Point: analyze_image(path, station=None, time=None)."""

from __future__ import annotations

import os

# Required for PyTorch 2.6+ / 2.14+ to load MegaDetector V6 checkpoints cleanly
os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.production_pipeline import ProductionCanopyPipeline
from src.store import PersistentStore

_PIPELINE: Optional[ProductionCanopyPipeline] = None


def _get_pipeline() -> ProductionCanopyPipeline:
    """Load models, GBIF checklist, and persistent store once."""
    global _PIPELINE
    if _PIPELINE is None:
        store = PersistentStore()
        _PIPELINE = ProductionCanopyPipeline(
            store=store,
            country="IN",
            state_province="Tamil Nadu",
            species_cutoff=0.50,
            rank_cutoff=0.55,
            expert_match_threshold=0.88,
        )
    return _PIPELINE


def analyze_image(
    path: str | Path,
    station: Optional[str] = None,
    time: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Analyze a camera-trap or wildlife image and return JSON-safe records."""
    pipeline = _get_pipeline()
    records, _ = pipeline.analyze_image(
        path=path,
        station=station or "",
        time=time or "",
        save_to_store=True,
    )
    return records
