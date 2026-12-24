"""Top-level public API for Beyond the Canopy (Member 2 — Image Module)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.embeddings import BioCLIP2Embedder, DINOv2Embedder
from src.pipeline import BeyondTheCanopyPipeline, ReferenceIndex
from src.step1_detection import MegaDetectorRunner

_PIPELINE_CACHE: Optional[BeyondTheCanopyPipeline] = None


def get_pipeline(
    artifacts_dir: str | Path = "artifacts",
    embedding_dir: str | Path = "artifacts/embeddings",
) -> BeyondTheCanopyPipeline:
    """Lazy-load and cache the full Beyond the Canopy pipeline."""
    global _PIPELINE_CACHE
    if _PIPELINE_CACHE is None:
        ref_index = ReferenceIndex.load(Path(artifacts_dir))
        detector = MegaDetectorRunner(version="MDV6-yolov10-e")
        bioclip = BioCLIP2Embedder()
        dinov2 = DINOv2Embedder()
        _PIPELINE_CACHE = BeyondTheCanopyPipeline(
            detector=detector,
            bioclip=bioclip,
            dinov2=dinov2,
            ref_index=ref_index,
            embedding_dir=Path(embedding_dir),
        )
    return _PIPELINE_CACHE


def analyze_image(
    path: str | Path,
    station: str = "",
    time: str = "",
) -> List[Dict[str, Any]]:
    """Analyze a single camera-trap image and return one record per animal (or noise)."""
    pipeline = get_pipeline()
    records, _ = pipeline.analyze_image(path=path, station=station, time=time)
    return records
