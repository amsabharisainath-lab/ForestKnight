"""Reusable image AI analysis service wrapping the Ghost ProductionCanopyPipeline.

Uses ForestKnightImageStore so GBIF checklists are cached as JSON, embeddings
are saved as NumPy files under storage/image/embeddings/, and expert feedback
is loaded from PostgreSQL without creating or writing to Ghost's SQLite DB.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.core.config import (
    IMAGE_ANNOTATED_DIR,
    IMAGE_EMBEDDINGS_DIR,
    IMAGE_EXPERT_EMBEDDINGS_DIR,
    IMAGE_STORAGE_DIR,
    PROJECT_ROOT,
)
from backend.app.services.image_store import ForestKnightImageStore

logger = logging.getLogger(__name__)

IMAGE_AI_ENGINE_ROOT = PROJECT_ROOT / "ai-engine" / "image"
IMAGE_HF_CACHE_DIR = PROJECT_ROOT / "storage" / "models" / "hf_cache"
MODEL_NAME = "MegaDetector V6 + BioCLIP 2 + DINOv2"
MODEL_VERSION = "MDV6-yolov10-e"


def _ensure_image_engine_on_path() -> None:
    path_str = str(IMAGE_AI_ENGINE_ROOT)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

    # Keep large Hugging Face caches (BioCLIP 2, TreeOfLife-200M, DINOv2) inside project storage
    # so they don't exhaust the WSL root filesystem / C: drive.
    IMAGE_HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(IMAGE_HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(IMAGE_HF_CACHE_DIR / "hub"))


class ImageAnalysisService:
    """Thread-safe lazy singleton wrapper around ProductionCanopyPipeline."""

    def __init__(self) -> None:
        self._init_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._pipeline = None
        self.store = ForestKnightImageStore(root=IMAGE_STORAGE_DIR)
        self.model_name = MODEL_NAME
        self.model_version = MODEL_VERSION

        for directory in (
            IMAGE_EMBEDDINGS_DIR,
            IMAGE_EXPERT_EMBEDDINGS_DIR,
            IMAGE_ANNOTATED_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def is_initialized(self) -> bool:
        return self._pipeline is not None

    def _get_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        with self._init_lock:
            if self._pipeline is not None:
                return self._pipeline

            _ensure_image_engine_on_path()
            logger.info("Initializing ProductionCanopyPipeline with ForestKnightImageStore...")
            from src.production_pipeline import ProductionCanopyPipeline

            self._pipeline = ProductionCanopyPipeline(store=self.store)
            logger.info(
                "ProductionCanopyPipeline ready (region=%s, checklist_size=%d).",
                self._pipeline.region_name,
                len(self._pipeline.checklist),
            )
            return self._pipeline

    def _validate_image_file(self, image_path: Path) -> None:
        if not image_path.is_file():
            raise FileNotFoundError(f"Stored image file not found: {image_path}")

        try:
            with Image.open(image_path) as im:
                im.verify()
            with Image.open(image_path) as im:
                ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid or unreadable image file: {exc}") from exc

    def _relocate_embedding(
        self,
        raw_embedding_path: str,
        analysis_id: str,
        detection_index: int,
    ) -> tuple[str | None, int | None]:
        """Move pipeline-generated .npy embedding to an analysis-scoped path."""
        if not raw_embedding_path:
            return None, None

        source = Path(raw_embedding_path)
        if not source.is_file():
            logger.warning("Expected embedding file missing: %s", source)
            return None, None

        target = IMAGE_EMBEDDINGS_DIR / f"{analysis_id}_det{detection_index}.npy"
        if source.resolve() != target.resolve():
            shutil.move(str(source), str(target))

        try:
            arr = np.load(target)
            dim = int(arr.reshape(-1).shape[0])
        except (OSError, ValueError) as exc:
            logger.warning("Could not read embedding dimension from %s: %s", target, exc)
            dim = 0

        return str(target.resolve()), dim

    def _save_annotated_image(
        self,
        annotated_arr: np.ndarray | None,
        analysis_id: str,
    ) -> str | None:
        if annotated_arr is None or annotated_arr.size == 0:
            return None

        IMAGE_ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = IMAGE_ANNOTATED_DIR / f"{analysis_id}.jpg"
        Image.fromarray(annotated_arr).convert("RGB").save(
            out_path,
            format="JPEG",
            quality=92,
            optimize=True,
        )
        return str(out_path.resolve())

    def analyze(
        self,
        file_path: str | Path,
        analysis_id: str,
        station: str = "",
        obs_time: str = "",
    ) -> dict[str, Any]:
        """Run MegaDetector + BioCLIP 2 + GBIF ranking + expert memory safely."""
        image_path = Path(file_path)
        self._validate_image_file(image_path)

        pipeline = self._get_pipeline()

        with self._inference_lock:
            records, annotated_arr = pipeline.analyze_image(
                str(image_path),
                station=station,
                time=obs_time,
                save_to_store=False,
            )

        processed_records: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            if rec.get("detection_type") == "error" or rec.get("regional_status") == "error":
                raise ValueError(rec.get("explanation") or "Image could not be analyzed.")

            emb_path, emb_dim = self._relocate_embedding(
                rec.get("embedding_path") or "",
                analysis_id=analysis_id,
                detection_index=idx,
            )

            enriched = dict(rec)
            enriched["embedding_path"] = emb_path
            enriched["embedding_dimension"] = emb_dim
            processed_records.append(enriched)

        annotated_path = self._save_annotated_image(annotated_arr, analysis_id=analysis_id)

        return {
            "records": processed_records,
            "annotated_image_path": annotated_path,
            "region": getattr(pipeline, "region_name", None),
            "model_name": self.model_name,
            "model_version": self.model_version,
        }

    def refresh_expert_memory(self) -> int:
        """Invalidate and reload the in-memory expert embedding index from PostgreSQL."""
        matrix, species, _ = self.store.refresh_expert_index()
        logger.info("Expert memory cache refreshed (%d embeddings).", len(species))
        return int(matrix.shape[0]) if matrix.ndim == 2 else 0

    def get_annotated_path(self, analysis_id: str) -> Path | None:
        path = IMAGE_ANNOTATED_DIR / f"{analysis_id}.jpg"
        return path if path.is_file() else None


_service_singleton: ImageAnalysisService | None = None
_service_singleton_lock = threading.Lock()


def get_image_analysis_service() -> ImageAnalysisService:
    global _service_singleton
    if _service_singleton is None:
        with _service_singleton_lock:
            if _service_singleton is None:
                _service_singleton = ImageAnalysisService()
    return _service_singleton
