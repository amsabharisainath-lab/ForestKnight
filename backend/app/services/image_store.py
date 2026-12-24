"""ForestKnight storage adapter for the Ghost image pipeline.

PostgreSQL is the source of truth for expert feedback.
GBIF checklists are cached locally as JSON.
Image embeddings are stored as NumPy files.
"""

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.db.session import SessionLocal
from backend.app.models import (
    ImageExpertFeedback,
    ImageDetection,
    ImageAnalysis,
    Observation,
)


class ForestKnightImageStore:
    def __init__(self, root: str | Path | None = None):
        project_root = Path(__file__).resolve().parents[3]

        self.root = Path(root) if root else project_root / "storage" / "image"

        self.emb_dir = self.root / "embeddings"
        self.expert_emb_dir = self.root / "expert_embeddings"
        self.cache_dir = self.root / "cache" / "gbif"

        for directory in (
            self.emb_dir,
            self.expert_emb_dir,
            self.cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self._expert_index = None

    def _checklist_path(self, region: str) -> Path:
        key = hashlib.sha256(region.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{key}.json"

    def save_gbif_checklist(
        self,
        region: str,
        items: list[dict[str, Any]],
    ) -> int:
        path = self._checklist_path(region)

        payload = {
            "region": region,
            "items": items,
        }

        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return len(items)

    def load_gbif_checklist(
        self,
        region: str,
    ) -> dict[str, dict[str, Any]]:
        path = self._checklist_path(region)

        if not path.exists():
            return {}

        payload = json.loads(path.read_text(encoding="utf-8"))

        return {
            item["canonical_name"].lower(): item
            for item in payload.get("items", [])
            if item.get("canonical_name")
        }

    def load_expert_index(self):
        if self._expert_index is not None:
            return self._expert_index

        embeddings = []
        species = []
        files = []

        with SessionLocal() as db:
            rows = (
                db.query(
                    ImageExpertFeedback,
                    Observation.original_filename,
                )
                .join(
                    ImageDetection,
                    ImageExpertFeedback.detection_id == ImageDetection.id,
                )
                .join(
                    ImageAnalysis,
                    ImageDetection.analysis_id == ImageAnalysis.id,
                )
                .join(
                    Observation,
                    ImageAnalysis.observation_id == Observation.id,
                )
                .order_by(ImageExpertFeedback.created_at)
                .all()
            )

            for feedback, filename in rows:
                if not feedback.embedding_path:
                    continue

                path = Path(feedback.embedding_path)

                if not path.exists():
                    continue

                try:
                    embedding = np.load(path).astype(np.float32).reshape(-1)
                except (OSError, ValueError):
                    continue

                embeddings.append(embedding)
                species.append(feedback.confirmed_species)
                files.append(filename)

        if not embeddings:
            result = (np.zeros((0, 0), dtype=np.float32), [], [])
        else:
            dimensions = {embedding.shape[0] for embedding in embeddings}

            if len(dimensions) != 1:
                raise ValueError(
                    "Expert embeddings have inconsistent dimensions."
                )

            matrix = np.vstack(embeddings).astype(np.float32)

            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.maximum(norms, 1e-12)

            result = (matrix, species, files)

        self._expert_index = result
        return result

    def refresh_expert_index(self):
        self._expert_index = None
        return self.load_expert_index()
