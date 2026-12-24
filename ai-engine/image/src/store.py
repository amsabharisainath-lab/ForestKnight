"""Persistent SQLite + .npy embedding store (Google Drive in Colab or local disk)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def resolve_store_dir(preferred_dir: Optional[str | Path] = None) -> Path:
    """Use Google Drive store in Colab if mounted, otherwise local btc_store/."""
    if preferred_dir is not None:
        p = Path(preferred_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    colab_drive = Path("/content/drive/MyDrive")
    if colab_drive.exists():
        p = colab_drive / "beyond_the_canopy_store"
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = Path("btc_store")
    p.mkdir(parents=True, exist_ok=True)
    return p


class PersistentStore:
    """SQLite + .npy store for GBIF checklists, analysis results, and expert feedback."""

    def __init__(self, store_dir: Optional[str | Path] = None) -> None:
        self.root = resolve_store_dir(store_dir)
        self.emb_dir = self.root / "embeddings"
        self.expert_emb_dir = self.root / "expert_embeddings"
        self.emb_dir.mkdir(parents=True, exist_ok=True)
        self.expert_emb_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "beyond_the_canopy.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS gbif_checklist (
                    region TEXT NOT NULL,
                    species_key INTEGER,
                    canonical_name TEXT NOT NULL,
                    scientific_name TEXT,
                    vernacular_name TEXT,
                    kingdom TEXT,
                    class_name TEXT,
                    family TEXT,
                    genus TEXT,
                    occurrence_count INTEGER DEFAULT 0,
                    PRIMARY KEY (region, canonical_name)
                );

                CREATE TABLE IF NOT EXISTS analysis_results (
                    record_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    station TEXT,
                    obs_time TEXT,
                    region TEXT,
                    global_id TEXT,
                    species TEXT,
                    regional_status TEXT,
                    status TEXT,
                    confidence REAL,
                    taxonomy_json TEXT,
                    top3_json TEXT,
                    quality_json TEXT,
                    embedding_path TEXT,
                    elapsed_ms REAL,
                    explanation TEXT
                );

                CREATE TABLE IF NOT EXISTS expert_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    original_prediction TEXT,
                    confirmed_species TEXT NOT NULL,
                    expert_note TEXT,
                    embedding_path TEXT NOT NULL
                );
                """
            )

    def save_gbif_checklist(self, region: str, items: List[Dict[str, Any]]) -> int:
        with self._connect() as conn:
            conn.execute("DELETE FROM gbif_checklist WHERE region = ?", (region,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO gbif_checklist
                (region, species_key, canonical_name, scientific_name, vernacular_name,
                 kingdom, class_name, family, genus, occurrence_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        region,
                        it.get("species_key"),
                        it["canonical_name"],
                        it.get("scientific_name", ""),
                        it.get("vernacular_name", ""),
                        it.get("kingdom", "Animalia"),
                        it.get("class", ""),
                        it.get("family", ""),
                        it.get("genus", ""),
                        int(it.get("occurrence_count", 0)),
                    )
                    for it in items
                ],
            )
        return len(items)

    def load_gbif_checklist(self, region: str) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM gbif_checklist WHERE region = ?", (region,)
            ).fetchall()
        return {r["canonical_name"].lower(): dict(r) for r in rows}

    def list_saved_regions(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT region FROM gbif_checklist ORDER BY region").fetchall()
        return [r["region"] for r in rows]

    def save_analysis_records(self, records: List[Dict[str, Any]], region: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO analysis_results
                (record_id, created_at, file_name, station, obs_time, region,
                 global_id, species, regional_status, status, confidence,
                 taxonomy_json, top3_json, quality_json, embedding_path, elapsed_ms, explanation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.get("record_id") or uuid.uuid4().hex[:12],
                        now,
                        Path(r.get("file", "")).name,
                        r.get("station", ""),
                        r.get("time", ""),
                        region,
                        r.get("global_id", ""),
                        r.get("species", ""),
                        r.get("regional_status", ""),
                        r.get("status", ""),
                        float(r.get("confidence", 0.0) or 0.0),
                        json.dumps(r.get("taxonomy", {})),
                        json.dumps(r.get("top3", [])),
                        json.dumps(r.get("quality", {})),
                        r.get("embedding_path", ""),
                        float(r.get("elapsed_ms", 0.0) or 0.0),
                        r.get("explanation", ""),
                    )
                    for r in records
                ],
            )

    def get_recent_results(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_results ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def save_expert_feedback(
        self,
        file_name: str,
        original_prediction: str,
        confirmed_species: str,
        embedding: np.ndarray,
        expert_note: str = "",
    ) -> str:
        fid = uuid.uuid4().hex[:12]
        emb_path = self.expert_emb_dir / f"expert_{fid}.npy"
        np.save(emb_path, embedding.astype(np.float32))
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO expert_feedback
                (feedback_id, created_at, file_name, original_prediction, confirmed_species, expert_note, embedding_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, now, Path(file_name).name, original_prediction, confirmed_species.strip(), expert_note.strip(), str(emb_path)),
            )
        return fid

    def load_expert_index(self) -> Tuple[np.ndarray, List[str], List[str]]:
        """Load all expert-confirmed embeddings and species labels for live kNN matching."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT confirmed_species, file_name, embedding_path FROM expert_feedback ORDER BY created_at"
            ).fetchall()
        embs, species, files = [], [], []
        for r in rows:
            ep = Path(r["embedding_path"])
            if not ep.exists():
                continue
            embs.append(np.load(ep))
            species.append(r["confirmed_species"])
            files.append(r["file_name"])
        if not embs:
            return np.zeros((0, 768), dtype=np.float32), [], []
        mat = np.vstack(embs).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.maximum(norms, 1e-12)
        return mat, species, files
