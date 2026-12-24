from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors


class PerchUnknownDetector:

    def __init__(
        self,
        embedding_dir="datasets/processed/perch/embeddings",
        metadata_csv="datasets/raw/birdclef2024/train_metadata.csv",
        k=5
    ):
        self.embedding_dir = Path(embedding_dir)
        self.metadata_csv = Path(metadata_csv)
        self.k = k

        self.embeddings = None
        self.reference_metadata = None
        self.neighbor_index = None

        self._load_reference_database()
        self._build_index()

    def _load_reference_database(self):

        metadata_df = pd.read_csv(self.metadata_csv)

        reference_embeddings = []
        reference_records = []

        for npz_file in sorted(self.embedding_dir.glob("*.npz")):

            recording_id = npz_file.stem

            with np.load(npz_file) as data:
                embeddings = data["embeddings"]
                starts = data["start_seconds"]
                ends = data["end_seconds"]

            metadata_match = metadata_df[
                metadata_df["filename"].str.contains(
                    recording_id,
                    regex=False,
                    na=False
                )
            ]

            if metadata_match.empty:
                raise ValueError(
                    f"Ground-truth metadata missing for {recording_id}"
                )

            ground_truth = metadata_match.iloc[0]

            for i, embedding in enumerate(embeddings):

                reference_embeddings.append(embedding)

                reference_records.append({
                    "recording_id": recording_id,
                    "window_index": i,
                    "start_seconds": float(starts[i]),
                    "end_seconds": float(ends[i]),
                    "primary_label": ground_truth["primary_label"],
                    "scientific_name": ground_truth["scientific_name"],
                    "common_name": ground_truth["common_name"]
                })

        if not reference_embeddings:
            raise ValueError("No reference embeddings found.")

        self.embeddings = normalize(
            np.asarray(reference_embeddings, dtype=np.float32),
            norm="l2"
        )

        self.reference_metadata = pd.DataFrame(reference_records)

        print(f"Loaded {len(self.embeddings)} reference embeddings.")
        print(f"Embedding dimension: {self.embeddings.shape[1]}")
        print(
            f"Reference species: "
            f"{self.reference_metadata['scientific_name'].nunique()}"
        )

    def _build_index(self):

        self.neighbor_index = NearestNeighbors(
            n_neighbors=min(self.k, len(self.embeddings)),
            metric="cosine",
            algorithm="brute"
        )

        self.neighbor_index.fit(self.embeddings)

        print("Cosine kNN index built successfully.")
    def find_nearest_neighbors(self, embedding, exclude_recording=None):

        embedding = np.asarray(embedding, dtype=np.float32)

        if embedding.shape != (self.embeddings.shape[1],):
            raise ValueError(
                f"Expected embedding shape "
                f"({self.embeddings.shape[1]},), got {embedding.shape}"
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Embedding contains invalid values.")

        query = normalize(embedding.reshape(1, -1), norm="l2")

        if exclude_recording is None:

            distances, indices = self.neighbor_index.kneighbors(query)

        else:

            mask = (
                self.reference_metadata["recording_id"] != exclude_recording
            ).to_numpy()

            available_embeddings = self.embeddings[mask]

            available_metadata = self.reference_metadata[mask].reset_index(
                drop=True
            )

            if len(available_embeddings) == 0:
                raise ValueError("No reference recordings available.")

            k = min(self.k, len(available_embeddings))

            temporary_index = NearestNeighbors(
                n_neighbors=k,
                metric="cosine",
                algorithm="brute"
            )

            temporary_index.fit(available_embeddings)

            distances, indices = temporary_index.kneighbors(query)

            results = []

            for distance, index in zip(distances[0], indices[0]):

                metadata = available_metadata.iloc[index]

                results.append({
                    "recording_id": metadata["recording_id"],
                    "window_index": int(metadata["window_index"]),
                    "start_seconds": float(metadata["start_seconds"]),
                    "end_seconds": float(metadata["end_seconds"]),
                    "scientific_name": metadata["scientific_name"],
                    "common_name": metadata["common_name"],
                    "cosine_distance": float(distance),
                    "cosine_similarity": float(1.0 - distance)
                })

            return results

        results = []

        for distance, index in zip(distances[0], indices[0]):

            metadata = self.reference_metadata.iloc[index]

            results.append({
                "recording_id": metadata["recording_id"],
                "window_index": int(metadata["window_index"]),
                "start_seconds": float(metadata["start_seconds"]),
                "end_seconds": float(metadata["end_seconds"]),
                "scientific_name": metadata["scientific_name"],
                "common_name": metadata["common_name"],
                "cosine_distance": float(distance),
                "cosine_similarity": float(1.0 - distance)
            })

        return results
    