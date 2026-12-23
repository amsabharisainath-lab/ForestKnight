import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EMBEDDING_DIR = (
    PROJECT_ROOT / "datasets/processed/perch/embeddings"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "datasets/processed/discovery"
)

RECORDING_LABELS = {
    "XC179229": "Asian Koel",
    "XC756557": "Yellow-billed Babbler",
    "XC49801": "Yellow-browed Bulbul",
}


def load_embeddings():

    all_embeddings = []
    metadata = []

    for path in sorted(EMBEDDING_DIR.glob("*.npz")):

        recording = path.stem
        data = np.load(path)

        embeddings = data["embeddings"]
        starts = data["start_seconds"]
        ends = data["end_seconds"]

        if not np.isfinite(embeddings).all():
            raise ValueError(
                f"Invalid embeddings in {recording}"
            )

        for index, embedding in enumerate(embeddings):

            all_embeddings.append(embedding)

            metadata.append({
                "recording": recording,
                "species": RECORDING_LABELS.get(
                    recording, "Unknown"
                ),
                "window_index": index,
                "start_seconds": float(starts[index]),
                "end_seconds": float(ends[index]),
            })

    return np.asarray(all_embeddings), metadata


def normalize_embeddings(embeddings):

    norms = np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError("Zero embedding detected.")

    return embeddings / norms


def calculate_similarity(embeddings, metadata):

    similarity_matrix = cosine_similarity(embeddings)

    records = []

    for i in range(len(metadata)):

        for j in range(i + 1, len(metadata)):

            first = metadata[i]
            second = metadata[j]

            records.append({
                "recording_1": first["recording"],
                "species_1": first["species"],
                "window_1": first["window_index"],
                "recording_2": second["recording"],
                "species_2": second["species"],
                "window_2": second["window_index"],
                "similarity": float(
                    similarity_matrix[i, j]
                ),
                "relationship": (
                    "within_recording"
                    if first["recording"]
                    == second["recording"]
                    else "between_recordings"
                )
            })

    return similarity_matrix, records


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    embeddings, metadata = load_embeddings()

    embeddings = normalize_embeddings(embeddings)

    similarity_matrix, records = calculate_similarity(
        embeddings, metadata
    )

    df = pd.DataFrame(records)

    csv_path = OUTPUT_DIR / "perch_similarity_pairs.csv"
    matrix_path = OUTPUT_DIR / "perch_similarity_matrix.npy"
    json_path = OUTPUT_DIR / "perch_similarity_summary.json"

    df.to_csv(csv_path, index=False)

    np.save(matrix_path, similarity_matrix)

    summary = {}

    for relationship in [
        "within_recording",
        "between_recordings"
    ]:

        values = df.loc[
            df["relationship"] == relationship,
            "similarity"
        ]

        summary[relationship] = {
            "count": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std()),
        }

    report = {
        "total_embeddings": len(embeddings),
        "embedding_dimension": embeddings.shape[1],
        "similarity_metric": "cosine_similarity",
        "normalization": "L2",
        "summary": summary,
    }

    with open(json_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print("PERCH SIMILARITY ANALYSIS COMPLETE")
    print("=" * 55)

    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])
    print("Similarity pairs:", len(records))

    for relationship, values in summary.items():
        print(f"\n{relationship.upper()}")
        for key, value in values.items():
            print(f"{key}: {value}")

    print("\nSaved:")
    print(csv_path)
    print(matrix_path)
    print(json_path)


if __name__ == "__main__":
    main()
