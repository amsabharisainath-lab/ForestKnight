import importlib.util
import pandas as pd
import numpy as np

MODULE_PATH = "ai-engine/discovery/knn/unknown_detector.py"

spec = importlib.util.spec_from_file_location(
    "unknown_detector",
    MODULE_PATH
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

detector = module.PerchUnknownDetector(k=5)

recording_ids = (
    detector.reference_metadata["recording_id"].unique()
)

results = []

for recording_id in recording_ids:

    query_indices = detector.reference_metadata.index[
        detector.reference_metadata["recording_id"] == recording_id
    ]

    for index in query_indices:

        query = detector.embeddings[index]

        neighbours = detector.find_nearest_neighbors(
            query,
            exclude_recording=recording_id
        )

        for rank, neighbour in enumerate(neighbours, start=1):

            query_metadata = detector.reference_metadata.iloc[index]

            results.append({
                "query_recording": recording_id,
                "query_species": query_metadata["scientific_name"],
                "query_window": int(query_metadata["window_index"]),
                "neighbour_recording": neighbour["recording_id"],
                "neighbour_species": neighbour["scientific_name"],
                "neighbour_window": neighbour["window_index"],
                "rank": rank,
                "cosine_similarity": neighbour["cosine_similarity"]
            })

results_df = pd.DataFrame(results)

output_path = (
    "datasets/processed/discovery/"
    "cross_recording_knn_evaluation.csv"
)

results_df.to_csv(output_path, index=False)

print("\nCROSS-RECORDING EVALUATION")
print("-" * 50)

summary = results_df.groupby(
    ["query_species", "neighbour_species"]
)["cosine_similarity"].agg(
    ["count", "mean", "median", "max"]
)

print(summary)

print("\nSaved:", output_path)