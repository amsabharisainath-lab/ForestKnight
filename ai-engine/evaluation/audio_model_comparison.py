import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

YAMNET_DIR = PROJECT_ROOT / "datasets/processed/yamnet"
PERCH_DIR = PROJECT_ROOT / "datasets/processed/perch"

METADATA_PATH = (
    PROJECT_ROOT / "datasets/raw/birdclef2024/train_metadata.csv"
)

PERCH_LABELS_PATH = (
    PROJECT_ROOT / "models/perch_v2_cpu/assets/labels.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "datasets/processed/comparison"

RECORDINGS = ["XC179229", "XC756557", "XC49801"]


def load_json(path):
    with open(path, "r") as file:
        return json.load(file)


def load_ground_truth():
    metadata = pd.read_csv(METADATA_PATH)

    ground_truth = {}

    for recording in RECORDINGS:
        rows = metadata[
            metadata["filename"].str.contains(
                recording, regex=False
            )
        ]

        if rows.empty:
            raise ValueError(
                f"Ground truth not found for {recording}"
            )

        row = rows.iloc[0]

        ground_truth[recording] = {
            "primary_label": row["primary_label"],
            "scientific_name": row["scientific_name"],
            "common_name": row["common_name"],
        }

    return ground_truth


def compare_recording(recording, ground_truth, perch_labels):

    yamnet_path = (
        YAMNET_DIR / "predictions" / f"{recording}.json"
    )

    perch_path = (
        PERCH_DIR / "predictions" / f"{recording}.json"
    )

    yamnet_data = load_json(yamnet_path)
    perch_data = load_json(perch_path)

    yamnet_windows = yamnet_data["windows"]
    perch_windows = perch_data["windows"]

    if len(yamnet_windows) != len(perch_windows):
        raise ValueError(
            f"Window count mismatch in {recording}"
        )

    expected_species = ground_truth[recording][
        "scientific_name"
    ]

    expected_class_available = (
        expected_species in perch_labels
    )

    results = []

    for y_window, p_window in zip(
        yamnet_windows, perch_windows
    ):

        y_start = y_window["start_seconds"]
        y_end = y_window["end_seconds"]

        p_start = p_window["start_seconds"]
        p_end = p_window["end_seconds"]

        if not np.allclose(
            [y_start, y_end],
            [p_start, p_end]
        ):
            raise ValueError(
                f"Timestamp mismatch in {recording}"
            )

        yamnet_predictions = y_window["predictions"]
        perch_predictions = p_window["top_predictions"]

        yamnet_labels = [
            item["label"]
            for item in yamnet_predictions
        ]

        perch_species = [
            item["scientific_name"]
            for item in perch_predictions
        ]

        perch_top1 = (
            perch_species[0] if perch_species else None
        )

        perch_top1_score = (
            perch_predictions[0]["score"]
            if perch_predictions else None
        )

        expected_in_top10 = (
            expected_species in perch_species
        )

        results.append({
            "recording": recording,
            "start_seconds": y_start,
            "end_seconds": y_end,
            "expected_species": expected_species,
            "expected_species_in_perch_labels":
                expected_class_available,
            "yamnet_top_labels": " | ".join(yamnet_labels),
            "perch_top1_species": perch_top1,
            "perch_top1_raw_score": perch_top1_score,
            "expected_species_in_perch_top10":
                expected_in_top10,
            "perch_top10_species": " | ".join(
                perch_species
            ),
        })

    top1_matches = sum(
        row["perch_top1_species"] == expected_species
        for row in results
    )

    top10_matches = sum(
        row["expected_species_in_perch_top10"]
        for row in results
    )

    summary = {
        "recording": recording,
        "common_name": ground_truth[recording]["common_name"],
        "scientific_name": expected_species,
        "total_windows": len(results),
        "perch_class_available": expected_class_available,
        "perch_top1_recording_label_matches": top1_matches,
        "perch_top10_recording_label_matches": top10_matches,
        "note": (
            "Recording-level label comparison only; "
            "not verified window-level ground truth."
        ),
    }

    return results, summary


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = load_ground_truth()

    perch_labels_df = pd.read_csv(PERCH_LABELS_PATH)

    perch_labels = set(
        perch_labels_df.iloc[:, 0].astype(str)
    )

    all_results = []
    all_summaries = []

    for recording in RECORDINGS:

        print(f"\nComparing: {recording}")

        results, summary = compare_recording(
            recording,
            ground_truth,
            perch_labels
        )

        all_results.extend(results)
        all_summaries.append(summary)

        print("Windows:", summary["total_windows"])
        print(
            "Perch class available:",
            summary["perch_class_available"]
        )
        print(
            "Perch top-1 matches:",
            summary["perch_top1_recording_label_matches"]
        )
        print(
            "Perch top-10 matches:",
            summary["perch_top10_recording_label_matches"]
        )

    csv_path = OUTPUT_DIR / "audio_model_comparison.csv"
    json_path = OUTPUT_DIR / "audio_model_comparison.json"

    pd.DataFrame(all_results).to_csv(
        csv_path,
        index=False
    )

    report = {
        "project": "ForestKnight",
        "comparison": "YAMNet vs Perch v2",
        "recording_count": len(RECORDINGS),
        "total_windows": len(all_results),
        "score_warning": (
            "YAMNet confidence scores and Perch raw scores "
            "are not calibrated probabilities and must not "
            "be compared numerically."
        ),
        "summaries": all_summaries,
        "window_results": all_results,
    }

    with open(json_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 55)
    print("AUDIO MODEL COMPARISON COMPLETE")
    print("=" * 55)

    print("Total recordings:", len(RECORDINGS))
    print("Total windows:", len(all_results))
    print("\nCSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
