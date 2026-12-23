import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "ai-engine"))

from audio.preprocessing.audio_loader import AudioLoader
from audio.perch.perch_classifier import PerchV2Classifier


class PerchPipeline:

    def __init__(self):
        print("Initializing Perch Pipeline...")

        self.loader = AudioLoader(
            target_sr=32000,
            window_seconds=5,
            overlap_seconds=0
        )

        self.classifier = PerchV2Classifier()

        self.prediction_dir = (
            PROJECT_ROOT / "datasets/processed/perch/predictions"
        )

        self.embedding_dir = (
            PROJECT_ROOT / "datasets/processed/perch/embeddings"
        )

        self.prediction_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dir.mkdir(parents=True, exist_ok=True)

        print("Perch Pipeline initialized!")

    def process_recording(self, audio_path):

        audio_path = Path(audio_path)

        print(f"\nProcessing: {audio_path.name}")

        processed = self.loader.process(audio_path)

        metadata = processed["metadata"]
        windows = processed["windows"]

        all_scores = []
        all_embeddings = []
        all_predictions = []
        start_times = []
        end_times = []

        for index, window in enumerate(windows):

            print(
                f"Processing window {index + 1}/{len(windows)}...",
                end="\r"
            )

            result = self.classifier.predict(window["audio"])

            all_scores.append(result["scores"])
            all_embeddings.append(result["embedding"])

            all_predictions.append({
                "window_index": index,
                "start_seconds": window["start_seconds"],
                "end_seconds": window["end_seconds"],
                "top_predictions": result["predictions"]
            })

            start_times.append(window["start_seconds"])
            end_times.append(window["end_seconds"])

        scores_array = np.stack(all_scores).astype(np.float32)
        embeddings_array = np.stack(all_embeddings).astype(np.float32)

        start_array = np.asarray(start_times, dtype=np.float32)
        end_array = np.asarray(end_times, dtype=np.float32)

        recording_id = audio_path.stem

        np.savez_compressed(
            self.embedding_dir / f"{recording_id}.npz",
            scores=scores_array,
            embeddings=embeddings_array,
            start_seconds=start_array,
            end_seconds=end_array
        )

        output = {
            "recording": recording_id,
            "metadata": metadata,
            "model": "Perch v2 CPU",
            "embedding_dimension": 1536,
            "class_count": 14795,
            "score_semantics": "Raw model scores, not calibrated probabilities",
            "windows": all_predictions
        }

        with open(
            self.prediction_dir / f"{recording_id}.json",
            "w"
        ) as file:
            json.dump(output, file, indent=2)

        print(f"\nCompleted: {recording_id}")
        print("Windows:", len(windows))
        print("Scores shape:", scores_array.shape)
        print("Embeddings shape:", embeddings_array.shape)

        return {
            "recording": recording_id,
            "window_count": len(windows),
            "scores_shape": scores_array.shape,
            "embeddings_shape": embeddings_array.shape
        }


if __name__ == "__main__":

    pipeline = PerchPipeline()

    sample_dir = (
        PROJECT_ROOT
        / "datasets/raw/birdclef2024/samples/train_audio"
    )

    recordings = sorted(sample_dir.rglob("*.ogg"))

    print("\nRecordings found:", len(recordings))

    summaries = []

    for recording in recordings:
        summaries.append(
            pipeline.process_recording(recording)
        )

    print("\n========== PERCH PIPELINE SUMMARY ==========")

    total_windows = 0

    for summary in summaries:
        print(summary)
        total_windows += summary["window_count"]

    print("\nTotal recordings:", len(summaries))
    print("Total windows:", total_windows)
    print("\nALL RECORDINGS PROCESSED!")
