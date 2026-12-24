import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import sys
from pathlib import Path

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(PROJECT_ROOT / "ai-engine"))

from audio.preprocessing.audio_loader import AudioLoader
from audio.yamnet.yamnet_classifier import YAMNetClassifier


class YAMNetPipeline:

    def __init__(self):

        self.loader = AudioLoader(
            target_sr=32000,
            window_seconds=5,
            overlap_seconds=0
        )

        self.classifier = YAMNetClassifier()

        self.prediction_dir = (
            PROJECT_ROOT / "datasets/processed/yamnet/predictions"
        )

        self.embedding_dir = (
            PROJECT_ROOT / "datasets/processed/yamnet/embeddings"
        )

        self.prediction_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dir.mkdir(parents=True, exist_ok=True)

    def process_recording(self, audio_path):

        audio_path = Path(audio_path)

        print(f"\nProcessing: {audio_path.name}")

        recording = self.loader.process(str(audio_path))

        window_results = []
        embedding_vectors = []

        for index, window in enumerate(recording["windows"]):

            audio_16k = librosa.resample(
                window["audio"],
                orig_sr=32000,
                target_sr=16000
            )

            result = self.classifier.predict(audio_16k)

            # Convert frame-level embeddings into one
            # 1024-dimensional vector per window.
            embedding = np.mean(
                result["embeddings"],
                axis=0
            )

            embedding_vectors.append(embedding)

            window_results.append({
                "window_id": index,
                "start_seconds": window["start_seconds"],
                "end_seconds": window["end_seconds"],
                "predictions": result["predictions"]
            })

            print(
                f"Window {index + 1}/"
                f"{recording['metadata']['window_count']} completed"
            )

        embeddings = np.stack(
            embedding_vectors
        ).astype(np.float32)

        # Save predictions and metadata as JSON.
        output_data = {
            "recording": audio_path.name,
            "metadata": recording["metadata"],
            "model": "YAMNet",
            "embedding_dimension": 1024,
            "embedding_pooling": "mean",
            "windows": window_results
        }

        json_path = (
            self.prediction_dir / f"{audio_path.stem}.json"
        )

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(output_data, file, indent=4)

        # Save numerical embeddings separately.
        embedding_path = (
            self.embedding_dir / f"{audio_path.stem}.npz"
        )

        np.savez_compressed(
            embedding_path,
            embeddings=embeddings,
            start_seconds=np.array([
                w["start_seconds"]
                for w in recording["windows"]
            ], dtype=np.float32),
            end_seconds=np.array([
                w["end_seconds"]
                for w in recording["windows"]
            ], dtype=np.float32)
        )

        print("Predictions saved:", json_path)
        print("Embeddings saved:", embedding_path)
        print("Embedding matrix shape:", embeddings.shape)

        return {
            "recording": audio_path.name,
            "windows_processed": len(window_results),
            "embedding_shape": embeddings.shape,
            "json_path": str(json_path),
            "embedding_path": str(embedding_path)
        }


if __name__ == "__main__":

    dataset_dir = (
        PROJECT_ROOT / "datasets/raw/birdclef2024/samples"
    )

    pipeline = YAMNetPipeline()

    audio_files = sorted(dataset_dir.rglob("*.ogg"))

    summaries = []

    for audio_file in audio_files:

        summary = pipeline.process_recording(audio_file)

        summaries.append(summary)

    print("\n" + "=" * 55)
    print("FORESTKNIGHT YAMNET PIPELINE SUMMARY")
    print("=" * 55)

    total_windows = 0

    for summary in summaries:

        total_windows += summary["windows_processed"]

        print(
            summary["recording"],
            "| Windows:",
            summary["windows_processed"],
            "| Embeddings:",
            summary["embedding_shape"]
        )

    print("\nTotal recordings:", len(summaries))
    print("Total windows:", total_windows)
    print("Pipeline completed successfully!")