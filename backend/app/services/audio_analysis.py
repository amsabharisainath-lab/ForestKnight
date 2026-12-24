import os
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AI_ENGINE_PATH = PROJECT_ROOT / "ai-engine"

if str(AI_ENGINE_PATH) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_PATH))

# Perch runs on CPU to avoid TensorFlow GPU memory issues.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from audio.preprocessing.audio_loader import AudioLoader
from audio.perch.perch_classifier import PerchV2Classifier


class AudioAnalysisService:
    def __init__(self):
        print("Initializing ForestKnight audio analysis...")

        self.loader = AudioLoader(
            target_sr=32000,
            window_seconds=5,
            overlap_seconds=0,
        )

        self.classifier = PerchV2Classifier()

        print("ForestKnight audio analysis ready!")

    def analyze(self, file_path: str):
        processed = self.loader.process(file_path)

        window_results = []
        all_scores = []
        all_embeddings = []

        for index, window in enumerate(processed["windows"]):
            result = self.classifier.predict(window["audio"])

            all_scores.append(result["scores"])
            all_embeddings.append(result["embedding"])

            window_results.append({
                "window_index": index,
                "start_seconds": window["start_seconds"],
                "end_seconds": window["end_seconds"],
                "valid_duration_seconds": window["valid_duration_seconds"],
                "predictions": result["predictions"],
            })

        if not all_scores:
            raise ValueError("No valid audio windows were produced.")

        # Aggregate raw Perch scores across the recording.
        mean_scores = np.mean(np.stack(all_scores), axis=0)

        top_indices = np.argsort(mean_scores)[::-1][:10]

        recording_predictions = []

        for index in top_indices:
            recording_predictions.append({
                "scientific_name": self.classifier.labels[index],
                "ebird_code": self.classifier.ebird_codes[index],
                "score": float(mean_scores[index]),
                "class_index": int(index),
            })

        embeddings = np.stack(all_embeddings)

        return {
            "metadata": processed["metadata"],
            "recording_predictions": recording_predictions,
            "windows": window_results,
            "embeddings": embeddings,
        }


@lru_cache(maxsize=1)
def get_audio_analysis_service():
    return AudioAnalysisService()
