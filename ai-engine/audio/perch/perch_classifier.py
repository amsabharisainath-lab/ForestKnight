import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


class PerchV2Classifier:
    MODEL_PATH = Path("models/perch_v2_cpu")

    def __init__(self):
        print("Loading Perch v2 CPU...")

        self.model = tf.saved_model.load(str(self.MODEL_PATH))
        self.infer = self.model.signatures["serving_default"]

        self.labels = pd.read_csv(
            self.MODEL_PATH / "assets" / "labels.csv"
        ).iloc[:, 0].tolist()

        self.ebird_codes = pd.read_csv(
            self.MODEL_PATH / "assets" / "perch_v2_ebird_classes.csv"
        ).iloc[:, 0].tolist()

        assert len(self.labels) == 14795
        assert len(self.ebird_codes) == 14795

        print("Perch v2 loaded successfully!")
        print("Available classes:", len(self.labels))

    def predict(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 1:
            raise ValueError("Audio must be mono (1D waveform).")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid values.")

        if len(audio) != 160000:
            raise ValueError(
                "Perch requires exactly 160000 samples (5 seconds at 32 kHz)."
            )

        audio = np.clip(audio, -1.0, 1.0)

        outputs = self.infer(
            inputs=tf.convert_to_tensor(audio[None, :])
        )

        scores = outputs["label"].numpy()[0]
        embedding = outputs["embedding"].numpy()[0]

        top_indices = np.argsort(scores)[::-1][:10]

        predictions = []

        for index in top_indices:
            predictions.append({
                "scientific_name": self.labels[index],
                "ebird_code": self.ebird_codes[index],
                "score": float(scores[index]),
                "class_index": int(index)
            })

        return {
            "predictions": predictions,
            "scores": scores,
            "embedding": embedding
        }
