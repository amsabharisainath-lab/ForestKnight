import tensorflow as tf
import tensorflow_hub as hub
import pandas as pd
import numpy as np


class YAMNetClassifier:

    MODEL_URL = "https://tfhub.dev/google/yamnet/1"

    def __init__(self):

        print("Loading YAMNet model...")

        with tf.device("/CPU:0"):
            self.model = hub.load(self.MODEL_URL)

        # Load YAMNet's official 521-class mapping
        class_map_path = self.model.class_map_path().numpy().decode("utf-8")

        self.class_map = pd.read_csv(class_map_path)

        print("YAMNet loaded!")
        print("Available classes:", len(self.class_map))

    def predict(self, audio):

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 1:
            raise ValueError("Audio must be mono (1D waveform).")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid values.")

        with tf.device("/CPU:0"):
            scores, embeddings, spectrogram = self.model(audio)

        # Average predictions across all audio frames
        mean_scores = tf.reduce_mean(scores, axis=0).numpy()

        # Get top 5 predictions
        top_indices = np.argsort(mean_scores)[::-1][:5]

        predictions = []

        for index in top_indices:

            predictions.append({
                "label": self.class_map.iloc[index]["display_name"],
                "confidence": float(mean_scores[index])
            })

        return {
            "predictions": predictions,
            "embeddings": embeddings.numpy(),
            "spectrogram": spectrogram.numpy()
        }