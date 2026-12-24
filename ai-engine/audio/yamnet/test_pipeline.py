import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
import sys
import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "ai-engine"))

from audio.preprocessing.audio_loader import AudioLoader
from yamnet_classifier import YAMNetClassifier


DATASET_PATH = PROJECT_ROOT / "datasets/raw/birdclef2024/samples"

loader = AudioLoader(
    target_sr=32000,
    window_seconds=5,
    overlap_seconds=0
)

classifier = YAMNetClassifier()

audio_files = sorted(DATASET_PATH.rglob("*.ogg"))

for file in audio_files:

    print("\n" + "=" * 60)
    print("RECORDING:", file.name)

    result = loader.process(str(file))

    predictions_per_window = []

    for i, window in enumerate(result["windows"]):

        audio_16k = librosa.resample(
            window["audio"],
            orig_sr=32000,
            target_sr=16000
        )

        prediction = classifier.predict(audio_16k)

        predictions_per_window.append(prediction)

        print(
            f"\nWindow {i + 1}: "
            f"{window['start_seconds']:.1f}s - "
            f"{window['end_seconds']:.1f}s"
        )

        for item in prediction["predictions"][:3]:
            print(
                f"  {item['label']}: "
                f"{item['confidence']:.4f}"
            )

    print("\nWindows processed:", len(predictions_per_window))
    print("Pipeline status: SUCCESS")

print("\nALL RECORDINGS PROCESSED!")
