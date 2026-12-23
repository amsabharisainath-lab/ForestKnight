import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pathlib import Path

from audio.perch.perch_classifier import PerchV2Classifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]

AUDIO_PATH = (
    PROJECT_ROOT
    / "datasets/raw/birdclef2024/samples/train_audio/asikoe2/XC179229.ogg"
)

print("Loading audio...")
audio, sr = sf.read(AUDIO_PATH, dtype="float32", always_2d=True)
audio = audio.mean(axis=1)

if sr != 32000:
    audio = resample_poly(audio, 32000, sr).astype(np.float32)

audio = audio[:160000]

if len(audio) < 160000:
    audio = np.pad(audio, (0, 160000 - len(audio)))

print("Audio shape:", audio.shape)

classifier = PerchV2Classifier()

print("\nRunning Perch prediction...")
result = classifier.predict(audio)

print("\nTOP 10 SPECIES")
for prediction in result["predictions"]:
    print(
        prediction["scientific_name"],
        "|",
        prediction["ebird_code"],
        "|",
        prediction["score"]
    )

print("\nEmbedding shape:", result["embedding"].shape)
print("Score vector shape:", result["scores"].shape)
print("Scores finite:", np.isfinite(result["scores"]).all())
print("Embedding finite:", np.isfinite(result["embedding"]).all())

print("\nCLASSIFIER TEST COMPLETE!")
