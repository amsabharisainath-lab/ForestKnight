import soundfile as sf
import librosa
import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
from yamnet_classifier import YAMNetClassifier

# Load audio
PROJECT_ROOT = Path(__file__).resolve().parents[3]
AUDIO_PATH = PROJECT_ROOT / "datasets" / "raw" / "test.wav"

audio, sr = sf.read(str(AUDIO_PATH))

# Convert stereo to mono
if audio.ndim == 2:
    audio = audio.mean(axis=1)

# Resample to 16 kHz
audio = librosa.resample(
    audio.astype(np.float32),
    orig_sr=sr,
    target_sr=16000
)

# Initialize classifier
classifier = YAMNetClassifier()

# Predict
result = classifier.predict(audio)

print("\nTOP 5 SOUND PREDICTIONS")

for prediction in result["predictions"]:
    print(
        f'{prediction["label"]}: '
        f'{prediction["confidence"]:.4f}'
    )

print("\nEmbedding shape:", result["embeddings"].shape)
print("Classification completed!")