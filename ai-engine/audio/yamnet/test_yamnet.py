import tensorflow as tf
import tensorflow_hub as hub
import librosa
import soundfile as sf
import numpy as np

MODEL_URL = "https://tfhub.dev/google/yamnet/1"

print("Loading YAMNet...")

with tf.device("/CPU:0"):
    model = hub.load(MODEL_URL)

print("YAMNet loaded successfully!")

# Load test audio
audio, sr = sf.read("datasets/raw/test.wav")

# Convert stereo to mono if needed
if audio.ndim == 2:
    audio = audio.mean(axis=1)

# Resample to 16 kHz
audio = librosa.resample(
    audio.astype(np.float32),
    orig_sr=sr,
    target_sr=16000
)

# Normalize and prepare waveform
audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

print("Input sample rate: 16000 Hz")
print("Input duration:", len(audio) / 16000)

# Run inference on CPU
with tf.device("/CPU:0"):
    scores, embeddings, spectrogram = model(audio)

print("\nInference successful!")
print("Scores shape:", scores.shape)
print("Embeddings shape:", embeddings.shape)
print("Spectrogram shape:", spectrogram.shape)

print("\nYAMNet test completed!")
