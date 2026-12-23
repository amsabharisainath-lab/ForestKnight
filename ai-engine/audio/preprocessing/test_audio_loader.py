from audio_loader import AudioLoader

loader = AudioLoader(
    target_sr=32000,
    window_seconds=5,
    overlap_seconds=0
)

result = loader.process("datasets/raw/test.wav")

print("\nMetadata:")
print(result["metadata"])

print("\nAudio windows:")
for i, window in enumerate(result["windows"]):
    print(f"Window {i + 1}: shape={window.shape}")
