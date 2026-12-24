from pathlib import Path
import soundfile as sf
import pandas as pd

base = Path("datasets/raw/birdclef2024/samples/train_audio")
manifest = pd.read_csv("datasets/processed/birdclef_selected_recordings.csv")

results = []

for filename in manifest["filename"]:
    path = base / filename

    try:
        info = sf.info(path)

        results.append({
            "filename": filename,
            "status": "OK",
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "duration": round(info.duration, 2),
            "frames": info.frames,
            "format": info.format,
            "subtype": info.subtype
        })

    except Exception as exc:
        results.append({
            "filename": filename,
            "status": "FAILED",
            "error": str(exc)
        })

df = pd.DataFrame(results)

output = Path("datasets/processed/audio_validation.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nAUDIO VALIDATION SUMMARY")
print("-" * 45)
print(df["status"].value_counts().to_string())

print("\nSAMPLE RATE DISTRIBUTION")
print(df["sample_rate"].value_counts().to_string())

print("\nCHANNEL DISTRIBUTION")
print(df["channels"].value_counts().to_string())

print("\nDURATION STATISTICS")
print(df["duration"].describe().round(2).to_string())

print("\nFAILED FILES")
print(df[df["status"] != "OK"].to_string(index=False))

print("\nSaved:", output)
