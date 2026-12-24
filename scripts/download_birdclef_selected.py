import pandas as pd
import requests
from pathlib import Path
from urllib.parse import quote
import time

manifest = Path("datasets/processed/birdclef_selected_recordings.csv")
base_dir = Path("datasets/raw/birdclef2024/samples/train_audio")

df = pd.read_csv(manifest)
session = requests.Session()
session.headers.update({"User-Agent": "ForestKnight/1.0 research project"})

downloaded = 0
skipped = 0
failed = []

for _, row in df.iterrows():
    relative_path = Path(row["filename"])
    destination = base_dir / relative_path

    if destination.exists() and destination.stat().st_size > 0:
        skipped += 1
        continue

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = str(row["url"]).rstrip("/") + "/download"

    try:
        response = session.get(url, timeout=60)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type or len(response.content) < 1024:
            raise ValueError("Response does not look like an audio file")

        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(response.content)
        temporary.replace(destination)

        downloaded += 1
        print(f"DOWNLOADED: {relative_path}")
        time.sleep(0.5)

    except Exception as exc:
        failed.append((str(relative_path), str(exc)))
        print(f"FAILED: {relative_path} -> {exc}")

print("\nDOWNLOAD SUMMARY")
print("Downloaded:", downloaded)
print("Already present:", skipped)
print("Failed:", len(failed))

if failed:
    pd.DataFrame(failed, columns=["filename", "error"]).to_csv(
        "datasets/processed/birdclef_download_failures.csv",
        index=False
    )
    print("Failure report saved.")
