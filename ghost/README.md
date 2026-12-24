# Beyond the Canopy (Image & Ghost Population Module)

Standalone wildlife camera-trap image analysis + offline multi-season occupancy module for **OOTY HACKS 2026 — Mission 02: Beyond the Canopy**.

## 1. Setup
```bash
pip install -r requirements.txt
```
*(In Google Colab on PyTorch 2.6+, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` is set automatically in `member2_image/__init__.py`.)*

## 2. Python API & Input
```python
from member2_image import analyze_image

records = analyze_image(
    path="path/to/camera_trap.jpg",
    station="CAM-04",          # optional (str or None)
    time="2026-10-14 06:30:00" # optional (str or None)
)
```

## 3. Real Example Output
```json
[
  {
    "file": "african_wildlife_sample.jpg",
    "station": "CAM-04",
    "time": "2026-10-14 06:30:00",
    "species": "unexpected here, needs review",
    "global_id": "African bush elephant (Loxodonta africana)",
    "regional_status": "unexpected here, needs review",
    "status": "unknown",
    "confidence": 0.9142,
    "taxonomy": {
      "class": "Mammalia",
      "family": "Elephantidae",
      "genus": "Loxodonta"
    },
    "top3": [
      {"species": "Loxodonta africana", "common_name": "African bush elephant", "score": 0.9142}
    ],
    "quality": {"flags": ["ok"], "is_low_quality": false},
    "elapsed_ms": 233.1
  }
]
```

## 4. FastAPI Backend Example (For Teammates)
```python
from fastapi import FastAPI, UploadFile, File, Form
import shutil, tempfile
from pathlib import Path
from member2_image import analyze_image

app = FastAPI(title="Beyond the Canopy — Member 2 API")

@app.post("/analyze-image")
async def analyze_endpoint(
    file: UploadFile = File(...),
    station: str | None = Form(None),
    time: str | None = Form(None),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    return {"records": analyze_image(tmp_path, station=station, time=time)}
```

## 5. Offline Ghost Population Add-On (`ghost/`)
```bash
python -m ghost.run
```
Outputs `occupancy.csv`, `losses.csv`, `site_priority.csv`, `cv_metrics.json`, and `cleaning_report.md` in `ghost/outputs/`.

## 6. Limitations
- Requires GPU (e.g., Colab T4) for fast MegaDetector + BioCLIP 2 inference (~230 ms/image); CPU inference is slower.
- Very small or heavily occluded animals may trigger `"no detector box"` whole-image fallback or be marked `ambiguous`.
- Unknown detections never claim a newly discovered species; they are flagged for expert review.
