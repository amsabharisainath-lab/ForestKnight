"""REST API for the Forest Knight frontend and camera trap pipeline."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# The existing image app uses local `src.*` imports, so expose its folder when
# the API is launched from the repository root with `uvicorn ghost.api:app`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import _ensure_models

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "ghost" / "outputs"
app = FastAPI(title="Forest Knight API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ReviewRequest(BaseModel):
    records: list[dict[str, Any]]
    location: str = ""
    habitat: str = ""
    notes: str = ""


@app.post("/api/review-observation")
def review_observation(request: ReviewRequest) -> dict[str, str]:
    """Create a researcher-facing summary from pipeline results via Adaption."""
    if not os.getenv("ADAPTION_API_KEY"):
        raise HTTPException(503, "Adaption is not configured. Set ADAPTION_API_KEY on the backend.")
    try:
        from adaption import Adaption

        client = Adaption()
        response = client.responses.create(
            model=os.getenv("ADAPTION_MODEL", "qwen3.5-397b"),
            instructions=(
                "You assist wildlife field researchers reviewing machine-generated detections. "
                "Summarize only the supplied metadata and model results. Do not claim a species "
                "is confirmed or newly discovered. Call out uncertainty, and recommend expert "
                "verification when status is unknown or confidence is low. Keep the response concise."
            ),
            input=json.dumps(
                {
                    "location": request.location,
                    "habitat": request.habitat,
                    "researcher_notes": request.notes,
                    "detections": request.records,
                },
                ensure_ascii=False,
            ),
        )
        return {"summary": response.output_text}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Adaption review failed: {exc}") from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "forest-knight-api"}


@app.get("/api/ghost/summary")
def ghost_summary() -> dict[str, Any]:
    path = OUTPUTS / "cv_metrics.json"
    if not path.exists():
        raise HTTPException(404, "Ghost analysis outputs are missing. Run `python -m ghost.run` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _csv_rows(name: str) -> list[dict[str, Any]]:
    import csv

    path = OUTPUTS / name
    if not path.exists():
        raise HTTPException(404, f"{name} is unavailable. Run `python -m ghost.run` first.")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@app.get("/api/ghost/occupancy")
def ghost_occupancy(limit: int = 100) -> list[dict[str, Any]]:
    return _csv_rows("occupancy.csv")[: max(1, min(limit, 1000))]


@app.get("/api/ghost/losses")
def ghost_losses(limit: int = 100) -> list[dict[str, Any]]:
    return _csv_rows("losses.csv")[: max(1, min(limit, 1000))]


@app.get("/api/ghost/site-priority")
def ghost_site_priority(limit: int = 50) -> list[dict[str, Any]]:
    return _csv_rows("site_priority.csv")[: max(1, min(limit, 1000))]


@app.post("/api/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    station: str = Form(""),
    time: str = Form(""),
    region: str = Form("Western Ghats"),
) -> dict[str, Any]:
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image.")
    suffix = Path(file.filename or "observation.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
        temporary.write(await file.read())
        image_path = Path(temporary.name)
    try:
        pipeline = _ensure_models()
        records, annotated = pipeline.analyze_image(
            path=str(image_path), station=station.strip(), time=time.strip()
        )
        # The returned records are directly usable by the frontend. The pipeline
        # owns model initialization; temporary uploads are removed after inference.
        return {"records": records, "count": len(records), "region": region}
    except Exception as exc:
        raise HTTPException(500, f"Image analysis failed: {exc}") from exc
    finally:
        image_path.unlink(missing_ok=True)
