from pathlib import Path
from uuid import UUID, uuid4
from datetime import datetime, timezone

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
    Depends,
)
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import UPLOAD_DIR
from backend.app.db.dependencies import get_db
from backend.app.models.observation import Observation
from backend.app.models.audio_analysis import AudioAnalysis
from backend.app.models.species_detection import SpeciesDetection
from backend.app.services.audio_analysis import get_audio_analysis_service

router = APIRouter(prefix="/audio", tags=["Audio"])

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
MAX_FILE_SIZE = 100 * 1024 * 1024
MODEL_NAME = "Perch v2"


@router.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    original_filename = Path(file.filename or "audio").name
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format.",
        )

    if len(original_filename) > 255:
        raise HTTPException(
            status_code=400,
            detail="Filename is too long.",
        )

    file_id = uuid4()
    stored_filename = f"{file_id}{extension}"
    destination = UPLOAD_DIR / stored_filename

    size = 0

    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Audio file exceeds 100 MB.",
                    )

                output.write(chunk)

        observation = Observation(
            id=file_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            storage_path=str(destination.resolve()),
            content_type=file.content_type,
            file_extension=extension,
            file_size_bytes=size,
            status="uploaded",
        )

        db.add(observation)
        db.commit()
        db.refresh(observation)

        return {
            "message": "Audio uploaded and recorded successfully",
            "file_id": str(observation.id),
            "filename": observation.original_filename,
            "size_bytes": observation.file_size_bytes,
            "status": observation.status,
        }

    except HTTPException:
        db.rollback()
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Audio upload or database operation failed.",
        )

    finally:
        await file.close()


@router.post("/analyze/{file_id}")
async def analyze_audio(
    file_id: str,
    db: Session = Depends(get_db),
):
    try:
        observation_id = UUID(file_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid recording ID.",
        )

    observation = (
        db.query(Observation)
        .filter(Observation.id == observation_id)
        .first()
    )

    if observation is None:
        raise HTTPException(
            status_code=404,
            detail="Audio recording not found.",
        )

    audio_path = Path(observation.storage_path)

    if not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Stored audio file is missing.",
        )

    analysis = AudioAnalysis(
        observation_id=observation.id,
        model_name=MODEL_NAME,
        status="running",
        started_at=datetime.now(timezone.utc),
    )

    db.add(analysis)
    observation.status = "processing"
    db.commit()
    db.refresh(analysis)

    try:
        service = get_audio_analysis_service()

        result = await run_in_threadpool(
            service.analyze,
            str(audio_path),
        )

        predictions = result["recording_predictions"]
        metadata = result["metadata"]

        for prediction in predictions:
            detection = SpeciesDetection(
                analysis_id=analysis.id,
                scientific_name=prediction["scientific_name"],
                model_name=MODEL_NAME,
                class_index=prediction["class_index"],
                raw_score=prediction["score"],
                is_recording_level=True,
            )
            db.add(detection)

        analysis.status = "completed"
        analysis.total_windows = len(result["windows"])
        analysis.completed_at = datetime.now(timezone.utc)

        observation.duration_seconds = metadata.get("duration_seconds")
        observation.sample_rate = metadata.get("sample_rate")
        observation.channels = metadata.get("channels")
        observation.status = "analyzed"

        db.commit()

    except (ValueError, FileNotFoundError) as error:
        db.rollback()

        analysis.status = "failed"
        analysis.error_message = str(error)
        analysis.completed_at = datetime.now(timezone.utc)
        observation.status = "analysis_failed"

        db.commit()

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        db.rollback()

        analysis.status = "failed"
        analysis.error_message = "Audio analysis failed."
        analysis.completed_at = datetime.now(timezone.utc)
        observation.status = "analysis_failed"

        db.commit()

        raise HTTPException(
            status_code=500,
            detail="Audio analysis failed.",
        )

    species_history = []

    for prediction in predictions:
        scientific_name = prediction["scientific_name"]

        previous_rows = (
            db.query(
                SpeciesDetection,
                AudioAnalysis,
                Observation,
            )
            .join(
                AudioAnalysis,
                SpeciesDetection.analysis_id == AudioAnalysis.id,
            )
            .join(
                Observation,
                AudioAnalysis.observation_id == Observation.id,
            )
            .filter(
                SpeciesDetection.scientific_name == scientific_name,
                SpeciesDetection.is_recording_level.is_(True),
                AudioAnalysis.status == "completed",
                AudioAnalysis.id != analysis.id,
                Observation.id != observation.id,
            )
            .order_by(
                func.coalesce(
                    Observation.recorded_at,
                    Observation.uploaded_at,
                ).desc()
            )
            .all()
        )

        previous_recordings = []

        for previous_detection, previous_analysis, previous_observation in previous_rows:
            timestamp = (
                previous_observation.recorded_at
                or previous_observation.uploaded_at
            )

            previous_recordings.append({
                "recording_id": str(previous_observation.id),
                "filename": previous_observation.original_filename,
                "recorded_at": timestamp.isoformat(),
                "timestamp_source": (
                    "recorded_at"
                    if previous_observation.recorded_at
                    else "uploaded_at"
                ),
                "location": previous_observation.location_description,
                "latitude": previous_observation.latitude,
                "longitude": previous_observation.longitude,
                "raw_score": previous_detection.raw_score,
            })

        species_history.append({
            "scientific_name": scientific_name,
            "raw_score": prediction["score"],
            "previously_recorded": bool(previous_recordings),
            "first_recorded": not bool(previous_recordings),
            "previous_recordings": previous_recordings,
        })

    return {
        "status": "analysis_completed",
        "recording_id": str(observation.id),
        "analysis_id": str(analysis.id),
        "model": MODEL_NAME,
        "metadata": metadata,
        "recording_predictions": predictions,
        "species_history": species_history,
        "windows": result["windows"],
    }
