import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import (
    IMAGE_ANNOTATED_DIR,
    IMAGE_EXPERT_EMBEDDINGS_DIR,
    IMAGE_UPLOAD_DIR,
)
from backend.app.db.dependencies import get_db
from backend.app.models import (
    ImageAnalysis,
    ImageDetection,
    ImageEmbedding,
    ImageExpertFeedback,
    Observation,
)
from backend.app.schemas.image import (
    ExpertFeedbackRequest,
    ExpertFeedbackResponse,
    ExpertFeedbackSummary,
    ImageAnalysisResponse,
    ImageDetectionResponse,
    ImageHistoryItem,
    ImageHistoryResponse,
    ImageUploadResponse,
)
from backend.app.services.image_analysis import (
    MODEL_NAME,
    MODEL_VERSION,
    get_image_analysis_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/image", tags=["Image"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


def _safe_str(value: object | None, max_len: int, default: str = "") -> str:
    text = str(value).strip() if value is not None else default
    if not text:
        text = default
    return text[:max_len]


def _annotated_url_if_exists(analysis_id: UUID) -> str | None:
    path = IMAGE_ANNOTATED_DIR / f"{analysis_id}.jpg"
    if path.is_file():
        return f"/image/annotated/{analysis_id}"
    return None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _serialize_detection(
    detection: ImageDetection,
    feedback_rows: list[ImageExpertFeedback],
) -> ImageDetectionResponse:
    quality = detection.quality_json if isinstance(detection.quality_json, dict) else None
    flags = quality.get("flags", []) if quality else []
    if not isinstance(flags, list):
        flags = []

    top3 = detection.top3_json if isinstance(detection.top3_json, list) else []

    feedback_items = [
        ExpertFeedbackSummary(
            id=str(fb.id),
            detection_id=str(fb.detection_id),
            original_prediction=fb.original_prediction,
            confirmed_species=fb.confirmed_species,
            expert_note=fb.expert_note,
            embedding_saved=bool(fb.embedding_path and Path(fb.embedding_path).is_file()),
            created_at=fb.created_at,
        )
        for fb in feedback_rows
    ]

    return ImageDetectionResponse(
        id=str(detection.id),
        detection_type=detection.detection_type,
        scientific_name=detection.scientific_name,
        common_name=detection.common_name,
        global_id=detection.global_id,
        regional_status=detection.regional_status,
        status=detection.status,
        raw_score=float(detection.confidence),
        confidence=float(detection.confidence),
        detector_confidence=detection.detector_confidence,
        bbox=detection.bbox_json if isinstance(detection.bbox_json, dict) else None,
        taxonomy=detection.taxonomy_json if isinstance(detection.taxonomy_json, dict) else None,
        top3=top3,
        quality=quality,
        quality_flags=[str(f) for f in flags],
        explanation=detection.explanation,
        embedding_saved=bool(detection.embedding_path and Path(detection.embedding_path).is_file()),
        expert_feedback=feedback_items,
        created_at=detection.created_at,
    )


def _build_analysis_response(
    analysis: ImageAnalysis,
    observation: Observation,
    db: Session,
) -> ImageAnalysisResponse:
    detections = (
        db.query(ImageDetection)
        .filter(ImageDetection.analysis_id == analysis.id)
        .order_by(ImageDetection.created_at.asc())
        .all()
    )

    det_ids = [d.id for d in detections]
    feedback_by_det: dict[UUID, list[ImageExpertFeedback]] = {d_id: [] for d_id in det_ids}
    if det_ids:
        fb_rows = (
            db.query(ImageExpertFeedback)
            .filter(ImageExpertFeedback.detection_id.in_(det_ids))
            .order_by(ImageExpertFeedback.created_at.desc())
            .all()
        )
        for fb in fb_rows:
            feedback_by_det.setdefault(fb.detection_id, []).append(fb)

    return ImageAnalysisResponse(
        analysis_id=str(analysis.id),
        observation_id=str(observation.id),
        filename=observation.original_filename,
        model_name=analysis.model_name,
        model_version=analysis.model_version,
        status=analysis.status,
        total_detections=analysis.total_detections,
        error_message=analysis.error_message,
        annotated_image_url=_annotated_url_if_exists(analysis.id),
        started_at=analysis.started_at,
        completed_at=analysis.completed_at,
        created_at=analysis.created_at,
        detections=[
            _serialize_detection(det, feedback_by_det.get(det.id, []))
            for det in detections
        ],
    )


@router.post("/upload", response_model=ImageUploadResponse)
async def upload_image(
    file: UploadFile = File(...),
    location: str | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    recorded_at: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    original_filename = Path(file.filename or "image").name
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported image format. Allowed formats: "
                + ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS))
            ),
        )

    if len(original_filename) > 255:
        raise HTTPException(
            status_code=400,
            detail="Filename is too long (max 255 characters).",
        )

    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        raise HTTPException(status_code=400, detail="Latitude must be between -90 and 90.")
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=400, detail="Longitude must be between -180 and 180.")

    file_id = uuid4()
    stored_filename = f"{file_id}{extension}"
    IMAGE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = IMAGE_UPLOAD_DIR / stored_filename
    size = 0

    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Image file exceeds 50 MB limit.",
                    )
                output.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

        def _verify_image(path: Path) -> None:
            with Image.open(path) as im:
                im.verify()

        try:
            await run_in_threadpool(_verify_image, destination)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupted image file: {exc}",
            ) from exc

        observation = Observation(
            id=file_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            storage_path=str(destination.resolve()),
            content_type=file.content_type,
            file_extension=extension,
            file_size_bytes=size,
            location_description=location.strip() if location and location.strip() else None,
            latitude=latitude,
            longitude=longitude,
            recorded_at=_parse_iso_datetime(recorded_at),
            status="uploaded",
        )

        db.add(observation)
        db.commit()
        db.refresh(observation)

        return ImageUploadResponse(
            message="Image uploaded and recorded successfully",
            file_id=str(observation.id),
            filename=observation.original_filename,
            content_type=observation.content_type,
            file_extension=observation.file_extension,
            size_bytes=observation.file_size_bytes,
            status=observation.status,
            uploaded_at=observation.uploaded_at,
        )

    except HTTPException:
        db.rollback()
        destination.unlink(missing_ok=True)
        raise

    except Exception as exc:
        logger.exception("Image upload failed: %s", exc)
        db.rollback()
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Image upload or database operation failed.",
        )

    finally:
        await file.close()


@router.post("/analyze/{file_id}", response_model=ImageAnalysisResponse)
async def analyze_image(
    file_id: str,
    db: Session = Depends(get_db),
):
    try:
        observation_id = UUID(file_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image observation ID.")

    observation = (
        db.query(Observation)
        .filter(Observation.id == observation_id)
        .first()
    )
    if observation is None:
        raise HTTPException(status_code=404, detail="Image observation not found.")

    if observation.file_extension.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Observation {file_id} is not a supported image ({observation.file_extension}).",
        )

    image_path = Path(observation.storage_path)
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Stored image file is missing.")

    analysis = ImageAnalysis(
        observation_id=observation.id,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        status="running",
        started_at=datetime.now(timezone.utc),
    )

    db.add(analysis)
    observation.status = "processing"
    db.commit()
    db.refresh(analysis)

    station = observation.location_description or ""
    obs_time = observation.recorded_at.isoformat() if observation.recorded_at else ""

    try:
        service = get_image_analysis_service()
        result = await run_in_threadpool(
            service.analyze,
            str(image_path),
            str(analysis.id),
            station,
            obs_time,
        )

        records = result["records"]

        for idx, rec in enumerate(records):
            det_type = _safe_str(rec.get("detection_type"), 30, default="animal")
            sci_name = _safe_str(
                rec.get("scientific_name") or rec.get("species"),
                255,
                default="unknown",
            )
            raw_common = rec.get("common_name")
            common_name = _safe_str(raw_common, 255) if raw_common else None
            global_id = _safe_str(rec.get("global_id"), 255) if rec.get("global_id") else None
            regional_status = (
                _safe_str(rec.get("regional_status"), 100)
                if rec.get("regional_status")
                else None
            )
            status_val = _safe_str(rec.get("status"), 30, default="unknown")

            quality = rec.get("quality") if isinstance(rec.get("quality"), dict) else None
            det_conf = rec.get("detector_confidence")
            if det_conf is None and quality and "det_confidence" in quality:
                det_conf = quality["det_confidence"]

            detection = ImageDetection(
                analysis_id=analysis.id,
                detection_type=det_type,
                scientific_name=sci_name,
                common_name=common_name,
                global_id=global_id,
                regional_status=regional_status,
                status=status_val,
                confidence=float(rec.get("confidence", 0.0) or 0.0),
                detector_confidence=float(det_conf) if det_conf is not None else None,
                class_index=idx,
                bbox_json=rec.get("bbox") if isinstance(rec.get("bbox"), dict) else None,
                taxonomy_json=rec.get("taxonomy") if isinstance(rec.get("taxonomy"), dict) else None,
                top3_json=rec.get("top3") if isinstance(rec.get("top3"), list) else None,
                quality_json=quality,
                embedding_path=rec.get("embedding_path") or None,
                explanation=rec.get("explanation") or None,
            )
            db.add(detection)
            db.flush()

            emb_path = rec.get("embedding_path")
            emb_dim = rec.get("embedding_dimension")
            if emb_path and emb_dim is not None:
                db.add(
                    ImageEmbedding(
                        analysis_id=analysis.id,
                        detection_id=detection.id,
                        model_name="BioCLIP 2",
                        model_version="hf-hub:imageomics/bioclip-2",
                        embedding_path=emb_path,
                        embedding_dimension=int(emb_dim),
                    )
                )

        analysis.status = "completed"
        analysis.total_detections = len(records)
        analysis.completed_at = datetime.now(timezone.utc)
        observation.status = "analyzed"

        db.commit()
        db.refresh(analysis)

        return _build_analysis_response(analysis, observation, db)

    except (ValueError, FileNotFoundError) as error:
        logger.warning("Image analysis validation error for %s: %s", file_id, error)
        db.rollback()

        failed_analysis = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis.id).first()
        failed_obs = db.query(Observation).filter(Observation.id == observation.id).first()
        if failed_analysis:
            failed_analysis.status = "failed"
            failed_analysis.error_message = str(error)
            failed_analysis.completed_at = datetime.now(timezone.utc)
        if failed_obs:
            failed_obs.status = "analysis_failed"
        db.commit()

        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Image analysis failed for observation %s", file_id)
        db.rollback()

        failed_analysis = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis.id).first()
        failed_obs = db.query(Observation).filter(Observation.id == observation.id).first()
        if failed_analysis:
            failed_analysis.status = "failed"
            failed_analysis.error_message = "Image analysis failed."
            failed_analysis.completed_at = datetime.now(timezone.utc)
        if failed_obs:
            failed_obs.status = "analysis_failed"
        db.commit()

        raise HTTPException(status_code=500, detail="Image analysis failed.")


@router.get("/results/{analysis_id}", response_model=ImageAnalysisResponse)
def get_image_results(
    analysis_id: str,
    db: Session = Depends(get_db),
):
    try:
        parsed_id = UUID(analysis_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid analysis ID.")

    row = (
        db.query(ImageAnalysis, Observation)
        .join(Observation, ImageAnalysis.observation_id == Observation.id)
        .filter(ImageAnalysis.id == parsed_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Image analysis not found.")

    analysis, observation = row
    return _build_analysis_response(analysis, observation, db)


@router.get("/annotated/{analysis_id}")
def get_annotated_image(
    analysis_id: str,
    db: Session = Depends(get_db),
):
    try:
        parsed_id = UUID(analysis_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid analysis ID.")

    exists = db.query(ImageAnalysis.id).filter(ImageAnalysis.id == parsed_id).first()
    if exists is None:
        raise HTTPException(status_code=404, detail="Image analysis not found.")

    path = IMAGE_ANNOTATED_DIR / f"{parsed_id}.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated image not available.")

    return FileResponse(path, media_type="image/jpeg", filename=f"{parsed_id}_annotated.jpg")


@router.get("/history", response_model=ImageHistoryResponse)
def get_image_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    total = db.query(func.count(ImageAnalysis.id)).scalar() or 0

    rows = (
        db.query(ImageAnalysis, Observation)
        .join(Observation, ImageAnalysis.observation_id == Observation.id)
        .order_by(ImageAnalysis.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    analysis_ids = [analysis.id for analysis, _ in rows]
    det_by_analysis: dict[UUID, list[ImageDetection]] = {a_id: [] for a_id in analysis_ids}
    if analysis_ids:
        dets = (
            db.query(ImageDetection)
            .filter(ImageDetection.analysis_id.in_(analysis_ids))
            .order_by(ImageDetection.confidence.desc())
            .all()
        )
        for det in dets:
            det_by_analysis.setdefault(det.analysis_id, []).append(det)

    items: list[ImageHistoryItem] = []
    for analysis, obs in rows:
        dets = det_by_analysis.get(analysis.id, [])
        status_counts: dict[str, int] = {}
        for det in dets:
            status_counts[det.status] = status_counts.get(det.status, 0) + 1

        preferred = [d for d in dets if d.detection_type in ("animal", "whole_image")]
        top_det = preferred[0] if preferred else (dets[0] if dets else None)
        top_species = None
        if top_det:
            top_species = (
                f"{top_det.common_name} ({top_det.scientific_name})"
                if top_det.common_name
                else top_det.scientific_name
            )

        items.append(
            ImageHistoryItem(
                analysis_id=str(analysis.id),
                observation_id=str(obs.id),
                filename=obs.original_filename,
                model_name=analysis.model_name,
                model_version=analysis.model_version,
                status=analysis.status,
                total_detections=analysis.total_detections,
                top_species=top_species,
                statuses=status_counts,
                annotated_image_url=_annotated_url_if_exists(analysis.id),
                location_description=obs.location_description,
                latitude=obs.latitude,
                longitude=obs.longitude,
                recorded_at=obs.recorded_at,
                uploaded_at=obs.uploaded_at,
                created_at=analysis.created_at,
                completed_at=analysis.completed_at,
            )
        )

    return ImageHistoryResponse(
        total=int(total),
        limit=limit,
        offset=offset,
        items=items,
    )


@router.post("/feedback/{detection_id}", response_model=ExpertFeedbackResponse)
async def submit_expert_feedback(
    detection_id: str,
    payload: ExpertFeedbackRequest,
    db: Session = Depends(get_db),
):
    try:
        parsed_id = UUID(detection_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid detection ID.")

    detection = (
        db.query(ImageDetection)
        .filter(ImageDetection.id == parsed_id)
        .first()
    )
    if detection is None:
        raise HTTPException(status_code=404, detail="Image detection not found.")

    confirmed_species = payload.confirmed_species.strip()
    if not confirmed_species:
        raise HTTPException(status_code=400, detail="Confirmed species name cannot be empty.")

    original_prediction = (
        f"{detection.common_name} ({detection.scientific_name})"
        if detection.common_name
        else detection.scientific_name
    )

    feedback_id = uuid4()
    saved_embedding_path: str | None = None

    source_emb_path: Path | None = None
    if detection.embedding_path:
        candidate = Path(detection.embedding_path)
        if candidate.is_file():
            source_emb_path = candidate

    if source_emb_path is None:
        emb_row = (
            db.query(ImageEmbedding)
            .filter(ImageEmbedding.detection_id == detection.id)
            .order_by(ImageEmbedding.created_at.desc())
            .first()
        )
        if emb_row and emb_row.embedding_path:
            candidate = Path(emb_row.embedding_path)
            if candidate.is_file():
                source_emb_path = candidate

    if source_emb_path is not None:
        try:
            embedding = np.load(source_emb_path).astype(np.float32).reshape(-1)
            IMAGE_EXPERT_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
            expert_emb_path = IMAGE_EXPERT_EMBEDDINGS_DIR / f"expert_{feedback_id}.npy"
            np.save(expert_emb_path, embedding)
            saved_embedding_path = str(expert_emb_path.resolve())
        except (OSError, ValueError) as exc:
            logger.exception("Failed to persist expert embedding for detection %s", detection_id)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save BioCLIP embedding for expert feedback: {exc}",
            ) from exc

    feedback = ImageExpertFeedback(
        id=feedback_id,
        detection_id=detection.id,
        original_prediction=_safe_str(original_prediction, 255, default="unknown"),
        confirmed_species=_safe_str(confirmed_species, 255),
        expert_note=payload.expert_note.strip() if payload.expert_note and payload.expert_note.strip() else None,
        embedding_path=saved_embedding_path,
    )

    try:
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
    except Exception:
        db.rollback()
        if saved_embedding_path:
            Path(saved_embedding_path).unlink(missing_ok=True)
        logger.exception("Failed to store expert feedback for detection %s", detection_id)
        raise HTTPException(status_code=500, detail="Failed to store expert feedback.")

    refreshed = False
    if saved_embedding_path:
        try:
            service = get_image_analysis_service()
            await run_in_threadpool(service.refresh_expert_memory)
            refreshed = True
        except Exception:
            logger.exception("Expert feedback saved, but cache refresh failed.")

    message = (
        "Expert feedback saved and added to expert memory."
        if saved_embedding_path
        else "Expert feedback saved (no BioCLIP embedding available for this detection)."
    )

    return ExpertFeedbackResponse(
        message=message,
        feedback_id=str(feedback.id),
        detection_id=str(feedback.detection_id),
        original_prediction=feedback.original_prediction,
        confirmed_species=feedback.confirmed_species,
        expert_note=feedback.expert_note,
        embedding_saved=bool(saved_embedding_path),
        expert_memory_refreshed=refreshed,
        created_at=feedback.created_at,
    )
