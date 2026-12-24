from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.db.dependencies import get_db
from backend.app.models import AdaptionReport
from backend.app.services.adaption_analysis import (
    generate_adaption_report,
)


router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post("/generate/{modality}/{analysis_id}")
def create_report(
    modality: str,
    analysis_id: UUID,
    db: Session = Depends(get_db),
):
    modality = modality.lower()

    if modality not in {"audio", "image"}:
        raise HTTPException(
            status_code=400,
            detail="Modality must be audio or image.",
        )

    try:
        report = generate_adaption_report(
            db=db,
            analysis_id=analysis_id,
            modality=modality,
        )

        return {
            "report_id": str(report.id),
            "analysis_id": str(analysis_id),
            "modality": report.modality,
            "model_name": report.model_name,
            "status": report.status,
            "report": report.report_content,
            "created_at": report.created_at.isoformat(),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed: {str(exc)}",
        ) from exc


@router.get("/{report_id}")
def get_report(
    report_id: UUID,
    db: Session = Depends(get_db),
):
    report = (
        db.query(AdaptionReport)
        .filter(AdaptionReport.id == report_id)
        .first()
    )

    if not report:
        raise HTTPException(
            status_code=404,
            detail="Report not found.",
        )

    return {
        "report_id": str(report.id),
        "analysis_id": str(
            report.audio_analysis_id or report.image_analysis_id
        ),
        "observation_id": str(report.observation_id),
        "modality": report.modality,
        "model_name": report.model_name,
        "status": report.status,
        "report": report.report_content,
        "error_message": report.error_message,
        "created_at": report.created_at.isoformat(),
        "updated_at": report.updated_at.isoformat(),
    }