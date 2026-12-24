import json
import os
import re
import uuid

from sqlalchemy.orm import Session

from adaption import Adaption

from backend.app.models import (
    AdaptionReport,
    AudioAnalysis,
    SpeciesDetection,
    ImageAnalysis,
    ImageDetection,
    ImageExpertFeedback,
    Observation,
)


MODEL_NAME = "qwen3.5-397b"


REPORT_INSTRUCTIONS = """
You are the biodiversity reporting engine for ForestKnight.

Your only task is to interpret the supplied structured analysis data
and produce a clear, scientifically cautious biodiversity report.

Rules:
1. Use ONLY the information supplied in the input.
2. Never invent species, locations, dates, population sizes, or trends.
3. Clearly distinguish automated predictions from expert-confirmed IDs.
4. Expert-confirmed identifications take precedence over automated
   predictions, but preserve both when relevant.
5. Model scores are raw, uncalibrated scores. Never describe them
   as calibrated probabilities.
6. Do not claim that a species is absent just because it was not detected.
7. Explain uncertainty and limitations.
8. Do not make unsupported ecological conclusions.
9. If information is unavailable, say so.
10. Return valid JSON only. No Markdown fences or additional text.

Use this exact JSON structure:

{
  "title": "string",
  "executive_summary": "string",
  "biodiversity_overview": "string",
  "findings": [
    {
      "species": "string",
      "scientific_name": "string",
      "identification_type": "automated_prediction or expert_confirmed",
      "evidence": "string",
      "confidence_note": "string"
    }
  ],
  "ecological_interpretation": "string",
  "limitations": ["string"],
  "recommendations": ["string"]
}
"""


def _json_response(text: str) -> dict:
    """Parse JSON returned by Adaption."""

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if not match:
            raise ValueError("Adaption did not return valid JSON.")

        result = json.loads(match.group(0))

    if not isinstance(result, dict):
        raise ValueError("Adaption report must be a JSON object.")

    required = {
        "title",
        "executive_summary",
        "biodiversity_overview",
        "findings",
        "ecological_interpretation",
        "limitations",
        "recommendations",
    }

    missing = required - result.keys()

    if missing:
        raise ValueError(
            f"Adaption report is missing fields: {sorted(missing)}"
        )

    return result


def _get_observation(db: Session, observation_id: uuid.UUID):
    observation = (
        db.query(Observation)
        .filter(Observation.id == observation_id)
        .first()
    )

    if not observation:
        raise ValueError("Associated observation was not found.")

    return observation


def _build_audio_input(db: Session, analysis_id: uuid.UUID) -> dict:
    analysis = (
        db.query(AudioAnalysis)
        .filter(AudioAnalysis.id == analysis_id)
        .first()
    )

    if not analysis:
        raise ValueError("Audio analysis was not found.")

    if analysis.status != "completed":
        raise ValueError("Audio analysis is not completed.")

    observation = _get_observation(db, analysis.observation_id)

    detections = (
        db.query(SpeciesDetection)
        .filter(SpeciesDetection.analysis_id == analysis_id)
        .all()
    )

    recording_predictions = []
    window_detections = []

    for detection in detections:
        item = {
            "scientific_name": detection.scientific_name,
            "common_name": detection.common_name,
            "raw_score": detection.raw_score,
            "model_name": detection.model_name,
            "class_index": detection.class_index,
        }

        if detection.is_recording_level:
            recording_predictions.append(item)
        else:
            item.update({
                "window_index": detection.window_index,
                "start_seconds": detection.start_seconds,
                "end_seconds": detection.end_seconds,
            })
            window_detections.append(item)

    return {
        "modality": "audio",
        "analysis": {
            "model_name": analysis.model_name,
            "model_version": analysis.model_version,
            "total_windows": analysis.total_windows,
            "status": analysis.status,
        },
        "observation": {
            "filename": observation.original_filename,
            "duration_seconds": observation.duration_seconds,
            "sample_rate": observation.sample_rate,
            "channels": observation.channels,
            "location_description": observation.location_description,
            "latitude": observation.latitude,
            "longitude": observation.longitude,
            "recorded_at": (
                observation.recorded_at.isoformat()
                if observation.recorded_at else None
            ),
        },
        "recording_level_predictions": recording_predictions,
        "window_level_detections": window_detections,
    }


def _build_image_input(db: Session, analysis_id: uuid.UUID) -> dict:
    analysis = (
        db.query(ImageAnalysis)
        .filter(ImageAnalysis.id == analysis_id)
        .first()
    )

    if not analysis:
        raise ValueError("Image analysis was not found.")

    if analysis.status != "completed":
        raise ValueError("Image analysis is not completed.")

    observation = _get_observation(db, analysis.observation_id)

    detections = (
        db.query(ImageDetection)
        .filter(ImageDetection.analysis_id == analysis_id)
        .all()
    )

    detection_data = []

    for detection in detections:
        feedback_records = (
            db.query(ImageExpertFeedback)
            .filter(
                ImageExpertFeedback.detection_id == detection.id
            )
            .all()
        )

        expert_feedback = [
            {
                "original_prediction": feedback.original_prediction,
                "confirmed_species": feedback.confirmed_species,
                "expert_note": feedback.expert_note,
            }
            for feedback in feedback_records
        ]

        detection_data.append({
            "detection_type": detection.detection_type,
            "scientific_name": detection.scientific_name,
            "common_name": detection.common_name,
            "status": detection.status,
            "confidence": detection.confidence,
            "detector_confidence": detection.detector_confidence,
            "taxonomy": detection.taxonomy_json,
            "top_predictions": detection.top3_json,
            "quality": detection.quality_json,
            "explanation": detection.explanation,
            "expert_feedback": expert_feedback,
        })

    return {
        "modality": "image",
        "analysis": {
            "model_name": analysis.model_name,
            "model_version": analysis.model_version,
            "total_detections": analysis.total_detections,
            "status": analysis.status,
        },
        "observation": {
            "filename": observation.original_filename,
            "location_description": observation.location_description,
            "latitude": observation.latitude,
            "longitude": observation.longitude,
            "recorded_at": (
                observation.recorded_at.isoformat()
                if observation.recorded_at else None
            ),
        },
        "detections": detection_data,
    }


def generate_adaption_report(
    db: Session,
    analysis_id: uuid.UUID,
    modality: str,
) -> AdaptionReport:

    if modality not in {"audio", "image"}:
        raise ValueError("Modality must be 'audio' or 'image'.")

    if not os.getenv("ADAPTION_API_KEY"):
        raise RuntimeError("ADAPTION_API_KEY is missing.")

    if modality == "audio":
        input_data = _build_audio_input(db, analysis_id)
        analysis_model = input_data["analysis"]["model_name"]
        observation_id = (
            db.query(AudioAnalysis)
            .filter(AudioAnalysis.id == analysis_id)
            .first()
            .observation_id
        )
        analysis_column = "audio_analysis_id"

    else:
        input_data = _build_image_input(db, analysis_id)
        analysis_model = input_data["analysis"]["model_name"]
        observation_id = (
            db.query(ImageAnalysis)
            .filter(ImageAnalysis.id == analysis_id)
            .first()
            .observation_id
        )
        analysis_column = "image_analysis_id"

    existing_report = (
        db.query(AdaptionReport)
        .filter(
            getattr(AdaptionReport, analysis_column) == analysis_id
        )
        .first()
    )

    if existing_report and existing_report.status == "completed":
        return existing_report

    if existing_report:
        report_record = existing_report
        report_record.status = "generating"
        report_record.error_message = None
    else:
        report_record = AdaptionReport(
            observation_id=observation_id,
            audio_analysis_id=(
                analysis_id if modality == "audio" else None
            ),
            image_analysis_id=(
                analysis_id if modality == "image" else None
            ),
            modality=modality,
            model_name=MODEL_NAME,
            status="generating",
        )
        db.add(report_record)

    db.commit()
    db.refresh(report_record)

    try:
        client = Adaption()

        response = client.responses.create(
            model=MODEL_NAME,
            instructions=REPORT_INSTRUCTIONS,
            input=json.dumps(input_data, ensure_ascii=False, default=str),
            tools=[],
        )

        if response.status != "completed":
            raise RuntimeError(
                f"Adaption generation failed: {response.status}"
            )

        report_content = _json_response(response.output_text)

        report_record.report_content = report_content
        report_record.status = "completed"
        report_record.error_message = None

        db.commit()
        db.refresh(report_record)

        return report_record

    except Exception as exc:
        db.rollback()

        failed_report = (
            db.query(AdaptionReport)
            .filter(AdaptionReport.id == report_record.id)
            .first()
        )

        if failed_report:
            failed_report.status = "failed"
            failed_report.error_message = str(exc)[:2000]
            db.commit()

        raise
