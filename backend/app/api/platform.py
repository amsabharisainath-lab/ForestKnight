"""Read-only aggregation endpoints over existing PostgreSQL tables.

Powers Overview, Species Index/Detail, Discovery Lab/Detail, Map, and Analytics
with real database records without modifying existing audio/image tables.
"""

from __future__ import annotations

from collections import Counter
from typing import Any
from urllib.parse import quote, unquote
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.core.config import IMAGE_ANNOTATED_DIR
from backend.app.db.dependencies import get_db
from backend.app.models import (
    AudioAnalysis,
    Discovery,
    ImageAnalysis,
    ImageDetection,
    ImageExpertFeedback,
    Observation,
    SpeciesDetection,
)

router = APIRouter(prefix="/platform", tags=["Platform"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def _annotated_url(analysis_id: UUID) -> str | None:
    path = IMAGE_ANNOTATED_DIR / f"{analysis_id}.jpg"
    return f"/image/annotated/{analysis_id}" if path.is_file() else None


def _is_meaningful_species(det: ImageDetection) -> bool:
    if det.detection_type in ("person", "vehicle", "non_animal", "error"):
        return False
    return det.status != "noise"


def _format_taxonomic_group(taxonomy: dict[str, Any] | None, modality: str) -> str:
    if taxonomy and isinstance(taxonomy, dict):
        cls_name = str(taxonomy.get("class") or "").strip()
        if cls_name:
            return cls_name
    return "Aves (Audio)" if modality == "Audio" else "Unclassified"


@router.get("/overview")
def get_overview(db: Session = Depends(get_db)):
    total_observations = db.query(func.count(Observation.id)).scalar() or 0
    total_audio_analyses = db.query(func.count(AudioAnalysis.id)).scalar() or 0
    total_image_analyses = db.query(func.count(ImageAnalysis.id)).scalar() or 0
    total_expert_feedback = db.query(func.count(ImageExpertFeedback.id)).scalar() or 0
    total_discoveries = db.query(func.count(Discovery.id)).scalar() or 0

    audio_species = {
        row[0]
        for row in db.query(SpeciesDetection.scientific_name)
        .filter(SpeciesDetection.is_recording_level.is_(True))
        .distinct()
        .all()
    }
    image_species = {
        row[0]
        for row in db.query(ImageDetection.scientific_name)
        .filter(
            ImageDetection.detection_type.in_(["animal", "whole_image"]),
            ImageDetection.status != "noise",
        )
        .distinct()
        .all()
    }
    unique_species = len(audio_species | image_species)

    flagged_image_detections = (
        db.query(func.count(ImageDetection.id))
        .filter(
            ImageDetection.status.in_(["unknown", "ambiguous"]),
            ImageDetection.detection_type.in_(["animal", "whole_image"]),
        )
        .scalar()
        or 0
    )

    locations = (
        db.query(Observation.location_description)
        .filter(Observation.location_description.isnot(None))
        .distinct()
        .all()
    )
    monitoring_locations = len({loc[0].strip() for loc in locations if loc[0] and loc[0].strip()})

    recent_image = (
        db.query(ImageAnalysis, Observation)
        .join(Observation, ImageAnalysis.observation_id == Observation.id)
        .order_by(ImageAnalysis.created_at.desc())
        .limit(5)
        .all()
    )
    recent_audio = (
        db.query(AudioAnalysis, Observation)
        .join(Observation, AudioAnalysis.observation_id == Observation.id)
        .order_by(AudioAnalysis.created_at.desc())
        .limit(5)
        .all()
    )

    recent_activity = []
    for analysis, obs in recent_image:
        recent_activity.append({
            "id": str(analysis.id),
            "modality": "Image",
            "filename": obs.original_filename,
            "status": analysis.status,
            "count": analysis.total_detections,
            "model_name": analysis.model_name,
            "location": obs.location_description,
            "created_at": analysis.created_at.isoformat(),
        })
    for analysis, obs in recent_audio:
        recent_activity.append({
            "id": str(analysis.id),
            "modality": "Audio",
            "filename": obs.original_filename,
            "status": analysis.status,
            "count": analysis.total_windows,
            "model_name": analysis.model_name,
            "location": obs.location_description,
            "created_at": analysis.created_at.isoformat(),
        })
    recent_activity.sort(key=lambda x: x["created_at"], reverse=True)

    return {
        "species_identified": unique_species,
        "total_observations": int(total_observations),
        "audio_analyses": int(total_audio_analyses),
        "image_analyses": int(total_image_analyses),
        "unknown_or_ambiguous": int(total_discoveries + flagged_image_detections),
        "monitoring_locations": monitoring_locations,
        "expert_feedback_count": int(total_expert_feedback),
        "recent_activity": recent_activity[:6],
    }


def _aggregate_species(db: Session) -> list[dict[str, Any]]:
    species_map: dict[str, dict[str, Any]] = {}

    img_rows = (
        db.query(ImageDetection, ImageAnalysis, Observation)
        .join(ImageAnalysis, ImageDetection.analysis_id == ImageAnalysis.id)
        .join(Observation, ImageAnalysis.observation_id == Observation.id)
        .filter(ImageAnalysis.status == "completed")
        .order_by(ImageDetection.created_at.desc())
        .all()
    )

    fb_rows = db.query(ImageExpertFeedback).all()
    fb_by_det: dict[UUID, list[ImageExpertFeedback]] = {}
    for fb in fb_rows:
        fb_by_det.setdefault(fb.detection_id, []).append(fb)

    for det, analysis, obs in img_rows:
        if not _is_meaningful_species(det):
            continue
        key = det.scientific_name.strip().lower()
        entry = species_map.get(key)
        if not entry:
            entry = {
                "id": quote(det.scientific_name, safe=""),
                "scientific_name": det.scientific_name,
                "common_name": det.common_name or det.scientific_name,
                "category": _format_taxonomic_group(det.taxonomy_json, "Image"),
                "taxonomy": det.taxonomy_json or {},
                "modalities": set(),
                "regions": set(),
                "regional_statuses": set(),
                "observation_count": 0,
                "max_raw_score": 0.0,
                "last_seen": None,
                "evidence": [],
                "expert_confirmed": False,
            }
            species_map[key] = entry

        entry["modalities"].add("Image")
        if obs.location_description:
            entry["regions"].add(obs.location_description)
        if det.regional_status:
            entry["regional_statuses"].add(det.regional_status)
        if det.common_name and entry["common_name"] == entry["scientific_name"]:
            entry["common_name"] = det.common_name
        if not entry["taxonomy"] and det.taxonomy_json:
            entry["taxonomy"] = det.taxonomy_json
            entry["category"] = _format_taxonomic_group(det.taxonomy_json, "Image")
        entry["observation_count"] += 1
        entry["max_raw_score"] = max(entry["max_raw_score"], float(det.confidence))
        if fb_by_det.get(det.id):
            entry["expert_confirmed"] = True

        ts = det.created_at.isoformat()
        if entry["last_seen"] is None or ts > entry["last_seen"]:
            entry["last_seen"] = ts

        entry["evidence"].append({
            "modality": "Image",
            "analysis_id": str(analysis.id),
            "observation_id": str(obs.id),
            "detection_id": str(det.id),
            "filename": obs.original_filename,
            "raw_score": float(det.confidence),
            "detector_confidence": det.detector_confidence,
            "status": det.status,
            "regional_status": det.regional_status,
            "location": obs.location_description,
            "annotated_image_url": _annotated_url(analysis.id),
            "explanation": det.explanation,
            "created_at": ts,
        })

    audio_rows = (
        db.query(SpeciesDetection, AudioAnalysis, Observation)
        .join(AudioAnalysis, SpeciesDetection.analysis_id == AudioAnalysis.id)
        .join(Observation, AudioAnalysis.observation_id == Observation.id)
        .filter(
            AudioAnalysis.status == "completed",
            SpeciesDetection.is_recording_level.is_(True),
        )
        .order_by(SpeciesDetection.created_at.desc())
        .all()
    )

    for det, analysis, obs in audio_rows:
        key = det.scientific_name.strip().lower()
        entry = species_map.get(key)
        if not entry:
            entry = {
                "id": quote(det.scientific_name, safe=""),
                "scientific_name": det.scientific_name,
                "common_name": det.common_name or det.scientific_name,
                "category": _format_taxonomic_group(None, "Audio"),
                "taxonomy": {},
                "modalities": set(),
                "regions": set(),
                "regional_statuses": set(),
                "observation_count": 0,
                "max_raw_score": 0.0,
                "last_seen": None,
                "evidence": [],
                "expert_confirmed": False,
            }
            species_map[key] = entry

        entry["modalities"].add("Audio")
        if obs.location_description:
            entry["regions"].add(obs.location_description)
        entry["observation_count"] += 1
        entry["max_raw_score"] = max(entry["max_raw_score"], float(det.raw_score))

        ts = det.created_at.isoformat()
        if entry["last_seen"] is None or ts > entry["last_seen"]:
            entry["last_seen"] = ts

        entry["evidence"].append({
            "modality": "Audio",
            "analysis_id": str(analysis.id),
            "observation_id": str(obs.id),
            "detection_id": str(det.id),
            "filename": obs.original_filename,
            "raw_score": float(det.raw_score),
            "detector_confidence": None,
            "status": "model_prediction",
            "regional_status": None,
            "location": obs.location_description,
            "annotated_image_url": None,
            "explanation": f"Perch v2 recording-level prediction (raw score {det.raw_score:.4f}).",
            "created_at": ts,
        })

    result = []
    for item in species_map.values():
        statuses = sorted(item["regional_statuses"])
        primary_status = (
            "expert_confirmed"
            if item["expert_confirmed"]
            else (statuses[0] if statuses else "model_prediction")
        )
        result.append({
            "id": item["id"],
            "scientific_name": item["scientific_name"],
            "common_name": item["common_name"],
            "category": item["category"],
            "taxonomy": item["taxonomy"],
            "modalities": sorted(item["modalities"]),
            "regions": sorted(item["regions"]),
            "primary_region": sorted(item["regions"])[0] if item["regions"] else "Region not recorded",
            "status": primary_status,
            "observation_count": item["observation_count"],
            "max_raw_score": round(item["max_raw_score"], 4),
            "last_seen": item["last_seen"],
            "evidence": item["evidence"][:20],
        })

    result.sort(key=lambda x: (x["observation_count"], x["max_raw_score"]), reverse=True)
    return result


@router.get("/species")
def list_species(db: Session = Depends(get_db)):
    items = _aggregate_species(db)
    return {
        "total": len(items),
        "items": items,
        "disclaimer": (
            "Species entries aggregate raw AI model outputs from PostgreSQL. "
            "Model scores are not calibrated probabilities or confirmed identifications."
        ),
    }


@router.get("/species/{species_key:path}")
def get_species_detail(species_key: str, db: Session = Depends(get_db)):
    decoded = unquote(species_key).strip().lower()
    items = _aggregate_species(db)
    for item in items:
        if item["scientific_name"].strip().lower() == decoded or item["id"].lower() == species_key.lower():
            return item
    raise HTTPException(status_code=404, detail="Species record not found.")


def _aggregate_discoveries(db: Session) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    db_discoveries = db.query(Discovery).order_by(Discovery.created_at.desc()).all()
    for d in db_discoveries:
        items.append({
            "id": str(d.id),
            "source": "discoveries",
            "cluster": f"CL-{d.cluster_id}" if d.cluster_id is not None else "Unclustered",
            "modality": "Audio",
            "title": d.title,
            "status": d.status,
            "priority": "High" if (d.anomaly_score or 0) >= 0.7 else "Medium",
            "raw_score": round(float(d.anomaly_score), 4) if d.anomaly_score is not None else None,
            "explanation": d.description or "Flagged acoustic pattern requiring review.",
            "nearest_examples": [],
            "annotated_image_url": None,
            "filename": None,
            "regional_status": None,
            "quality_flags": [],
            "created_at": d.created_at.isoformat(),
        })

    flagged_images = (
        db.query(ImageDetection, ImageAnalysis, Observation)
        .join(ImageAnalysis, ImageDetection.analysis_id == ImageAnalysis.id)
        .join(Observation, ImageAnalysis.observation_id == Observation.id)
        .filter(
            ImageAnalysis.status == "completed",
            ImageDetection.detection_type.in_(["animal", "whole_image"]),
            ImageDetection.status.in_(["unknown", "ambiguous"]),
        )
        .order_by(ImageDetection.created_at.desc())
        .all()
    )

    for det, analysis, obs in flagged_images:
        top3 = det.top3_json if isinstance(det.top3_json, list) else []
        nearest = [
            f"{c.get('common_name') or c.get('species')} ({c.get('score', 0):.2f})"
            for c in top3[:3]
            if c.get("species")
        ]
        qual = det.quality_json if isinstance(det.quality_json, dict) else {}
        flags = qual.get("flags", []) if isinstance(qual.get("flags"), list) else []
        priority = "High" if det.status == "unknown" else "Medium"

        items.append({
            "id": str(det.id),
            "source": "image_detections",
            "cluster": det.regional_status or det.status,
            "modality": "Image",
            "title": (
                f"{det.common_name} ({det.scientific_name})"
                if det.common_name
                else det.scientific_name
            ),
            "status": "Unfamiliar" if det.status == "unknown" else "Ambiguous",
            "priority": priority,
            "raw_score": round(float(det.confidence), 4),
            "explanation": det.explanation or "Detection flagged for expert review.",
            "nearest_examples": nearest,
            "annotated_image_url": _annotated_url(analysis.id),
            "filename": obs.original_filename,
            "regional_status": det.regional_status,
            "quality_flags": [str(f) for f in flags],
            "analysis_id": str(analysis.id),
            "observation_id": str(obs.id),
            "created_at": det.created_at.isoformat(),
        })

    return items


@router.get("/discoveries")
def list_discoveries(db: Session = Depends(get_db)):
    items = _aggregate_discoveries(db)
    return {
        "total": len(items),
        "items": items,
        "disclaimer": (
            "Unfamiliar or ambiguous detections indicate model uncertainty or regional mismatch, "
            "not verified new-species discoveries."
        ),
    }


@router.get("/discoveries/{discovery_id}")
def get_discovery_detail(discovery_id: str, db: Session = Depends(get_db)):
    items = _aggregate_discoveries(db)
    for item in items:
        if item["id"] == discovery_id:
            return item
    raise HTTPException(status_code=404, detail="Discovery record not found.")


@router.get("/map")
def get_map_observations(db: Session = Depends(get_db)):
    observations = (
        db.query(Observation)
        .filter(
            Observation.latitude.isnot(None),
            Observation.longitude.isnot(None),
        )
        .order_by(Observation.uploaded_at.desc())
        .all()
    )

    items = []
    for obs in observations:
        is_image = obs.file_extension.lower() in IMAGE_EXTENSIONS
        top_species = None
        if is_image:
            det = (
                db.query(ImageDetection)
                .join(ImageAnalysis, ImageDetection.analysis_id == ImageAnalysis.id)
                .filter(
                    ImageAnalysis.observation_id == obs.id,
                    ImageDetection.detection_type.in_(["animal", "whole_image"]),
                )
                .order_by(ImageDetection.confidence.desc())
                .first()
            )
            if det:
                top_species = (
                    f"{det.common_name} ({det.scientific_name})"
                    if det.common_name
                    else det.scientific_name
                )
        else:
            det = (
                db.query(SpeciesDetection)
                .join(AudioAnalysis, SpeciesDetection.analysis_id == AudioAnalysis.id)
                .filter(
                    AudioAnalysis.observation_id == obs.id,
                    SpeciesDetection.is_recording_level.is_(True),
                )
                .order_by(SpeciesDetection.raw_score.desc())
                .first()
            )
            if det:
                top_species = det.scientific_name

        items.append({
            "id": str(obs.id),
            "filename": obs.original_filename,
            "modality": "Image" if is_image else "Audio",
            "location": obs.location_description or "Recorded coordinates",
            "species": top_species or "Pending analysis",
            "latitude": obs.latitude,
            "longitude": obs.longitude,
            "status": obs.status,
            "timestamp": (obs.recorded_at or obs.uploaded_at).isoformat(),
        })

    return {
        "total": len(items),
        "items": items,
    }


@router.get("/analytics")
def get_analytics(db: Session = Depends(get_db)):
    observations = db.query(Observation).all()
    monthly_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()

    for obs in observations:
        ts = obs.recorded_at or obs.uploaded_at
        monthly_counts[ts.strftime("%Y-%m")] += 1
        modality = "Image" if obs.file_extension.lower() in IMAGE_EXTENSIONS else "Audio"
        modality_counts[modality] += 1

    monthly_series = [
        {"month": month, "observations": count}
        for month, count in sorted(monthly_counts.items())
    ]

    taxonomic_counts: Counter[str] = Counter()
    image_detections = db.query(ImageDetection).all()
    for det in image_detections:
        if not _is_meaningful_species(det):
            continue
        cls_label = _format_taxonomic_group(det.taxonomy_json, "Image")
        taxonomic_counts[cls_label] += 1

    audio_det_count = (
        db.query(func.count(SpeciesDetection.id))
        .filter(SpeciesDetection.is_recording_level.is_(True))
        .scalar()
        or 0
    )
    if audio_det_count:
        taxonomic_counts["Aves / Audio"] += int(audio_det_count)

    distribution = [
        {"name": name, "value": value}
        for name, value in taxonomic_counts.most_common()
    ]

    status_counts: Counter[str] = Counter(d.status for d in image_detections)
    flagged_count = (
        sum(
            1
            for d in image_detections
            if d.status in ("unknown", "ambiguous") and _is_meaningful_species(d)
        )
        + (db.query(func.count(Discovery.id)).scalar() or 0)
    )

    return {
        "total_observations": len(observations),
        "modality_breakdown": [
            {"name": name, "value": count}
            for name, count in modality_counts.items()
        ],
        "species_categories": len(distribution),
        "unfamiliar_patterns": flagged_count,
        "monthly_observations": monthly_series,
        "taxonomic_distribution": distribution,
        "image_detection_statuses": dict(status_counts),
        "total_image_detections": len(image_detections),
        "total_expert_feedback": db.query(func.count(ImageExpertFeedback.id)).scalar() or 0,
    }
