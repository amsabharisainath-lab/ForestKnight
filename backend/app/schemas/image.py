from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ImageUploadResponse(BaseModel):
    message: str
    file_id: str
    filename: str
    content_type: str | None = None
    file_extension: str
    size_bytes: int
    status: str
    uploaded_at: datetime


class BoundingBoxSchema(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int
    image_width: int
    image_height: int


class TopPredictionSchema(BaseModel):
    species: str
    common_name: str | None = None
    genus: str | None = None
    family: str | None = None
    class_name: str | None = Field(default=None, alias="class")
    kingdom: str | None = None
    score: float

    model_config = {"populate_by_name": True}


class ExpertFeedbackSummary(BaseModel):
    id: str
    detection_id: str
    original_prediction: str
    confirmed_species: str
    expert_note: str | None = None
    embedding_saved: bool
    created_at: datetime


class ImageDetectionResponse(BaseModel):
    id: str
    detection_type: str
    scientific_name: str
    common_name: str | None = None
    global_id: str | None = None
    regional_status: str | None = None
    status: str
    raw_score: float = Field(
        description="Raw model score (BioCLIP similarity/score or detector confidence). Not a calibrated probability."
    )
    confidence: float = Field(
        description="Raw model score stored by the pipeline. Do not interpret as a calibrated probability."
    )
    detector_confidence: float | None = None
    bbox: BoundingBoxSchema | dict[str, Any] | None = None
    taxonomy: dict[str, Any] | None = None
    top3: list[dict[str, Any]] = Field(default_factory=list)
    quality: dict[str, Any] | None = None
    quality_flags: list[str] = Field(default_factory=list)
    explanation: str | None = None
    embedding_saved: bool = False
    expert_feedback: list[ExpertFeedbackSummary] = Field(default_factory=list)
    created_at: datetime


class ImageAnalysisResponse(BaseModel):
    analysis_id: str
    observation_id: str
    filename: str
    model_name: str
    model_version: str | None = None
    status: str
    total_detections: int
    error_message: str | None = None
    annotated_image_url: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    detections: list[ImageDetectionResponse] = Field(default_factory=list)
    disclaimer: str = (
        "Model scores are raw similarity/ranking outputs, not calibrated probabilities "
        "or scientifically confirmed species identifications. Review low-quality or "
        "out-of-region detections with an expert."
    )


class ImageHistoryItem(BaseModel):
    analysis_id: str
    observation_id: str
    filename: str
    model_name: str
    model_version: str | None = None
    status: str
    total_detections: int
    top_species: str | None = None
    statuses: dict[str, int] = Field(default_factory=dict)
    annotated_image_url: str | None = None
    location_description: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    recorded_at: datetime | None = None
    uploaded_at: datetime | None = None
    created_at: datetime
    completed_at: datetime | None = None


class ImageHistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ImageHistoryItem]


class ExpertFeedbackRequest(BaseModel):
    confirmed_species: str = Field(..., min_length=1, max_length=255)
    expert_note: str | None = Field(default=None, max_length=2000)


class ExpertFeedbackResponse(BaseModel):
    message: str
    feedback_id: str
    detection_id: str
    original_prediction: str
    confirmed_species: str
    expert_note: str | None = None
    embedding_saved: bool
    expert_memory_refreshed: bool
    created_at: datetime
