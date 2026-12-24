import uuid

from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Float,
    Integer,
    DateTime,
    ForeignKey,
    Text,
    JSON,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class ImageDetection(Base):
    __tablename__ = "image_detections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("image_analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    detection_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="animal",
    )

    scientific_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        default="unknown",
    )

    common_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    global_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    regional_status: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="unknown",
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    detector_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    class_index: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    bbox_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    taxonomy_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    top3_json: Mapped[list | None] = mapped_column(
        JSON,
        nullable=True,
    )

    quality_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    embedding_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    explanation: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index(
            "ix_image_detection_analysis_species",
            "analysis_id",
            "scientific_name",
        ),
    )
