import uuid

from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Float,
    Integer,
    DateTime,
    ForeignKey,
    Boolean,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class SpeciesDetection(Base):
    __tablename__ = "species_detections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("audio_analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    scientific_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )

    common_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    class_index: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    raw_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    # Audio window information
    window_index: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    start_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    end_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    is_recording_level: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index(
            "ix_species_detection_analysis_species",
            "analysis_id",
            "scientific_name",
        ),
    )
