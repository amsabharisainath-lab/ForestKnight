import uuid

from datetime import datetime, timezone

from sqlalchemy import String, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class ImageExpertFeedback(Base):
    __tablename__ = "image_expert_feedback"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    detection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("image_detections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    original_prediction: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    confirmed_species: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    expert_note: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    embedding_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
