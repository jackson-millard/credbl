from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class TenantUpload(Base):
    """One row per PDF upload (lifecycle: pending → completed | failed), scoped by org + content hash."""

    __tablename__ = "uploads"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "content_sha256",
            name="uq_uploads_org_sha256",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    org_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    document_type: Mapped[str] = mapped_column(String(255), nullable=False)
    s3_key: Mapped[str] = mapped_column(Text, nullable=False)
    file_name: Mapped[str] = mapped_column(String(1024), nullable=False)
    property_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    property_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    uploaded_by_user_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ingestion_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
    )
    ingestion_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingestion_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class ChatSession(Base):
    """Server-side RAG chat transcript per org + client conversation id (shared across ECS tasks)."""

    __tablename__ = "chat_sessions"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "conversation_id",
            name="uq_chat_sessions_org_conversation",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    org_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    conversation_id: Mapped[str] = mapped_column(String(200), nullable=False)
    messages: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
