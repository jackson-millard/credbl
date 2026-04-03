"""chat_sessions for multi-instance RAG history

Revision ID: 003_chat_sessions
Revises: 002_uploads_org
Create Date: 2026-04-02

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "003_chat_sessions"
down_revision = "002_uploads_org"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("org_id", sa.String(length=255), nullable=False),
        sa.Column("conversation_id", sa.String(length=200), nullable=False),
        sa.Column(
            "messages",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "org_id",
            "conversation_id",
            name="uq_chat_sessions_org_conversation",
        ),
    )
    op.create_index(
        "ix_chat_sessions_org_id",
        "chat_sessions",
        ["org_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_chat_sessions_org_id", table_name="chat_sessions")
    op.drop_table("chat_sessions")
