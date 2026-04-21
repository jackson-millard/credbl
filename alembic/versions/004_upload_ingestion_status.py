"""upload ingestion status and error fields

Revision ID: 004_upload_ingestion
Revises: 003_chat_sessions
Create Date: 2026-04-21

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "004_upload_ingestion"
down_revision = "003_chat_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "uploads",
        sa.Column(
            "ingestion_status",
            sa.String(length=32),
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column("uploads", sa.Column("ingestion_error", sa.Text(), nullable=True))
    op.add_column(
        "uploads",
        sa.Column("ingestion_error_code", sa.String(length=64), nullable=True),
    )
    op.execute(sa.text("UPDATE uploads SET ingestion_status = 'completed'"))
    op.alter_column("uploads", "ingestion_status", server_default=None)


def downgrade() -> None:
    op.drop_column("uploads", "ingestion_error_code")
    op.drop_column("uploads", "ingestion_error")
    op.drop_column("uploads", "ingestion_status")
