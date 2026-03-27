"""create uploads table

Revision ID: 001_create_uploads
Revises:
Create Date: 2026-03-26

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "001_create_uploads"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "uploads",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=255), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("document_type", sa.String(length=255), nullable=False),
        sa.Column("s3_key", sa.Text(), nullable=False),
        sa.Column("file_name", sa.String(length=1024), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "tenant_id",
            "content_sha256",
            name="uq_uploads_tenant_sha256",
        ),
    )
    op.create_index("ix_uploads_tenant_id", "uploads", ["tenant_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_uploads_tenant_id", table_name="uploads")
    op.drop_table("uploads")
