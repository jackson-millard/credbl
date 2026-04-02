"""uploads: org_id rename, uploader, unique per org

Revision ID: 002_uploads_org
Revises: 001_create_uploads
Create Date: 2026-04-02

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "002_uploads_org"
down_revision = "001_create_uploads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("uq_uploads_tenant_sha256", "uploads", type_="unique")
    op.drop_index("ix_uploads_tenant_id", table_name="uploads")
    op.alter_column(
        "uploads",
        "tenant_id",
        new_column_name="org_id",
        existing_type=sa.String(length=255),
        existing_nullable=False,
    )
    op.create_index("ix_uploads_org_id", "uploads", ["org_id"], unique=False)
    op.create_unique_constraint(
        "uq_uploads_org_sha256",
        "uploads",
        ["org_id", "content_sha256"],
    )
    op.add_column(
        "uploads",
        sa.Column("uploaded_by_user_id", sa.String(length=255), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("uploads", "uploaded_by_user_id")
    op.drop_constraint("uq_uploads_org_sha256", "uploads", type_="unique")
    op.drop_index("ix_uploads_org_id", table_name="uploads")
    op.alter_column(
        "uploads",
        "org_id",
        new_column_name="tenant_id",
        existing_type=sa.String(length=255),
        existing_nullable=False,
    )
    op.create_index("ix_uploads_tenant_id", "uploads", ["tenant_id"], unique=False)
    op.create_unique_constraint(
        "uq_uploads_tenant_sha256",
        "uploads",
        ["tenant_id", "content_sha256"],
    )
