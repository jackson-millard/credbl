"""uploads: property address and name from upload form

Revision ID: 005_upload_property
Revises: 004_upload_ingestion
Create Date: 2026-05-06

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "005_upload_property"
down_revision = "004_upload_ingestion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("uploads", sa.Column("property_address", sa.Text(), nullable=True))
    op.add_column(
        "uploads",
        sa.Column("property_name", sa.String(length=200), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("uploads", "property_name")
    op.drop_column("uploads", "property_address")
