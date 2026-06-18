"""properties table and upload address resolution columns

Revision ID: 006_properties_resolution
Revises: 005_upload_property
Create Date: 2026-06-11

"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "006_properties_resolution"
down_revision = "005_upload_property"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "properties",
        sa.Column("property_id", sa.String(length=32), primary_key=True),
        sa.Column("org_id", sa.String(length=255), nullable=False),
        sa.Column("address_key", sa.String(length=512), nullable=False),
        sa.Column("canonical_address", sa.Text(), nullable=False),
        sa.Column("city", sa.String(length=120), nullable=True),
        sa.Column("state", sa.String(length=32), nullable=True),
        sa.Column("zip", sa.String(length=32), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("resolver", sa.String(length=64), nullable=False),
        sa.Column(
            "resolution_status",
            sa.String(length=32),
            nullable=False,
            server_default="resolved",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("org_id", "address_key", name="uq_properties_org_address_key"),
    )
    op.create_index("ix_properties_org_id", "properties", ["org_id"])

    op.add_column("uploads", sa.Column("property_id", sa.String(length=32), nullable=True))
    op.add_column("uploads", sa.Column("resolved_canonical_address", sa.Text(), nullable=True))
    op.add_column("uploads", sa.Column("address_key", sa.String(length=512), nullable=True))
    op.add_column("uploads", sa.Column("latitude", sa.Float(), nullable=True))
    op.add_column("uploads", sa.Column("longitude", sa.Float(), nullable=True))
    op.add_column(
        "uploads",
        sa.Column("property_resolution_status", sa.String(length=32), nullable=True),
    )
    op.add_column("uploads", sa.Column("property_resolver", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("uploads", "property_resolver")
    op.drop_column("uploads", "property_resolution_status")
    op.drop_column("uploads", "longitude")
    op.drop_column("uploads", "latitude")
    op.drop_column("uploads", "address_key")
    op.drop_column("uploads", "resolved_canonical_address")
    op.drop_column("uploads", "property_id")
    op.drop_index("ix_properties_org_id", table_name="properties")
    op.drop_table("properties")
