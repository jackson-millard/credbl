"""Postgres duplicate upload lookup by org + content SHA-256."""

from __future__ import annotations

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from credbl_ai_extract.backend.db.models import TenantUpload


class UploadDuplicateHint(BaseModel):
    """Whether this file content was already recorded for the org."""

    upload_id: str | None = None
    ingestion_status: str | None = None
    blocking: bool = False
    detail: str | None = None


async def lookup_upload_duplicate(
    session: AsyncSession,
    *,
    org_id: str,
    content_sha256: str,
) -> UploadDuplicateHint | None:
    """Return duplicate hint when org already has a row for this content hash."""
    result = await session.execute(
        select(TenantUpload).where(
            TenantUpload.org_id == org_id,
            TenantUpload.content_sha256 == content_sha256,
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        return None

    status = row.ingestion_status
    upload_id = str(row.id)
    if status == "completed":
        return UploadDuplicateHint(
            upload_id=upload_id,
            ingestion_status=status,
            blocking=True,
            detail="This file was already uploaded (same content).",
        )
    if status == "pending":
        return UploadDuplicateHint(
            upload_id=upload_id,
            ingestion_status=status,
            blocking=True,
            detail="This file is already being processed. Check back shortly.",
        )
    if status == "failed":
        return UploadDuplicateHint(
            upload_id=upload_id,
            ingestion_status=status,
            blocking=False,
            detail="A previous upload of this file failed. You can confirm to retry.",
        )
    return UploadDuplicateHint(
        upload_id=upload_id,
        ingestion_status=status,
        blocking=False,
        detail=f"Existing upload has status {status!r}.",
    )
