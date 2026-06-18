"""Thin wrapper for GET /api/properties."""

from __future__ import annotations

from credbl_ai_extract.backend.db.upload_properties_list import list_properties_from_uploads_sync

__all__ = ["list_properties_for_org_sync"]


def list_properties_for_org_sync(*, org_id: str) -> list[dict[str, str]]:
    return list_properties_from_uploads_sync(org_id=org_id)
