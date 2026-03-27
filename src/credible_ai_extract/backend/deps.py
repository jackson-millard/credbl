from __future__ import annotations

import os

from fastapi import Header, HTTPException


def get_tenant_id(
    x_tenant_id: str | None = Header(None, alias="X-Tenant-ID"),
) -> str:
    """Tenant scope for multi-tenant APIs. Prefer auth-derived tenant in production."""
    if x_tenant_id and x_tenant_id.strip():
        return x_tenant_id.strip()
    default = os.getenv("CREDIBLE_DEFAULT_TENANT_ID", "").strip()
    if default:
        return default
    raise HTTPException(
        status_code=400,
        detail=(
            "Missing X-Tenant-ID header. Set it per request, or set "
            "CREDIBLE_DEFAULT_TENANT_ID for single-tenant local dev."
        ),
    )
