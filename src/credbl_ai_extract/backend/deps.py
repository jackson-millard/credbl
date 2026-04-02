from __future__ import annotations

import os

from fastapi import Header, HTTPException


def get_tenant_id(
    x_tenant_id: str | None = Header(None, alias="X-Tenant-ID"),
) -> str:
    """Tenant scope for multi-tenant APIs (typically Clerk org id). Prefer JWT-verified values in production."""
    if x_tenant_id and x_tenant_id.strip():
        return x_tenant_id.strip()
    default = os.getenv("CREDBL_DEFAULT_TENANT_ID", "").strip()
    if default:
        return default
    raise HTTPException(
        status_code=400,
        detail=(
            "Missing X-Tenant-ID header. Set it per request, or set "
            "CREDBL_DEFAULT_TENANT_ID for single-tenant local dev."
        ),
    )


def get_org_id(
    x_org_id: str | None = Header(None, alias="X-Org-ID"),
) -> str:
    """Active organization id (required for scoped data). Prefer JWT-verified values in production."""
    if x_org_id and x_org_id.strip():
        return x_org_id.strip()
    default = os.getenv("CREDBL_DEFAULT_ORG_ID", "").strip()
    if default:
        return default
    raise HTTPException(
        status_code=400,
        detail=(
            "Missing X-Org-ID header. Set it per request, or set CREDBL_DEFAULT_ORG_ID for local dev."
        ),
    )


def get_optional_tenant_id(
    x_tenant_id: str | None = Header(None, alias="X-Tenant-ID"),
) -> str | None:
    """Optional tenant label for audit metadata (S3); not used for access scope."""
    if x_tenant_id and x_tenant_id.strip():
        return x_tenant_id.strip()
    default = os.getenv("CREDBL_DEFAULT_TENANT_ID", "").strip()
    return default or None


def get_optional_user_id(
    x_user_id: str | None = Header(None, alias="X-User-ID"),
) -> str | None:
    """Clerk user id from the client; verify against the session JWT in production."""
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()
    return None
