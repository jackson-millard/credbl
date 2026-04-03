from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException

from credbl_ai_extract.backend.auth import AuthContext, get_auth_context


async def get_org_id(
    auth: Annotated[AuthContext, Depends(get_auth_context)],
) -> str:
    """Active organization id from verified JWT (credbl-base-token)."""
    if not auth.org_id:
        raise HTTPException(
            status_code=403,
            detail="Active organization required. Select an organization in the app.",
        )
    return auth.org_id


async def get_optional_user_id(
    auth: Annotated[AuthContext, Depends(get_auth_context)],
) -> str | None:
    """Same as JWT user id; kept for route signatures that expect optional audit id."""
    return auth.user_id
