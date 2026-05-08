from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from clerk_backend_api.security.types import TokenVerificationError, VerifyTokenOptions
from clerk_backend_api.security.verifytoken import verify_token_async
from fastapi import Header, HTTPException

from credbl_ai_extract.backend.utils import env_bool

logger = logging.getLogger(__name__)
_bypass_log_once = False


@dataclass(frozen=True)
class AuthContext:
    """Identity and org scope from a verified Clerk JWT (credbl-base-token template)."""

    org_id: str | None
    user_id: str
    user_role: str | None


def _auth_bypass_enabled() -> bool:
    return env_bool("CREDBL_AUTH_BYPASS", default=False)


def _bypass_context() -> AuthContext:
    org_id = os.getenv("CREDBL_DEFAULT_ORG_ID", "").strip() or None
    user_id = os.getenv("CREDBL_DEFAULT_USER_ID", "").strip() or "dev_user"
    role = os.getenv("CREDBL_DEFAULT_USER_ROLE", "").strip() or None
    return AuthContext(org_id=org_id, user_id=user_id, user_role=role)


def _verify_options() -> VerifyTokenOptions:
    secret = os.getenv("CLERK_SECRET_KEY", "").strip()
    if not secret:
        logger.error("auth misconfiguration: CLERK_SECRET_KEY is not set")
        raise HTTPException(
            status_code=500,
            detail="Server misconfiguration: CLERK_SECRET_KEY is not set.",
        )
    audience = os.getenv("CLERK_JWT_AUDIENCE", "").strip() or None
    if not audience:
        logger.error("auth misconfiguration: CLERK_JWT_AUDIENCE is not set")
        raise HTTPException(
            status_code=500,
            detail="Server misconfiguration: CLERK_JWT_AUDIENCE is not set.",
        )
    parties_raw = os.getenv("CLERK_AUTHORIZED_PARTIES", "").strip()
    authorized_parties: list[str] | None
    if parties_raw:
        authorized_parties = [p.strip() for p in parties_raw.split(",") if p.strip()]
    else:
        authorized_parties = None
    return VerifyTokenOptions(
        secret_key=secret,
        audience=audience,
        authorized_parties=authorized_parties,
    )


def _user_id_from_payload(payload: dict) -> str | None:
    uid = payload.get("user_id") or payload.get("sub")
    if isinstance(uid, str) and uid.strip():
        return uid.strip()
    return None


def _org_id_from_payload(payload: dict) -> str | None:
    oid = payload.get("org_id")
    if oid is None:
        return None
    if isinstance(oid, str) and oid.strip():
        return oid.strip()
    return None


def _user_role_from_payload(payload: dict) -> str | None:
    role = payload.get("user_role")
    if role is None:
        return None
    if isinstance(role, str) and role.strip():
        return role.strip()
    return None


async def get_auth_context(
    authorization: str | None = Header(None, alias="Authorization"),
) -> AuthContext:
    """Verify Clerk JWT from Authorization Bearer or dev bypass."""
    global _bypass_log_once
    if _auth_bypass_enabled():
        if not _bypass_log_once:
            logger.warning(
                "CREDBL_AUTH_BYPASS is enabled; JWT verification is skipped (dev only)."
            )
            _bypass_log_once = True
        return _bypass_context()

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid Authorization header (expected Bearer token).",
        )
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Empty Bearer token.",
        )
    options = _verify_options()
    try:
        payload = await verify_token_async(token, options)
    except TokenVerificationError as exc:
        logger.info("JWT verification failed: %s", exc)
        raise HTTPException(status_code=401, detail="Invalid or expired token.") from exc

    user_id = _user_id_from_payload(payload)
    if not user_id:
        raise HTTPException(status_code=401, detail="Token missing user identity.")

    return AuthContext(
        org_id=_org_id_from_payload(payload),
        user_id=user_id,
        user_role=_user_role_from_payload(payload),
    )
