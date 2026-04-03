from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from credbl_ai_extract.backend.auth import AuthContext, get_auth_context
from credbl_ai_extract.backend.deps import get_org_id


def test_get_auth_context_missing_bearer_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDBL_AUTH_BYPASS", raising=False)

    async def _call() -> None:
        await get_auth_context(authorization=None)

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(_call())
    assert exc_info.value.status_code == 401


def test_get_auth_context_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDBL_AUTH_BYPASS", "true")
    monkeypatch.setenv("CREDBL_DEFAULT_ORG_ID", "org_test")
    monkeypatch.setenv("CREDBL_DEFAULT_USER_ID", "user_test")

    async def _call() -> AuthContext:
        return await get_auth_context(authorization=None)

    ctx = asyncio.run(_call())
    assert ctx.org_id == "org_test"
    assert ctx.user_id == "user_test"


def test_get_org_id_requires_org() -> None:
    async def _call() -> None:
        await get_org_id(AuthContext(org_id=None, user_id="user_1", user_role=None))

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(_call())
    assert exc_info.value.status_code == 403


def test_get_org_id_ok() -> None:
    async def _call() -> str:
        return await get_org_id(
            AuthContext(org_id="org_1", user_id="user_1", user_role="org:admin"),
        )

    assert asyncio.run(_call()) == "org_1"
