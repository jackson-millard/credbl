from __future__ import annotations

import os
import asyncio
from unittest.mock import AsyncMock, patch

os.environ.setdefault("CREDBL_LOG_FORMAT", "console")

from credbl_ai_extract.backend.server import AskRequest, api_ask, api_properties


class _FakeResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


class _FakeSession:
    def __init__(self) -> None:
        self.execute_calls = 0

    async def execute(self, statement):  # noqa: ANN001
        self.execute_calls += 1
        if self.execute_calls == 1:
            return _FakeResult(None)  # no existing chat history
        if self.execute_calls == 2:
            return _FakeResult(None)  # no pending uploads
        return _FakeResult(None)  # upsert chat row


def test_api_ask_forwards_optional_property_scope_to_rag() -> None:
    session = _FakeSession()
    captured: dict = {}

    async def _fake_to_thread(fn, *args, **kwargs):  # noqa: ANN001
        captured["kwargs"] = kwargs
        return {"answer": "Scoped answer", "sources": []}

    async def _call() -> None:
        with (
            patch("credbl_ai_extract.backend.server.asyncio.to_thread", new=AsyncMock(side_effect=_fake_to_thread)),
            patch("credbl_ai_extract.backend.rag.answer_from_qdrant", return_value={"answer": "", "sources": []}),
        ):
            out = await api_ask(
                AskRequest(
                    prompt="What are taxes for 1551 Busse Rd?",
                    conversation_id="conv_1",
                    property_id="prop_1551",
                    property_address="1551 Busse Rd",
                ),
                org_id="org_1",
                user_id="user_1",
                session=session,
            )
        assert out.answer == "Scoped answer"

    asyncio.run(_call())
    assert captured["kwargs"]["property_id"] == "prop_1551"
    assert captured["kwargs"]["property_address"] == "1551 Busse Rd"


def test_api_properties_returns_qdrant_distinct_options() -> None:
    async def _fake_to_thread(fn, *args, **kwargs):  # noqa: ANN001
        return [
            {"property_id": "prop_7600", "property_address": "7600 n barrington rd"},
            {"property_id": "prop_1551", "property_address": "1551 busse rd"},
        ]

    async def _call() -> None:
        with patch(
            "credbl_ai_extract.backend.server.asyncio.to_thread",
            new=AsyncMock(side_effect=_fake_to_thread),
        ):
            out = await api_properties(org_id="org_1", user_id="user_1")
        assert [p.property_id for p in out] == ["prop_7600", "prop_1551"]
        assert [p.property_address for p in out] == ["7600 n barrington rd", "1551 busse rd"]

    asyncio.run(_call())
