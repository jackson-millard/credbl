from __future__ import annotations

import asyncio

from credbl_ai_extract.backend.upload_duplicate import (
    UploadDuplicateHint,
    lookup_upload_duplicate,
)


class _FakeRow:
    def __init__(self, *, id: str, ingestion_status: str) -> None:
        self.id = id
        self.ingestion_status = ingestion_status


class _FakeResult:
    def __init__(self, row: _FakeRow | None) -> None:
        self._row = row

    def scalar_one_or_none(self) -> _FakeRow | None:
        return self._row


class _FakeSession:
    def __init__(self, row: _FakeRow | None) -> None:
        self._row = row

    async def execute(self, _stmt: object) -> _FakeResult:
        return _FakeResult(self._row)


def test_lookup_upload_duplicate_none() -> None:
    hint = asyncio.run(
        lookup_upload_duplicate(
            _FakeSession(None),
            org_id="org_1",
            content_sha256="abc",
        )
    )
    assert hint is None


def test_lookup_upload_duplicate_completed_blocks() -> None:
    hint = asyncio.run(
        lookup_upload_duplicate(
            _FakeSession(_FakeRow(id="u1", ingestion_status="completed")),
            org_id="org_1",
            content_sha256="abc",
        )
    )
    assert isinstance(hint, UploadDuplicateHint)
    assert hint.blocking is True
    assert hint.upload_id == "u1"
    assert "already uploaded" in (hint.detail or "").lower()


def test_lookup_upload_duplicate_failed_allows_retry() -> None:
    hint = asyncio.run(
        lookup_upload_duplicate(
            _FakeSession(_FakeRow(id="u2", ingestion_status="failed")),
            org_id="org_1",
            content_sha256="abc",
        )
    )
    assert hint is not None
    assert hint.blocking is False
    assert "retry" in (hint.detail or "").lower()
