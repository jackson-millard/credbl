from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from credbl_ai_extract.backend import gemini_retry
from credbl_ai_extract.backend.s3_object_ingest import IngestionTerminalFailure, process_s3_object_for_qdrant


class _FakeS3Client:
    def __init__(self, metadata: dict[str, str]) -> None:
        self._metadata = metadata

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        return {
            "Metadata": self._metadata,
            "Body": io.BytesIO(b"fake-pdf"),
        }


def test_is_rate_limit_error_detects_gemini_unavailable() -> None:
    exc = RuntimeError(
        "503 UNAVAILABLE. {'error': {'message': 'This model is currently experiencing high demand.'}}"
    )
    assert gemini_retry._is_rate_limit_error(exc) is True


def test_process_s3_object_failure_after_upsert_attempt_cleans_and_marks_failed() -> None:
    s3_client = _FakeS3Client(
        {
            "org-id": "org_test",
            "upload-id": "8c5e3abb-7457-45cc-bccc-cf73693a21cc",
            "document-type": "offering_memorandum",
            "content-sha256": "11b147903490e9fc3dc713e762d82b4d52e09f51b48167e8465879af65057d22",
        }
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_from_upload",
            return_value=SimpleNamespace(),
        ),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="doc")],
        ),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant",
            side_effect=RuntimeError("503 UNAVAILABLE high demand"),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest._cleanup_partial_vectors") as cleanup_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync", return_value=True) as update_mock,
    ):
        with pytest.raises(IngestionTerminalFailure):
            process_s3_object_for_qdrant(
                s3_client=s3_client,
                config=config,
                embed_model=SimpleNamespace(),
                vector_store=SimpleNamespace(),
                bucket="credbl-dev-credbl-pdf-bucket",
                key="uploads/org_test/offering_memorandum/file.pdf",
            )

    cleanup_mock.assert_called_once()
    update_mock.assert_called_once()
    assert update_mock.call_args.kwargs["ingestion_status"] == "failed"
    assert update_mock.call_args.kwargs["ingestion_error_code"] == "rate_limited"


def test_process_s3_object_success_marks_completed() -> None:
    s3_client = _FakeS3Client(
        {
            "org-id": "org_test",
            "upload-id": "0f3d126b-b906-455f-8f76-79b91d8a9bd5",
            "document-type": "offering_memorandum",
            "content-sha256": "498326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550",
        }
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_from_upload",
            return_value=SimpleNamespace(),
        ),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="doc")],
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant", return_value=7),
        patch("credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync", return_value=True) as update_mock,
    ):
        process_s3_object_for_qdrant(
            s3_client=s3_client,
            config=config,
            embed_model=SimpleNamespace(),
            vector_store=SimpleNamespace(),
            bucket="credbl-dev-credbl-pdf-bucket",
            key="uploads/org_test/offering_memorandum/file.pdf",
        )

    update_mock.assert_called_once()
    assert update_mock.call_args.kwargs["ingestion_status"] == "completed"
    assert update_mock.call_args.kwargs["ingestion_error"] is None
    assert update_mock.call_args.kwargs["ingestion_error_code"] is None
