from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from credbl_ai_extract.backend import gemini_retry
from credbl_ai_extract.backend.s3_object_ingest import IngestionTerminalFailure, process_s3_object_for_qdrant

_PROP_ID = "prop_from_upload"


class _FakeS3Client:
    def __init__(self, metadata: dict[str, str]) -> None:
        self._metadata = metadata

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        return {
            "Metadata": self._metadata,
            "Body": io.BytesIO(b"fake-pdf"),
        }


def _base_metadata(**extra: str) -> dict[str, str]:
    return {
        "org-id": "org_test",
        "upload-id": "0f3d126b-b906-455f-8f76-79b91d8a9bd5",
        "document-type": "offering_memorandum",
        "content-sha256": "498326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550",
        "property-id": _PROP_ID,
        **extra,
    }


def test_is_rate_limit_error_detects_gemini_unavailable() -> None:
    exc = RuntimeError(
        "503 UNAVAILABLE. {'error': {'message': 'This model is currently experiencing high demand.'}}"
    )
    assert gemini_retry._is_rate_limit_error(exc) is True


def test_process_s3_object_failure_after_upsert_attempt_cleans_and_marks_failed() -> None:
    s3_client = _FakeS3Client(
        _base_metadata(
            **{
                "upload-id": "8c5e3abb-7457-45cc-bccc-cf73693a21cc",
                "content-sha256": "11b147903490e9fc3dc713e762d82b4d52e09f51b48167e8465879af65057d22",
            }
        )
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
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
    s3_client = _FakeS3Client(_base_metadata())
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
        ) as metadata_mock,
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

    metadata_mock.assert_called_once()
    assert metadata_mock.call_args.kwargs["property_id"] == _PROP_ID
    update_mock.assert_called_once()
    assert update_mock.call_args.kwargs["ingestion_status"] == "completed"
    assert update_mock.call_args.kwargs["ingestion_error"] is None
    assert update_mock.call_args.kwargs["ingestion_error_code"] is None


def test_process_s3_object_hybrid_schema_mismatch_marks_failed_with_specific_code() -> None:
    s3_client = _FakeS3Client(
        _base_metadata(
            **{
                "upload-id": "8b3e56ef-d640-4d2d-a68c-7f5c79e87f3e",
                "content-sha256": "0a71eb8a4ecf9f6de53f2f35f2d333e6885dd55831ecf6328802f4f0cf8575f1",
            }
        )
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=True),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.assert_qdrant_hybrid_collection_ready",
            side_effect=RuntimeError("Qdrant hybrid collection schema mismatch"),
        ),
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

    update_mock.assert_called_once()
    assert update_mock.call_args.kwargs["ingestion_status"] == "failed"
    assert update_mock.call_args.kwargs["ingestion_error_code"] == "qdrant_vector_schema_mismatch"


def test_process_s3_object_completed_status_write_failure_does_not_mark_failed() -> None:
    s3_client = _FakeS3Client(
        _base_metadata(
            **{
                "upload-id": "63ed4294-f6f0-45d1-ad89-16fd9188be14",
                "content-sha256": "9f7a83c3ba2df8db346f15f7e6539f44a9f37dbf2f5d4f24f745f0506fae31ec",
            }
        )
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
        ),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="doc")],
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant", return_value=3),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync",
            side_effect=RuntimeError("db write failed"),
        ) as update_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest._persist_ingestion_failure") as persist_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest._call_with_retry", side_effect=lambda fn, **kwargs: fn()),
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

    update_mock.assert_called_once()
    persist_mock.assert_not_called()


def test_process_s3_object_completed_status_retries_until_row_visible() -> None:
    s3_client = _FakeS3Client(
        _base_metadata(
            **{
                "upload-id": "63ed4294-f6f0-45d1-ad89-16fd9188be14",
                "content-sha256": "9f7a83c3ba2df8db346f15f7e6539f44a9f37dbf2f5d4f24f745f0506fae31ec",
            }
        )
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name=None),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch("credbl_ai_extract.backend.s3_object_ingest.fetch_upload_file_name_sync", return_value=None),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
        ),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="doc")],
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant", return_value=3),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync",
            side_effect=[False, True],
        ) as update_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest.time.sleep"),
    ):
        process_s3_object_for_qdrant(
            s3_client=s3_client,
            config=config,
            embed_model=SimpleNamespace(),
            vector_store=SimpleNamespace(),
            bucket="credbl-dev-credbl-pdf-bucket",
            key="uploads/org_test/offering_memorandum/file.pdf",
        )

    assert update_mock.call_count == 2
    assert update_mock.call_args.kwargs["ingestion_status"] == "completed"


def test_process_s3_object_docx_calls_word_parser() -> None:
    s3_client = _FakeS3Client(_base_metadata(**{"file-name": "Lease memo.docx"}))
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="offering_memorandum")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name="Lease memo.docx"),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents") as pdf_mock,
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.word_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="word chunk")],
        ) as word_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant", return_value=2),
        patch("credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync", return_value=True),
    ):
        process_s3_object_for_qdrant(
            s3_client=s3_client,
            config=config,
            embed_model=SimpleNamespace(),
            vector_store=SimpleNamespace(),
            bucket="credbl-dev-credbl-pdf-bucket",
            key="uploads/org_test/offering_memorandum/498326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550.docx",
        )

    pdf_mock.assert_not_called()
    word_mock.assert_called_once()
    call_kw = word_mock.call_args.kwargs
    assert call_kw["original_filename"] == "Lease memo.docx"
    assert call_kw["result_type"] == "markdown"


def test_process_s3_object_csv_calls_csv_parser() -> None:
    s3_client = _FakeS3Client(
        _base_metadata(
            **{
                "document-type": "lease_comp",
                "file-name": "Comps.csv",
                "content-sha256": "b98326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550",
            }
        )
    )
    config = SimpleNamespace(llama_parse_result_type="markdown", vector_db_collection="credbl_doc_chunks")

    with (
        patch("credbl_ai_extract.backend.s3_object_ingest.get_document_type", return_value=SimpleNamespace(key="lease_comp")),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.parse_upload_metadata_from_s3_metadata",
            return_value=SimpleNamespace(upload_file_name="Comps.csv"),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.qdrant_hybrid_enabled", return_value=False),
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.normalized_document_metadata_for_ingest",
            return_value=SimpleNamespace(property_id=_PROP_ID),
        ),
        patch("credbl_ai_extract.backend.s3_object_ingest.pdf_bytes_to_markdown_documents") as pdf_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest.word_bytes_to_markdown_documents") as word_mock,
        patch(
            "credbl_ai_extract.backend.s3_object_ingest.csv_bytes_to_markdown_documents",
            return_value=[SimpleNamespace(text="csv chunk")],
        ) as csv_mock,
        patch("credbl_ai_extract.backend.s3_object_ingest.ingest_markdown_documents_to_qdrant", return_value=2),
        patch("credbl_ai_extract.backend.s3_object_ingest.update_upload_ingestion_sync", return_value=True),
    ):
        process_s3_object_for_qdrant(
            s3_client=s3_client,
            config=config,
            embed_model=SimpleNamespace(),
            vector_store=SimpleNamespace(),
            bucket="credbl-dev-credbl-pdf-bucket",
            key="uploads/org_test/lease_comp/b98326aa7e693f01d67218ad90fd1b04be000c5d7c2a576ac6cae9be24762550.csv",
        )

    pdf_mock.assert_not_called()
    word_mock.assert_not_called()
    csv_mock.assert_called_once()
    call_kw = csv_mock.call_args.kwargs
    assert call_kw["original_filename"] == "Comps.csv"
    assert call_kw["result_type"] == "markdown"
