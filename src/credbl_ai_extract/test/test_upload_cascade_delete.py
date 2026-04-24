from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

pytest.importorskip("qdrant_client")

from credbl_ai_extract.backend.upload_cascade_delete import delete_upload_vectors_and_s3


@patch("credbl_ai_extract.backend.upload_cascade_delete.boto3.client")
@patch("credbl_ai_extract.backend.upload_cascade_delete.qdrant_client_from_env")
@patch("credbl_ai_extract.backend.upload_cascade_delete.ensure_ingestion_payload_indexes")
@patch("credbl_ai_extract.backend.upload_cascade_delete.delete_chunks_for_s3_object")
def test_delete_upload_vectors_and_s3_calls_qdrant_then_s3(
    mock_delete_chunks: MagicMock,
    mock_ensure: MagicMock,
    mock_qdrant_from_env: MagicMock,
    mock_boto_client: MagicMock,
) -> None:
    qdrant = MagicMock()
    mock_qdrant_from_env.return_value = qdrant
    s3 = MagicMock()
    mock_boto_client.return_value = s3

    delete_upload_vectors_and_s3(
        bucket="my-bucket",
        vector_collection="credbl_doc_chunks",
        org_id="org_1",
        s3_key="org_1/offering_memorandum/abc.pdf",
    )

    mock_qdrant_from_env.assert_called_once()
    mock_ensure.assert_called_once_with(qdrant, "credbl_doc_chunks")
    mock_delete_chunks.assert_called_once_with(
        qdrant,
        "credbl_doc_chunks",
        org_id="org_1",
        object_id="s3://my-bucket/org_1/offering_memorandum/abc.pdf",
    )
    s3.delete_object.assert_called_once_with(
        Bucket="my-bucket",
        Key="org_1/offering_memorandum/abc.pdf",
    )


@patch("credbl_ai_extract.backend.upload_cascade_delete.boto3.client")
@patch("credbl_ai_extract.backend.upload_cascade_delete.qdrant_client_from_env")
@patch("credbl_ai_extract.backend.upload_cascade_delete.ensure_ingestion_payload_indexes")
@patch("credbl_ai_extract.backend.upload_cascade_delete.delete_chunks_for_s3_object")
def test_delete_upload_vectors_and_s3_s3_no_such_key_ok(
    mock_delete_chunks: MagicMock,
    mock_ensure: MagicMock,
    mock_qdrant_from_env: MagicMock,
    mock_boto_client: MagicMock,
) -> None:
    mock_qdrant_from_env.return_value = MagicMock()
    s3 = MagicMock()
    s3.delete_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "not found"}},
        "DeleteObject",
    )
    mock_boto_client.return_value = s3

    delete_upload_vectors_and_s3(
        bucket="b",
        vector_collection="c",
        org_id="o",
        s3_key="k",
    )


@patch("credbl_ai_extract.backend.upload_cascade_delete.boto3.client")
@patch("credbl_ai_extract.backend.upload_cascade_delete.qdrant_client_from_env")
@patch("credbl_ai_extract.backend.upload_cascade_delete.ensure_ingestion_payload_indexes")
@patch("credbl_ai_extract.backend.upload_cascade_delete.delete_chunks_for_s3_object")
def test_delete_upload_vectors_and_s3_s3_access_denied_raises(
    mock_delete_chunks: MagicMock,
    mock_ensure: MagicMock,
    mock_qdrant_from_env: MagicMock,
    mock_boto_client: MagicMock,
) -> None:
    mock_qdrant_from_env.return_value = MagicMock()
    s3 = MagicMock()
    s3.delete_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "no"}},
        "DeleteObject",
    )
    mock_boto_client.return_value = s3

    with pytest.raises(ClientError):
        delete_upload_vectors_and_s3(
            bucket="b",
            vector_collection="c",
            org_id="o",
            s3_key="k",
        )
