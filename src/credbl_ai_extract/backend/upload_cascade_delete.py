"""Sync Qdrant + S3 cleanup for upload delete; intended to run via ``asyncio.to_thread`` from the API."""

from __future__ import annotations

import logging

import boto3
from botocore.exceptions import ClientError

from credbl_ai_extract.backend.qdrant_document_chunks import (
    delete_chunks_for_s3_object,
    ensure_ingestion_payload_indexes,
    qdrant_client_from_env,
)
from credbl_ai_extract.backend.utils import aws_region_from_env

logger = logging.getLogger(__name__)


def delete_upload_vectors_and_s3(
    *,
    bucket: str,
    vector_collection: str,
    org_id: str,
    s3_key: str,
) -> None:
    """
    Remove all Qdrant points for ``s3://{bucket}/{s3_key}``, then delete the S3 object.

    Raises ``ClientError`` if S3 delete fails (except missing-object, treated as success).
    Raises any exception from Qdrant client if vector delete fails.
    """
    object_id = f"s3://{bucket}/{s3_key}"
    qdrant = qdrant_client_from_env()
    ensure_ingestion_payload_indexes(qdrant, vector_collection)
    delete_chunks_for_s3_object(
        qdrant,
        vector_collection,
        org_id=org_id,
        object_id=object_id,
    )

    region = aws_region_from_env()
    s3_client = boto3.client("s3", region_name=region)
    try:
        s3_client.delete_object(Bucket=bucket, Key=s3_key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            logger.info(
                "delete_upload s3_already_absent bucket=%s key=%s code=%s",
                bucket,
                s3_key,
                code,
            )
            return
        raise

    logger.info(
        "delete_upload cascade_ok org_id=%s bucket=%s s3_key=%s object_id=%s",
        org_id,
        bucket,
        s3_key,
        object_id,
    )
