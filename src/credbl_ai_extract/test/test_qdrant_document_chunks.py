from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from qdrant_client.http import models as qdrant_models

pytest.importorskip("qdrant_client")

from credbl_ai_extract.backend.qdrant_document_chunks import (
    delete_chunks_for_s3_object,
    ensure_ingestion_payload_indexes,
    list_properties_for_org,
)


def test_delete_chunks_for_s3_object_uses_org_and_object_filter() -> None:
    client = MagicMock()
    client.delete.return_value = MagicMock(status="completed")

    delete_chunks_for_s3_object(
        client,
        "my_collection",
        org_id="org_1",
        object_id="s3://bucket/path/to/file.pdf",
    )

    client.delete.assert_called_once()
    kwargs = client.delete.call_args.kwargs
    assert kwargs["collection_name"] == "my_collection"
    assert kwargs["wait"] is True
    sel = kwargs["points_selector"]
    assert isinstance(sel, qdrant_models.Filter)
    assert len(sel.must) == 2
    org_cond = sel.must[0]
    obj_cond = sel.must[1]
    assert org_cond.key == "org_id"
    assert org_cond.match.value == "org_1"
    assert obj_cond.key == "object_id"
    assert obj_cond.match.value == "s3://bucket/path/to/file.pdf"


def test_ensure_ingestion_payload_indexes_creates_property_indexes() -> None:
    client = MagicMock()

    ensure_ingestion_payload_indexes(client, "my_collection")

    created_fields = [call.kwargs["field_name"] for call in client.create_payload_index.call_args_list]
    keyword_fields = [
        call.kwargs["field_name"]
        for call in client.create_payload_index.call_args_list
        if call.kwargs.get("field_schema") == qdrant_models.PayloadSchemaType.KEYWORD
        or "field_schema" not in call.kwargs
    ]
    assert keyword_fields == [
        "org_id",
        "object_id",
        "property_id",
        "property_address",
        "address_key",
        "chunk_id",
    ]
    bool_calls = [
        call
        for call in client.create_payload_index.call_args_list
        if call.kwargs.get("field_schema") == qdrant_models.PayloadSchemaType.BOOL
    ]
    assert len(bool_calls) == 1
    assert bool_calls[0].kwargs["field_name"] == "is_table"


def test_list_properties_for_org_dedupes_by_property_id() -> None:
    client = MagicMock()
    point1 = MagicMock(payload={"property_id": "prop_1", "property_address": "1551 busse rd"})
    point2 = MagicMock(payload={"property_id": "prop_1", "property_address": "1551 busse rd"})
    point3 = MagicMock(payload={"property_id": "prop_2", "property_address": "7600 n barrington rd"})
    client.scroll.side_effect = [([point1, point2], "next"), ([point3], None)]

    rows = list_properties_for_org(client, "my_collection", org_id="org_1", page_limit=2)

    assert rows == [
        {"property_id": "prop_1", "property_address": "1551 busse rd"},
        {"property_id": "prop_2", "property_address": "7600 n barrington rd"},
    ]
