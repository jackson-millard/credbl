from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from qdrant_client.http import models as qdrant_models

pytest.importorskip("qdrant_client")

from credbl_ai_extract.backend.qdrant_document_chunks import delete_chunks_for_s3_object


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
