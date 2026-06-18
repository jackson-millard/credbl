from __future__ import annotations

from unittest.mock import patch

import pytest
from llama_index.core import Document
from llama_index.core.schema import TextNode

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    NormalizedDocumentMetadata,
    UploadMetadataInput,
    normalized_document_metadata_from_upload,
)
from credbl_ai_extract.backend.workerFunctions import markdown_ingester
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import (
    _chunk_id_prefix,
    _is_header_only_text,
    _merge_orphan_table_prefaces,
    markdown_documents_to_nodes,
)


def _doc_meta() -> object:
    return normalized_document_metadata_from_upload(
        UploadMetadataInput(
            property_address="123 Main St",
            document_type=DocumentTypeKey.offering_memorandum,
        ),
        org_id="org_test",
        source_file="/tmp/x.md",
    )


def _small_doc_type(*, chunk_size: int = 200) -> DocumentType:
    return DocumentType(
        key="test_om",
        label="Test",
        extraction_instructions="test",
        chunk_size=chunk_size,
        chunk_overlap=0,
    )


def _pdf_document(text: str) -> Document:
    return Document(text=text, metadata={"source_format": "pdf"})


def test_is_header_only() -> None:
    assert _is_header_only_text("Tenant Summary", is_table=False) is True
    assert _is_header_only_text("Operating Data", is_table=False) is True
    assert _is_header_only_text("Tenant Summary", is_table=True) is False
    assert _is_header_only_text("Tenant Summary\n\nExtra line of story.", is_table=False) is False
    assert _is_header_only_text("* Bullet intro", is_table=False) is False


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_subsplit_assigns_distinct_chunk_ids(mock_parser) -> None:
    filler = "word. " * 400
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text=filler, metadata={}),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="# Doc\n\n" + filler)],
        doc_type=_small_doc_type(chunk_size=800),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) >= 2
    ids = [n.metadata["chunk_id"] for n in nodes]
    assert len(ids) == len(set(ids))
    indices = [n.metadata["chunk_index"] for n in nodes]
    assert indices == list(range(len(indices)))


def test_merge_orphan_table_preface_into_following_table() -> None:
    preface = TextNode(
        text=(
            "This table displays metrics.,\nwith the following columns:\n"
            "- TOTAL PRICE: The total price.\n"
        ),
        metadata={"col_schema": "Column: TOTAL PRICE\nType: CURRENCY"},
    )
    table = TextNode(
        text="This table displays metrics.\n\n<table><tr><td>1</td></tr></table>",
        metadata={
            "table_summary": "This table displays metrics.",
            "table_df": "<table><tr><td>1</td></tr></table>",
        },
    )
    merged = _merge_orphan_table_prefaces([preface, table])
    assert len(merged) == 1
    assert merged[0] is table
    assert "TOTAL PRICE" in (merged[0].metadata or {}).get("col_schema", "")


def test_merge_orphan_preface_kept_when_no_table_follows() -> None:
    only = TextNode(
        text="This table describes something.,\nwith the following columns:\n- A: x\n",
        metadata={"col_schema": "Column: A\nType: TEXT"},
    )
    merged = _merge_orphan_table_prefaces([only])
    assert len(merged) == 1
    assert merged[0] is only


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_markdown_nodes_drop_preface_before_table(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(
            text="Summary.,\nwith the following columns:\n- X: y\n",
            metadata={"col_schema": "Column: X\nType: TEXT"},
        ),
        TextNode(
            text="Summary.\n\n<table><tr><td>1</td></tr></table>",
            metadata={
                "table_summary": "Summary.",
                "table_df": "<table><tr><td>1</td></tr></table>",
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="x")],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 1
    assert nodes[0].metadata.get("is_table") is True
    assert "Column: X" in (nodes[0].metadata.get("col_schema") or "")


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_header_only_skipped_and_applied_to_next(mock_parser) -> None:
    doc_text = "## Tenant Summary\n\nNext chunk has real body text for retrieval."
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="## Tenant Summary", metadata={}),
        TextNode(text="Next chunk has real body text for retrieval.", metadata={}),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [_pdf_document(doc_text)],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 1
    assert nodes[0].metadata.get("section_title") == "Tenant Summary"
    assert nodes[0].metadata.get("section_type") == "tenant_summary"
    assert nodes[0].metadata.get("section_hierarchy") == "Tenant Summary"


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_table_uses_split_heading_from_previous_chunk(mock_parser) -> None:
    prose = "Occupied Tenants: 2\n\n---\n\nDocument part 5/12\n\n## OPERATING STATEMENT\n"
    table = "<table><tr><th>Income</th><th>Current</th></tr><tr><td>X</td><td>1</td></tr></table>"
    doc_text = f"{prose}\n\n{table}"
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text=prose, metadata={}),
        TextNode(
            text=table,
            metadata={
                "table_summary": "This table explains values.",
                "table_df": table,
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [_pdf_document(doc_text)],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 2
    assert nodes[1].metadata.get("is_table") is True
    assert nodes[1].metadata.get("section_title") == "OPERATING STATEMENT"
    assert "OPERATING STATEMENT" in (nodes[1].metadata.get("section_hierarchy") or "")


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_table_uses_split_pricing_heading_not_summary_label(mock_parser) -> None:
    prose = (
        "1 Reimbursement Income notes\n\n---\n\nDocument part 6/12\n\n"
        "## PRICING & RETURN METRICS\n\nPotbelly Retail Center\n"
    )
    table = (
        "<table><thead><tr><th colspan='2'>Summary</th></tr></thead>"
        "<tbody><tr><td>A</td><td>B</td></tr></tbody></table>"
    )
    doc_text = f"{prose}\n\n{table}"
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text=prose, metadata={}),
        TextNode(
            text=table,
            metadata={
                "table_summary": "This table has context.\nwith the following table title:\nSummary,\n",
                "table_df": table,
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [_pdf_document(doc_text)],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 2
    assert nodes[1].metadata.get("section_title") == "PRICING & RETURN METRICS"
    assert nodes[1].metadata.get("table_title") is None


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_second_table_uses_distinct_th_caption(mock_parser) -> None:
    table1 = "<table><tr><th>Income</th></tr><tr><td>1</td></tr></table>"
    table2 = "<table><tr><th>Other Table Header</th></tr><tr><td>1</td></tr></table>"
    doc_text = f"## OPERATING STATEMENT\n\n{table1}\n\n{table2}"
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="## OPERATING STATEMENT", metadata={}),
        TextNode(
            text=table1,
            metadata={
                "table_summary": "This table has context.",
                "table_df": table1,
            },
        ),
        TextNode(
            text=table2,
            metadata={
                "table_summary": "This table has context.",
                "table_df": table2,
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [_pdf_document(doc_text)],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 2
    assert nodes[0].metadata.get("section_title") == "OPERATING STATEMENT"
    assert nodes[0].metadata.get("table_title") is None
    assert nodes[1].metadata.get("section_title") == "OPERATING STATEMENT"
    assert nodes[1].metadata.get("table_title") == "Other Table Header"


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_unresolved_metadata_uses_object_id_chunk_prefix(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="Body text for chunk.", metadata={}),
    ]
    doc_meta = NormalizedDocumentMetadata(
        property_id=None,
        property_address="1551 busse rd",
        property_resolution_status="needs_review",
        document_type=DocumentTypeKey.offering_memorandum,
    )
    object_id = "s3://bucket/key/file.pdf"
    prefix = _chunk_id_prefix(doc_meta, object_id)
    assert prefix.startswith("unresolved_")

    nodes = markdown_documents_to_nodes(
        [Document(text="Body text for chunk.")],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id=object_id,
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert len(nodes) == 1
    assert nodes[0].metadata["property_id"] is None
    assert nodes[0].metadata["property_address"] == "1551 busse rd"
    assert nodes[0].metadata["property_resolution_status"] == "needs_review"
    assert nodes[0].metadata["chunk_id"].startswith("unresolved_")


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_resolved_metadata_includes_canonical_fields(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="Body text.", metadata={}),
    ]
    doc_meta = NormalizedDocumentMetadata(
        property_id="prop_abc",
        property_address="1551 busse rd",
        resolved_canonical_address="1551 BUSSE RD, ELK GROVE VILLAGE, IL, 60007",
        address_key="1551|busse|rd|il|60007",
        latitude=42.0,
        longitude=-87.95,
        property_resolution_status="resolved",
        property_resolver="census",
        document_type=DocumentTypeKey.offering_memorandum,
    )
    nodes = markdown_documents_to_nodes(
        [Document(text="Body text.")],
        doc_type=_small_doc_type(),
        bucket="b",
        key="k.md",
        object_id="oid",
        document_metadata=doc_meta,
        org_id="org",
        chunk_ingested_at="2026-01-01T00:00:00+00:00",
    )
    assert nodes[0].metadata["property_id"] == "prop_abc"
    assert nodes[0].metadata["resolved_canonical_address"] == doc_meta.resolved_canonical_address
    assert nodes[0].metadata["address_key"] == doc_meta.address_key
    assert nodes[0].metadata["chunk_id"] == "prop_abc:0"
