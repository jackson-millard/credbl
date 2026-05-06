from __future__ import annotations

from unittest.mock import patch

import pytest
from llama_index.core import Document
from llama_index.core.schema import TextNode

from credbl_ai_extract.backend.document_types import DocumentType
from credbl_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    UploadMetadataInput,
    normalized_document_metadata_from_upload,
)
from credbl_ai_extract.backend.workerFunctions import markdown_ingester
from credbl_ai_extract.backend.workerFunctions.markdown_ingester import (
    _extract_heading_candidate,
    _infer_heading_from_chunk_start,
    _is_header_only_text,
    _merge_orphan_table_prefaces,
    _resolve_section_metadata,
    markdown_documents_to_nodes,
)


def _doc_meta() -> object:
    return normalized_document_metadata_from_upload(
        UploadMetadataInput(
            property_address="123 Main St",
            document_type=DocumentTypeKey.offering_memorandum,
        ),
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


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("# Executive Summary", "Executive Summary"),
        ("## <u>Investment Highlights</u>", "Investment Highlights"),
        ("Tenant Summary", "Tenant Summary"),
        ("RETURNS", "RETURNS"),
        ("## Document part 3/12", None),
        ("Some long prose that is not a heading " * 5, None),
    ],
)
def test_extract_heading_candidate(line: str, expected: str | None) -> None:
    assert _extract_heading_candidate(line) == expected


def test_infer_heading_skips_document_part() -> None:
    text = "## Document part 2/12\n\n# Broker of Record\n\nDetails here."
    title, sty = _infer_heading_from_chunk_start(text)
    assert title == "Broker of Record"
    assert sty == "other"


def test_infer_heading_u_under_heading_markdown() -> None:
    text = "## <u>Executive Summary</u>\n\nBody."
    assert _infer_heading_from_chunk_start(text) == ("Executive Summary", "executive_summary")


def test_is_header_only() -> None:
    assert _is_header_only_text("Tenant Summary", is_table=False) is True
    assert _is_header_only_text("Operating Data", is_table=False) is True
    assert _is_header_only_text("Tenant Summary", is_table=True) is False
    assert _is_header_only_text("Tenant Summary\n\nExtra line of story.", is_table=False) is False
    assert _is_header_only_text("* Bullet intro", is_table=False) is False


def test_resolve_section_pending_then_own_heading() -> None:
    st, sty, p_t, p_ty, c_t, c_ty = _resolve_section_metadata(
        "<u>Returns</u>\n\ntable intro",
        pending_title="Operating Data",
        pending_type="operating_data",
        current_title=None,
        current_type="other",
    )
    assert st == "Returns"
    assert sty == "returns"
    assert p_t is None


def test_resolve_section_carry_forward() -> None:
    st, sty, *_ = _resolve_section_metadata(
        "Continuation without a new heading.",
        pending_title=None,
        pending_type="other",
        current_title="Executive Summary",
        current_type="executive_summary",
    )
    assert st == "Executive Summary"
    assert sty == "executive_summary"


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
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="Tenant Summary", metadata={}),
        TextNode(text="Next chunk has real body text for retrieval.", metadata={}),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="ignored")],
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


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_table_uses_split_heading_from_previous_chunk(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(
            text="Occupied Tenants: 2\n\n---\n\nDocument part 5/12\n\nOPERATING STATEMENT\n",
            metadata={},
        ),
        TextNode(
            text="<table><tr><th>Income</th><th>Current</th></tr><tr><td>X</td><td>1</td></tr></table>",
            metadata={
                "table_summary": "This table explains values.",
                "table_df": "<table><tr><th>Income</th><th>Current</th></tr><tr><td>X</td><td>1</td></tr></table>",
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="ignored")],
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


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_table_uses_split_pricing_heading_not_summary_label(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(
            text=(
                "1 Reimbursement Income notes\n\n---\n\nDocument part 6/12\n\n"
                "PRICING & RETURN METRICS\n\nPotbelly Retail Center\n\nSummary\n"
            ),
            metadata={},
        ),
        TextNode(
            text="<table><thead><tr><th colspan='2'>Summary</th></tr></thead><tbody><tr><td>A</td><td>B</td></tr></tbody></table>",
            metadata={
                "table_summary": "This table has context.\nwith the following table title:\nSummary,\n",
                "table_df": "<table><thead><tr><th colspan='2'>Summary</th></tr></thead><tbody><tr><td>A</td><td>B</td></tr></tbody></table>",
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="ignored")],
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
    assert nodes[1].metadata.get("section_title") != "Summary"


@patch.object(markdown_ingester, "_NODE_PARSER")
def test_table_pending_heading_consumed_once(mock_parser) -> None:
    mock_parser.get_nodes_from_documents.return_value = [
        TextNode(text="OPERATING STATEMENT", metadata={}),
        TextNode(
            text="<table><tr><th>Income</th></tr><tr><td>1</td></tr></table>",
            metadata={
                "table_summary": "This table has context.",
                "table_df": "<table><tr><th>Income</th></tr><tr><td>1</td></tr></table>",
            },
        ),
        TextNode(
            text="<table><tr><th>Other Table Header</th></tr><tr><td>1</td></tr></table>",
            metadata={
                "table_summary": "This table has context.",
                "table_df": "<table><tr><th>Other Table Header</th></tr><tr><td>1</td></tr></table>",
            },
        ),
    ]
    doc_meta = _doc_meta()
    nodes = markdown_documents_to_nodes(
        [Document(text="ignored")],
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
    assert nodes[1].metadata.get("section_title") == "Other Table Header"
