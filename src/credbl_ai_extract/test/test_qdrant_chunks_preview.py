"""Debug: markdown file → same TextNodes the worker would embed into Qdrant.

Does not call LlamaParse, Qdrant, or the embedding API.

Examples::

    PYTHONPATH=src pytest src/credbl_ai_extract/test/test_qdrant_chunks_preview.py -m integration -s \
        --markdown src/credbl_ai_extract/test/markdowns/OM_1551_Busse_Rd.md --chunk-preview-out src/credbl_ai_extract/test/chunks/busse_rd.txt

    PYTHONPATH=src pytest ... -m integration -s \\
        --markdown /path/to/file.md \\
        --chunk-preview-out ./scratch/chunks.txt
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from llama_index.core.schema import BaseNode

from credbl_ai_extract.backend.document_types import get_document_type
from credbl_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    UploadMetadataInput,
    normalized_document_metadata_from_upload,
)
from credbl_ai_extract.test.qdrant_chunk_preview import (
    build_preview_text_nodes_for_markdown_documents,
    documents_from_markdown_path,
    documents_from_markdown_text,
)


def test_documents_from_combined_markdown_splits_pages() -> None:
    doc_type = get_document_type("offering_memorandum")
    combined = (
        "## Document part 1/2\n\n"
        "Page one body.\n\n"
        "---\n\n"
        "## Document part 2/2\n\n"
        "Page two body."
    )
    docs = documents_from_markdown_text(combined, doc_type=doc_type)
    assert len(docs) == 2
    assert docs[0].text == "Page one body."
    assert docs[0].metadata["page_number"] == 1
    assert docs[1].text == "Page two body."
    assert docs[1].metadata["page_number"] == 2


def test_documents_from_plain_markdown_stays_single() -> None:
    doc_type = get_document_type("offering_memorandum")
    docs = documents_from_markdown_text("# Title\n\nBody.", doc_type=doc_type)
    assert len(docs) == 1
    assert "Body." in docs[0].text


def _format_qdrant_chunk_preview(markdown_path: Path, nodes: list[BaseNode]) -> str:
    parts: list[str] = []
    parts.append(
        f"\n{'=' * 72}\n{markdown_path}\n{len(nodes)} chunk(s)\n{'=' * 72}\n"
    )
    for i, node in enumerate(nodes):
        meta = dict(node.metadata)
        parts.append(f"--- chunk {i} ---\n")
        parts.append(json.dumps(meta, indent=2, default=str))
        parts.append("\n--- text ---\n")
        parts.append(node.text)
        parts.append("\n\n")
    return "".join(parts)


@pytest.mark.integration
def test_print_qdrant_chunks_from_markdown(
    markdown_paths: list[Path],
    chunk_preview_out_path: Path | None,
) -> None:
    doc_type = get_document_type("offering_memorandum")
    out_parts: list[str] = []

    for markdown_path in markdown_paths:
        if not markdown_path.is_file():
            pytest.fail(f"Markdown file not found: {markdown_path}")
        documents = documents_from_markdown_path(markdown_path, doc_type=doc_type)

        document_metadata = normalized_document_metadata_from_upload(
            UploadMetadataInput(
                property_address=f"debug preview {markdown_path.stem}",
                document_type=DocumentTypeKey.offering_memorandum,
            ),
            org_id="org_debug",
            source_file=str(markdown_path),
        )
        bucket = "local-debug"
        key = markdown_path.name
        object_id = f"file://{markdown_path.resolve()}"

        nodes = build_preview_text_nodes_for_markdown_documents(
            documents,
            doc_type=doc_type,
            bucket=bucket,
            key=key,
            object_id=object_id,
            document_metadata=document_metadata,
        )

        block = _format_qdrant_chunk_preview(markdown_path, nodes)
        print(block, end="")
        out_parts.append(block)

    if chunk_preview_out_path is not None:
        chunk_preview_out_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_preview_out_path.write_text("".join(out_parts), encoding="utf-8")
        print(f"\nWrote chunk preview: {chunk_preview_out_path}\n")
