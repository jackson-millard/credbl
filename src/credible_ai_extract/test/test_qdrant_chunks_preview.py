"""Debug: markdown file → same TextNodes the worker would embed into Qdrant.

Does not call LlamaParse, Qdrant, or the embedding API.

Examples::

    PYTHONPATH=src pytest src/credible_ai_extract/test/test_qdrant_chunks_preview.py -m integration -s \\
        --markdown /path/to/file.md
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from llama_index.core import Document

from credible_ai_extract.backend.document_types import get_document_type
from credible_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    UploadMetadataInput,
    normalized_document_metadata_from_upload,
)
from credible_ai_extract.test.qdrant_chunk_preview import (
    build_preview_text_nodes_for_markdown_documents,
)


@pytest.mark.integration
def test_print_qdrant_chunks_from_markdown(markdown_paths: list[Path]) -> None:
    doc_type = get_document_type("offering_memorandum")

    for markdown_path in markdown_paths:
        if not markdown_path.is_file():
            pytest.fail(f"Markdown file not found: {markdown_path}")
        text = markdown_path.read_text(encoding="utf-8")
        documents = [Document(text=text, metadata={"source_file": str(markdown_path)})]

        document_metadata = normalized_document_metadata_from_upload(
            UploadMetadataInput(
                property_address=f"debug preview {markdown_path.stem}",
                document_type=DocumentTypeKey.offering_memorandum,
            ),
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

        print(f"\n{'=' * 72}\n{markdown_path}\n{len(nodes)} chunk(s)\n{'=' * 72}\n")
        for i, node in enumerate(nodes):
            meta = dict(node.metadata)
            print(f"--- chunk {i} ---")
            print(json.dumps(meta, indent=2, default=str))
            print("--- text ---")
            print(node.text)
            print()
