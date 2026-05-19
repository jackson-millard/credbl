"""Integration test: PDF → LlamaParse → LlamaIndex Documents (markdown text).

Requires optional worker dependencies and ``LLAMA_CLOUD_API_KEY``.

Examples::

    PYTHONPATH=src pytest src/credbl_ai_extract/test/test_worker_pdf_to_markdown.py -m integration -s --pdf src/credbl_ai_extract/test/pdfs/OM_1551_Busse_Rd.pdf --markdown-out src/credbl_ai_extract/test/markdowns
    PYTHONPATH=src pytest ... -m integration -s \\
        --pdf /path/to/a.pdf --pdf /path/to/b.pdf \\
        --markdown-out ./scratch/llamaparse_out
"""

from __future__ import annotations

from llama_index.core.schema import Document

import os
from pathlib import Path

import pytest

from credbl_ai_extract.backend.document_types import get_document_type
from credbl_ai_extract.backend.workerFunctions.pdf_to_markdown import pdf_bytes_to_markdown_documents

pytest.importorskip("llama_cloud")

@pytest.mark.integration
def test_pdf_bytes_to_markdown_documents(
    pdf_paths: list[Path],
    markdown_out_dir: Path | None,
) -> None:
    if not os.getenv("LLAMA_CLOUD_API_KEY", "").strip():
        pytest.skip("Set LLAMA_CLOUD_API_KEY to call LlamaParse.")

    result_type = os.getenv("CREDBL_LLAMA_PARSE_RESULT_TYPE", "markdown").strip()
    doc_type = get_document_type("offering_memorandum")

    if markdown_out_dir is not None:
        markdown_out_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in pdf_paths:
        if not pdf_path.is_file():
            pytest.fail(f"PDF not found: {pdf_path}")

        pdf_bytes = pdf_path.read_bytes()
        documents = pdf_bytes_to_markdown_documents(
            pdf_bytes,
            doc_type=doc_type,
            result_type=result_type,
        )

        assert documents, f"LlamaParse returned no documents for {pdf_path}"

        parts: list[str] = []
        for i, doc in enumerate[Document](documents):
            title = f"## Document part {i + 1}/{len(documents)}\n\n"
            parts.append(title + (doc.text or "").strip())

        combined = "\n\n---\n\n".join(parts)

        print(f"\n{'=' * 72}\n{pdf_path}\n{'=' * 72}\n")
        print(combined)

        if markdown_out_dir is not None:
            out_file = markdown_out_dir / f"{pdf_path.stem}.md"
            out_file.write_text(combined, encoding="utf-8")
            print(f"\nWrote: {out_file}\n")
