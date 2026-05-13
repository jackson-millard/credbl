"""Integration test: Word (.doc / .docx) → LlamaParse → LlamaIndex Documents (markdown text).

Requires optional worker dependencies and ``LLAMA_CLOUD_API_KEY``.
Legacy ``.doc`` (binary Word) support depends on your Llama Cloud tier; failures surface as API errors.

Examples::

    PYTHONPATH=src pytest src/credbl_ai_extract/test/test_worker_word_to_markdown.py -m integration -s \\
        --word ./src/credbl_ai_extract/test/wordDocs/3900RogersRd.doc \\
        --markdown-out ./src/credbl_ai_extract/test/markdowns
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from credbl_ai_extract.backend.document_types import get_document_type
from credbl_ai_extract.backend.workerFunctions.word_to_markdown import word_bytes_to_markdown_documents

pytest.importorskip("llama_cloud")


@pytest.mark.integration
def test_word_bytes_to_markdown_documents(
    word_paths: list[Path],
    markdown_out_dir: Path | None,
) -> None:
    if not os.getenv("LLAMA_CLOUD_API_KEY", "").strip():
        pytest.skip("Set LLAMA_CLOUD_API_KEY to call LlamaParse.")

    result_type = os.getenv("CREDBL_LLAMA_PARSE_RESULT_TYPE", "markdown").strip()
    doc_type = get_document_type("offering_memorandum")

    if markdown_out_dir is not None:
        markdown_out_dir.mkdir(parents=True, exist_ok=True)

    for word_path in word_paths:
        if not word_path.is_file():
            pytest.fail(f"Word file not found: {word_path}")
        suffix = word_path.suffix.lower()
        if suffix not in (".doc", ".docx"):
            pytest.fail(f"Expected .doc or .docx, got {word_path}")

        doc_bytes = word_path.read_bytes()
        documents = word_bytes_to_markdown_documents(
            doc_bytes,
            original_filename=word_path.name,
            doc_type=doc_type,
            result_type=result_type,
        )

        assert documents, f"LlamaParse returned no documents for {word_path}"

        parts: list[str] = []
        for i, doc in enumerate(documents):
            title = f"## Document part {i + 1}/{len(documents)}\n\n"
            parts.append(title + (doc.text or "").strip())

        combined = "\n\n---\n\n".join(parts)

        print(f"\n{'=' * 72}\n{word_path}\n{'=' * 72}\n")
        print(combined)

        if markdown_out_dir is not None:
            out_file = markdown_out_dir / f"{word_path.stem}.md"
            out_file.write_text(combined, encoding="utf-8")
            print(f"\nWrote: {out_file}\n")
