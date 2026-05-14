"""Integration test: .csv → LlamaParse → LlamaIndex Documents (markdown text).

Requires optional worker dependencies and ``LLAMA_CLOUD_API_KEY``.

Example (run from repo root; ``--markdown-out`` is a directory):

    PYTHONPATH=src pytest src/credbl_ai_extract/test/test_worker_csv_to_markdown.py -m integration -s --csv /path/to/file.csv --markdown-out ./scratch/llamaparse_csv
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from credbl_ai_extract.backend.document_types import get_document_type
from credbl_ai_extract.backend.workerFunctions.csv_to_markdown import csv_bytes_to_markdown_documents

pytest.importorskip("llama_cloud")


@pytest.mark.integration
def test_csv_bytes_to_markdown_documents(
    csv_paths: list[Path],
    markdown_out_dir: Path | None,
) -> None:
    if not os.getenv("LLAMA_CLOUD_API_KEY", "").strip():
        pytest.skip("Set LLAMA_CLOUD_API_KEY to call LlamaParse.")

    result_type = os.getenv("CREDBL_LLAMA_PARSE_RESULT_TYPE", "markdown").strip()
    doc_type = get_document_type("offering_memorandum")

    if markdown_out_dir is not None:
        markdown_out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in csv_paths:
        if not csv_path.is_file():
            pytest.fail(f"CSV file not found: {csv_path}")
        if csv_path.suffix.lower() != ".csv":
            pytest.fail(f"Expected .csv, got {csv_path}")

        doc_bytes = csv_path.read_bytes()
        documents = csv_bytes_to_markdown_documents(
            doc_bytes,
            original_filename=csv_path.name,
            doc_type=doc_type,
            result_type=result_type,
        )

        assert documents, f"LlamaParse returned no documents for {csv_path}"

        parts: list[str] = []
        for i, doc in enumerate(documents):
            title = f"## Document part {i + 1}/{len(documents)}\n\n"
            parts.append(title + (doc.text or "").strip())

        combined = "\n\n---\n\n".join(parts)

        print(f"\n{'=' * 72}\n{csv_path}\n{'=' * 72}\n")
        print(combined)

        if markdown_out_dir is not None:
            out_file = markdown_out_dir / f"{csv_path.stem}.md"
            out_file.write_text(combined, encoding="utf-8")
            print(f"\nWrote: {out_file}\n")
