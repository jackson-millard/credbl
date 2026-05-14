from __future__ import annotations

from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--pdf",
        action="append",
        default=None,
        help="Path to a PDF to parse (repeatable). Default: bundled sample OM under test/pdfs/.",
    )
    parser.addoption(
        "--word",
        action="append",
        default=None,
        help="Path to a .doc or .docx file for LlamaParse (repeatable). Required for Word integration tests.",
    )
    parser.addoption(
        "--csv",
        action="append",
        default=None,
        help="Path to a .csv file for LlamaParse (repeatable). Required for CSV integration tests.",
    )
    parser.addoption(
        "--markdown-out",
        action="store",
        default=None,
        help="Directory to write generated .md files (integration tests: PDF, Word, spreadsheets).",
    )
    parser.addoption(
        "--markdown",
        action="append",
        default=None,
        help="Path to a markdown file to chunk (repeatable). Default: bundled sample markdown under test/markdowns/.",
    )
    parser.addoption(
        "--chunk-preview-out",
        action="store",
        default=None,
        help="Write chunk preview output (same as -s stdout) to this .txt path (test_qdrant_chunks_preview).",
    )


@pytest.fixture
def pdf_paths(request: pytest.FixtureRequest) -> list[Path]:
    raw = request.config.getoption("--pdf")
    if raw:
        return [Path(p).expanduser().resolve() for p in raw]
    default = (
        Path(__file__).resolve().parent
        / "pdfs"
        / "Offering Memorandum - 1551 Busse Rd.pdf"
    )
    if not default.is_file():
        pytest.skip(f"Default PDF not found: {default} (pass --pdf PATH)")
    return [default]


@pytest.fixture
def word_paths(request: pytest.FixtureRequest) -> list[Path]:
    raw = request.config.getoption("--word")
    if not raw:
        pytest.skip("Pass --word PATH to run Word LlamaParse integration tests (see test_worker_word_to_markdown.py).")
    return [Path(p).expanduser().resolve() for p in raw]


@pytest.fixture
def csv_paths(request: pytest.FixtureRequest) -> list[Path]:
    raw = request.config.getoption("--csv")
    if not raw:
        pytest.skip(
            "Pass --csv PATH to run CSV LlamaParse integration tests (see test_worker_csv_to_markdown.py)."
        )
    return [Path(p).expanduser().resolve() for p in raw]


@pytest.fixture
def markdown_out_dir(request: pytest.FixtureRequest) -> Path | None:
    raw = request.config.getoption("--markdown-out")
    if raw is None:
        return None
    return Path(raw).expanduser().resolve()


@pytest.fixture
def chunk_preview_out_path(request: pytest.FixtureRequest) -> Path | None:
    raw = request.config.getoption("--chunk-preview-out")
    if raw is None:
        return None
    return Path(raw).expanduser().resolve()


@pytest.fixture
def markdown_paths(request: pytest.FixtureRequest) -> list[Path]:
    raw = request.config.getoption("--markdown")
    if raw:
        return [Path(p).expanduser().resolve() for p in raw]
    default = (
        Path(__file__).resolve().parent
        / "markdowns"
        / "markdown.md"
    )
    if not default.is_file():
        pytest.skip(f"Default markdown not found: {default} (pass --markdown PATH)")
    return [default]
