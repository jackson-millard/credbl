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
        "--markdown-out",
        action="store",
        default=None,
        help="Directory to write generated .md files (one per input PDF).",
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
def markdown_out_dir(request: pytest.FixtureRequest) -> Path | None:
    raw = request.config.getoption("--markdown-out")
    if raw is None:
        return None
    return Path(raw).expanduser().resolve()
