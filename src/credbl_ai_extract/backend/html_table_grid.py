"""Parse HTML tables with colspan/rowspan and export to Excel with merged cells."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from io import BytesIO
from typing import Any

_CELL_OPEN_RE = re.compile(
    r"<(th|td)\b([^>]*)>(.*?)</(?:th|td)\s*>",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class MergeRange:
    """Inclusive 0-based grid coordinates for a merged region."""

    start_row: int
    start_col: int
    end_row: int
    end_col: int


@dataclass(frozen=True)
class ParsedHtmlTable:
    cells: list[list[str]]
    merges: list[MergeRange]


def _parse_attr_int(attrs: str, name: str, default: int = 1) -> int:
    m = re.search(rf"{name}\s*=\s*[\"']?(\d+)", attrs, re.IGNORECASE)
    return int(m.group(1)) if m else default


def _clean_html_table_cell(cell_html: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", cell_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(text).strip()


def _normalize_cell_text(text: str) -> str:
    t = text.strip()
    if t.upper() == "EMPTY":
        return ""
    return t


def _parse_tr_cells(tr_inner: str) -> list[tuple[str, int, int]]:
    cells: list[tuple[str, int, int]] = []
    for m in _CELL_OPEN_RE.finditer(tr_inner):
        attrs = m.group(2)
        content = m.group(3)
        colspan = max(1, _parse_attr_int(attrs, "colspan", 1))
        rowspan = max(1, _parse_attr_int(attrs, "rowspan", 1))
        text = _normalize_cell_text(_clean_html_table_cell(content))
        cells.append((text, colspan, rowspan))
    return cells


def _extract_table_rows(table_html: str) -> list[list[tuple[str, int, int]]]:
    inner_m = re.search(r"<table\b[^>]*>(.*)</table>", table_html, re.IGNORECASE | re.DOTALL)
    if not inner_m:
        return []
    inner = inner_m.group(1)
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", inner, flags=re.IGNORECASE | re.DOTALL)
    raw_rows: list[list[tuple[str, int, int]]] = []
    for tr_inner in trs:
        cells = _parse_tr_cells(tr_inner)
        if cells:
            raw_rows.append(cells)
    return raw_rows


def _ensure_grid_size(
    cells: list[list[str]],
    occupied: list[list[bool]],
    rows: int,
    cols: int,
) -> None:
    while len(cells) < rows:
        cells.append([])
        occupied.append([])
    for r in range(rows):
        while len(cells[r]) < cols:
            cells[r].append("")
            occupied[r].append(False)


def _build_grid(raw_rows: list[list[tuple[str, int, int]]]) -> ParsedHtmlTable:
    if not raw_rows:
        raise ValueError("no table rows found")

    cells: list[list[str]] = []
    occupied: list[list[bool]] = []
    merges: list[MergeRange] = []

    for row_idx, raw_row in enumerate(raw_rows):
        col_idx = 0
        for text, colspan, rowspan in raw_row:
            while True:
                _ensure_grid_size(cells, occupied, row_idx + 1, col_idx + 1)
                if col_idx < len(occupied[row_idx]) and not occupied[row_idx][col_idx]:
                    break
                col_idx += 1
                if col_idx > 500:
                    raise ValueError("table column overflow")

            end_row = row_idx + rowspan - 1
            end_col = col_idx + colspan - 1
            _ensure_grid_size(cells, occupied, end_row + 1, end_col + 1)

            cells[row_idx][col_idx] = text
            if rowspan > 1 or colspan > 1:
                merges.append(
                    MergeRange(
                        start_row=row_idx,
                        start_col=col_idx,
                        end_row=end_row,
                        end_col=end_col,
                    )
                )

            for dr in range(rowspan):
                for dc in range(colspan):
                    r = row_idx + dr
                    c = col_idx + dc
                    _ensure_grid_size(cells, occupied, r + 1, c + 1)
                    occupied[r][c] = True
                    if dr == 0 and dc == 0:
                        cells[r][c] = text
                    else:
                        cells[r][c] = ""

            col_idx += colspan

    if not cells:
        raise ValueError("empty table grid")

    width = max(len(row) for row in cells)
    for row in cells:
        while len(row) < width:
            row.append("")

    return ParsedHtmlTable(cells=cells, merges=merges)


def normalize_table_html(table_html: str) -> str:
    raw = (table_html or "").strip()
    if not raw or "<table" not in raw.lower():
        raise ValueError("table_html must contain an HTML <table>")
    return raw


def parse_html_table_grid(table_html: str) -> ParsedHtmlTable:
    """Parse HTML table into a rectangular grid and merge ranges."""
    normalized = normalize_table_html(table_html)
    raw_rows = _extract_table_rows(normalized)
    if not raw_rows:
        raise ValueError("no parseable rows in table_html")
    return _build_grid(raw_rows)


def html_table_to_xlsx_bytes(table_html: str) -> bytes:
    """Write table HTML to an .xlsx workbook with merged cells preserved."""
    from openpyxl import Workbook

    parsed = parse_html_table_grid(table_html)
    wb = Workbook()
    ws = wb.active
    ws.title = "Table"

    for r_idx, row in enumerate(parsed.cells, start=1):
        for c_idx, value in enumerate(row, start=1):
            if value:
                ws.cell(row=r_idx, column=c_idx, value=value)

    for merge in parsed.merges:
        ws.merge_cells(
            start_row=merge.start_row + 1,
            start_column=merge.start_col + 1,
            end_row=merge.end_row + 1,
            end_column=merge.end_col + 1,
        )

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
