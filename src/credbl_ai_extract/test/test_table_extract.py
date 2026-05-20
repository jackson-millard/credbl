from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("openpyxl")
pytest.importorskip("qdrant_client")

from credbl_ai_extract.backend.html_table_grid import (
    html_table_to_xlsx_bytes,
    parse_html_table_grid,
)
from credbl_ai_extract.backend.table_extract import (
    list_table_summaries_for_org,
    paginate_summaries,
    resolve_file_name,
    _payload_to_summary,
)


def _scratch_table_html() -> str:
    return Path(__file__).resolve().parent.joinpath(
        "markdowns", "test", "scratch.md"
    ).read_text()


def test_resolve_file_name_prefers_upload_name() -> None:
    assert resolve_file_name({"upload_file_name": "OM.pdf", "key": "hash/x.pdf"}) == "OM.pdf"


def test_payload_to_summary_skips_non_table() -> None:
    assert _payload_to_summary({"is_table": False, "table_df": "<table></table>"}) is None


def test_parse_html_table_grid_scratch_colspan_row() -> None:
    parsed = parse_html_table_grid(_scratch_table_html())
    last_row = parsed.cells[-1]
    assert last_row[0] == "Occupied Tenants: 2"
    assert last_row[7] == "Occupied GLA: 100.00%"
    assert last_row[1] == ""
    assert len(parsed.merges) >= 2
    footer_merges = [m for m in parsed.merges if m.start_row == len(parsed.cells) - 1]
    assert any(m.end_col - m.start_col + 1 == 7 for m in footer_merges)


def test_html_table_to_xlsx_bytes_scratch_merges() -> None:
    from openpyxl import load_workbook
    from io import BytesIO

    xlsx = html_table_to_xlsx_bytes(_scratch_table_html())
    wb = load_workbook(BytesIO(xlsx))
    ws = wb.active
    assert ws.cell(row=5, column=1).value == "Occupied Tenants: 2"
    assert ws.cell(row=5, column=8).value == "Occupied GLA: 100.00%"
    merged_ranges = list(ws.merged_cells.ranges)
    assert len(merged_ranges) >= 2


def test_paginate_summaries() -> None:
    from credbl_ai_extract.backend.table_extract import TableSummary

    items = [
        TableSummary(
            chunk_id=f"id:{i}",
            property_id="p1",
            property_address="A St",
            city=None,
            zip=None,
            file_name="f.pdf",
            section_title=f"Section {i}",
            chunk_index=i,
        )
        for i in range(5)
    ]
    page, total = paginate_summaries(items, page=2, page_size=10)
    assert total == 5
    assert len(page) == 0


def test_list_table_summaries_scroll_loop() -> None:
    point1 = MagicMock(
        payload={
            "is_table": True,
            "table_df": "<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
            "chunk_id": "prop:0",
            "property_id": "prop",
            "property_address": "123 Main",
            "chunk_index": 0,
        }
    )
    point2 = MagicMock(
        payload={
            "is_table": True,
            "table_df": "<table><tr><th>B</th></tr><tr><td>2</td></tr></table>",
            "chunk_id": "prop:1",
            "property_id": "prop",
            "property_address": "123 Main",
            "chunk_index": 1,
        }
    )
    client = MagicMock()
    client.scroll.side_effect = [
        ([point1, point2], "next"),
        ([], None),
    ]

    rows = list_table_summaries_for_org(
        client,
        "my_collection",
        org_id="org_1",
        scroll_batch_size=2,
        max_points=100,
    )

    assert len(rows) == 2
    assert client.scroll.call_count == 2
