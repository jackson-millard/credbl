from __future__ import annotations

import pytest

from credbl_ai_extract.backend.workerFunctions.markdown_sections import (
    SectionContext,
    SectionSpan,
    build_section_spans,
    extract_heading_candidate,
    normalize_om_markdown_headings,
    prepare_page_markdown,
    section_context_at_offset,
    section_type_for_hierarchy,
    table_caption_for_metadata,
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
    assert extract_heading_candidate(line) == expected


def test_normalize_promotes_u_heading_and_all_caps() -> None:
    raw = (
        "## <u>Executive Summary</u>\n\n"
        "Body paragraph.\n\n"
        "TENANT SUMMARY\n\n"
        "<table><tr><td>x</td></tr></table>\n"
    )
    out = normalize_om_markdown_headings(raw)
    assert "## Executive Summary" in out
    assert "## TENANT SUMMARY" in out
    assert "<u>" not in out


def test_prepare_page_markdown_matches_normalize() -> None:
    raw = "TENANT SUMMARY\n\nBody."
    assert prepare_page_markdown(raw) == normalize_om_markdown_headings(raw)


def test_extract_heading_candidate_skips_document_part() -> None:
    assert extract_heading_candidate("## Document part 3/12") is None


def test_build_section_spans_hierarchy() -> None:
    text = prepare_page_markdown(
        "# OPERATING STATEMENT\n\n"
        "## Income\n\n"
        "Revenue line items.\n\n"
        "## Expenses\n\n"
        "Cost line items.\n"
    )
    spans = build_section_spans(text)
    assert spans
    income_offset = text.find("Revenue line")
    ctx = section_context_at_offset(spans, income_offset)
    assert ctx.section_title == "Income"
    assert ctx.section_hierarchy == "OPERATING STATEMENT > Income"
    assert ctx.section_type == "income_statement"


def test_section_type_for_hierarchy_uses_parent_when_leaf_unknown() -> None:
    assert (
        section_type_for_hierarchy("OPERATING STATEMENT > Custom Subsection")
        == "operating_data"
    )


def test_section_context_nearest_previous_in_gap() -> None:
    spans = [
        SectionSpan(0, 10, "A", "A", "other"),
        SectionSpan(20, 30, "B", "B", "other"),
    ]
    ctx = section_context_at_offset(spans, 15, carry_in=None)
    assert ctx.section_title == "A"


def test_section_context_nearest_previous_after_last_span() -> None:
    spans = [
        SectionSpan(0, 10, "A", "A", "other"),
        SectionSpan(20, 30, "B", "B", "other"),
    ]
    ctx = section_context_at_offset(spans, 35, carry_in=None)
    assert ctx.section_title == "B"


def test_table_caption_for_metadata_filters_generic_captions() -> None:
    assert table_caption_for_metadata("PRICING", "Summary") is None
    assert table_caption_for_metadata("OPERATING STATEMENT", "Income") is None
    assert (
        table_caption_for_metadata("OPERATING STATEMENT", "Other Table Header")
        == "Other Table Header"
    )


def test_section_context_carry_in_when_no_span_covers_offset() -> None:
    carry = SectionContext(
        section_title="Carried",
        section_hierarchy="Carried",
        section_type="other",
    )
    ctx = section_context_at_offset([], 5, carry_in=carry)
    assert ctx.section_title == "Carried"
