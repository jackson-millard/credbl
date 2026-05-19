"""Document-level OM section indexing for PDF/Word markdown (heading-first metadata)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import TextNode

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_U_HEADING_RE = re.compile(r"^\s*<u>([^<]+)</u>\s*$", re.IGNORECASE)
_SIMPLE_HTML_RE = re.compile(r"</?u>", re.IGNORECASE)
_DOCUMENT_PART_LINE_RE = re.compile(
    r"^#*\s*document part \d+/\d+\s*$",
    re.IGNORECASE,
)
_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)

_SECTION_TYPE_BY_NORMALIZED_KEY: dict[str, str] = {
    "executive summary": "executive_summary",
    "investment highlights": "investment_highlights",
    "tenant summary": "tenant_summary",
    "operating data": "operating_data",
    "operating statement": "operating_data",
    "returns": "returns",
    "property overview": "property_overview",
    "site overview": "site_overview",
    "demographics": "demographics",
    "location overview": "location_overview",
    "sale comparables": "sale_comparables",
    "lease comparables": "lease_comparables",
    "rent roll": "rent_roll",
    "financial summary": "financial_summary",
    "income": "income_statement",
    "expenses": "expenses",
    "capitalization": "capitalization",
    "financing": "financing",
}

_HEADER_PATH_SEP = " > "


@dataclass(frozen=True)
class SectionSpan:
    start_char: int
    end_char: int
    section_title: str | None
    section_hierarchy: str | None
    section_type: str


@dataclass(frozen=True)
class SectionContext:
    section_title: str | None
    section_hierarchy: str | None
    section_type: str


def section_type_for_title(title: str | None) -> str:
    if not title:
        return "other"
    key = _normalize_section_key(title)
    return _SECTION_TYPE_BY_NORMALIZED_KEY.get(key, "other")


def _normalize_section_key(title: str) -> str:
    t = title.strip().lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _strip_outer_u_html(line: str) -> str:
    m = _U_HEADING_RE.match(line.strip())
    if m:
        return m.group(1).strip()
    return _SIMPLE_HTML_RE.sub("", line).strip()


def extract_heading_candidate(line: str) -> str | None:
    """Best-effort heading from a single line (markdown, <u>, short titles)."""
    raw = line.strip()
    if not raw:
        return None
    if raw.startswith("#"):
        raw = raw.lstrip("#").strip()
        if not raw:
            return None
    raw = _strip_outer_u_html(raw)
    if not raw:
        return None
    if _DOCUMENT_PART_LINE_RE.match(raw) or _DOCUMENT_PART_LINE_RE.match(line.strip()):
        return None
    if len(raw) > 120:
        return None
    letters = [c for c in raw if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(raw.split()) <= 12:
        return raw.strip()[:300]
    words = raw.split()
    if len(words) <= 10 and len(raw) <= 100:
        if not any(w.startswith(("-", "*", "•")) for w in words):
            if raw.endswith("."):
                return None
            return raw.strip()[:300]
    return None


def extract_all_caps_heading_candidate(line: str) -> str | None:
    """OM brochure headings for normalize_om_markdown_headings (ALL-CAPS lines only)."""
    raw = line.strip()
    if not raw or raw.startswith("#"):
        return None
    raw = _strip_outer_u_html(raw)
    if not raw or _DOCUMENT_PART_LINE_RE.match(raw):
        return None
    if len(raw) > 120:
        return None
    letters = [c for c in raw if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(raw.split()) <= 12:
        return raw.strip()[:300]
    return None


def _clean_atx_heading_line(line: str) -> str | None:
    m = _ATX_HEADING_RE.match(line.strip())
    if not m:
        return None
    level = len(m.group(1))
    title = _strip_outer_u_html(m.group(2).strip())
    if not title or _DOCUMENT_PART_LINE_RE.match(title):
        return None
    return f"{'#' * level} {title}"


def normalize_om_markdown_headings(text: str) -> str:
    """Promote OM-style headings to ATX and strip underline HTML before section indexing."""
    lines = text.split("\n")
    out: list[str] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if _TABLE_OPEN_RE.search(stripped):
            in_table = True
        if in_table:
            out.append(line)
            if _TABLE_CLOSE_RE.search(stripped):
                in_table = False
            continue
        if _DOCUMENT_PART_LINE_RE.match(stripped):
            out.append(line)
            continue
        atx = _clean_atx_heading_line(line)
        if atx:
            out.append(atx)
            continue
        cand = extract_all_caps_heading_candidate(line)
        if cand:
            out.append(f"## {cand}")
            continue
        out.append(line)
    return "\n".join(out)


def prepare_page_markdown(text: str) -> str:
    """Normalize OM headings for section indexing and chunking (caller strips analysis blocks)."""
    return normalize_om_markdown_headings(text)


def _title_from_section_text(section_text: str) -> str | None:
    for line in section_text.split("\n"):
        s = line.strip()
        if not s:
            continue
        m = _ATX_HEADING_RE.match(s)
        if m:
            title = _strip_outer_u_html(m.group(2).strip())
            return title[:300] if title else None
        cand = extract_heading_candidate(s)
        if cand:
            return cand
        break
    return None


def _parse_header_path(header_path: str) -> list[str]:
    if not header_path:
        return []
    parts = [p.strip() for p in header_path.split(_HEADER_PATH_SEP) if p.strip()]
    return parts


def section_type_for_hierarchy(hierarchy: str | None) -> str:
    """Map section_type from breadcrumb leaf to root (first known OM section type wins)."""
    for part in reversed(_parse_header_path(hierarchy or "")):
        section_type = section_type_for_title(part)
        if section_type != "other":
            return section_type
    return "other"


def _hierarchy_from_parents_and_title(parents: list[str], title: str | None) -> str | None:
    chain: list[str] = []
    for p in parents:
        if p and (not chain or chain[-1] != p):
            chain.append(p)
    if title:
        if not chain or chain[-1] != title:
            chain.append(title)
    if not chain:
        return None
    return _HEADER_PATH_SEP.join(chain)


def build_section_spans(normalized_text: str) -> list[SectionSpan]:
    """Build char-offset section spans from pre-normalized page markdown (see prepare_page_markdown)."""
    if not normalized_text.strip():
        return []

    parser = MarkdownNodeParser.from_defaults(header_path_separator=_HEADER_PATH_SEP)
    mdp_nodes = parser.get_nodes_from_node(TextNode(text=normalized_text))

    spans: list[SectionSpan] = []
    search_from = 0
    for node in mdp_nodes:
        section_text = (node.text or "").strip()
        if not section_text:
            continue
        start = node_start_offset(normalized_text, section_text, search_from)
        if start < 0:
            continue
        end = start + len(section_text)
        search_from = max(search_from, start + 1)

        header_path = str((node.metadata or {}).get("header_path") or "")
        parents = _parse_header_path(header_path)
        title = _title_from_section_text(section_text)
        hierarchy = _hierarchy_from_parents_and_title(parents, title)

        spans.append(
            SectionSpan(
                start_char=start,
                end_char=end,
                section_title=title,
                section_hierarchy=hierarchy,
                section_type=section_type_for_hierarchy(hierarchy),
            )
        )

    if not spans and normalized_text.strip():
        spans.append(
            SectionSpan(
                start_char=0,
                end_char=len(normalized_text),
                section_title=None,
                section_hierarchy=None,
                section_type="other",
            )
        )
    return spans


def _context_from_span(span: SectionSpan) -> SectionContext:
    return SectionContext(
        section_title=span.section_title,
        section_hierarchy=span.section_hierarchy,
        section_type=span.section_type,
    )


def section_context_at_offset(
    spans: list[SectionSpan],
    offset: int,
    *,
    carry_in: SectionContext | None = None,
) -> SectionContext:
    if offset < 0:
        offset = 0
    containing: SectionSpan | None = None
    nearest_previous: SectionSpan | None = None
    for span in spans:
        if span.start_char <= offset < span.end_char:
            containing = span
            break
        if span.start_char <= offset:
            if nearest_previous is None or span.start_char > nearest_previous.start_char:
                nearest_previous = span
    if containing is not None:
        return _context_from_span(containing)
    if nearest_previous is not None:
        return _context_from_span(nearest_previous)
    if carry_in is not None:
        return carry_in
    return SectionContext(section_title=None, section_hierarchy=None, section_type="other")


def node_start_offset(full_text: str, node_text: str, search_from: int) -> int:
    """Monotonic search for node text start in full document text."""
    snippet = (node_text or "").strip()
    if not snippet:
        return search_from
    idx = full_text.find(snippet, search_from)
    if idx >= 0:
        return idx
    first_line = snippet.split("\n", 1)[0].strip()
    if len(first_line) >= 20:
        idx = full_text.find(first_line[:200], search_from)
        if idx >= 0:
            return idx
    return search_from


_GENERIC_TABLE_CAPTIONS = frozenset(
    {
        "summary",
        "total",
        "totals",
        "notes",
        "income",
        "expenses",
        "rent roll",
    }
)


def _looks_like_column_header_caption(caption: str) -> bool:
    if " / " in caption:
        return True
    return _normalize_section_key(caption) in _GENERIC_TABLE_CAPTIONS


def table_caption_for_metadata(
    indexed_title: str | None,
    raw_caption: str | None,
) -> str | None:
    """Distinct table caption for chunk metadata; never overwrites indexed section fields."""
    if not raw_caption:
        return None
    if _looks_like_column_header_caption(raw_caption):
        return None
    if indexed_title and raw_caption == indexed_title:
        return None
    return raw_caption
