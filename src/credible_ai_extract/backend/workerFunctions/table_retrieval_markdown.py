"""HTML table → retrieval-friendly markdown."""
from __future__ import annotations

import re
from html import unescape

def replace_html_tables_for_retrieval(markdown: str) -> str:
    """
    Replace raw HTML tables with simpler markdown that embeds better.

    - 2-column tables -> bullet key/value lines
    - Dual-panel demographics (8 col) -> split population vs income/education
    - Multi-row thead + section rows (operating statement) -> merged headers + line items
    - header-based multi-column tables -> Record blocks or bullets
    - transposed summary tables -> label/value bullets
    - fallback -> pipe-delimited bullet rows
    """
    table_pattern = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.IGNORECASE | re.DOTALL)

    def _sub(match: re.Match[str]) -> str:
        table_html = match.group(0)
        thead_rows, tbody_rows = _parse_html_table_sections(table_html)
        if not thead_rows and not tbody_rows:
            return ""
        return "\n\n" + _table_sections_to_retrieval_markdown(thead_rows, tbody_rows) + "\n\n"

    return table_pattern.sub(_sub, markdown)


_CELL_OPEN_RE = re.compile(
    r"<(th|td)\b([^>]*)>(.*?)</(?:th|td)\s*>",
    re.IGNORECASE | re.DOTALL,
)


def _parse_attr_int(attrs: str, name: str, default: int = 1) -> int:
    m = re.search(rf"{name}\s*=\s*[\"']?(\d+)", attrs, re.IGNORECASE)
    return int(m.group(1)) if m else default


def _normalize_table_cell_token(text: str) -> str:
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
        if rowspan > 1:
            # rowspan is rare in OM PDF tables; first row wins, rest padded when building grid.
            pass
        text = _normalize_table_cell_token(_clean_html_table_cell(content))
        cells.append((text, colspan, rowspan))
    return cells


def _row_logical_width(cells: list[tuple[str, int, int]]) -> int:
    return sum(max(1, c[1]) for c in cells)


def _expand_row_cells(cells: list[tuple[str, int, int]], width: int) -> list[str]:
    row = [""] * width
    pos = 0
    for text, cs, _rs in cells:
        cs = max(1, cs)
        if pos >= width:
            break
        span = min(cs, width - pos)
        row[pos] = text
        for j in range(pos + 1, pos + span):
            row[j] = ""
        pos += span
    return row


def _parse_rows_from_fragment(fragment: str) -> list[list[str]]:
    trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", fragment, flags=re.IGNORECASE | re.DOTALL)
    raw_rows: list[list[tuple[str, int, int]]] = []
    for tr_inner in trs:
        cells = _parse_tr_cells(tr_inner)
        if not cells:
            continue
        raw_rows.append(cells)
    if not raw_rows:
        return []
    width = max(_row_logical_width(r) for r in raw_rows)
    return [_expand_row_cells(r, width) for r in raw_rows]


def _parse_html_table_sections(table_html: str) -> tuple[list[list[str]], list[list[str]]]:
    inner_m = re.search(r"<table\b[^>]*>(.*)</table>", table_html, re.IGNORECASE | re.DOTALL)
    if not inner_m:
        return [], []
    inner = inner_m.group(1)
    thead_m = re.search(r"<thead\b[^>]*>(.*?)</thead>", inner, re.IGNORECASE | re.DOTALL)
    tbody_m = re.search(r"<tbody\b[^>]*>(.*?)</tbody>", inner, re.IGNORECASE | re.DOTALL)
    thead_rows: list[list[str]] = []
    tbody_rows: list[list[str]] = []
    if thead_m and tbody_m:
        thead_rows = _parse_rows_from_fragment(thead_m.group(1))
        tbody_rows = _parse_rows_from_fragment(tbody_m.group(1))
    elif thead_m:
        thead_rows = _parse_rows_from_fragment(thead_m.group(1))
        tbody_rows = []
    elif tbody_m:
        tbody_rows = _parse_rows_from_fragment(tbody_m.group(1))
    else:
        tbody_rows = _parse_rows_from_fragment(inner)
    if not thead_rows and not tbody_rows:
        return [], []
    all_rows = thead_rows + tbody_rows
    w = max(len(r) for r in all_rows)
    thead_rows = [_pad_table_row(r, w) for r in thead_rows]
    tbody_rows = [_pad_table_row(r, w) for r in tbody_rows]
    return thead_rows, tbody_rows


def _pad_table_row(row: list[str], width: int) -> list[str]:
    row = row[:width]
    return row + [""] * (width - len(row))


def _table_sections_to_retrieval_markdown(
    thead_rows: list[list[str]],
    tbody_rows: list[list[str]],
) -> str:
    if not thead_rows and not tbody_rows:
        return ""

    if thead_rows and _looks_like_demographics_dual_header([thead_rows[0]]):
        header = thead_rows[0]
        data_rows = thead_rows[1:] + tbody_rows
        return _demographics_dual_panel_to_markdown(header, data_rows)

    if not thead_rows and tbody_rows and _looks_like_demographics_dual_header([tbody_rows[0]]):
        header = tbody_rows[0]
        data_rows = tbody_rows[1:]
        return _demographics_dual_panel_to_markdown(header, data_rows)

    if thead_rows and tbody_rows and len(thead_rows) >= 2:
        merged = _merge_multiline_headers(thead_rows)
        return _tbody_with_merged_headers(merged, tbody_rows)

    rows = thead_rows + tbody_rows
    return _table_rows_to_retrieval_markdown(rows)


def _looks_like_demographics_dual_header(rows: list[list[str]]) -> bool:
    if not rows:
        return False
    header = _pad_table_row(rows[0], 8)
    if len(header) < 8:
        return False
    h = [c.strip().upper() for c in header]
    if h[0] != "POPULATION":
        return False
    if "HOUSEHOLD" not in h[4] or "INCOME" not in h[4]:
        return False
    if "MILE" not in header[1].upper() and not re.search(r"\b1\b", header[1]):
        return False
    return True


def _merge_multiline_headers(thead_rows: list[list[str]]) -> list[str]:
    if len(thead_rows) == 1:
        return thead_rows[0]
    r0 = thead_rows[0]
    r1 = thead_rows[1]
    w = max(len(r0), len(r1))
    r0 = _pad_table_row(r0, w)
    r1 = _pad_table_row(r1, w)
    merged: list[str] = []
    for i in range(w):
        a, b = r0[i].strip(), r1[i].strip()
        if a and b and a != b:
            merged.append(f"{a} / {b}")
        elif a:
            merged.append(a)
        else:
            merged.append(b)
    if w > 0 and not r1[0].strip():
        merged[0] = "Line item"
    elif w > 0 and not merged[0].strip() and r1[0].strip():
        merged[0] = r1[0]
    elif w > 0 and not merged[0].strip():
        merged[0] = "Line item"
    return _disambiguate_duplicate_psf_headers(merged, r1)


def _disambiguate_duplicate_psf_headers(headers: list[str], r1: list[str]) -> list[str]:
    """Distinguish two ``Per Square Foot`` columns (Current vs Year 2) after thead merge."""
    out = list(headers)
    psf_idx = [i for i, h in enumerate(out) if h.strip().lower() == "per square foot"]
    if len(psf_idx) != 2:
        return out
    year_col = next((i for i, h in enumerate(r1) if "year" in h.lower() and "2" in h), None)
    if year_col is not None and psf_idx[0] < year_col < psf_idx[1]:
        out[psf_idx[0]] = "Per Square Foot (Current)"
        out[psf_idx[1]] = "Per Square Foot (Year 2)"
    return out


def _record_block_from_pairs(record_idx: int, pairs: list[tuple[str, str]]) -> str:
    """One ``Record N`` block: title from first pair value, then ``- Header: cell`` lines."""
    title = pairs[0][1]
    lines = [f"Record {record_idx}: {title}"]
    for key, value in pairs:
        lines.append(f"- {_normalize_table_label(key)}: {value}")
    return "\n".join(lines)


def _tbody_with_merged_headers(headers: list[str], tbody_rows: list[list[str]]) -> str:
    resolved_headers = _synthesize_missing_headers(headers, tbody_rows)
    hw = len(resolved_headers)
    blocks: list[str] = []
    record_idx = 0
    for row in tbody_rows:
        row = _pad_table_row(row, hw)
        non_empty = [c for c in row if c.strip()]
        if len(non_empty) == 1:
            blocks.append(f"### {non_empty[0].strip()}")
            continue
        if not row[0].strip():
            continue
        pairs = [
            (resolved_headers[i], row[i])
            for i in range(hw)
            if i < len(resolved_headers)
            and resolved_headers[i].strip()
            and i < len(row)
            and row[i].strip()
        ]
        if not pairs:
            continue
        record_idx += 1
        blocks.append(_record_block_from_pairs(record_idx, pairs))
    return "\n\n".join(blocks)


def _demographics_dual_panel_to_markdown(header: list[str], data_rows: list[list[str]]) -> str:
    header = _pad_table_row(header, 8)
    left_radii = [_normalize_radius_label(header[i]) for i in range(1, 4)]
    right_radii = [_normalize_radius_label(header[i]) for i in range(5, 8)]
    lines: list[str] = []

    for row in data_rows:
        row = _pad_table_row(row, 8)
        L = row[0:4]
        R = row[4:8]
        if not any(c.strip() for c in L) and not any(c.strip() for c in R):
            continue

        left_title_only = (
            L[0].strip()
            and not any(L[i].strip() for i in range(1, 4))
            and _looks_like_demographics_section_title(L[0])
        )
        right_title_only = (
            R[0].strip()
            and not any(R[i].strip() for i in range(1, 4))
            and _looks_like_demographics_section_title(R[0])
        )

        if left_title_only and not any(R[i].strip() for i in range(4)):
            lines.append(f"### {L[0].strip()}")
            continue
        if right_title_only and not any(L[i].strip() for i in range(4)):
            lines.append(f"### {R[0].strip()}")
            continue

        if right_title_only and not left_title_only:
            lines.extend(_format_radius_metrics(L[0], L[1:4], left_radii))
            lines.append(f"### {R[0].strip()}")
            continue

        if left_title_only and not right_title_only:
            lines.append(f"### {L[0].strip()}")
            lines.extend(_format_radius_metrics(R[0], R[1:4], right_radii))
            continue

        if left_title_only and right_title_only:
            lines.append(f"### {L[0].strip()} / {R[0].strip()}")
            continue

        if L[0].strip() and any(L[i].strip() for i in range(1, 4)):
            lines.extend(_format_radius_metrics(L[0], L[1:4], left_radii))
        if R[0].strip() and not right_title_only and any(R[i].strip() for i in range(1, 4)):
            lines.extend(_format_radius_metrics(R[0], R[1:4], right_radii))

    return "\n".join(lines)


def _normalize_radius_label(s: str) -> str:
    t = s.strip()
    if re.fullmatch(r"\d+", t):
        return f"{t} mile(s)"
    return t


def _looks_like_demographics_section_title(text: str) -> bool:
    t = text.strip().upper()
    if len(t) < 3:
        return False
    if re.fullmatch(r"[\d,$.%\s-]+", text.strip()):
        return False
    return True


def _format_radius_metrics(metric: str, values: list[str], radii: list[str]) -> list[str]:
    out: list[str] = []
    m = metric.strip()
    if not m:
        return out
    for val, rad in zip(values, radii):
        v = val.strip()
        if v:
            out.append(f"- {m} ({rad}): {v}")
    return out


def _parse_html_table_rows(table_html: str) -> list[list[str]]:
    """Flatten thead+tbody for tests and callers that expect a single row list."""
    thead_rows, tbody_rows = _parse_html_table_sections(table_html)
    return thead_rows + tbody_rows


def _clean_html_table_cell(cell_html: str) -> str:
    text = re.sub(r"<.*?>", " ", cell_html, flags=re.DOTALL)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _table_rows_to_retrieval_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""

    # Case 1: simple 2-column key/value table
    if rows and all(len(row) == 2 for row in rows):
        return "\n".join(
            f"- {key}: {value}" for key, value in rows if key.strip() or value.strip()
        )

    # Case 2: transposed table:
    if (
        len(rows) >= 2
        and len(rows[0]) == len(rows[1])
        and _looks_like_value_row(rows[0])
        and _looks_like_label_row(rows[1])
    ):
        values = rows[0]
        labels = rows[1]
        return "\n".join(
            f"- {_normalize_table_label(label)}: {value}"
            for label, value in zip(labels, values)
        )

    # Case 3: header row + data rows
    if len(rows) >= 2 and _looks_like_header_row(rows[0]):
        headers = rows[0]
        data_rows = rows[1:]
        resolved_headers = _synthesize_missing_headers(headers, data_rows)
        width = len(resolved_headers)
        record_blocks: list[str] = []
        for idx, row in enumerate(data_rows, start=1):
            row = _pad_table_row(row, width)
            pairs = [
                (resolved_headers[i], row[i])
                for i in range(width)
                if resolved_headers[i].strip() and row[i].strip()
            ]
            if not pairs:
                continue
            record_blocks.append(_record_block_from_pairs(idx, pairs))

        if record_blocks:
            return "\n\n".join(record_blocks)

    return "\n".join("- " + " | ".join(row) for row in rows)


def _normalize_table_label(label: str) -> str:
    label = label.strip()
    label = re.sub(r"\s+", " ", label)
    return label.title() if label.isupper() else label


def _synthesize_missing_headers(headers: list[str], data_rows: list[list[str]]) -> list[str]:
    """Fill blank header cells so numeric/value columns are not dropped."""
    resolved = [h.strip() for h in headers]
    n = len(resolved)
    for i in range(n):
        if resolved[i]:
            continue
        if not _column_has_any_values(data_rows, i):
            continue
        left = _nearest_nonempty_left(resolved, i)
        right = _nearest_nonempty_right(resolved, i)
        if left is not None:
            base = resolved[left]
            offset = i - left
            if offset == 1:
                resolved[i] = f"{base} Value"
            else:
                resolved[i] = f"{base} Value {offset}"
        elif right is not None:
            base = resolved[right]
            resolved[i] = f"{base} Value"
        else:
            resolved[i] = f"Column {i + 1}"
    return _dedupe_headers(resolved)


def _column_has_any_values(rows: list[list[str]], idx: int) -> bool:
    return any(idx < len(r) and r[idx].strip() for r in rows)


def _nearest_nonempty_left(items: list[str], idx: int) -> int | None:
    for j in range(idx - 1, -1, -1):
        if items[j].strip():
            return j
    return None


def _nearest_nonempty_right(items: list[str], idx: int) -> int | None:
    for j in range(idx + 1, len(items)):
        if items[j].strip():
            return j
    return None


def _dedupe_headers(headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for h in headers:
        k = h.strip()
        if not k:
            out.append(k)
            continue
        seen[k] = seen.get(k, 0) + 1
        if seen[k] == 1:
            out.append(k)
        else:
            out.append(f"{k} {seen[k]}")
    return out


def _looks_like_value_row(row: list[str]) -> bool:
    valueish = sum(1 for cell in row if re.search(r"\d|\$|%", cell))
    return valueish >= max(1, len(row) // 2)


def _looks_like_label_row(row: list[str]) -> bool:
    labelish = sum(
        1
        for cell in row
        if re.search(r"[A-Za-z]", cell) and not re.fullmatch(r"[\d$,.%()-]+", cell)
    )
    return labelish >= max(1, len(row) // 2)


def _looks_like_header_row(row: list[str]) -> bool:
    headerish = sum(
        1
        for cell in row
        if re.search(r"[A-Za-z]", cell) and len(cell) <= 80
    )
    return headerish >= max(1, len(row) // 2)
