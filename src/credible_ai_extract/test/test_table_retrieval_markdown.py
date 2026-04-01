"""Unit tests for HTML table → retrieval markdown in ``pdf_to_markdown``."""

from __future__ import annotations

from credible_ai_extract.backend.workerFunctions.table_retrieval_markdown import (
    replace_html_tables_for_retrieval,
)

# 2-column snapshot (from busse.md Demographics | 3-Mile Radius)
HTML_DEMO_SNAPSHOT = """
<table>
  <tbody>
    <tr>
        <td>2023 Population</td>
        <td>63,294</td>
    </tr>
    <tr>
        <td>2023 Daytime Population</td>
        <td>141,076</td>
    </tr>
    <tr>
        <td>2023 Avg. Household Income</td>
        <td>$92,807</td>
    </tr>
  </tbody>
</table>
"""

# Composite demographics header + two data rows (population + education banner)
HTML_DEMO_DUAL = """
<table>
  <thead>
    <tr>
        <th>POPULATION</th>
        <th>1 MILE</th>
        <th>3 MILES</th>
        <th>5 MILES</th>
        <th>HOUSEHOLD INCOME</th>
        <th>1 MILE</th>
        <th>3 MILES</th>
        <th>5 MILES</th>
    </tr>
  </thead>
  <tbody>
    <tr>
        <td>2020 Census</td>
        <td>467</td>
        <td>63,831</td>
        <td>221,884</td>
        <td colspan="4">EDUCATIONAL ATTAINMENT</td>
    </tr>
    <tr>
        <td>2010 Census</td>
        <td>498</td>
        <td>62,457</td>
        <td>216,251</td>
        <td>High School Graduate (12)</td>
        <td>32.3%</td>
        <td>28.0%</td>
        <td>25.7%</td>
    </tr>
  </tbody>
</table>
"""

# Operating statement style: two-row thead, section row, line item
HTML_OPERATING = """
<table>
  <thead>
    <tr>
        <th colspan="7">Income</th>
    </tr>
    <tr>
        <th>EMPTY</th>
        <th>Current</th>
        <th>EMPTY</th>
        <th>Per Square Foot</th>
        <th>Year 2</th>
        <th>EMPTY</th>
        <th>Per Square Foot</th>
    </tr>
  </thead>
  <tbody>
    <tr>
        <td>Scheduled Base Rental Income</td>
        <td>126,840</td>
        <td>EMPTY</td>
        <td>28.19</td>
        <td>127,596</td>
        <td>EMPTY</td>
        <td>28.35</td>
    </tr>
    <tr>
        <td colspan="7">Expense Reimbursement Income (NNN)</td>
    </tr>
    <tr>
        <td>CAM</td>
        <td>26,533</td>
        <td>EMPTY</td>
        <td>5.90</td>
        <td>27,329</td>
        <td>EMPTY</td>
        <td>6.07</td>
    </tr>
  </tbody>
</table>
"""

# Operating data with unlabeled value columns under Current/Year 2 groups.
HTML_OPERATING_DATA = """
<table>
  <thead>
    <tr>
        <th>Income</th>
        <th colspan="2">Current</th>
        <th colspan="2">Year 2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
        <td>Total Reimbursement Income</td>
        <td>114.6%</td>
        <td>$145,298</td>
        <td>114.7%</td>
        <td>$146,401</td>
    </tr>
    <tr>
        <td>Net Cash Flow After Debt Service</td>
        <td>6.87%</td>
        <td>$39,586</td>
        <td>6.99%</td>
        <td>$40,265</td>
    </tr>
  </tbody>
</table>
"""


def test_two_column_snapshot_bullets() -> None:
    out = replace_html_tables_for_retrieval(HTML_DEMO_SNAPSHOT)
    assert "- 2023 Population: 63,294" in out
    assert "- 2023 Daytime Population: 141,076" in out
    assert "$92,807" in out
    assert "<table" not in out.lower()


def test_demographics_dual_panel_colspan_section() -> None:
    out = replace_html_tables_for_retrieval(HTML_DEMO_DUAL)
    assert "- 2020 Census (1 MILE): 467" in out
    assert "### EDUCATIONAL ATTAINMENT" in out
    assert "- 2010 Census (1 MILE): 498" in out
    assert "- High School Graduate (12) (1 MILE): 32.3%" in out
    assert "<table" not in out.lower()


def test_operating_statement_merged_thead_and_sections() -> None:
    out = replace_html_tables_for_retrieval(HTML_OPERATING)
    assert "Record 1: Scheduled Base Rental Income" in out
    assert "- Line item: Scheduled Base Rental Income" in out
    assert "- Current: 126,840" in out
    assert "- Per Square Foot (Current): 28.19" in out
    assert "- Year 2: 127,596" in out
    assert "- Per Square Foot (Year 2): 28.35" in out
    assert "### Expense Reimbursement Income (NNN)" in out
    assert "Record 2: CAM" in out
    assert "- Current: 26,533" in out
    assert " — " not in out
    assert "<table" not in out.lower()


def test_operating_data_preserves_unlabeled_value_columns() -> None:
    out = replace_html_tables_for_retrieval(HTML_OPERATING_DATA)
    assert "Total Reimbursement Income" in out
    assert "Current: 114.6%" in out
    assert "Current Value: $145,298" in out
    assert "Year 2: 114.7%" in out
    assert "Year 2 Value: $146,401" in out
    assert "Current Value: $39,586" in out
    assert "Year 2 Value: $40,265" in out
