"""app.core.row_ids: the row-id, paging and refusal helpers every row-by-row
table tool shares. The bill tools now read them from here; their own words
must come out exactly as before the move (pinned against the literal texts
the bill tools printed at origin/main c81842d7)."""

from __future__ import annotations

import hashlib
import json

import pytest

from app.core import bill_aggregate as agg
from app.core import row_ids


def _old_digest(items):
    blob = json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@pytest.mark.parametrize("items", [
    [[1, ["Bill 1", "Part A"], "A1", "Concrete", "m3", "12.5", "300", "3750", [4]]],
    {"b": [1, 2], "a": "Ünïcode"},
])
def test_digest_and_fingerprint_are_the_old_sha256_cut(items):
    assert row_ids.digest(items) == _old_digest(items)
    assert row_ids.fingerprint(items) == _old_digest(items)[:6]
    assert len(row_ids.fingerprint(items)) == 6


def test_fingerprint_moves_with_any_cell_and_not_with_key_order():
    a = [["x", "1"], ["y", "2"]]
    b = [["x", "1"], ["y", "3"]]
    assert row_ids.fingerprint(a) != row_ids.fingerprint(b)
    assert row_ids.digest({"p": 1, "q": 2}) == row_ids.digest({"q": 2, "p": 1})


@pytest.mark.parametrize("n, page, want_page, want_count, want_len", [
    (0, 1, 1, 1, 0),                                         # empty: one empty page
    (row_ids.READ_PAGE_LINES, 1, 1, 1, row_ids.READ_PAGE_LINES),  # exactly one page
    (row_ids.READ_PAGE_LINES + 1, 2, 2, 2, 1),               # one line over
    (row_ids.READ_PAGE_LINES + 1, 9, 2, 2, 1),               # past the end: last page
    (row_ids.READ_PAGE_LINES + 1, 0, 1, 2, row_ids.READ_PAGE_LINES),   # below 1: first
    (row_ids.READ_PAGE_LINES + 1, -3, 1, 2, row_ids.READ_PAGE_LINES),
])
def test_page_of_bounds(n, page, want_page, want_count, want_len):
    lines = list(range(n))
    shown, got_page, count = row_ids.page_of(lines, page)
    assert (got_page, count, len(shown)) == (want_page, want_count, want_len)
    start = (want_page - 1) * row_ids.READ_PAGE_LINES
    assert shown == lines[start:start + want_len]


@pytest.mark.parametrize("tool, key, part, want", [
    ("bill_rows_read", "section", 3, "call bill_rows_read again with section=3, page=2 for the next page"),
    ("table_rows_read", "sheet", 1, "call table_rows_read again with sheet=1, page=2 for the next page"),
    ("table_rows_read", "sheet", None, "call table_rows_read again with page=2 for the next page"),
    ("table_rows_read", "sheet", 0, "call table_rows_read again with sheet=0, page=2 for the next page"),
])
def test_next_page_names_the_tool_and_part(tool, key, part, want):
    assert row_ids.next_page(tool, 1, 2, key, part) == want


@pytest.mark.parametrize("page, count", [(2, 2), (3, 2), (1, 1)])
def test_next_page_is_empty_on_the_last_page(page, count):
    assert row_ids.next_page("table_rows_read", page, count, "sheet", 1) == ""


@pytest.mark.parametrize("rid, ok", [
    ("abc123-1.2", True), ("000000-0.0", True), ("ffffff-12.30", True),
    ("abc123-01.1", False), ("abc123-1.01", False), ("ABC123-1.1", False),
    ("abc12-1.1", False), ("abc123-1.1 ", False), ("abc123-١.1", False), ("", False),
])
def test_row_id_shape(rid, ok):
    assert bool(row_ids.ROW_ID_RE.fullmatch(rid)) is ok


def test_bill_words_are_unchanged_by_the_move():
    assert agg.REREAD == ("this bill was read again since that id was given; read the section "
                          "again with bill_rows_read")
    assert agg.UNKNOWN_ID == "no row has this id in this bill; read the section with bill_rows_read for its ids"
    assert agg.NOT_AN_ID == "not a row id; ids look like abc123-12.3 and come from bill_rows_read"
    assert agg.NO_IDS == ("name the rows by id: read the bill's sections with bill_rows_read, then its "
                          "section's rows, and pass the ids of the rows the question means")
    assert agg._next_page(1, 3, 2) == "call bill_rows_read again with section=2, page=2 for the next page"
    assert agg._next_page(1, 3, None) == "call bill_rows_read again with page=2 for the next page"
    assert agg.READ_PAGE_LINES == row_ids.READ_PAGE_LINES == 100


def test_refusals_carry_each_tools_own_words():
    bill = row_ids.refusals("bill", "section", "bill_rows_read")
    table = row_ids.refusals("workbook", "sheet", "table_rows_read")
    assert set(bill) == set(table) == {"reread", "unknown", "not_an_id", "no_ids"}
    for key in bill:
        assert bill[key] != table[key]
        assert "table_rows_read" in table[key] and "bill" not in table[key]
    assert table["unknown"] == ("no row has this id in this workbook; read the sheet with "
                                "table_rows_read for its ids")
    assert table["no_ids"].startswith("name the rows by id: read the workbook's sheets with table_rows_read")
