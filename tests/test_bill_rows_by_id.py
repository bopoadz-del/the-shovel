"""The model reads a bill's rows and names them by id; code checks the ids,
sums the rows named and states what it did not add (app.core.bill_aggregate,
app.agents.base.bill_rows).

Every bill here is built in the test and written through the derivation's
own ``write_bill_workbook`` (one sheet per heading path), so the reader runs
on the real sheet layout. Two of them have the shapes the stored copy of a
real priced bill has:

* a section whose heading holds the words of its first item (the item's
  first line was stored as the heading), its other items below, and the
  page's carry line;
* one table printed over two sheets, each closed by its own carry line.

No word selects a row anywhere in this file: the rows are named by id.
"""

from __future__ import annotations

import json

import pytest

from app.agents.base import bill_rows as tool
from app.agents.base.bill_rows import (
    handle_bill_rows_aggregate,
    handle_bill_rows_read,
    read_hits,
    row_ids,
    whole,
)
from app.agents.base.tools import bill_rows_statement
from app.agents.core.tool_registry import ToolCall
from app.core import bill_aggregate as agg
from app.core import bill_table_geometry as g


def _row(path, page, ref, desc, unit="", qty="", rate="", amount=""):
    fields = {"description": desc}
    for k, v in (("unit", unit), ("quantity", qty), ("rate", rate), ("total", amount)):
        if v:
            fields[k] = v
    return g.BillRow(section=path[-1], source_page=page, fields=fields,
                     extra={"Item": ref} if ref else {}, path=tuple(path))


SECURITY = ("Bill No. 4 - Security", "Gate cameras on poles for vehicle plate")
#: The heading holds the first item's words; its row prints only the rest.
CAMERAS = [
    _row(SECURITY, 66, "", "reading (External)", "Nr", "157", "15,000", "2,355,000.00"),
    _row(SECURITY, 66, "B", "Dome camera (External)", "Nr", "323", "5,500", "1,776,500.00"),
    _row(SECURITY, 66, "C", "Pan tilt zoom camera", "Nr", "40", "6,200", "248,000.00"),
    _row(SECURITY, 66, "", "Carried to Collection", amount="4,379,500.00"),
]

STORM = "Bill No. 7 - Storm water"
PITS_1 = (STORM, "Chambers")
PITS_2 = (STORM, "Chambers 2")
#: One table over two sheets: 7 rows on p.31, 6 more of the same size on
#: p.32 before a larger size starts, each sheet closed by its carry line.
CHAMBERS = [
    *[_row(PITS_1, 31, ref, f"Size 1.5 x 1.5m, depth {d}", "No", q, r, a)
      for ref, d, q, r, a in [
          ("A", "1.5-2.0m", "18", "17,000", "306,000.00"),
          ("B", "2.0-2.5m", "26", "19,200", "499,200.00"),
          ("C", "2.5-3.0m", "64", "21,500", "1,376,000.00"),
          ("D", "3.0-3.5m", "22", "25,000", "550,000.00"),
          ("E", "3.5-4.0m", "15", "31,000", "465,000.00"),
          ("F", "4.0-4.5m", "7", "36,000", "252,000.00"),
          ("G", "4.5-5.0m", "2", "38,500", "77,000.00")]],
    _row(PITS_1, 31, "", "Carried to Collection", amount="3,525,200.00"),
    *[_row(PITS_2, 32, ref, f"Size {s}, depth {d}", "No", q, r, a)
      for ref, s, d, q, r, a in [
          ("A", "1.5 x 1.5m", "5.0-5.5m", "1", "40,000", "40,000.00"),
          ("B", "1.5 x 1.5m", "6.0-6.5m", "1", "42,000", "42,000.00"),
          ("C", "1.5 x 1.5m", "6.5-7.0m", "1", "45,000", "45,000.00"),
          ("D", "1.5 x 1.5m", "7.0-7.5m", "1", "50,000", "50,000.00"),
          ("E", "1.5 x 1.5m", "7.5-8.0m", "1", "60,000", "60,000.00"),
          ("F", "1.5 x 1.5m", "18-18.5m", "1", "100,000", "100,000.00"),
          ("G", "1.8 x 1.8m", "2.0-2.5m", "2", "19,000", "38,000.00")]],
    _row(PITS_2, 32, "", "Carried to Collection", amount="375,000.00"),
]


def _rows(tmp_path, bill, name="bill.xlsx"):
    path = tmp_path / name
    g.write_bill_workbook(bill, str(path))
    return agg.read_sheet_rows(str(path))


def _items(tmp_path, bill):
    return agg.join_page_continuations(_rows(tmp_path, bill))


def _ids(read: dict) -> list[str]:
    return [line.split(" | ", 1)[0] for line in read["rows"]]


def _item_ids(read: dict) -> list[str]:
    return [line.split(" | ", 1)[0] for line in read["rows"] if line.endswith("| item")]


# ── the read ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bill, sections, items, last", [
    (CAMERAS, 1, [3], ["collection"]),
    (CHAMBERS, 2, [7, 7], ["collection", "collection"]),
], ids=["cameras", "chambers"])
def test_index_lists_every_section_with_its_items_and_last_line(tmp_path, bill, sections, items, last):
    out = agg.read_bill(_items(tmp_path, bill))
    assert out["status"] == "success"
    assert out["sections_total"] == sections
    assert [s["items"] for s in out["sections"]] == items
    assert [s["total_lines"] for s in out["sections"]] == [1] * sections
    assert [s["last_line"] for s in out["sections"]] == last


def _two_sections(first_path, second_path):
    return [_row(first_path, 10, "A", "Kerb type 1", "m", "120", "45", "5,400.00"),
            _row(second_path, 11, "A", "Paving block 80mm", "m2", "300", "60", "18,000.00")]


@pytest.mark.parametrize("bill, first, second", [
    (CHAMBERS, (0, list(PITS_1)), (1, ["Chambers 2"])),
    (_two_sections(("Bill No. 2 - Roads", "Kerbs"), ("Bill No. 2 - Roads", "Paving")),
     (0, ["Bill No. 2 - Roads", "Kerbs"]), (1, ["Paving"])),
    # Nothing shared: the second section prints its whole heading.
    (_two_sections(("Bill No. 2 - Roads", "Kerbs"), ("Bill No. 3 - Drainage", "Paving")),
     (0, ["Bill No. 2 - Roads", "Kerbs"]), (0, ["Bill No. 3 - Drainage", "Paving"])),
], ids=["chambers", "roads-shared", "nothing-shared"])
def test_index_prints_a_shared_heading_once(tmp_path, bill, first, second):
    out = agg.read_bill(_items(tmp_path, bill))
    one, two = out["sections"]
    assert (one["depth"], one["heading"]) == first
    # A level the previous line already printed is not printed again.
    assert (two["depth"], two["heading"]) == second


@pytest.mark.parametrize("bill, heading, descriptions", [
    (CAMERAS, list(SECURITY), ["reading (External)", "Dome camera (External)",
                               "Pan tilt zoom camera", "Carried to Collection"]),
    (CHAMBERS, list(PITS_1), [f"Size 1.5 x 1.5m, depth {d}" for d in (
        "1.5-2.0m", "2.0-2.5m", "2.5-3.0m", "3.0-3.5m", "3.5-4.0m", "4.0-4.5m", "4.5-5.0m")]
     + ["Carried to Collection"]),
], ids=["cameras", "chambers"])
def test_a_section_is_read_whole_under_its_heading_with_ids(tmp_path, bill, heading, descriptions):
    out = agg.read_bill(_items(tmp_path, bill), section=1)
    assert out["heading"] == heading
    assert out["columns"] == agg.ROW_COLUMNS
    assert [line.split(" | ")[3] for line in out["rows"]] == descriptions
    fp = out["bill"]
    assert _ids(out) == [f"{fp}-1.{n}" for n in range(1, len(descriptions) + 1)]
    # The carry line is printed where it stands, with its kind.
    assert out["rows"][-1].endswith("| collection")


@pytest.mark.parametrize("section, rows_total", [(1, 8), (2, 8)])
def test_section_of_the_second_sheet(tmp_path, section, rows_total):
    out = agg.read_bill(_items(tmp_path, CHAMBERS), section=section)
    assert out["rows_total"] == rows_total
    assert out["heading"] == list((PITS_1, PITS_2)[section - 1])


@pytest.mark.parametrize("section", [0, 3, -1])
def test_a_section_the_bill_does_not_have_is_an_error_naming_the_range(tmp_path, section):
    out = agg.read_bill(_items(tmp_path, CHAMBERS), section=section)
    assert out["status"] == "error"
    assert "sections 1 to 2" in out["error"]


def _long_section(n):
    return [_row(("Bill No. 9 - Roads", "Kerbs"), 5 + i // 40, f"K{i}", f"Kerb type {i}",
                 "m", str(i + 1), "10", str(10 * (i + 1))) for i in range(n)]


@pytest.mark.parametrize("n, pages, last_page_rows", [
    (agg.READ_PAGE_LINES, 1, agg.READ_PAGE_LINES),        # exactly one page
    (agg.READ_PAGE_LINES + 1, 2, 1),                      # one line over
    (2 * agg.READ_PAGE_LINES + 7, 3, 7),
], ids=["budget", "budget+1", "three"])
def test_a_long_section_is_paged_never_dumped(tmp_path, n, pages, last_page_rows):
    items = _items(tmp_path, _long_section(n))
    first = agg.read_bill(items, section=1)
    assert first["pages"] == pages
    assert len(first["rows"]) == min(n, agg.READ_PAGE_LINES)
    assert bool(first["next"]) is (pages > 1)
    last = agg.read_bill(items, section=1, page=pages)
    assert len(last["rows"]) == last_page_rows
    assert last["next"] == ""
    # Every id once over all pages, in order.
    seen = [i for p in range(1, pages + 1) for i in _ids(agg.read_bill(items, section=1, page=p))]
    assert seen == [f"{first['bill']}-1.{k}" for k in range(1, n + 1)]


@pytest.mark.parametrize("page, given", [(0, 1), (99, 2)])
def test_a_page_out_of_range_gives_the_nearest_page(tmp_path, page, given):
    items = _items(tmp_path, _long_section(agg.READ_PAGE_LINES + 3))
    assert agg.read_bill(items, section=1, page=page)["page"] == given


@pytest.mark.parametrize("extra", [2, 5])
def test_the_index_is_paged_too(tmp_path, extra):
    bill = [_row(("Bill No. 1 - Works", f"Part {i}"), 3 + i, "A", f"Item {i}", "m", "1", "2", "2")
            for i in range(agg.READ_PAGE_LINES + extra)]
    items = _items(tmp_path, bill)
    first, second = agg.read_bill(items), agg.read_bill(items, page=2)
    assert first["sections_total"] == second["sections_total"] == agg.READ_PAGE_LINES + extra
    # A page ends before the reply would pass the size limit, so it may hold
    # fewer than the row cap; the two pages hold every section once, in order.
    held = len(first["sections"])
    assert first["pages"] == 2 and 0 < held <= agg.READ_PAGE_LINES
    assert [x["section"] for x in first["sections"] + second["sections"]] == list(
        range(1, agg.READ_PAGE_LINES + extra + 1))
    # A page reads on its own: its first line prints the whole heading.
    assert second["sections"][0]["depth"] == 0
    assert second["sections"][0]["heading"] == ["Bill No. 1 - Works", f"Part {held}"]
    assert "bill_checks" in first and "bill_checks" not in second


@pytest.mark.parametrize("page", [1, 4])
def test_an_empty_bill_reads_as_no_sections(tmp_path, page):
    out = agg.read_bill([], page=page)
    assert (out["sections_total"], out["sections"], out["pages"], out["page"]) == (0, [], 1, 1)
    assert out["next"] == ""


@pytest.mark.parametrize("bill, section, n_rows", [
    ([_row(("Bill No. 2 - Roads", "Kerbs"), None, "A", "Kerb type 1", "m", "120", "45", "5,400.00"),
      _row(("Bill No. 2 - Roads", "Kerbs"), 10, "B", "Kerb type 2", "m", "80", "50", "4,000.00")], 1, 2),
    ([_row(("Bill No. 3 - Drainage", "Pipes"), None, "A", "Pipe 150mm", "m", "40", "90", "3,600.00")], 1, 1),
], ids=["one-of-two-without-page", "only-row-without-page"])
def test_a_row_with_no_page_reads_with_a_dash_page(tmp_path, bill, section, n_rows):
    out = agg.read_bill(_items(tmp_path, bill), section=section)
    assert out["status"] == "success"
    pages = [line.split(" | ")[2] for line in out["rows"]]
    assert len(pages) == n_rows
    assert pages[0] == "p.-"
    # A row that has a page still prints it.
    assert pages[1:] == [f"p.{r.source_page}" for r in bill[1:]]


# ── the sum over named rows ──────────────────────────────────────────────────

def _read_ids(tmp_path, bill, section):
    return _item_ids(agg.read_bill(_items(tmp_path, bill), section=section))


@pytest.mark.parametrize("bill, count, qty, unit, amount, heading, pages", [
    (CAMERAS, 3, 520.0, "Nr", 4_379_500.0, list(SECURITY), [66, 66]),
    (CHAMBERS, 7, 154.0, "No", 3_525_200.0, list(PITS_1), [31, 31]),
], ids=["cameras", "chambers-first-sheet"])
def test_every_item_of_a_section_named_is_summed_and_none_left_out(
        tmp_path, bill, count, qty, unit, amount, heading, pages):
    ids = _read_ids(tmp_path, bill, 1)
    out = agg.aggregate_ids(_rows(tmp_path, bill), ids)
    assert (out["count"], out["sum"], out["unit"]) == (count, qty, unit)
    assert out["other_measure"]["sum"] == pytest.approx(amount)
    # Only the section touched is stated: an untouched second sheet is not.
    assert out["not_named"] == [{
        "section": 1, "heading": heading, "pages": pages, "items_held": count, "items_not_named": 0,
        "not_named_quantity": {"sum": 0.0, "unit": "", "sum_by_unit": {}},
        "not_named_amount": 0.0, "not_named_ids": []}]


@pytest.mark.parametrize("bill, keep, count, amount, left_amount", [
    (CAMERAS, slice(1, None), 2, 2_024_500.0, 2_355_000.0),
    (CHAMBERS, slice(0, 6), 6, 3_448_200.0, 77_000.0),
], ids=["cameras-first-left-out", "chambers-last-left-out"])
def test_a_short_selection_states_what_was_not_named(tmp_path, bill, keep, count, amount, left_amount):
    ids = _read_ids(tmp_path, bill, 1)
    out = agg.aggregate_ids(_rows(tmp_path, bill), ids[keep], measure="amount")
    assert (out["count"], out["sum"]) == (count, pytest.approx(amount))
    (sec,) = out["not_named"]
    assert (sec["items_held"], sec["items_not_named"]) == (len(ids), len(ids) - count)
    assert sec["not_named_amount"] == pytest.approx(left_amount)
    assert sec["not_named_ids"] == [i for i in ids if i not in ids[keep]]


@pytest.mark.parametrize("first_keep, second_keep, count, qty, amount, left, left_qty", [
    (slice(None), slice(0, 6), 13, 160.0, 3_862_200.0, [(1, 0), (2, 1)], [0.0, 2.0]),
    (slice(0, 5), slice(None), 12, 153.0, 3_571_200.0, [(1, 2), (2, 0)], [9.0, 0.0]),
], ids=["second-sheet-short", "first-sheet-short"])
def test_rows_named_over_two_sheets_sum_as_one_selection(
        tmp_path, first_keep, second_keep, count, qty, amount, left, left_qty):
    first = _read_ids(tmp_path, CHAMBERS, 1)[first_keep]
    second = _read_ids(tmp_path, CHAMBERS, 2)[second_keep]
    out = agg.aggregate_ids(_rows(tmp_path, CHAMBERS), first + second)
    assert (out["count"], out["sum"], out["unit"]) == (count, qty, "No")
    assert out["other_measure"]["sum"] == pytest.approx(amount)
    assert [(s["section"], s["items_not_named"]) for s in out["not_named"]] == left
    assert [s["not_named_quantity"]["sum"] for s in out["not_named"]] == left_qty


@pytest.mark.parametrize("make_id, reason", [
    (lambda fp: f"{fp}-9.1", agg.UNKNOWN_ID),         # no such section
    (lambda fp: f"{fp}-1.99", agg.UNKNOWN_ID),        # no such row
    (lambda fp: f"{fp}-1.0", agg.UNKNOWN_ID),         # rows count from 1
    (lambda fp: "000000-1.1" if fp != "000000" else "ffffff-1.1", agg.REREAD),
    (lambda fp: "row 1", agg.NOT_AN_ID),
    (lambda fp: "", agg.NOT_AN_ID),
], ids=["section", "row", "zero", "reread", "words", "blank"])
def test_a_bad_id_is_refused_by_id_and_the_rest_still_sum(tmp_path, make_id, reason):
    rows = _rows(tmp_path, CAMERAS)
    fp = agg.bill_fingerprint(agg.join_page_continuations(rows))
    good = _read_ids(tmp_path, CAMERAS, 1)[:1]
    bad = make_id(fp)
    out = agg.aggregate_ids(rows, good + [bad])
    assert out["refused"] == [{"id": bad, "reason": reason}]
    assert (out["count"], out["sum"]) == (1, 157.0)


@pytest.mark.parametrize("ids", [[], ["nonsense"], ["000000-1.1"]])
def test_no_valid_id_is_an_error_in_words_never_a_silent_zero(tmp_path, ids):
    out = agg.aggregate_ids(_rows(tmp_path, CAMERAS), ids)
    assert out["status"] == "error"
    assert out["error"] == agg.NO_IDS
    assert "count" not in out
    assert len(out["refused"]) == len(ids)


@pytest.mark.parametrize("which", [0, 2])
def test_the_same_id_twice_counts_once_and_is_named(tmp_path, which):
    ids = _read_ids(tmp_path, CAMERAS, 1)
    out = agg.aggregate_ids(_rows(tmp_path, CAMERAS), ids + [ids[which]])
    assert out["count"] == 3 and out["sum"] == 520.0
    assert out["repeated"] == [ids[which]]


def _respell(rid: str, zero: int) -> str:
    """``rid`` with every digit of its row after the first written in another
    script's digits (``zero`` is that script's digit zero), as in ``1.1`` +
    an Arabic-Indic zero for row 10: ``int()`` reads it as the same row."""
    head, row = rid.rsplit(".", 1)
    assert len(row) >= 2, "a row of two digits or more"
    return head + "." + row[0] + "".join(chr(zero + int(c)) for c in row[1:])


#: Arabic-Indic, Extended Arabic-Indic and fullwidth digit zero.
_OTHER_ZEROS = [0x0660, 0x06F0, 0xFF10]


@pytest.mark.parametrize("n, at", [(12, 9), (230, 99)], ids=["row-10-of-12", "row-100-of-230"])
@pytest.mark.parametrize("zero", _OTHER_ZEROS, ids=["arabic-indic", "extended", "fullwidth"])
def test_an_id_in_another_scripts_digits_is_not_an_id_and_its_row_counts_once(tmp_path, n, at, zero):
    bill = _long_section(n)
    ids = _read_ids(tmp_path, bill, 1)
    alias = _respell(ids[at], zero)
    assert alias != ids[at] and int(alias.rsplit(".", 1)[1]) == at + 1
    out = agg.aggregate_ids(_rows(tmp_path, bill), [ids[at], alias])
    assert out["refused"] == [{"id": alias, "reason": agg.NOT_AN_ID}]
    assert (out["count"], out["sum"], out["repeated"]) == (1, float(at + 1), [])
    (sec,) = out["not_named"]
    assert (sec["items_held"], sec["items_not_named"]) == (n, n - 1)
    # Alone it names nothing: an error in words, not a row.
    alone = agg.aggregate_ids(_rows(tmp_path, bill), [alias])
    assert alone["status"] == "error" and alone["refused"] == [{"id": alias, "reason": agg.NOT_AN_ID}]


@pytest.mark.parametrize("bill, at, respell", [
    (CAMERAS, 0, lambda fp, s, r: f"{fp}-0{s}.0{r}"),
    (CHAMBERS, 4, lambda fp, s, r: f"{fp}-{s}.00{r}"),
], ids=["cameras", "chambers"])
def test_a_repeat_is_found_on_the_row_whatever_the_pattern_accepts(tmp_path, monkeypatch, bill, at, respell):
    # A pattern that took a second spelling of one row (leading zeros here)
    # still counts that row once: the repeat is the row, not the text.
    import re
    monkeypatch.setattr(agg, "_ROW_ID_RE", re.compile(r"([0-9a-f]{6})-0*([0-9]+)\.0*([0-9]+)"))
    ids = _read_ids(tmp_path, bill, 1)
    fp, rest = ids[at].split("-")
    s, r = rest.split(".")
    twin = respell(fp, s, r)
    out = agg.aggregate_ids(_rows(tmp_path, bill), [ids[at], twin])
    assert out["count"] == 1 and out["repeated"] == [twin] and out["refused"] == []
    assert [u["id"] for u in out["rows"]] == [ids[at]]


@pytest.mark.parametrize("seed, n", [(3, 14), (11, 40)])
def test_count_never_exceeds_the_items_a_section_holds(tmp_path, seed, n):
    import random
    rng = random.Random(seed)
    bill = _long_section(n)
    ids = _read_ids(tmp_path, bill, 1)
    rows = _rows(tmp_path, bill)
    for _ in range(25):
        named = [rng.choice(ids) for _ in range(rng.randint(1, 2 * n))]
        named += [_respell(rng.choice(ids[9:]), rng.choice(_OTHER_ZEROS))]
        out = agg.aggregate_ids(rows, named)
        (sec,) = out["not_named"]
        assert out["count"] == len(set(named) & set(ids)) <= sec["items_held"] == n
        assert out["count"] + sec["items_not_named"] == n


@pytest.mark.asyncio
@pytest.mark.parametrize("n, at, zero", [(12, 9, 0x0660), (230, 99, 0xFF10)],
                         ids=["row-10-arabic-indic", "row-100-fullwidth"])
async def test_the_screen_counts_one_row_once_beside_its_respelled_id(tmp_path, monkeypatch, n, at, zero):
    from app.core import bill_derived, projects
    path = str(tmp_path / "roads.xlsx")
    g.write_bill_workbook(_long_section(n), path)
    docs = [{"id": "r1", "original_name": "roads.bill.xlsx", "path": path,
             "metadata": {"derivation": bill_derived.DERIVATION, "derived_from": "r0"}}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": "r1", "section": 1}))
    named = [line.split(" | ", 1)[0] for line in read["result"]["rows"]]
    page = 1
    while len(named) <= at:
        page += 1
        more = await handle_bill_rows_read(_call(tool.READ, {"document_id": "r1", "section": 1, "page": page}))
        named += [line.split(" | ", 1)[0] for line in more["result"]["rows"]]
    alias = _respell(named[at], zero)
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": [named[at], alias]}))
    assert out["ok"] is True
    (bill,) = out["result"]["bills"]
    assert (bill["count"], bill["sum"]) == (1, float(at + 1))
    assert bill["refused"] == [{"id": alias, "reason": agg.NOT_AN_ID}]
    sts = bill_rows_statement(out["result"])
    assert [st.figure for st in sts if st.basis == "count"] == [1]
    (rest,) = [st for st in sts if "not named" in st.what]
    assert rest.count == n - 1


@pytest.mark.parametrize("bill, section", [(CAMERAS, 1), (CHAMBERS, 2)])
def test_a_total_line_named_is_listed_and_not_summed(tmp_path, bill, section):
    read = agg.read_bill(_items(tmp_path, bill), section=section)
    carry = _ids(read)[-1]
    items = _item_ids(read)
    out = agg.aggregate_ids(_rows(tmp_path, bill), items + [carry], measure="amount")
    alone = agg.aggregate_ids(_rows(tmp_path, bill), items, measure="amount")
    assert out["sum"] == alone["sum"]
    assert [(n["id"], n["kind"]) for n in out["not_items"]] == [(carry, "collection")]


@pytest.mark.parametrize("at, changed", [
    (2, _row(SECURITY, 66, "C", "Pan tilt zoom camera", "Nr", "41", "6,200", "254,200.00")),
    (1, _row(SECURITY, 67, "B", "Dome camera (External)", "Nr", "323", "5,500", "1,776,500.00")),
], ids=["quantity-changed", "page-changed"])
def test_an_id_from_a_copy_derived_again_is_refused_never_rematched(tmp_path, at, changed):
    ids = _read_ids(tmp_path, CAMERAS, 1)
    # The same place in a copy with one cell changed: a different fingerprint.
    again = [changed if i == at else r for i, r in enumerate(CAMERAS)]
    out = agg.aggregate_ids(_rows(tmp_path, again, "again.xlsx"), ids)
    assert out["status"] == "error"
    assert {r["reason"] for r in out["refused"]} == {agg.REREAD}
    # The same copy read twice keeps its ids.
    assert agg.aggregate_ids(_rows(tmp_path, CAMERAS, "same.xlsx"), ids)["count"] == 3


@pytest.mark.parametrize("bill", [CAMERAS, CHAMBERS])
def test_the_fingerprint_is_stable_and_six_hex(tmp_path, bill):
    a = agg.bill_fingerprint(_items(tmp_path, bill))
    b = agg.bill_fingerprint(agg.join_page_continuations(_rows(tmp_path, bill, "b.xlsx")))
    assert a == b and len(a) == 6 and int(a, 16) >= 0


def test_an_unknown_measure_is_refused(tmp_path):
    with pytest.raises(ValueError):
        agg.aggregate_ids(_rows(tmp_path, CAMERAS), [], measure="rate")


@pytest.mark.parametrize("bill", [CAMERAS, CHAMBERS])
def test_the_bill_check_of_the_named_rows_bill_is_stated(tmp_path, bill):
    ids = _read_ids(tmp_path, bill, 1)
    out = agg.aggregate_ids(_rows(tmp_path, bill), ids)
    assert [c["bill"] for c in out["bill_checks"]] == [("4" if bill is CAMERAS else "7")]


# ── the statement ────────────────────────────────────────────────────────────

def _project_result(bill_result):
    return {"status": "success", "bills": [{"filename": "b.bill.xlsx", **bill_result}]}


@pytest.mark.parametrize("drop, stated", [(0, None), (1, 1), (2, 2)])
def test_statement_states_the_items_a_section_holds_that_were_not_named(tmp_path, drop, stated):
    ids = _read_ids(tmp_path, CAMERAS, 1)
    out = agg.aggregate_ids(_rows(tmp_path, CAMERAS), ids[drop:])
    sts = bill_rows_statement(_project_result(out))
    assert sts[0].count == 3 - drop
    not_named = [s for s in sts if "not named" in s.what]
    if stated is None:
        assert not_named == []
    else:
        assert [s.count for s in not_named] == [stated]
        assert "of 3" in not_named[0].what


@pytest.mark.parametrize("reason", [agg.UNREADABLE_SHEET, agg.NO_READABLE_BYTES])
def test_statement_of_a_bill_that_did_not_return_names_its_reason(reason):
    sts = bill_rows_statement({"status": "error", "bills": [
        {"document_id": "d", "status": "error", "reason": reason}]})
    assert [(s.figure, s.failure) for s in sts] == [(None, reason)]


# ── the tools, by name ───────────────────────────────────────────────────────

@pytest.mark.parametrize("value, ids", [
    (["a1b2c3-1.1", " a1b2c3-1.2 "], ["a1b2c3-1.1", "a1b2c3-1.2"]),
    ("a1b2c3-1.1, a1b2c3-2.3;a1b2c3-2.4", ["a1b2c3-1.1", "a1b2c3-2.3", "a1b2c3-2.4"]),
    ("", []), (None, []), ([], []),
])
def test_row_ids_reads_a_list_or_a_string(value, ids):
    assert row_ids(value) == ids


@pytest.mark.parametrize("value, n", [(3, 3), ("12", 12), ("two", None), (True, None),
                                      (None, None), ("1.5", None)])
def test_whole_reads_only_a_whole_number(value, n):
    assert whole(value) == n


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Two derived bills in one project, plus a source PDF."""
    from app.core import bill_derived, projects

    paths = {}
    for name, rows in (("cams", CAMERAS), ("pits", CHAMBERS)):
        paths[name] = str(tmp_path / f"{name}.xlsx")
        g.write_bill_workbook(rows, paths[name])
    derived = {"derivation": bill_derived.DERIVATION}
    docs = [
        {"id": "d1", "original_name": "cams.bill.xlsx", "path": paths["cams"],
         "metadata": {**derived, "derived_from": "s1"}},
        {"id": "d2", "original_name": "pits.bill.xlsx", "path": paths["pits"],
         "metadata": {**derived, "derived_from": "s2"}},
        {"id": "s1", "original_name": "cams.pdf", "path": "", "metadata": {}},
    ]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return docs


def _call(name, args, project_id="p"):
    from app.agents.runtime import Agent
    agent = Agent(name="t", description="t", system_prompt="t", allowed_blocks=[])
    return ToolCall(agent=agent, name=name, args=args, project_id=project_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{}, {"section": 1, "page": 2}])
async def test_read_with_two_bills_and_no_document_lists_them(project, args):
    out = await handle_bill_rows_read(_call(tool.READ, args))
    assert out["ok"] is False
    assert [b["document_id"] for b in out["result"]["bills"]] == ["d1", "d2"]
    assert [b["filename"] for b in out["result"]["bills"]] == ["cams.bill.xlsx", "pits.bill.xlsx"]
    assert "rows" not in out["result"] and "sections" not in out["result"]


@pytest.mark.parametrize("document_id, section, n_rows, heading", [
    ("d1", 1, 4, list(SECURITY)),
    ("s2", 2, 8, ["Chambers 2"]),
], ids=["by-own-id", "by-source-id"])
def test_read_project_bill_reads_the_one_bill_named(project, document_id, section, n_rows, heading):
    out = agg.read_project_bill("p", document_id=document_id, section=section)
    assert out["status"] == "success"
    assert len(out["rows"]) == n_rows
    assert out["heading"][-len(heading):] == heading


@pytest.mark.parametrize("document_id", [None, "nope"])
def test_read_project_bill_chooses_no_bill_for_the_model(project, document_id):
    out = agg.read_project_bill("p", document_id=document_id)
    assert out["status"] == "error"
    if document_id is None:
        assert [b["document_id"] for b in out["bills"]] == ["d1", "d2"]
    else:
        assert (out["status"], out["reason"]) == ("error", "no_such_document_in_project")


@pytest.mark.asyncio
@pytest.mark.parametrize("doc, total, ids", [("s1", 3, 3), ("d2", 7, 7)])
async def test_read_then_aggregate_through_the_tools(project, doc, total, ids):
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": doc, "section": "1"}))
    assert read["ok"] is True
    result = read["result"]
    # The read is also a passage, so a figure quoted from a row is backed.
    (hit,) = result["results"]
    assert hit["document_id"] == result["document_id"] and hit["page"] in (66, 31)
    named = _item_ids(result)
    assert len(named) == ids
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": named}))
    assert out["ok"] is True
    (bill,) = out["result"]["bills"]
    assert bill["count"] == total
    assert out["result"]["refused"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("b_section, take_a, take_b", [(2, 1, 2), (1, 3, 5)])
async def test_ids_from_two_bills_give_two_results_never_one_sum(project, b_section, take_a, take_b):
    a = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d1", "section": 1}))
    b = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d2", "section": b_section}))
    named = _item_ids(a["result"])[:take_a] + _item_ids(b["result"])[:take_b]
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": named}))
    assert [(x["document_id"], x["count"]) for x in out["result"]["bills"]] == [("d1", take_a), ("d2", take_b)]


@pytest.mark.asyncio
@pytest.mark.parametrize("args, error", [
    ({"row_ids": []}, agg.NO_IDS),
    ({"row_ids": "123456-1.1"}, agg.NO_IDS),
])
async def test_aggregate_without_a_valid_id_says_what_to_do(project, args, error):
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, args))
    assert out["ok"] is False
    assert out["result"]["error"] == error
    assert [r["id"] for r in out["result"]["refused"]] == row_ids(args["row_ids"])


@pytest.mark.asyncio
@pytest.mark.parametrize("handler, name, args", [
    (handle_bill_rows_read, tool.READ, {}),
    (handle_bill_rows_aggregate, tool.AGGREGATE, {"row_ids": ["a"]}),
])
async def test_tools_need_a_project(handler, name, args):
    out = await handler(_call(name, args, project_id=None))
    assert out == {"name": name, "ok": False,
                   "result": {"status": "error", "error": "no project in scope"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("section", ["two", "1.5"])
async def test_read_refuses_a_section_that_is_not_a_number(project, section):
    out = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d1", "section": section}))
    assert out["ok"] is False and repr(section) in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("docs", [
    [],
    [{"id": "s1", "original_name": "cams.pdf", "path": "", "metadata": {}}],
], ids=["no-documents", "only-a-source-pdf"])
@pytest.mark.parametrize("handler, name, args", [
    (handle_bill_rows_read, tool.READ, {}),
    (handle_bill_rows_aggregate, tool.AGGREGATE, {"row_ids": ["x"]}),
])
async def test_read_and_aggregate_with_no_derived_bill(monkeypatch, docs, handler, name, args):
    from app.core import projects
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    out = await handler(_call(name, args))
    assert out["ok"] is False
    assert out["result"]["reason"] == agg.NO_DERIVED_SHEET


@pytest.mark.parametrize("bill, starts", [
    (CHAMBERS, ["section 1 | p.31 | 7 items", "  section 2 | p.32 | 7 items"]),
    (CAMERAS, ["section 1 | p.66 | 3 items"]),
], ids=["chambers", "cameras"])
def test_read_hits_of_the_index_is_one_passage_of_section_lines(tmp_path, bill, starts):
    res = {"document_id": "d", "filename": "f", **agg.read_bill(_items(tmp_path, bill))}
    (hit,) = read_hits(res)
    lines = hit["text"].split("\n")
    assert len(lines) == len(starts)
    assert all(line.startswith(s) for line, s in zip(lines, starts))


def test_both_tools_are_offered_and_in_the_manifest():
    from pathlib import Path

    from app.agents.core import tool_registry
    from app.agents.driver import sources

    manifest = json.loads(Path("app/agents/manifests/fork.base.json").read_text(encoding="utf-8"))
    tool_registry.load()
    for name in (tool.READ, tool.AGGREGATE):
        assert name in manifest["available_tools"]
        assert name in tool_registry.tools_of("base")
    assert tool.READ in sources.RETRIEVAL_TOOLS
    assert tool.AGGREGATE not in sources.RETRIEVAL_TOOLS


# ── a count of 0 over named total lines, and ids as parts ───────────────────

@pytest.mark.parametrize("bill, section, heading", [
    (CAMERAS, 1, SECURITY[-1]),
    (CHAMBERS, 2, PITS_2[-1]),
], ids=["cameras", "chambers-2"])
def test_a_zero_over_named_total_lines_says_its_section(tmp_path, bill, section, heading):
    read = agg.read_bill(_items(tmp_path, bill), section=section)
    carry = [i for i in _ids(read) if i not in _item_ids(read)]
    out = agg.aggregate_ids(_rows(tmp_path, bill), carry)
    assert out["count"] == 0 and [n["section"][-1] for n in out["not_items"]] == [heading]
    count = bill_rows_statement(_project_result(out))[0]
    assert (count.count, count.within) == (0, (heading,))


@pytest.mark.parametrize("bill, section, heading", [
    (CAMERAS, 1, SECURITY[-1]),
    (CHAMBERS, 2, PITS_2[-1]),
], ids=["cameras", "chambers-2"])
def test_a_count_over_items_only_is_labelled_by_the_items_section(tmp_path, bill, section, heading):
    """Must not fire: with no total line named, the label is the items' own
    heading once, never a heading added by the total-line rule."""
    ids = _read_ids(tmp_path, bill, section)
    out = agg.aggregate_ids(_rows(tmp_path, bill), ids)
    assert out["not_items"] == []
    count = bill_rows_statement(_project_result(out))[0]
    assert (count.count, count.within) == (len(ids), (heading,))


@pytest.mark.parametrize("one, two", [
    (["a1b2c3-1.1", "d4e5f6-1.2"], ["a1b2c3-1.2", "d4e5f6-1.1"]),
    (["0f0f0f-2.3", "abcdef-1.7"], ["0f0f0f-1.7", "abcdef-2.3"]),
])
def test_ids_of_two_bills_with_their_rows_swapped_are_different_parts(one, two):
    from app.agents.core.computed_answer import Call, covers, selection
    assert selection({"row_ids": one}) != selection({"row_ids": two})
    assert selection({"row_ids": one}) == selection({"row_ids": list(reversed(one))})
    from app.agents.core.tool_registry import Statement
    a = Call(tool="bill_rows_aggregate", heading="H", asked={"row_ids": one},
             statements=(Statement(figure=2.0, what="quantity", basis="count", count=2),))
    b = Call(tool=a.tool, heading="H", asked={"row_ids": two})
    assert covers(a, Call(tool=a.tool, heading="H", asked={"row_ids": list(reversed(one))})) is True
    assert covers(a, b) is False


# ── the model's label for the rows it named: shown, never read ───────────────


def _named(out):
    """The figures over the rows named (count and sums), not the line on
    what a section holds that was not named."""
    return [st for st in bill_rows_statement(out) if st.basis in ("count", "sum")]


def _shown(out, lab):
    from app.agents.core.computed_answer import _statement_lines
    return ["\n".join(_statement_lines(st, lab)) for st in _named(out)]


def _not_named_line(out, lab):
    from app.agents.core.computed_answer import _statement_lines
    return ["\n".join(_statement_lines(st, lab)) for st in bill_rows_statement(out)
            if st.basis not in ("count", "sum")]


def _figures(statements):
    return [(st.figure, st.unit, st.what, st.count, st.rows, st.within) for st in statements]


@pytest.mark.asyncio
@pytest.mark.parametrize("doc, section, take, label", [
    # Each label names rows other than the ids passed.
    ("d1", 1, 2, "Pan tilt zoom cameras and every chamber"),
    ("d2", 2, 3, "Size 1.8 x 1.8m only"),
])
async def test_a_label_naming_other_rows_changes_no_figure(project, doc, section, take, label):
    from app.agents.core.computed_answer import LABELS, _stated_selection
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": doc, "section": section}))
    named = _item_ids(read["result"])[:take]
    plain = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": named}))
    labelled = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": named, "label": label}))
    assert labelled["result"]["label"] == label and "label" not in plain["result"]
    assert {k: v for k, v in labelled["result"].items() if k != "label"} == plain["result"]
    (bill,) = labelled["result"]["bills"]
    assert bill["count"] == take
    with_label, without = _named(labelled), _named(plain)
    assert _figures(with_label) == _figures(without) and len(with_label) >= 2
    assert _figures(bill_rows_statement(labelled)) == _figures(bill_rows_statement(plain))
    assert all(st.label == label for st in with_label) and all(st.label == "" for st in without)
    # Never read as the part of the question a figure answers.
    assert [_stated_selection(st) for st in with_label] == [_stated_selection(st) for st in without]
    for lab in (LABELS["en"], LABELS["ar"]):
        for shown, bare in zip(_shown(labelled, lab), _shown(plain, lab)):
            assert shown == "- " + lab["part"].format(label=label) + bare[2:]
            # The label leads, the bill's own description follows it, and
            # nothing between them reads as "label: figure".
            gap = shown[len("- ") + len(label):len(shown) - len(bare) + len("- ")]
            assert shown.startswith("- " + label) and gap.strip() and ":" not in gap
        # What the section holds that was not named is not the model's rows.
        assert _not_named_line(labelled, lab) == _not_named_line(plain, lab) != []


@pytest.mark.asyncio
@pytest.mark.parametrize("doc, section, heading, label", [
    ("d1", 1, SECURITY[-1], None),
    ("d2", 2, "Chambers 2", "   "),
])
async def test_no_label_gives_the_section_heading(project, doc, section, heading, label):
    from app.agents.core.computed_answer import LABELS
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": doc, "section": section}))
    args = {"row_ids": _item_ids(read["result"])[:2]}
    if label is not None:
        args["label"] = label
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, args))
    assert "label" not in out["result"]
    lab = LABELS["en"]
    shown = _shown(out, lab)
    assert shown and all(st.within == (heading,) for st in _named(out))
    count_line = shown[0].splitlines()[0]
    assert count_line.startswith("- " + lab["count"] + lab["within"].format(terms=heading) + ": **2**")
    assert all("—" not in s.splitlines()[0] for s in shown)


@pytest.mark.parametrize("bill, label, shown", [
    (CAMERAS, "Cameras\non poles", "Cameras on poles"),
    (CHAMBERS, "  chambers,\r\n deep ones ", "chambers, deep ones"),
])
def test_a_label_is_shown_on_one_line_as_written(tmp_path, bill, label, shown):
    from app.agents.core.computed_answer import LABELS
    out = agg.aggregate_ids(_rows(tmp_path, bill), _read_ids(tmp_path, bill, 1)[:2])
    lab = LABELS["en"]
    lines = _shown({**_project_result(out), "label": label}, lab)
    assert lines and all(x.startswith("- " + lab["part"].format(label=shown)) for x in lines)
    assert all(label not in x for x in lines)


@pytest.mark.parametrize("doc, section, take, label", [
    ("d1", 1, 2, "the two cameras the client asked about"),
    ("d2", 2, 3, "deep chambers, first three"),
])
def test_a_turn_shows_the_label_beside_the_figure_with_the_heading(
        monkeypatch, project, doc, section, take, label):
    from tests.lane5_core_support import answer_text, call, drive, install_driver_stream

    read = agg.read_project_bill("p", document_id=doc, section=section)
    named = _item_ids(read)[:take]
    heading = read["heading"][-1]
    install_driver_stream(monkeypatch)
    events, seen = drive(monkeypatch, "How many of these rows are there?", [
        {"content": "", "tool_calls": [call(tool.AGGREGATE, {"row_ids": named, "label": label}, "b1")]},
        {"content": ""},
    ], project_id="p")
    text = answer_text(events)
    (line,) = [x for x in text.splitlines() if f"**{take}**" in x]
    assert line.index(label) < line.index(heading) < line.index(f"**{take}**"), line
    # The model saw the result with its label; the count is the ids named.
    tool_msgs = [m for m in seen[-1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and label in str(tool_msgs[-1].get("content"))


@pytest.mark.parametrize("junk", [None, "cams.bill.xlsx"])
def test_a_bill_entry_that_is_not_a_bill_is_skipped_and_the_rest_stated(tmp_path, junk):
    out = agg.aggregate_ids(_rows(tmp_path, CAMERAS), _read_ids(tmp_path, CAMERAS, 1)[:2])
    result = _project_result(out)
    result["bills"] = [junk, *result["bills"]]
    statements = bill_rows_statement(result)
    assert statements[0].count == 2 and statements[0].basis == "count"
    assert [st.failure for st in statements] == [""] * len(statements)


# ── one spelling per row id ──────────────────────────────────────────────────

def _respelled(rid: str, how: str) -> str:
    """``rid`` with a leading zero put on its section or on its row."""
    fp, place = rid.split("-")
    sec, row = place.split(".")
    return f"{fp}-0{sec}.{row}" if how == "section" else f"{fp}-{sec}.0{row}"


@pytest.mark.parametrize("which, qty", [(0, 157.0), (2, 40.0)])
def test_an_id_with_a_leading_zero_is_not_an_id_and_never_counts_its_row_again(tmp_path, which, qty):
    rows = _rows(tmp_path, CAMERAS)
    rid = _read_ids(tmp_path, CAMERAS, 1)[which]
    spelled = [_respelled(rid, "section"), _respelled(rid, "row")]
    out = agg.aggregate_ids(rows, [rid, *spelled, rid])
    assert (out["count"], out["sum"]) == (1, qty)
    assert out["refused"] == [{"id": x, "reason": agg.NOT_AN_ID} for x in spelled]
    assert out["repeated"] == [rid]
    # Alone, a respelled id names nothing: it is not matched to the row.
    alone = agg.aggregate_ids(rows, spelled)
    assert alone["status"] == "error" and "count" not in alone


def _long_section(n):
    return [_row(("Bill No. 2 - Roads", "Kerbs"), 5 + i // 40, "", f"Kerb type {i + 1}", "m",
                 str(i + 1), "10", f"{(i + 1) * 10}.00") for i in range(n)]


@pytest.mark.parametrize("n, picks", [(12, (10, 12)), (230, (10, 100, 230))])
def test_ids_with_a_zero_inside_their_number_are_ids(tmp_path, n, picks):
    """The no-leading-zero rule refuses only a zero in front: rows 10, 100
    and 230 are read and summed."""
    rows = _rows(tmp_path, _long_section(n))
    fp = agg.bill_fingerprint(agg.join_page_continuations(rows))
    out = agg.aggregate_ids(rows, [f"{fp}-1.{r}" for r in picks])
    assert out["refused"] == []
    assert (out["count"], out["sum"]) == (len(picks), float(sum(picks)))
    # The section spans pages: the not-named line can name it by them.
    assert out["not_named"][0]["pages"] == [5, 5 + (n - 1) // 40]


@pytest.mark.asyncio
@pytest.mark.parametrize("doc, section, which", [("d1", 1, 0), ("d2", 2, 1)])
async def test_a_respelled_id_through_the_tool_is_refused_and_the_row_counted_once(
        project, doc, section, which):
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": doc, "section": section}))
    rid = _item_ids(read["result"])[which]
    spelled = [_respelled(rid, "section"), _respelled(rid, "row")]
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": [rid, *spelled]}))
    (bill,) = out["result"]["bills"]
    assert bill["count"] == 1 and [r["id"] for r in bill["rows"]] == [rid]
    assert [r["reason"] for r in bill["refused"]] == [agg.NOT_AN_ID, agg.NOT_AN_ID]
    (sec,) = bill["not_named"]
    assert sec["items_held"] == sec["items_not_named"] + 1


# ── which bill an id is refused for ──────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("read_doc, given_doc, other_name", [
    ("d2", "d1", "pits.bill.xlsx"),
    ("d1", "s2", "cams.bill.xlsx"),
], ids=["pits-under-cams", "cams-under-pits-source"])
async def test_an_id_of_a_bill_the_document_id_left_out_names_that_bill(
        project, read_doc, given_doc, other_name):
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": read_doc, "section": 1}))
    rid = _item_ids(read["result"])[0]
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": [rid], "document_id": given_doc}))
    assert out["ok"] is False
    (ref,) = out["result"]["refused"]
    assert ref["reason"] == agg.OTHER_BILL != agg.REREAD
    assert [d["filename"] for d in ref["documents"]] == [other_name]
    # Following the advice -- the bill's own document_id, or none -- counts it.
    for doc in (read_doc, None):
        args = {"row_ids": [rid], **({"document_id": doc} if doc else {})}
        again = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, args))
        assert [b["count"] for b in again["result"]["bills"]] == [1]


@pytest.mark.parametrize("given_doc", ["d1", None])
def test_an_id_of_no_bill_in_the_project_is_still_read_again(project, given_doc):
    out = agg.aggregate_project_bills("p", row_ids=["abcdef-1.1", "row one"], document_id=given_doc)
    assert out["refused"] == [{"id": "abcdef-1.1", "reason": agg.REREAD},
                              {"id": "row one", "reason": agg.NOT_AN_ID}]


@pytest.fixture
def twin_project(project, tmp_path):
    """The project with a second document holding the very same pits bill."""
    copy = str(tmp_path / "pits-copy.xlsx")
    g.write_bill_workbook(CHAMBERS, copy)
    project.append({"id": "d3", "original_name": "pits-copy.bill.xlsx", "path": copy,
                    "metadata": {**project[1]["metadata"], "derived_from": "s3"}})
    return project


@pytest.mark.asyncio
@pytest.mark.parametrize("section, take", [(1, 2), (2, 3)])
async def test_ids_of_a_bill_held_by_two_documents_name_neither_until_one_is_given(
        twin_project, section, take):
    read = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d3", "section": section}))
    pits = _item_ids(read["result"])[:take]
    cams = _item_ids((await handle_bill_rows_read(
        _call(tool.READ, {"document_id": "d1", "section": 1})))["result"])[:1]
    out = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": pits + cams}))
    # The other bill's id still counts; the twin bill states no figure at all.
    assert [(b["document_id"], b["count"]) for b in out["result"]["bills"]] == [("d1", 1)]
    assert [r["id"] for r in out["result"]["refused"]] == pits
    assert {r["reason"] for r in out["result"]["refused"]} == {agg.SAME_BILL}
    assert [d["document_id"] for d in out["result"]["refused"][0]["documents"]] == ["d2", "d3"]
    # Naming the document read gives that one bill's result, once.
    one = await handle_bill_rows_aggregate(_call(tool.AGGREGATE, {"row_ids": pits, "document_id": "d3"}))
    assert [(b["document_id"], b["count"]) for b in one["result"]["bills"]] == [("d3", take)]
    assert one["result"]["refused"] == []


# ── what the screen calls a section ──────────────────────────────────────────

@pytest.mark.parametrize("bill, section, drop, named", [
    (CAMERAS, 1, 1, SECURITY[-1]),
    (CHAMBERS, 2, 2, "Chambers 2"),
])
def test_the_not_named_line_names_the_section_by_its_heading_not_its_number(
        tmp_path, bill, section, drop, named):
    ids = _read_ids(tmp_path, bill, section)
    out = agg.aggregate_ids(_rows(tmp_path, bill), ids[drop:])
    (line,) = [s for s in bill_rows_statement(_project_result(out)) if "not named" in s.what]
    assert line.what == f"items of {named} not named (of {len(ids)})"
    assert f"section {section}" not in line.what


@pytest.mark.parametrize("sec, named", [
    ({"heading": [], "pages": [12, 12]}, "the section on p.12"),
    ({"heading": [], "pages": [31, 33]}, "the section on p.31-33"),
    ({"heading": ["  "], "pages": []}, "the same section"),
    ({"heading": ["Outer", "Drains"], "pages": [4, 5]}, "Drains"),
])
def test_a_section_without_a_heading_is_named_by_its_pages(sec, named):
    from app.agents.base.tools import _section_named
    assert _section_named({"section": 7, **sec}) == named


# ── reads: a long section, nested headings ──────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("n, pages", [(230, 3), (101, 2)])
async def test_a_long_section_read_with_no_page_gives_its_first_page(project, tmp_path, n, pages):
    path = str(tmp_path / "long.xlsx")
    g.write_bill_workbook(_long_section(n), path)
    project.append({"id": "d9", "original_name": "long.bill.xlsx", "path": path,
                    "metadata": dict(project[0]["metadata"])})
    out = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d9", "section": 1}))
    result = out["result"]
    assert (result["page"], result["pages"], result["rows_total"]) == (1, pages, n)
    assert _ids(result)[0].endswith("-1.1") and _ids(result)[-1].endswith("-1.100")
    assert "section=1, page=2" in result["next"]


@pytest.mark.parametrize("paths, depths, headings", [
    ([("A", "B"), ("A", "B", "C"), ("D",)], [0, 2, 0], [["A", "B"], ["C"], ["D"]]),
    ([("X",), ("X", "Y"), ("X", "Y", "Z")], [0, 1, 2], [["X"], ["Y"], ["Z"]]),
])
def test_a_heading_that_extends_the_one_before_prints_only_its_new_levels(tmp_path, paths, depths, headings):
    bill = [_row(p, 3 + n, "A", f"Item {n}", "m", "1", "1", "1.00") for n, p in enumerate(paths)]
    out = agg.read_bill(_items(tmp_path, bill))
    assert [s["depth"] for s in out["sections"]] == depths
    assert [s["heading"] for s in out["sections"]] == headings


@pytest.mark.parametrize("asked, tokens, same_as_spaced", [
    ({"terms": "pre-cast concrete"}, {"pre-cast", "concrete"}, False),
    ({"size": "1.5-2.0m"}, {"1.5-2.0m"}, False),
    ({"terms": "precast concrete"}, {"precast", "concrete"}, True),
])
def test_selection_keeps_a_hyphenated_word_whole_for_every_tool(asked, tokens, same_as_spaced):
    """The hyphen joins a token for any tool's arguments, not only row ids:
    a call written with a hyphen and one written with a space are two parts."""
    from app.agents.core.computed_answer import selection
    assert selection(asked) == frozenset(tokens)
    spaced = {k: v.replace("-", " ") for k, v in asked.items()}
    assert (selection(spaced) == selection(asked)) is same_as_spaced


@pytest.mark.parametrize("given_doc, read_doc", [("d1", "d2"), ("d2", "d1")])
def test_an_unreadable_bill_beside_a_document_id_does_not_stop_the_other_bill_refusal(
        project, given_doc, read_doc):
    """A bill with no bytes in the project is skipped when the bills the
    document_id left out are looked through: the refusal still names the
    bill the id belongs to."""
    project.append({"id": "d8", "original_name": "gone.bill.xlsx", "path": "",
                    "metadata": dict(project[0]["metadata"])})
    rid = _item_ids(agg.read_project_bill("p", document_id=read_doc, section=1))[0]
    out = agg.aggregate_project_bills("p", row_ids=[rid], document_id=given_doc)
    (ref,) = out["refused"]
    assert ref["reason"] == agg.OTHER_BILL
    assert [d["document_id"] for d in ref["documents"]] == [read_doc]


# ── find by text (bill_rows_read's text argument) ────────────────────────────

@pytest.mark.parametrize("bill, text, refs", [
    (CAMERAS, "camera", ["B", "C"]),
    (CHAMBERS, "3.5-4.0m", ["E"]),
], ids=["cameras", "chambers"])
def test_find_rows_returns_the_rows_whose_cells_contain_the_text(tmp_path, bill, text, refs):
    out = agg.find_rows(_items(tmp_path, bill), text)
    assert out["status"] == "success"
    assert out["matches_total"] == len(refs) and out["text"] == text
    got = [line.split(" | ") for line in out["rows"]]
    assert [c[1] for c in got] == refs
    assert out["columns"] == agg.ROW_COLUMNS


@pytest.mark.parametrize("bill, text, section, refs", [
    (CAMERAS, "camera", None, ["B", "C"]),        # whole bill
    (CAMERAS, "camera", 1, ["B", "C"]),           # the section that holds them
    (CHAMBERS, "Size", 2, list("ABCDEFG")),       # scoped to the second section
    (CHAMBERS, "1.8 x 1.8m", 2, ["G"]),           # a row only the second section holds
    (CHAMBERS, "1.8 x 1.8m", 1, []),              # negative: its match lives in section 2 only
], ids=["bill-wide", "in-section", "section-2", "only-section-2", "wrong-section"])
def test_find_rows_scopes_to_one_section_or_the_whole_bill(tmp_path, bill, text, section, refs):
    out = agg.find_rows(_items(tmp_path, bill), text, section=section)
    assert out["status"] == "success"
    assert [line.split(" | ")[1] for line in out["rows"]] == refs
    assert out["matches_total"] == len(refs)


@pytest.mark.parametrize("text, n", [("CAMERA", 2), ("pan tilt", 1), ("6,200", 1), ("Nr", 3)])
def test_find_rows_is_case_folded_containment_on_every_printed_cell(tmp_path, text, n):
    """Case is folded; a match in a figure or unit cell counts too (not only
    the description)."""
    out = agg.find_rows(_items(tmp_path, CAMERAS), text)
    assert out["status"] == "success" and out["matches_total"] == n


@pytest.mark.parametrize("text", ["escalator", "qq"])
def test_find_rows_with_no_match_is_a_success_stating_zero(tmp_path, text):
    out = agg.find_rows(_items(tmp_path, CAMERAS), text)
    assert out["status"] == "success"
    assert out["matches_total"] == 0 and out["rows"] == []


@pytest.mark.parametrize("text", ["", "   ", None])
def test_find_rows_refuses_empty_text(tmp_path, text):
    out = agg.find_rows(_items(tmp_path, CAMERAS), text)
    assert out["status"] == "error" and out["error"]


@pytest.mark.parametrize("section", [0, 3])
def test_find_rows_of_a_section_the_bill_does_not_have_is_an_error(tmp_path, section):
    out = agg.find_rows(_items(tmp_path, CAMERAS), "camera", section=section)
    assert out["status"] == "error" and "1 to 1" in out["error"]


def test_find_rows_prints_the_same_ids_read_section_prints(tmp_path):
    items = _items(tmp_path, CAMERAS)
    section = agg.read_section(items, 1)
    found = agg.find_rows(items, "camera")
    section_ids = {line.split(" | ", 1)[0] for line in section["rows"]}
    assert {line.split(" | ", 1)[0] for line in found["rows"]} <= section_ids
    # And the found ids aggregate as read_section's ids do.
    out = agg.aggregate_ids(items, _ids(found))
    assert out["status"] == "success" and out["count"] == 2


def test_find_rows_is_paged_with_the_total_stated(tmp_path, monkeypatch):
    from app.core import row_ids
    monkeypatch.setattr(row_ids, "READ_PAGE_LINES", 3)
    items = _items(tmp_path, CHAMBERS)
    out = agg.find_rows(items, "Size")
    assert out["matches_total"] == 14 and len(out["rows"]) == 3 and out["pages"] == 5
    assert "page=2" in out["next"]
    last = agg.find_rows(items, "Size", page=99)
    assert last["page"] == 5 and len(last["rows"]) == 2 and last["next"] == ""


@pytest.mark.parametrize("doc, text, n", [("d1", "camera", 2), ("d2", "chambers", 0)])
def test_read_project_bill_finds_by_text(project, doc, text, n):
    out = agg.read_project_bill("p", document_id=doc, text=text)
    assert out["status"] == "success" and out["matches_total"] == n
    assert out["document_id"] == doc


@pytest.mark.asyncio
@pytest.mark.parametrize("doc, text, n, hit_doc", [("d1", "Dome", 1, "d1"), ("s2", "Size", 14, "d2")])
async def test_read_tool_finds_rows_by_the_text_the_model_passes(project, doc, text, n, hit_doc):
    out = await handle_bill_rows_read(_call(tool.READ, {"document_id": doc, "text": text}))
    assert out["ok"] is True
    assert out["result"]["matches_total"] == n
    # The read rides back as a passage like every search tool's, rows readable.
    (hit,) = out["result"]["results"]
    assert hit["document_id"] == hit_doc and "description" in hit["text"]


@pytest.mark.asyncio
async def test_read_tool_without_text_still_reads_the_index(project):
    out = await handle_bill_rows_read(_call(tool.READ, {"document_id": "d1"}))
    assert out["ok"] is True and "sections" in out["result"]


def _stream_call(name, args, cid):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.parametrize("doc, text, described", [
    ("d1", "zoom", "Pan tilt zoom camera"),
    ("d2", "7.5-8.0m", "Size 1.5 x 1.5m, depth 7.5-8.0m"),
])
def test_a_chat_turn_through_the_public_route_finds_rows_by_text(
        project, monkeypatch, _stream_through_call, doc, text, described):
    """POST /v1/chat/stream with the provider stubbed: the model's call
    carries the text, and the rows come back to it as the tool result."""
    from fastapi.testclient import TestClient

    from app.agents.driver import llm
    from app.core import projects
    from app.main import app
    from tests._dev_key import DEV_KEY

    monkeypatch.setenv("DRIVER_MODE", "request")
    # The route keeps a project_id only for a project the caller can access.
    monkeypatch.setattr(projects, "get_project_accessible",
                        lambda pid, uid=None: {"id": pid, "name": "P"})
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        if len(seen) == 1:
            return {"status": "success", "message": {
                "content": "",
                "tool_calls": [_stream_call(tool.READ, {"document_id": doc, "text": text}, "c1")]}}
        return {"status": "success", "message": {"content": "Found them."}}

    monkeypatch.setattr(llm, "call", fake_call)
    body = {"message": f"Which bill rows mention {text}?", "project_id": "p", "history": []}
    with TestClient(app) as client:
        client.post("/v1/chat/stream", json=body,
                    headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"})
    assert len(seen) == 2
    result = json.loads(seen[1][-1]["content"])
    assert result["result"]["matches_total"] == 1
    assert described in result["result"]["rows"][0]


@pytest.fixture
def _stream_through_call(monkeypatch):
    from app.agents.driver import llm

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            if text:
                yield "content", text
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)


# --- a text the headings print: named beside the rows, matched or not ---------

@pytest.mark.parametrize("bill, text, rows, sections", [
    (CAMERAS, "Security", 0, [1]), (CHAMBERS, "storm water", 0, [1, 2]), (CHAMBERS, "Chambers", 0, [1, 2]),
])
def test_a_text_the_headings_print_names_the_sections_under_them(tmp_path, bill, text, rows, sections):
    items = _items(tmp_path, bill)
    out = agg.find_rows(items, text)
    assert out["matches_total"] == rows
    named = out["headings_with_the_text"]
    assert sorted({s for h in named for s in h["sections"]}) == sections
    assert all(text.casefold() in h["heading"].casefold() for h in named) and out["headings_total"] == len(named)
    assert all(agg.read_section(items, s)["status"] == "success" for s in sections)


@pytest.mark.parametrize("crane, text", [
    (("Bill No. 20 - Pump station", "Electric overhead travelling crane, 2 tons"), "overhead"),
    (("Bill No. 7 - Workshop", "Monorail hoist over the site road"), "site"),
])
def test_rows_that_match_do_not_hide_a_heading_that_prints_the_text(tmp_path, crane, text):
    bill = [_row(("Bill No. 1 - General",), 20, "", "site overhead and profit"),
            _row(crane, 314, "B", "single girder type", "Nr", "1"), _row(crane, 314, "C", "hoist", "Nr", "1")]
    out = agg.find_rows(_items(tmp_path, bill), text)
    assert out["matches_total"] == 1 and "profit" in out["rows"][0]
    assert out["headings_with_the_text"] == [{"heading": crane[1], "sections": [2], "sections_total": 1}]


@pytest.mark.parametrize("bill, text", [(CAMERAS, "escalator"), (CAMERAS, "2,355,000.00"), (CHAMBERS, "qq")])
def test_a_text_no_heading_prints_carries_no_heading(tmp_path, bill, text):
    out = agg.find_rows(_items(tmp_path, bill), text)
    assert "headings_with_the_text" not in out and "headings_total" not in out


@pytest.mark.parametrize("letters, count", [(185, 24), (95, 40)])
def test_long_headings_never_push_out_the_rows_that_match(tmp_path, letters, count):
    """A letter outside ASCII takes six characters of a reply."""
    word = "\u062d\u0641\u0631"
    bill = [_row(("Bill", f"{word} {n % 10} " + "\u0628" * letters), n, "", f"{word} {n}", "m", "1")
            for n in range(1, count + 1)]
    items = _items(tmp_path, bill)
    out = agg.find_rows(items, word)
    assert out["matches_total"] == count and out["rows"] and "refused" not in out
    assert out["headings_total"] == 10 and 1 <= len(out["headings_with_the_text"]) < 10
    pages = [agg.find_rows(items, word, page=p) for p in range(1, out["pages"] + 1)]
    assert sum(len(p["rows"]) for p in pages) == count and not any("refused" in p for p in pages)


@pytest.mark.parametrize("count", [40, 23])
def test_the_headings_named_are_bounded_and_say_how_many_there_are(tmp_path, count):
    bill = [_row(("Bill", f"Pipe size {n}"), n, "", f"laying {n}", "m", "1") for n in range(1, count + 1)]
    out = agg.find_rows(_items(tmp_path, bill), "pipe size")
    assert out["headings_total"] == count and len(out["headings_with_the_text"]) == agg.HEADINGS_NAMED
    out = agg.find_rows(_items(tmp_path, bill), "bill")
    assert out["headings_with_the_text"][0]["sections_total"] == count
    assert len(out["headings_with_the_text"][0]["sections"]) == agg.SECTIONS_NAMED
