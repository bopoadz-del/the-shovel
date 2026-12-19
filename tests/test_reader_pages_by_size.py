"""A page of a row reader ends at a row count or at the size the model can be
sent whole, whichever comes first. Every reader is run on made-up wide, tall
and many-part inputs, and its pages are walked: nothing lost, nothing twice."""

from __future__ import annotations

import json

import openpyxl
import pytest

from app.agents.base import bill_rows as bill_tools
from app.agents.base.table_rows import handle_table_rows_read
from app.agents.core.tool_registry import ToolCall
from app.agents.driver import loop
from app.core import bill_aggregate, document_ref, projects, row_ids, table_rows


def _xlsx(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return str(path)


def _project(monkeypatch, tmp_path, sheets):
    docs = [{"id": "d1", "original_name": "w.xlsx", "path": _xlsx(tmp_path / "w.xlsx", sheets)}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])


async def _read(handler=handle_table_rows_read, name="table_rows_read", **args):
    return await handler(ToolCall(agent=None, name=name, args=args, project_id="p1"))


async def _walk(**args):
    replies = [await _read(**args)]
    for page in range(2, replies[0]["result"]["pages"] + 1):
        replies.append(await _read(**args, page=page))
    assert all(document_ref.size(r) <= loop._TOOL_RESULT_CHARS for r in replies)
    return [r["result"] for r in replies]


def _wide(columns, rows):
    return [[f"head {c}" for c in range(columns)],
            *[[r * 1000 + c for c in range(columns)] for r in range(rows)]]


@pytest.mark.asyncio
@pytest.mark.parametrize("columns,rows,match", [(60, 300, None), (25, 450, None),
                                                (60, 300, "a: "), (40, 120, "1")])
async def test_every_page_of_a_wide_sheet_fits_and_no_row_is_lost(
        monkeypatch, tmp_path, columns, rows, match):
    _project(monkeypatch, tmp_path, [("S", _wide(columns, rows))])
    args = {"document_id": "d1", "sheet": 1}
    if match:
        args["match"] = "1" if match == "1" else "00"
    pages = await _walk(**args)
    got = [int(line.split(" | ")[0].rsplit(".", 1)[1]) for p in pages for line in p["rows"]]
    want = [r + 2 for r in range(rows)
            if not match or any(args["match"] in str(r * 1000 + c) for c in range(columns))]
    assert got == want and len(pages) > 1
    assert all(0 < len(p["rows"]) < row_ids.READ_PAGE_LINES for p in pages[:-1])
    assert all(bool(p["next"]) is (p["page"] < p["pages"]) for p in pages)
    if match:
        assert pages[0]["matches_total"] == len(want) and pages[0]["truncated"]
        second = len(pages[0]["rows"]) + 1
        assert f"matches {second} to {second + len(pages[1]['rows']) - 1} are shown" in pages[1]["message"]
        assert "page=2" in pages[0]["next"]
    else:
        assert all(p["rows_total"] == rows and p["header_rows"] for p in pages)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [350, 700])
async def test_the_sheet_list_is_paged(monkeypatch, tmp_path, count):
    _project(monkeypatch, tmp_path, [(f"Sheet number {n:04d}", [["a", 1]]) for n in range(count)])
    pages = await _walk(document_id="d1")
    assert [s["sheet"] for p in pages for s in p["sheets"]] == list(range(1, count + 1))
    assert all(p["sheet_count"] == count for p in pages) and len(pages) > 1
    assert "page=2" in pages[0]["next"] and "sheet=<number>" in pages[-1]["next"]
    assert "page=" not in pages[-1]["next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("heads", [400, 900])
async def test_a_header_block_too_big_to_repeat_is_paged_once(monkeypatch, tmp_path, heads):
    words = [[f"note line {n} " + "w" * 40] for n in range(heads)]
    _project(monkeypatch, tmp_path, [("S", [*words, [1], [2]])])
    pages = await _walk(document_id="d1", sheet=1)
    assert [h.split(" | ")[0] for p in pages for h in p["header_rows"]] == [
        f"row {n}" for n in range(1, heads + 1)]
    assert [r.split("| A: ")[1] for p in pages for r in p["rows"]] == ["1", "2"]
    found = await _walk(document_id="d1", sheet=1, match="2")
    assert all(p["header_rows"] == [] and p["header_found"] for p in found)


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [25000, 31000])
async def test_a_row_longer_than_a_page_is_cut_and_says_so(monkeypatch, tmp_path, length):
    _project(monkeypatch, tmp_path, [("S", [["h"], [1, "x" * length], [2, "short"]])])
    pages = await _walk(document_id="d1", sheet=1)
    lines = [line for p in pages for line in p["rows"]]
    full = len(lines[0].split(" | ")[0] + " | A: 1 | B: ") + length
    assert lines[0].endswith(f"[cut: this line is {full} characters long]")
    assert lines[1].endswith("A: 2 | B: short") and len(lines) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("args,said", [
    ({"match_column": "A"}, "match_column is read only together with match"),
    ({"sheet": 1, "match_column": "B"}, "match_column is read only together with match"),
    ({"sheet": 1, "page": "two"}, "page must be a whole number, not 'two'; page 1 is given"),
    ({"page": 1.5}, "page must be a whole number, not '1.5'; page 1 is given"),
])
async def test_an_input_that_is_not_used_is_said(monkeypatch, tmp_path, args, said):
    _project(monkeypatch, tmp_path, [("S", [["h"], [1]])])
    assert (await _read(document_id="d1", **args))["result"]["not_used"] == [said]


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{}, {"sheet": 1, "page": "1"}, {"sheet": 1, "match": "1", "match_column": "A"},
                                  {"match_column": "", "page": ""}])
async def test_used_inputs_are_not_reported(monkeypatch, tmp_path, args):
    _project(monkeypatch, tmp_path, [("S", [["h"], [1]])])
    assert "not_used" not in (await _read(document_id="d1", **args))["result"]


def _items(sections, rows, heading, description):
    return [bill_aggregate.SheetRow(path=(heading, f"part {s}"), ref=f"{s}/{r}", description=description,
                                    unit="m", quantity="1", rate="2", amount="2", pages=[s + 1], sheet=s)
            for s in range(sections) for r in range(rows)]


def _bills(monkeypatch, count, items):
    docs = [{"id": f"bill-{n:04d}", "original_name": f"priced bill {n:04d}.xlsx"} for n in range(count)]
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope", lambda pid, did: (
        [d for d in docs if did in (None, d["id"])], None, pid, "own"))
    monkeypatch.setattr(bill_aggregate, "_load_bill", lambda d: (
        {"document_id": d["id"], "filename": d["original_name"]}, items, None))


@pytest.mark.asyncio
@pytest.mark.parametrize("args,sections,rows,key", [
    ({}, 400, 1, "sections"), ({}, 250, 2, "sections"),
    ({"section": 1}, 1, 400, "rows"), ({"section": 1}, 2, 150, "rows"),
    ({"text": "long"}, 1, 400, "rows"), ({"text": "ref"}, 3, 90, "rows"),
])
async def test_every_page_of_each_bill_read_fits(monkeypatch, args, sections, rows, key):
    items = _items(sections, rows, "A long heading " * 6, "long description with ref " * 5)
    _bills(monkeypatch, 1, items)
    pages = await _walk(handler=bill_tools.handle_bill_rows_read, name="bill_rows_read", **args)
    got = [x for p in pages for x in p[key]]
    if key == "sections":
        assert [x["section"] for x in got] == list(range(1, sections + 1))
    else:
        want = rows if "section" in args else sections * rows
        assert [x.split(" | ")[1] for x in got] == [i.ref for i in items[:want]]
    assert len(pages) > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("count,args,unused", [
    (600, {}, None),
    (350, {"section": 2}, ["section is read only together with document_id"]),
    (350, {"text": "steel"}, ["text is read only together with document_id"]),
])
async def test_the_list_of_bills_is_paged(monkeypatch, count, args, unused):
    _bills(monkeypatch, count, [])
    pages = await _walk(handler=bill_tools.handle_bill_rows_read, name="bill_rows_read", **args)
    assert [b["document_id"] for p in pages for b in p["bills"]] == [f"bill-{n:04d}" for n in range(count)]
    assert all(p["bills_total"] == count and p.get("not_used") == unused for p in pages)
    assert "page=2" in pages[0]["next"] and pages[-1]["next"] == ""


@pytest.mark.parametrize("item", ["abc", {"k": "v" * 30}])
def test_cost_counts_both_copies(item):
    import json

    assert row_ids.cost(item) == 2 * len(json.dumps(item)) + 2


@pytest.mark.parametrize("fixed,taken", [(None, 0), (["ab"], 3 * len('["ab"]'))])
def test_room_beside_takes_the_repeated_content(fixed, taken):
    assert row_ids.room_beside(fixed) == loop._TOOL_RESULT_CHARS - row_ids.RESERVE_CHARS - taken


@pytest.mark.parametrize("length,room", [(500, 200), (9000, 4000)])
def test_shortened_fits_and_states_the_length(length, room):
    out = row_ids.shortened("y" * length, room)
    assert row_ids.cost(out) <= room and out.startswith("y")
    assert out.endswith(f"[cut: this line is {length} characters long]")


@pytest.mark.parametrize("n", [3, 5])
def test_page_of_fills_a_page_to_the_room_exactly(n):
    # n lines that cost exactly the room make one page; one line more, two.
    each = row_ids.room_beside() // n
    line = "z" * ((each - 6) // 2)
    exact = [line] * (row_ids.room_beside() // row_ids.cost(line))
    shown, page, count = row_ids.page_of(exact, 1)
    assert (len(shown), count) == (len(exact), 1)
    assert row_ids.page_of([*exact, line], 2) == ([line], 2, 2)
    whole_room = "z" * ((row_ids.room_beside() - 6) // 2)
    assert row_ids.page_of([whole_room], 1)[0] == [whole_room]


@pytest.mark.parametrize("size", [100, 9000])
def test_repeats_only_a_header_that_leaves_half_a_page(size):
    assert table_rows._repeats(["h" * size]) is (size == 100)


@pytest.mark.parametrize("value,said", [(None, False), ("", False), (3, False), ("7", False),
                                        ("x", True), (True, True)])
def test_unused_page(value, said):
    assert bool(bill_tools.unused_page(value)) is said


def _billed(bills, parts):
    items = [bill_aggregate.SheetRow(path=(f"Bill {n}", f"part {s}"), ref=f"{n}/{s}", description="d",
                                     unit="m", quantity="1", rate="2", amount="2", pages=[n * 100 + s],
                                     sheet=n * 100 + s)
             for n in range(1, bills + 1) for s in range(parts)]
    return items, {str(n): (n * 100, n * 100 + 99) for n in range(1, bills + 1)}


@pytest.mark.parametrize("bills,parts", [(30, 5), (150, 2)])
def test_many_bill_checks_do_not_shrink_the_index_pages(bills, parts):
    items, ranges = _billed(bills, parts)
    first = bill_aggregate.read_index(items, ranges, 1)
    pages = [first] + [bill_aggregate.read_index(items, ranges, n) for n in range(2, first["pages"] + 1)]
    checks = [c["bill"] for p in pages for c in p.get("bill_checks", [])]
    assert sorted(checks, key=int) == [str(n) for n in range(1, bills + 1)]
    assert [s["section"] for p in pages for s in p["sections"]] == list(range(1, bills * parts + 1))
    assert len(pages) <= 1 + (bills + bills * parts) // 20
    assert all(document_ref.size(p) <= loop._TOOL_RESULT_CHARS for p in pages)


@pytest.mark.parametrize("value,number", [("²", None), ("9" * 5000, None), ("9" * 19, None),
                                          ("9" * 18, int("9" * 18)), ("٣", 3), (" 12 ", 12)])
def test_whole_reads_only_a_number_it_can_hold(value, number):
    assert bill_tools.whole(value) == number


@pytest.mark.parametrize("lines,sizes", [(100, [100]), (101, [100, 1]), (200, [100, 100])])
def test_a_page_of_short_lines_ends_at_the_row_count(lines, sizes):
    rows = [f"r{n}" for n in range(lines)]
    got = [row_ids.page_of(rows, n + 1)[0] for n in range(row_ids.page_of(rows, 1)[2])]
    assert [len(p) for p in got] == sizes


@pytest.mark.parametrize("length,repeats", [(2912, True), (2913, False), (4000, False)])
def test_a_header_is_repeated_up_to_half_a_page(length, repeats):
    assert table_rows._repeats(["h" * length]) is repeats


@pytest.mark.asyncio
@pytest.mark.parametrize("asked,given,said", [
    (0, 1, ["there is no page 0; page 1 is given"]),
    (99, 3, ["there is no page 99; page 3 is given"]),
    ("4", 3, ["there is no page 4; page 3 is given"]),
    (3, 3, None),
    (1, 1, None),
])
async def test_a_page_that_does_not_exist_is_said(monkeypatch, tmp_path, asked, given, said):
    _project(monkeypatch, tmp_path, [("S", [["h"], *[[n] for n in range(250)]])])
    out = (await _read(document_id="d1", sheet=1, page=asked))["result"]
    assert (out["page"], out["pages"], out.get("not_used")) == (given, 3, said)


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    {"sheet": 1, "match": "z" * 30000}, {"sheet": 1, "match": "q" * 12000},
    {"sheet": "9x" * 15000}, {"sheet": 1, "match": "1", "match_column": "A" * 30000},
])
async def test_a_long_input_cannot_outgrow_a_table_reply(monkeypatch, tmp_path, args):
    _project(monkeypatch, tmp_path, [("S", [["h"], [1]])])
    reply = await _read(document_id="d1", **args)
    assert document_ref.size(reply) <= loop._TOOL_RESULT_CHARS


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{"text": "z" * 30000}, {"text": "d " * 9000},
                                  {"section": "x" * 30000}])
async def test_a_long_input_cannot_outgrow_a_bill_reply(monkeypatch, args):
    items = _items(2, 3, "Bill", "d")
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope", lambda p, d: ([{"id": "b"}], None, p, "own"))
    monkeypatch.setattr(bill_aggregate, "_load_bill", lambda d: ({}, items, None))
    monkeypatch.setattr(bill_aggregate, "join_page_continuations", lambda rows: rows)
    reply = await _read(bill_tools.handle_bill_rows_read, "bill_rows_read", **args)
    assert document_ref.size(reply) <= loop._TOOL_RESULT_CHARS


@pytest.mark.asyncio
@pytest.mark.parametrize("args,count", [({"section": 1, "page": 7}, 2), ({"text": "x", "page": 5}, 2)])
async def test_the_bill_list_says_each_unused_input(monkeypatch, args, count):
    docs = [{"id": "b1", "original_name": "a.xlsx"}, {"id": "b2", "original_name": "b.xlsx"}]
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope", lambda p, d: (docs, None, p, "own"))
    out = (await _read(bill_tools.handle_bill_rows_read, "bill_rows_read", **args))["result"]
    assert len(out["not_used"]) == count
    assert out["not_used"][-1] == f"there is no page {args['page']}; page 1 is given"


@pytest.mark.parametrize("length,cut", [(200, False), (201, True), (5000, True)])
def test_echoed_keeps_a_short_input_whole(length, cut):
    out = row_ids.echoed("a" * length)
    assert out == ("a" * 200 + f" [cut: {length} characters long]" if cut else "a" * length)


@pytest.mark.parametrize("letter,index", [("A", 0), ("ZZZ", 18277), ("AAAA", None)])
def test_column_index_reads_no_more_than_three_letters(letter, index):
    assert table_rows.column_index(letter) == index


@pytest.mark.parametrize("length", [2500, 3000])
def test_a_long_search_text_does_not_shrink_the_pages(length):
    items = _items(2, 30, "Bill", "d" * 3000)
    long, short = (bill_aggregate.find_rows(items, "d" * n) for n in (length, 1))
    assert long["matches_total"] == 60 and len(long["rows"]) == len(short["rows"]) > 1


@pytest.mark.parametrize("section,kept", [(None, "with the same text, page=2 "),
                                          (1, "with section=1, the same text, page=2 ")])
def test_the_next_page_of_a_text_search_keeps_the_text(section, kept):
    items = _items(2, 150, "H", "x row")
    first = bill_aggregate.find_rows(items, "x row", section=section)
    assert first["pages"] > 1 and kept in first["next"]
    last = bill_aggregate.find_rows(items, "x row", section=section, page=first["pages"])
    assert last["next"] == ""


@pytest.mark.parametrize("column,kept", [(None, "the same match and page=2 "),
                                         ("A", "the same match, match_column=A and page=2 "),
                                         ("B", "the same match, match_column=B and page=2 ")])
def test_the_next_page_of_a_filtered_read_keeps_the_column(column, kept):
    sheets = [("S", [["a", "b"], *[[str(n + 100000)] * 2 for n in range(150)]])]
    assert kept in table_rows.locate_rows(sheets, 1, "1", column)["next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("letter,length", [("H", 9000), ("é", 4000)])
async def test_a_long_bill_heading_cannot_outgrow_a_reply(monkeypatch, letter, length):
    _bills(monkeypatch, 1, _items(3, 40, letter * length, "d"))
    section = await _walk(handler=bill_tools.handle_bill_rows_read, name="bill_rows_read", section=2)
    assert [line.split(" | ")[1] for p in section for line in p["rows"]] == [f"1/{r}" for r in range(40)]
    assert len(section) < 3
    first, leaf = section[0]["heading"]
    assert first.startswith(letter * 100) and first.endswith(f"[cut: {length} characters long]")
    assert leaf == "part 1"
    index = await _walk(handler=bill_tools.handle_bill_rows_read, name="bill_rows_read")
    lines = [s for p in index for s in p["sections"]]
    assert [s["heading"][-1] for s in lines] == ["part 0", "part 1", "part 2"]


@pytest.mark.parametrize("levels", [("a", "b"), ("one level", "another", "a third")])
def test_headed_keeps_a_short_path_whole(levels):
    assert row_ids.headed(levels) == list(levels)


@pytest.mark.parametrize("over,cut", [(0, False), (1, True)])
def test_headed_cuts_only_past_its_size(over, cut):
    # A one-level path serialises as its text and four characters around it.
    text = "x" * (row_ids.HEADING_CHARS - 4 + over)
    assert (row_ids.headed([text]) != [text]) is cut


@pytest.mark.parametrize("count", [0, 200])
def test_headed_ends_on_an_empty_path_and_on_very_many_levels(count):
    assert len(row_ids.headed(["w" * 50] * count)) == count


@pytest.mark.parametrize("length", [5000, 8000])
def test_the_index_compares_levels_as_the_bill_holds_them(length):
    # Two outer headings that differ only past the cut are still two headings.
    items = [bill_aggregate.SheetRow(path=("o" * length + end, "leaf"), ref="1", description="d",
                                     unit="m", quantity="1", rate="2", amount="2", pages=[n], sheet=n)
             for n, end in enumerate(("A", "B"), start=1)]
    second = bill_aggregate.read_index(items)["sections"][1]
    assert second["depth"] == 0 and len(second["heading"]) == 2


_LONG_NAMES = [chr(0x639) * 250, chr(0x1F600) * 200]


@pytest.mark.parametrize("head", [{"filename": name} for name in _LONG_NAMES])
def test_row_ids_room_beside_counts_the_head_twice(head):
    taken = row_ids.room_beside() - row_ids.room_beside(head=head)
    assert taken == 2 * len(json.dumps(head)) > row_ids.RESERVE_CHARS
    lines = ["x" * 90] * 300
    assert len(row_ids.page_of(lines, 1, head=head)[0]) < len(row_ids.page_of(lines, 1)[0])
    assert row_ids.room_beside(head=None) == row_ids.room_beside()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _LONG_NAMES)
@pytest.mark.parametrize("args,heads", [({"sheet": 1}, 1), ({"sheet": 1}, 400),
                                        ({"sheet": 1, "match": "cell"}, 1), ({}, 0)])
async def test_a_long_file_name_is_counted_in_every_table_page(
        monkeypatch, tmp_path, name, args, heads):
    notes = [[f"note {n} " + "w" * 40] for n in range(heads)]
    rows = [*notes, *[[f"cell {r} " + "v" * 150, r] for r in range(600)]]
    sheets = [("S", rows)] if args else [(f"Sheet number {n:04d}", [["a", 1]]) for n in range(500)]
    docs = [{"id": "d1", "original_name": name + ".xlsx", "path": _xlsx(tmp_path / "w.xlsx", sheets)}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    pages = await _walk(document_id="d1", **args)
    if args:
        got = [line.split(" | ")[0].rsplit(".", 1)[1] for p in pages for line in p["rows"]]
        assert len(got) == len(set(got)) == 600
    else:
        assert [s["sheet"] for p in pages for s in p["sheets"]] == list(range(1, 501))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _LONG_NAMES)
@pytest.mark.parametrize("args", [{}, {"section": 1}, {"text": "item"}])
async def test_a_long_file_name_is_counted_in_every_bill_page(monkeypatch, name, args):
    count = 600
    rows = [bill_aggregate.SheetRow((f"Heading {n} " + "h" * 150,), f"r{n}", f"item {n} " + "d" * 150, "m", "1", "2", "2",
                                    [n + 1], 0 if args == {"section": 1} else n)
            for n in range(count)]
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope", lambda pid, did: ([{"id": "d1"}], None, pid, "own"))
    monkeypatch.setattr(bill_aggregate, "_load_bill",
                        lambda doc: ({"document_id": "d1", "filename": name}, rows, None))
    pages = await _walk(handler=bill_tools.handle_bill_rows_read, name="bill_rows_read", **args)
    if args:
        got = [line.split(" | ")[0] for p in pages for line in p["rows"]]
    else:
        got = [s["section"] for p in pages for s in p["sections"]]
    assert len(got) == len(set(got)) == count


def _index(count, outer, leaf):
    items = [bill_aggregate.SheetRow(path=(*outer(n), leaf + str(n)), ref="1", description="d",
                                     unit="m", quantity="1", rate="2", amount="2", pages=[n], sheet=n)
             for n in range(1, count + 1)]
    first = bill_aggregate.read_index(items)
    return items, [first] + [bill_aggregate.read_index(items, None, n) for n in range(2, first["pages"] + 1)]


def _rebuilt(pages):
    out = []
    for page in pages:
        path = []
        assert page["sections"][0]["depth"] == 0
        for line in page["sections"]:
            path = path[:line["depth"]] + line["heading"]
            out.append(tuple(path))
    return out


@pytest.mark.parametrize("count,width", [(400, 600), (250, 900)])
def test_the_index_sizes_its_pages_on_the_headings_it_prints(count, width):
    items, pages = _index(count, lambda n: ("o" * width, "group"), "leaf ")
    assert _rebuilt(pages) == [item.path for item in items]
    # A line sized with its whole heading, sent twice, allows half this at most.
    assert min(len(p["sections"]) for p in pages[:-1]) > loop._TOOL_RESULT_CHARS // width
    assert all(document_ref.size(p) <= loop._TOOL_RESULT_CHARS for p in pages)


@pytest.mark.parametrize("count,width", [(120, 600), (90, 900)])
def test_headings_that_share_no_level_are_sized_whole(count, width):
    items, pages = _index(count, lambda n: (f"{n:04d}" + "o" * width,), "leaf ")
    assert _rebuilt(pages) == [item.path for item in items]
    assert all(line["depth"] == 0 for p in pages for line in p["sections"])
    assert len(pages) > count * width // loop._TOOL_RESULT_CHARS
    assert all(document_ref.size(p) <= loop._TOOL_RESULT_CHARS for p in pages)


@pytest.mark.parametrize("first,after", [(3000, 10), (1500, 700)])
def test_page_of_counts_a_moved_line_in_its_first_line_form(first, after):
    def printed(line, before):
        return {"n": line, "text": "x" * (first if before is None else after)}

    lines = list(range(300))
    pages = [row_ids.page_of(lines, n + 1, printed=printed)[0]
             for n in range(row_ids.page_of(lines, 1, printed=printed)[2])]
    assert [form["n"] for p in pages for form in p] == lines
    assert all([len(f["text"]) for f in p] == [first] + [after] * (len(p) - 1) for p in pages)
    assert all(sum(row_ids.cost(f) for f in p) <= row_ids.room_beside() for p in pages)
    # Every page but the last is full: the next line would not have fitted.
    assert all(len(p) == row_ids.READ_PAGE_LINES or
               sum(row_ids.cost(f) for f in p) + row_ids.cost(printed(0, 0)) + 8 > row_ids.room_beside()
               for p in pages[:-1])


@pytest.mark.parametrize("outer,deeper", [(("a",), ("b",)), (("a", "b"), ("c", "d"))])
def test_a_heading_inside_the_next_one_is_not_printed_again(outer, deeper):
    items = [bill_aggregate.SheetRow(path=path, ref="1", description="d", unit="m", quantity="1",
                                     rate="2", amount="2", pages=[n], sheet=n)
             for n, path in enumerate((outer, (*outer, *deeper)), start=1)]
    second = bill_aggregate.read_index(items)["sections"][1]
    assert second["depth"] == len(outer) and second["heading"] == list(deeper)
