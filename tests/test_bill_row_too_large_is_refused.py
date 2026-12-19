"""A bill line ends in its figures, so a line too long for one reply is refused
by id with none of its cells (``app.core.bill_aggregate._row_page``): a cut
line could hand the model the first digits of a figure as the figure."""

from __future__ import annotations

import pytest

from app.agents.base import bill_rows as bill_tools
from app.agents.core.tool_registry import ToolCall
from app.agents.driver import loop
from app.core import bill_aggregate, document_ref, row_ids


def _row(ref, description, amount="7", page=3):
    return bill_aggregate.SheetRow(path=("Works", "part"), ref=ref, description=description,
                                   unit="m", quantity="5", rate="6", amount=amount,
                                   pages=[page], sheet=0)


def _bill(monkeypatch, items):
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope", lambda p, d: ([{"id": "b"}], None, p, "own"))
    monkeypatch.setattr(bill_aggregate, "_load_bill",
                        lambda d: ({"document_id": "b", "filename": "b.xlsx"}, items, None))
    monkeypatch.setattr(bill_aggregate, "join_page_continuations", lambda rows: rows)


async def _walk(**args):
    async def read(**more):
        call = ToolCall(agent=None, name="bill_rows_read", args={**args, **more}, project_id="p1")
        return await bill_tools.handle_bill_rows_read(call)

    replies = [await read()]
    for page in range(2, replies[0]["result"]["pages"] + 1):
        replies.append(await read(page=page))
    assert all(document_ref.size(r) <= loop._TOOL_RESULT_CHARS for r in replies)
    return [r["result"] for r in replies]


@pytest.mark.asyncio
@pytest.mark.parametrize("args,length,amount", [
    ({"section": 1}, 25000, "987654321"), ({"section": 1}, 61000, "13572468"),
    ({"text": "pipe"}, 25000, "987654321"), ({"text": "pipe"}, 61000, "13572468"),
])
async def test_a_too_long_bill_row_is_refused_whole(monkeypatch, args, length, amount):
    items = [_row("A", "pipe one"), _row("B", "pipe " + "x" * length, amount, page=9),
             _row("C", "pipe two")]
    _bill(monkeypatch, items)
    pages = await _walk(**args)
    assert [line.split(" | ")[1] for p in pages for line in p["rows"]] == ["A", "C"]
    (refused,) = [r for p in pages for r in p.get("refused", [])]
    fp = bill_aggregate.bill_fingerprint(items)
    assert (refused["id"], refused["reason"], refused["source_pages"]) == (
        f"{fp}-1.2", "row_too_large", "p.9")
    full = len(bill_aggregate._row_line(refused["id"], items[1], "item"))
    assert f"this row is {full} characters long" in refused["error"]
    sent = str([(p["rows"], p.get("refused"), p["results"]) for p in pages])
    assert amount not in sent and "xxxx" not in sent and "[cut:" not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize("args,length", [({"section": 1}, 10), ({"text": "pipe"}, 6000)])
async def test_a_row_that_fits_is_not_refused(monkeypatch, args, length):
    _bill(monkeypatch, [_row("A", "pipe " + "y" * length, "424242")])
    (page,) = await _walk(**args)
    assert "refused" not in page and page["rows"][0].endswith("| 424242 | item")


@pytest.mark.parametrize("fixed,head", [(None, None), (["h" * 900], {"filename": "f" * 300})])
def test_row_page_refuses_only_past_the_room(fixed, head):
    room = row_ids.room_beside(fixed, head)
    spare = (room - 2) // 2 - len('""') - len(bill_aggregate._row_line("i", _row("A", "d"), "item")) + 1
    fits, over = _row("A", "d" * spare), _row("A", "d" * (spare + 1))
    assert row_ids.cost(bill_aggregate._row_line("i", fits, "item")) <= room
    assert row_ids.cost(bill_aggregate._row_line("i", over, "item")) > room
    kept = bill_aggregate._row_page([("i", fits, "item")], 1, fixed, head)
    assert kept == {"page": 1, "pages": 1,
                    "rows": [bill_aggregate._row_line("i", fits, "item")]}
    gone = bill_aggregate._row_page([("j", over, "item")], 1, fixed, head)
    assert gone["rows"] == [] and [r["id"] for r in gone["refused"]] == ["j"]


@pytest.mark.parametrize("count", [0, 130])
def test_row_page_keeps_the_pager(count):
    rows = [(f"i{n}", _row(str(n), "d"), "item") for n in range(count)]
    first = bill_aggregate._row_page(rows, 1, None, None)
    last = bill_aggregate._row_page(rows, 99, None, None)
    assert "refused" not in first
    assert (first["pages"], last["page"]) == ((1, 1) if not count else (2, 2))
    assert len(first["rows"]) + (len(last["rows"]) if count else 0) == count


@pytest.mark.parametrize("length,amount", [(25000, "987654321"), (61000, "13572468")])
def test_read_section_and_find_rows_refuse_the_long_row(length, amount):
    items = [_row("A", "pipe one"), _row("B", "pipe " + "x" * length, amount)]
    fp = bill_aggregate.bill_fingerprint(items)
    for out in (bill_aggregate.read_section(items, 1), bill_aggregate.find_rows(items, "pipe")):
        assert out["status"] == "success" and (out["page"], out["pages"], out["next"]) == (1, 1, "")
        assert out["rows"] == [bill_aggregate._row_line(f"{fp}-1.1", items[0], "item")]
        assert [r["id"] for r in out["refused"]] == [f"{fp}-1.2"]
        assert amount not in str(out)


@pytest.mark.parametrize("section", [0, 2, 40])
def test_read_section_and_find_rows_name_a_section_the_bill_lacks(section):
    items = [_row("A", "pipe one")]
    for out in (bill_aggregate.read_section(items, section),
                bill_aggregate.find_rows(items, "pipe", section=section)):
        assert out == {"status": "error", "error": "this bill has sections 1 to 1; "
                                                   f"section {section} is not one of them"}


@pytest.mark.parametrize("text", ["", "   ", None])
def test_find_rows_needs_text(text):
    out = bill_aggregate.find_rows([_row("A", "pipe one")], text)
    assert out["status"] == "error" and "rows" not in out


@pytest.mark.parametrize("count", [101, 250])
def test_read_section_and_find_rows_say_the_next_page(count):
    items = [_row(str(n), "pipe") for n in range(count)]
    for out in (bill_aggregate.read_section(items, 1), bill_aggregate.find_rows(items, "pipe")):
        assert len(out["rows"]) == 100 and "page=2" in out["next"]
