"""The messages to Meta and their words (app/core/whatsapp/client.py, render.py), one at a time."""
from __future__ import annotations

import asyncio
import re
import time

import httpx
import pytest

from app.core.whatsapp import client, render
from tests.meta_on_this_machine import SETTINGS, Meta


@pytest.fixture(autouse=True)
def on(monkeypatch):
    for name, value in SETTINGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(client, "_BASE", "http://127.0.0.1:9")  # never the real one, whatever a test forgets


@pytest.fixture
def meta(monkeypatch):
    held = Meta()
    monkeypatch.setattr(client, "_BASE", held.url)
    yield held
    held.close()


@pytest.mark.parametrize("words,mark", [("One line.", None), ("سطر واحد", "d-1:2")])
def test_each_kind_of_message_is_what_meta_asks_for(meta, words, mark):
    long = "A project with a name longer than a row"
    ids = [asyncio.run(sent) for sent in (
        client.send_text("P.1", words, mark), client.send_buttons("P.1", words, [("a", "Yes" * 9), ("b", "No")] * 2, mark),
        client.send_list("P.1", words, "Projects", [("x", "Short"), ("y", long)] * 6, mark),
        client.send_file("P.1", b"%doc", "Answer.docx", "application/x", mark),
        client._send("P.1", {"type": "text", "text": {"body": words}}, mark))]
    assert ids == [f"wamid.out{n}" for n in range(1, 6)]
    text, buttons, rows, file, raw = meta.to("P.1")
    assert {m.get("biz_opaque_callback_data") for m in meta.sent} == {mark}
    assert {(m["messaging_product"], m["recipient_type"]) for m in meta.sent} == {("whatsapp", "individual")}
    assert text["text"] == {"body": words, "preview_url": False} and raw["text"] == {"body": words}
    asked = buttons["interactive"]
    assert asked["body"]["text"] == words and [b["reply"]["title"] for b in asked["action"]["buttons"]] == [
        ("Yes" * 9)[:20], "No", ("Yes" * 9)[:20]]
    listed = rows["interactive"]["action"]["sections"][0]["rows"]
    assert len(listed) == 10 and listed[0] == {"id": "x", "title": "Short"}
    assert listed[1] == {"id": "y", "title": long[:24], "description": long}
    assert file["document"] == {"id": "media-1", "filename": "Answer.docx"} and b"%doc" in meta.files[0]


@pytest.mark.parametrize("language,sent", [("", "en"), ("ar", "ar")])
def test_the_notice_is_the_approved_one_in_its_language_and_nothing_more(meta, monkeypatch, language, sent):
    monkeypatch.setenv("WHATSAPP_TEMPLATE_LANGUAGE", language)
    asyncio.run(client.send_notice("P.1", "answer_ready", "d:1"))
    assert meta.sent[0]["template"] == {"name": "answer_ready", "language": {"code": sent}}


@pytest.mark.parametrize("reply,ends", [
    ((400, {"error": {"code": 131047}}), client.WINDOW_CLOSED), ((400, {"error": {"code": 131042}}), client.NO_PAYMENT),
    ((400, {"error": {"code": 131056}}), client.TOO_FAST), ((401, {"error": {"code": 190}}), client.NO_TOKEN),
    ((200, {"error": {"code": 5}}), client.REFUSED), ((500, {}), None), ((200, []), None), ((200, {"messages": []}), None),
    ((200, {"messages": [{"id": None}]}), None), ((400, {"error": {"code": {"words": 1}}}), client.REFUSED),
    ("lost", None), ((502, b"<a page>"), None), ((200, b"<a page>"), None), ((200, "a page"), None)])
def test_a_refusal_has_our_name_and_no_clear_reply_is_lost(meta, reply, ends):
    meta.reply = lambda _m: reply
    with pytest.raises(client.Lost if ends is None else client.Refused) as stop:
        asyncio.run(client.send_text("P.1", "words"))
    assert ends is None or stop.value.code == ends
    assert "words" not in str(stop.value)


@pytest.mark.parametrize("at", ["message", "file"])
def test_what_never_reached_meta_is_refused_not_lost(monkeypatch, at):
    monkeypatch.setattr(client, "_BASE", "http://127.0.0.1:9")
    sent = client.send_text("P.1", "x") if at == "message" else client.send_file("P.1", b"x", "x", "x/y")
    with pytest.raises(client.Refused) as stop:
        asyncio.run(sent)
    assert stop.value.code == client.REFUSED


@pytest.mark.parametrize("fault,ends", [
    (httpx.ProxyError, client.Refused), (httpx.ConnectTimeout, client.Refused), (httpx.ReadTimeout, client.Lost),
    (httpx.RemoteProtocolError, client.Lost)])
def test_only_what_could_have_reached_meta_is_lost(monkeypatch, fault, ends):
    """client._post"""
    async def post(*_args, **_request):
        raise fault("words")
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(ends) as stop:
        asyncio.run(client.send_text("P.1", "x"))
    assert "words" not in str(stop.value)


@pytest.mark.parametrize("send,most", [
    (lambda words: client.send_text("P.1", words), client.MAX_TEXT),
    (lambda words: client.send_buttons("P.1", words, [("a", "Yes")]), client.MAX_BUTTONS_TEXT),
    (lambda words: client.send_list("P.1", words, "Open", [("a", "One")]), client.MAX_TEXT)])
def test_a_message_longer_than_whatsapp_takes_does_not_leave(meta, caplog, send, most):
    """client._fits"""
    assert asyncio.run(send("w" * most)) == "wamid.out1"
    with pytest.raises(client.Refused) as stop:
        asyncio.run(send("w" * (most + 1)))
    assert stop.value.code == client.TOO_LONG and len(meta.sent) == 1
    assert f"{most + 1} characters" in caplog.text and "www" not in caplog.text


@pytest.mark.parametrize("answer", [(500, {}), (200, {"nothing": 1})])
def test_a_file_that_was_not_taken_in_sends_no_message(monkeypatch, answer):
    async def post(path, **_request):
        assert path == "media"
        if answer[0] == 500:
            raise client.Lost("HTTP 500")
        return answer[1]
    monkeypatch.setattr(client, "_post", post)
    with pytest.raises(client.Refused):
        asyncio.run(client.send_file("P.1", b"x", "x", "x/y"))


@pytest.mark.parametrize("errors,name", [([{"code": 190}, {"code": 1}], client.NO_TOKEN), ({"code": 131042}, client.NO_PAYMENT),
                                         ([], client.REFUSED), ("words", client.REFUSED), (None, client.REFUSED)])
def test_metas_code_has_our_name(errors, name):
    assert client.code_of(errors) == name


@pytest.mark.parametrize("address,shown", [("sam@example.com", "s***@example.com"), ("ليلى@example.org", "ل***@example.org"),
                                           (None, "***@")])
def test_an_address_is_half_hidden(address, shown):
    assert render.hidden(address) == shown


@pytest.mark.parametrize("rows,lines", [
    ([["Item", "Total"]], ["Item | Total"]), ([["", "Total"]], ["Total"]),
    ([["Item", "Total"], ["Steel", "5 t"], ["Sand", ""]], ["Item: Steel; Total: 5 t", "Item: Sand"]),
    ([["Item", "Total"], ["", "7"], ["", ""]], ["Item", "Total: 7"]), ([["Item"], ["Steel", "extra"]], ["Item: Steel; extra"]),
    ([["Item", "Total", "Note"], ["Steel", "5 t", ""]], ["Note", "Item: Steel; Total: 5 t"]),
    ([["2023", "2024"], ["100", "200"]], ["2023: 100; 2024: 200"]), ([["Total"], ["500"]], ["Total: 500"])])
def test_a_table_is_read_row_by_row(rows, lines):
    assert render._table(rows) == lines


@pytest.mark.parametrize("code", [client.NO_PAYMENT, client.WINDOW_CLOSED])
def test_a_refusal_carries_its_code(code):
    """Refused.__init__"""
    held = client.Refused(code)
    assert held.code == str(held) == code


# -- the words -------------------------------------------------------------------------

TABLES = {
    "one column": "| Materials |\n|---|\n| Steel B500 |\n| Sand |",
    "no outer bars": "Item | Qty | Rate\n--- | ---: | ---\nSteel | 5 t | 1,250.00\nSand | |\n | 7 | 8",
    "an empty column": "| Item | Note | |\n|:--|--|--|\n| Steel | | 3 |\n| | | |",
    "a longer row": "| الوصف | الكمية |\n|---|---|\n| حديد | 5 | ملاحظة |",
    "heads alone": "| A1 | B2 |\n|---|---|"}


@pytest.mark.parametrize("table", TABLES.values(), ids=TABLES)
def test_every_cell_of_a_table_is_in_the_message(table):
    """render._table, render._read, render.cells_of, render.as_text"""
    text = render.as_text(f"Before\n\n{table}\n\nAfter")
    cells = [c.strip() for line in table.split("\n") if not re.fullmatch(r"[|:\- ]+", line) for c in line.split("|") if c.strip()]
    assert all(c in text for c in cells) and "|" not in text.replace(" | ", "") and "---" not in text
    assert text.startswith("Before") and text.endswith("After")


@pytest.mark.parametrize("head,cell,text", [
    ("Phase 1", "250,000", "Phase 1: 250,000"), ("2024", "500", "2024: 500"), ("Total:", "7", "Total: 7"), ("", "7", "7")])
def test_a_columns_name_and_its_figure_never_read_as_one_figure(head, cell, text):
    """render._named"""
    assert render.as_text(f"| Item | {head} |\n|---|---|\n| Slab | {cell} |").split("\n")[-1] == f"Item: Slab; {text}"
    assert render._named(head, cell) == text


@pytest.mark.parametrize("markdown,text", [
    (r"| A | B |"+"\n|---|---|\n"+r"| x \| y | 1 |", "A: x | y; B: 1"),
    ("````\n```\n**x**\n````\n**y**", "````\n```\n**x**\n````\n*y*"), ("~~~\n```\n**x**\n~~~\n**y**", "~~~\n```\n**x**\n~~~\n*y*"),
    ("## Rebar 60#", "*Rebar 60#*"), ("## Rebar ##", "*Rebar*"), ("Name ____________", "Name ____________")])
def test_marks_that_are_not_the_ones_looked_for_stay(markdown, text):
    """render.as_text, render.cells_of"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("text", ["Either a | b\nor c | d", "| 1 | 2 |\n| 3 | 4 |", "Title | x\n---", "- a | b\n--- | ---"])
def test_what_the_page_shows_as_words_is_no_table(text):
    """render._read"""
    assert render.as_text(text) == text


@pytest.mark.parametrize("markdown,text", [
    ("> Look:\n>\n> | A | B |\n> |---|---|\n> | 1 | 2 |\n\nend", "> Look:\n> \n> A: 1; B: 2\n\nend"),
    (">> | A |\n>> |---|\n>> | 9 |", "> A: 9"), ("> **said**\n> ## Next", "> *said*\n> *Next*"), (">" * 3000 + " 5", "> 5"),
    ("- | A | B |\n  |---|---|\n  | 1 | 2 |\n  | 3 | 4 |\n- next", "- A: 1; B: 2\n  A: 3; B: 4\n- next"),
    ("1. said\n\n   | A | B |\n   |---|---|\n   | 1 | 2 |", "1. said\n\nA: 1; B: 2"), ("- a\n  b", "- a\n  b")])
def test_a_table_in_a_quote_or_a_point_is_a_table_too(markdown, text):
    """render.as_text, render._written"""
    assert render.as_text(markdown) == text


TABLE, AS_LINES = "| Item | Qty |\n|---|---|\n| Slab | 1,250 |", "Item: Slab; Qty: 1,250"


@pytest.mark.parametrize("before", [
    "```V = 30 x 20```",                       # code inside one line: no block is opened
    "1. ```\n   V = 30 x 20\n   ```",          # a block that opens on the line of a list point
    "```\n```python\nx\n```",                  # a line inside the block that looks like its end
    "~~~\n| a | b |\n|---|---|\n~~~",          # a table's lines inside a block are code
    "```\nV = 30 x 20\n```"])
def test_a_table_after_code_is_a_table_whatever_the_code_looked_like(before):
    """render._read, render.as_text"""
    assert render.as_text(f"{before}\n\n{TABLE}") == f"{before}\n\n{AS_LINES}"


@pytest.mark.parametrize("below,said", [("---\n500 is the limit", "---\n500 is the limit"), ("***\n7 more", "***\n7 more")])
def test_a_rule_under_a_table_ends_it_and_what_follows_is_under_no_column(below, said):
    """render._read"""
    assert render.as_text(f"{TABLE}\n{below}") == f"{AS_LINES}\n{said}"


@pytest.mark.parametrize("markdown", [f"Shown as typed:\n\n    {TABLE.replace(chr(10), chr(10) + '    ')}",
                                      f"```\n{TABLE}\n```", f"~~~text\n{TABLE}\n~~~"])
def test_what_the_page_shows_as_code_stays_as_it_was_typed(markdown):
    """render._read"""
    assert render.as_text(markdown) == markdown


@pytest.mark.parametrize("markdown,text", [
    ("| Qty | Rate |\n|---|---|\n| 5 | 100 |\n| 7 | 200 |", "Qty: 5; Rate: 100\nQty: 7; Rate: 200"),
    ("| 2023 | 2024 |\n|---|---|\n| 100 | 200 |", "2023: 100; 2024: 200"), ("| Total |\n|---|\n| 500 |", "Total: 500"),
    ("| a | b |\n|---|---|\n| 1 | 2 | 3 |", "a: 1; b: 2; 3")])
def test_every_figure_of_a_row_stands_after_its_own_column_also_the_first(markdown, text):
    """render._table, render._named"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("markdown,text", [(">a | b\n>--- | ---\n>1 | 2\n>", "> a: 1; b: 2"),
                                           ("> a | b\n> --- | ---\n> ", "> a | b")])
def test_an_answer_that_ends_in_a_quotes_mark_is_read(markdown, text):
    """render._read"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("fault", [IndexError, ValueError])
def test_a_fault_in_the_reader_loses_nothing_of_the_answer_and_logs_none_of_it(monkeypatch, caplog, fault):
    """render._read"""
    def broken(_text):
        raise fault("1,250 Slab")
    monkeypatch.setattr(render._PAGE, "parse", broken)
    with caplog.at_level(0):
        assert render.as_text(f"**Total** 1,250\n\n{TABLE}") == f"*Total* 1,250\n\n{TABLE}"
    assert fault.__name__ in caplog.text and "1,250" not in caplog.text and "Slab" not in caplog.text


#: Read as the page reads them. Each was put to the page's own reader (react-markdown 10.1.0 with remark-gfm 4.0.1):
#: it finds a table on these lines, with these rows, and nowhere else in the answer.
AS_THE_PAGE = {
    "a table in a quote that opens on a point's line, and one set in with a tab": [
        ('- > | Item | Rate |\n  > |---|---|\n  > | Slab | 1,250 |',
         '- > Item: Slab; Rate: 1,250'),
        ('1. > | Item | Rate |\n   > |---|---|\n   > | Slab | 1,250 |\n   > | Beam | 2,300 |',
         '1. > Item: Slab; Rate: 1,250\n   > Item: Beam; Rate: 2,300'),
        ('> - > | Item | Rate |\n>   > |---|---|\n>   > | Slab | 1,250 |',
         '> - > Item: Slab; Rate: 1,250'),
        ('- | Item | Rate |\n\t|---|---|\n\t| Slab | 1,250 |',
         '- Item: Slab; Rate: 1,250'),
        ('1.\t| Item | Rate |\n\t|---|---|\n\t| Slab | 1,250 |\n\t| Beam | 2,300 |',
         '1.\tItem: Slab; Rate: 1,250\n   Item: Beam; Rate: 2,300'),
    ],
    "a tab is measured from the line's beginning, also in a quote in a quote": [
        ('> > 1.\t| Item | Rate |\n> >     |---|---|\n> >     | Slab | 1,250 |',
         '> 1.\tItem: Slab; Rate: 1,250'),
        ('> > > -\t| Item | Rate |\n> > >     |---|---|\n> > >     | Slab | 1,250 |',
         '> -\tItem: Slab; Rate: 1,250'),
    ],
    'a head needs no bar, and a bar after two backslashes divides': [
        ('Item\n|---|\n1,250',
         'Item: 1,250'),
        ('Item | Rate\n---|---\nSlab | 1,250',
         'Item: Slab; Rate: 1,250'),
        ('| Item \\\\| Rate |\n|---|---|\n| Slab | 1,250 |',
         'Item \\\\: Slab; Rate: 1,250'),
        ('| Item \\| Rate |\n|---|\n| 1,250 |',
         'Item | Rate: 1,250'),
        ('Item | Rate\n-|-\nSlab | 1,250',
         'Item: Slab; Rate: 1,250'),
        ('Item\n:--\n1,250',
         'Item: 1,250'),
    ],
    'a head may stand left of its point, the rules may not': [
        ('- Note\n| Item | Rate |\n  |---|---|\n  | Slab | 1,250 |',
         '- Note\nItem: Slab; Rate: 1,250'),
        ('| Item |\n    |---|\n| 1,250 |',
         '| Item |\n    |---|\n| 1,250 |'),
        ('    | Item |\n|---|\n| 1,250 |',
         '| Item |\n|---|\n| 1,250 |'),
    ],
    'what may not break into a paragraph or set-in code is no point there': [
        ('    code\n\n10. Item | Rate\n|---|---|\n| Slab | 1,250 |',
         'code\n\n10. Item: Slab; Rate: 1,250'),
        ('    code\n\n- 10. Item | Rate\n  |---|---|\n  | Slab | 1,250 |',
         'code\n\n- 10. Item: Slab; Rate: 1,250'),
        ('    code\n\n> 10. Item | Rate\n> |---|---|\n> | Slab | 1,250 |',
         'code\n\n> 10. Item: Slab; Rate: 1,250'),
        ('Note\n> 10. Item | Rate\n> |---|---|\n> | Slab | 1,250 |',
         'Note\n> 10. Item: Slab; Rate: 1,250'),
        ('Note\n- 10. Item | Rate\n  |---|---|\n  | Slab | 1,250 |',
         'Note\n- 10. Item: Slab; Rate: 1,250'),
        ('Note\n10. Item | Rate\n---|---\nSlab | 1,250',
         'Note\n10. Item: Slab; Rate: 1,250'),
    ],
    "a line that leaves the paragraph's point first is a point": [
        ('- Note\n> 10. Item | Rate\n>     |---|---|\n>     | Slab | 1,250 |',
         '- Note\n> 10. Item: Slab; Rate: 1,250'),
        ('- a\nb\n\n>  -\n>     | Item | Rate |\n>     |---|---|\n>     | Slab | 1,250 |',
         '- a\nb\n\n> -\n> Item: Slab; Rate: 1,250'),
        ('10. Item | Rate\n    ---|---\n    Slab | 1,250',
         '10. Item: Slab; Rate: 1,250'),
        ('- Item | Rate\n  --- | ---\n  Slab | 1,250',
         '- Item: Slab; Rate: 1,250'),
    ],
    'a table ends where the page begins something else': [
        ('| Item | Rate |\n|---|---|\n| Slab | 1,250 |\n10. next',
         'Item: Slab; Rate: 1,250\n10. next'),
        ('| Item | Rate |\n|---|---|\n| Slab | 1,250 |\n-\nnext',
         'Item: Slab; Rate: 1,250\n-\nnext'),
        ('| Item |\n|---|\n| Slab |\n<br>\n| 1,250 |',
         'Item: Slab\n<br>\n| 1,250 |'),
        ('| Item |\n|---|\n| Slab |\n<div>\n| 1,250 |',
         'Item: Slab\n<div>\n| 1,250 |'),
        ('| Item |\n|---|\n| Slab |\n# Next\n| 1,250 |',
         'Item: Slab\n*Next*\n| 1,250 |'),
        ('| Item |\n|---|\n| Slab |\n=\n| 1,250 |',
         'Item: Slab\nItem: =\nItem: 1,250'),
        ('- | Item |\n  |---|\n- | 1,250 |',
         '- Item\n- | 1,250 |'),
    ],
    "a line that only leaves a table's quote is no head, and none without its quote's mark": [
        ('> | Item |\n> |---|\n| Rate |\n|---|\n| 1,250 |',
         '> Item\n| Rate |\n|---|\n| 1,250 |'),
        ('> | Item |\n> |---|\n\n| Rate |\n|---|\n| 1,250 |',
         '> Item\n\nRate: 1,250'),
        ('> Note\n| Item |\n|---|\n| 1,250 |',
         '> Note\n| Item |\n|---|\n| 1,250 |'),
        ('> | Item |\n> |---|\n     > | 1,250 |',
         '> Item\n     > | 1,250 |'),
        ('- - | Item |\n    |---|\n    | 1,250 |\n  | Rate |\n  |---|\n  | 2,300 |',
         '- - Item: 1,250\n  | Rate |\n  |---|\n  | 2,300 |'),
    ],
    'as many rules as cells, and not what the page reads as a list or a rule across': [
        ('| Item |\n|---|---|\n| 1,250 |',
         '| Item |\n|---|---|\n| 1,250 |'),
        ('Item | Rate\n- | -\nSlab | 1,250',
         'Item | Rate\n- | -\nSlab | 1,250'),
        ('Item\n---\n1,250',
         'Item\n---\n1,250'),
        ('- Item | Rate\n--- | ---',
         '- Item | Rate\n--- | ---'),
        ('|\n|---|\n| 1,250 |',
         '|\n|---|\n| 1,250 |'),
    ],
    'a row has the cells it has': [
        ('| Item | Rate |\n|---|---|\n| Slab | 1,250 | C40 |\n| Beam |',
         'Item: Slab; Rate: 1,250; C40\nItem: Beam'),
        ('| Item | Rate |\n|---|---|\n|\n| Slab | 1,250 |',
         'Item: Slab; Rate: 1,250'),
        ('> ```\n> | Item | Rate |\n> |---|---|\n> ```\n| Item | Rate |\n|---|---|\n| Slab | 1,250 |',
         '> ```\n> | Item | Rate |\n> |---|---|\n> ```\nItem: Slab; Rate: 1,250'),
    ],
}


@pytest.mark.parametrize("markdown,text", [case for cases in AS_THE_PAGE.values() for case in cases])
def test_a_table_is_one_where_the_page_shows_one_and_nowhere_else(markdown, text):
    """render._page_table, render._sooner, render._in_paragraph, render._after_code, render._stops, render._quote,
    render._list, render._read, render._said, render._written"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("markdown,text", [
    (">```\n>| a | b |\n>|---|---|\n>```", "> ```\n> | a | b |\n> |---|---|\n> ```"),
    (">> ~~~\n>> **x**\n>> ~~~\n>> **y**", "> ~~~\n> **x**\n> ~~~\n> *y*")])
def test_code_in_a_quote_is_read_with_its_quote(markdown, text):
    """render._read, render._said: the quote's mark is written as every quote's is, and the code under it as it was typed."""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("inside", ["\u2028", "\u2029", "\x0b", "\x0c", "\x85", "\x1c", "\x1d", "\x1e"])
def test_a_line_ends_where_the_page_ends_it_and_not_inside_a_cell(inside):
    """render.as_text: these are no ends of a line on the page, so the cells after them keep their columns."""
    table = f"| Item | Note | Qty | Rate |\n|---|---|---|---|\n| Slab | C40{inside}wet | 5 | 1250 |"
    assert render.as_text(table) == f"Item: Slab; Note: C40{inside}wet; Qty: 5; Rate: 1250"


@pytest.mark.parametrize("end", ["\r\n", "\r", "\n"])
def test_every_end_of_a_line_that_the_page_knows_is_one(end):
    """render.as_text"""
    assert render.as_text(end.join(["Before", "", "| Item | Rate |", "|---|---|", "| Slab | 1,250 |", "| Beam | 2,300 |"])) == (
        "Before\n\nItem: Slab; Rate: 1,250\nItem: Beam; Rate: 2,300")


@pytest.mark.parametrize("row,cells", [
    ("| a | b |", ["a", "b"]), ("a | b", ["a", "b"]), ("  | a |  ", ["a"]), (r"a \| b | c", ["a | b", "c"]), ("a \\\\| b", ["a \\\\", "b"]),
    ("a || b", ["a", "", "b"]), ("a ||", ["a", ""]), ("||", [""]), ("|", []), ("| `x | y` |", ["`x", "y`"]), ("", [])])
def test_a_row_is_divided_as_the_page_divides_it(row, cells):
    """render.cells_of"""
    assert render.cells_of(row) == cells


@pytest.mark.parametrize("lines", [600, 2500])
def test_a_long_answer_deep_in_quotes_is_read_in_the_time_of_its_length(lines):
    """render._stops: the tabs' stops are counted once for a quote, not once for each of its lines."""
    deep = "\n".join(f"> > > - point {n}\n> > >\t| Item | Rate |\n> > >\t|---|---|\n> > >\t| Slab | {n} |" for n in range(lines // 4))
    began = time.perf_counter()
    said = render.as_text(deep)
    assert said.count("Item: Slab; Rate: ") == lines // 4 and time.perf_counter() - began < 5


@pytest.mark.parametrize("ends", ["- a point", "- a | b", "> said", "## Next"])
def test_a_table_ends_where_another_block_begins(ends):
    said = render.as_text(f"| A | B |\n|---|---|\n| x | 1 |\n{ends}").split("\n")
    assert said[0] == "A: x; B: 1" and len(said) == 2 and ends.lstrip("# ") in said[1]


@pytest.mark.parametrize("markdown,text", [
    ("See [the spec](https://a.example/x_(1)) now", "See the spec (https://a.example/x_(1)) now"),
    ("[https://a.example](https://a.example)", "https://a.example"), ("**[Bill](b.pdf 'its name')**", "*Bill (its name: b.pdf)*"),
    ("[Bill](b.pdf \"rev 7\")", "Bill (rev 7: b.pdf)"),
    ("![Plan](<p.png>)", "Plan (p.png)"), ("`[a](b)` and [`c`](d)", "`[a](b)` and `c` (d)"),
    ("https://a.example/__x__/y **b**", "https://a.example/__x__/y *b*"), ("Clause [3] (see 4)", "Clause [3] (see 4)"),
    ("[https://a.example](https://a.example 'page 4')", "https://a.example (page 4: https://a.example)"),
    ("\ue0000\ue001 `x` \ue000", "\ue0000\ue001 `x` \ue000"), ("**the `a` of b**", "*the `a` of b*")])
def test_a_link_shows_its_words_and_its_address(markdown, text):
    """render._plain, render.link"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("figure", ["12 345 678", "1 000 000.50"])
@pytest.mark.parametrize("size", range(60, 75))
def test_a_piece_never_ends_inside_a_figure(figure, size):
    """render.cut"""
    text = "word " * 11 + f"{figure} AED and {figure} USD"
    pieces = render.cut(text, size)
    assert " ".join(pieces) == text and all(len(p) <= size for p in pieces)
    assert sum(p.count(figure) for p in pieces) == 2
    assert render.cut("1 " * 40, 9)[0] == "1 1 1 1"  # nothing but such spaces: still between two of them


@pytest.mark.parametrize("markdown,text", [
    ("Area is `3**2 + 4**2` = 25", "Area is `3**2 + 4**2` = 25"), ("See HTQ__A__1.pdf", "See HTQ__A__1.pdf"),
    ("It is 3**2 and 4**2", "It is 3**2 and 4**2"), ("**Total:** 25 and __net__", "*Total:* 25 and *net*"),
    ("## The `a**b` rule **now**", "*The `a**b` rule now*"), ("| A | B |\n|---|---|\n| **x** | `2**3` |", "A: *x*; B: `2**3`"),
    ("```\n# a\n| 1 | 2 |\n**x**\n```\n**y**", "```\n# a\n| 1 | 2 |\n**x**\n```\n*y*")])
def test_marks_become_bold_only_where_they_are_marks(markdown, text):
    assert render.as_text(markdown) == text


# -- a whole answer ----------------------------------------------------------------------

@pytest.mark.parametrize("size,messages,in_file", [(1, 1, False), (render.SIZE + 1, 2, False), (render.SIZE * 4, 4, False),
                                                   (render.SIZE * 4 + 9, 1, True)])
def test_a_long_answer_is_numbered_and_a_longer_one_is_its_opening_and_a_file(size, messages, in_file):
    """render.answer, render.numbered"""
    text = ("line of words\n" * (size // 14 + 1))[:size].strip()
    said, file = render.answer(text)
    assert (len(said), file) == (messages, in_file)
    if in_file:
        assert said[0].endswith("The whole answer is in the file below.") and said[0].startswith("line of words")
    elif messages > 1:
        assert said[0].startswith(f"(1/{messages}) line") and said[-1].startswith(f"({messages}/{messages}) ")
        assert "".join(p.split(") ", 1)[1] for p in said).replace("\n", "") == text.replace("\n", "")
    else:
        assert said == [text]
    assert all(len(p) <= client.MAX_TEXT for p in said)


@pytest.mark.parametrize("sources,url,text", [
    (["spec.pdf, page 3", "Email of 2 March"], "https://a.example/c",
     "*Sources*\n• spec.pdf, page 3\n• Email of 2 March\n\nProject: Quay\nhttps://a.example/c"),
    ([], "https://a.example/c", "Project: Quay\nhttps://a.example/c"), ([], "", "Project: Quay")])
def test_the_last_message_names_the_sources_the_project_and_the_chat(sources, url, text):
    """render.foot"""
    assert render.foot(sources, "Quay", url) == [text]


@pytest.mark.parametrize("size", [client.MAX_BUTTONS_TEXT, render.SIZE])
@pytest.mark.parametrize("many", [80, 400])
def test_many_sources_and_a_long_card_are_whole_in_messages_that_fit(size, many):
    """render.foot, render.card"""
    named = [f"Specification part {n}, page {n * 3} of the tender" for n in range(many)]
    for pieces in (render.foot(named, "Quay", "https://a.example/c", size),
                   render.card({"title": "New item", "rows": [["Source", n] for n in named], "note": "Quay"}, size)):
        assert len(pieces) > 1 and max(map(len, pieces)) <= size
        assert [n for line in "\n".join(pieces).split("\n") for n in named if line.endswith(n)] == named and "Quay" in pieces[-1]


@pytest.mark.parametrize("card,text", [
    ({"title": "New item", "rows": [["When", "Every day"], ["Zone", "Dubai"]], "note": "Nothing runs before you press."},
     ["*New item*\n*When:* Every day\n*Zone:* Dubai\nNothing runs before you press."]),
    ({"title": "New item"}, ["*New item*"]), ({"rows": [["When", "Now"]], "note": None}, ["**\n*When:* Now"])])
def test_a_card_is_told_whole(card, text):
    """render.card"""
    assert render.card(card) == text
