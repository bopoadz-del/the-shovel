"""The messages to Meta and their words (app/core/whatsapp/client.py, render.py), one at a time."""
from __future__ import annotations

import asyncio
import re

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
    """render._table, render._is_table, render._cells, render.as_text"""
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
    """render.as_text, render._cells"""
    assert render.as_text(markdown) == text


@pytest.mark.parametrize("text", ["Either a | b\nor c | d", "| 1 | 2 |\n| 3 | 4 |", "Title | x\n---", "- a | b\n--- | ---"])
def test_what_the_page_shows_as_words_is_no_table(text):
    """render._is_table"""
    assert render.as_text(text) == text


@pytest.mark.parametrize("markdown,text", [
    ("> Look:\n>\n> | A | B |\n> |---|---|\n> | 1 | 2 |\n\nend", "> Look:\n> \n> A: 1; B: 2\n\nend"),
    (">> | A |\n>> |---|\n>> | 9 |", "> A: 9"), ("> **said**\n> ## Next", "> *said*\n> *Next*"), (">" * 3000 + " 5", "> 5"),
    ("- | A | B |\n  |---|---|\n  | 1 | 2 |\n  | 3 | 4 |\n- next", "- A: 1; B: 2\n  A: 3; B: 4\n- next"),
    ("1. said\n\n   | A | B |\n   |---|---|\n   | 1 | 2 |", "1. said\n\nA: 1; B: 2"), ("- a\n  b", "- a\n  b")])
def test_a_table_in_a_quote_or_a_point_is_a_table_too(markdown, text):
    """render.as_text, render._written"""
    assert render.as_text(markdown) == text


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
