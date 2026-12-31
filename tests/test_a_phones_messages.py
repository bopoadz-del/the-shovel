"""The messages to Meta and their words (app/core/whatsapp/client.py, render.py), one at a time."""
from __future__ import annotations

import asyncio

import pytest

from app.core.whatsapp import client, render
from tests.whatsapp_steps import meta, on  # noqa: F401 -- on, meta and web are fixtures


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
    ("lost", None)])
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
    ([["Item", "Total"], ["Steel", "5 t"], ["Sand", ""]], ["Item", "Steel: Total 5 t", "Sand"]),
    ([["Item", "Total"], ["", "7"], ["", ""]], ["Item: Total 7"]), ([["Item"], ["Steel", "extra"]], ["Item", "Steel: extra"]),
    ([["Item", "Total", "Note"], ["Steel", "5 t", ""]], ["Item | Note", "Steel: Total 5 t"])])
def test_a_table_is_read_row_by_row(rows, lines):
    assert render._table(rows) == lines


@pytest.mark.parametrize("code", [client.NO_PAYMENT, client.WINDOW_CLOSED])
def test_a_refusal_carries_its_code(code):
    """Refused.__init__"""
    held = client.Refused(code)
    assert held.code == str(held) == code
