"""The driver streams a reply in pieces, each checked on its own; it cuts
them where the answer contract ends a sentence (answer_contract.stream_cut),
never at the point of a reference ("Bill No. 10", "p. 174") or inside a
bracket still open, and a check's line about a clause (the clause's own
figure) goes after the whole reply, once -- never between the pieces of the
sentence it is about. Line-break cuts (list items, table rows) are as before.

Every turn goes through the real route (/v1/chat/stream, driver mode) with
the model stubbed at its last hop (``llm_client.provider_stream``) and the
search tool's result scripted; the stream may break the reply anywhere, so
each reply is fed at every break point. Invented documents and figures only;
two inputs per decision.
"""
from __future__ import annotations

import json

import pytest

from app.agents import answer_contract
from app.agents.answer_exit import _closing_lines, _with_closing, _without_closing, check_end_event
from app.agents.driver import loop
from app.core import llm_client
from tests._dev_key import DEV_KEY

# ── the cut itself ──────────────────────────────────────────────────────────


def _pieces(text):
    out, rest = [], text
    while (cut := answer_contract.stream_cut(rest)) is not None:
        assert cut > 0
        out.append(rest[:cut])
        rest = rest[cut:]
    return out, rest


@pytest.mark.parametrize("text,first", [
    ("Ducts are billed in Bill No. 10 at 550 per metre [Source: Priced bill.pdf, p. 174]. Next. ",
     "Ducts are billed in Bill No. 10 at 550 per metre [Source: Priced bill.pdf, p. 174]. "),
    ("Clause cl. 4.2 sets 85 mm (Synthetic spec.docx, p. 22). Then more. ",
     "Clause cl. 4.2 sets 85 mm (Synthetic spec.docx, p. 22). "),
])
def test_a_reference_point_or_an_open_bracket_never_ends_a_piece(text, first):
    pieces, rest = _pieces(text)
    assert pieces == [first]
    assert rest == text[len(first):]


@pytest.mark.parametrize("text", ["Bill No. ", "Rate [Source: Priced bill.pdf, p. "])
def test_a_stop_waits_for_the_character_after_it(text):
    assert answer_contract.stream_cut(text) is None
    # Once the next character is a capital, the stop did end a sentence --
    # unless a bracket is still open.
    after = answer_contract.stream_cut(text + "The")
    assert after == (None if "[" in text else len(text))


@pytest.mark.parametrize("text,pieces", [
    ("Plain one. Plain two. Three", ["Plain one. ", "Plain two. "]),
    ("Row one is 4 m\nRow two is 6 m\n", ["Row one is 4 m\n", "Row two is 6 m\n"]),
    ("Open [never closed. still going\nNext line. Then", ["Open [never closed. still going\n", "Next line. "]),
    ("A stop at the end.\n\nNext.", ["A stop at the end.\n", "\n"]),
])
def test_plain_sentences_and_line_breaks_cut_as_before(text, pieces):
    assert _pieces(text)[0] == pieces


@pytest.mark.parametrize("text", ["", "   ", "no stop at all", "12.5 m and 3.75 m"])
def test_nothing_finished_is_never_cut(text):
    assert answer_contract.stream_cut(text) is None


@pytest.mark.parametrize("line", [
    'He said "Use 12 bars. Not ten." Then he left.',
    "Total (incl. VAT) is due. Pay now.",
    "See p. 12 and Fig. 3 here. Done.",
    "Width 5 m. 12 bars are used.",
])
def test_the_finished_answer_reads_its_sentences_as_before(line):
    # _sentences now shares its scan with the stream cut; on a finished line
    # its pieces are what they were (pinned by the explicit expectations).
    expected = {
        'He said "Use 12 bars. Not ten." Then he left.': ['He said "Use 12 bars. Not ten."', " Then he left."],
        "Total (incl. VAT) is due. Pay now.": ["Total (incl. VAT) is due.", " Pay now."],
        "See p. 12 and Fig. 3 here. Done.": ["See p. 12 and Fig. 3 here.", " Done."],
        "Width 5 m. 12 bars are used.": ["Width 5 m.", " 12 bars are used."],
    }[line]
    assert answer_contract._sentences(line) == expected


# ── the whole turn, through the route ───────────────────────────────────────

DOC_A = "Synthetic priced bill.pdf"
DOC_B = "Synthetic duct schedule.pdf"

PASSAGES = {
    DOC_A: ("Bill No. 10 - gas network. Pipe 110 mm laid in trench: 4,736 m at SAR 550 per metre, "
            "amount SAR 2,604,800.", 174),
    DOC_B: ("Section No. 7 - cable ducts. Duct 150 mm: 150 m at 85 per metre, amount 12,750.", 22),
}

#: Two replies: the citation ends the first sentence; in the second it sits
#: in the middle of the sentence, before more figures.
REPLY_END = ("The gas pipe is billed in Bill No. 10 at SAR 550 per metre, giving SAR 2,604,800 "
             f"[Source: {DOC_A}, p. 174].\n\nThat is the only gas line in the bill.")
REPLY_MID = (f"The 150 mm duct in Section No. 7 (Source: {DOC_B}, p. 22) is priced at 85 per metre "
             "for 150 m, giving 12,750.\n\nNo other duct size is billed.")


def _sse(choice):
    return "data: " + json.dumps({"choices": [choice]})


def _search_call(query):
    args = json.dumps({"query": query})
    return [_sse({"delta": {"tool_calls": [{"index": 0, "id": "s1", "type": "function",
                                            "function": {"name": "search_project_documents",
                                                         "arguments": args}}]}}),
            _sse({"delta": {}, "finish_reason": "tool_calls"})]


def _text(content, cuts):
    """``content`` as provider deltas broken at each index in ``cuts``."""
    bounds = [0, *sorted(set(cuts)), len(content)]
    lines = [_sse({"delta": {"content": content[a:b]}}) for a, b in zip(bounds, bounds[1:]) if b > a]
    return lines + [_sse({"delta": {}, "finish_reason": "stop"})]


_APP: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _one_app():
    """One running app for the module's turns: its start and stop cost more
    than the turns themselves (each mutant of the gate reruns this file)."""
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.test_driver_mode import _no_retrieval

    with pytest.MonkeyPatch.context() as mp:
        _no_retrieval(mp)
        mp.setenv("DRIVER_MODE", "request")
        mp.setenv("DEEPSEEK_API_KEY", "invented-key")
        mp.delenv("LLM_PROVIDER", raising=False)
        mp.delenv("USAGE_DAILY_CAP_USD", raising=False)
        with TestClient(app) as client:
            _APP["client"] = client
            yield
    _APP.clear()


def _turns(monkeypatch, user, runs, doc):
    """Each run (the provider completions of one turn) through POST
    /v1/chat/stream on the module's app; the events of each turn."""
    from app.agents.runtime import Agent

    client = _APP["client"]
    replies: list = []

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        for line in replies.pop(0):
            yield line
        yield "data: [DONE]"

    async def search(self, call, api_key=None, project_id=None, conversation_id=None, **kw):
        text, page = PASSAGES[doc]
        return {"ok": True, "result": {"results": [{"text": text, "doc_name": doc, "filename": doc,
                                                     "document_id": "d-" + str(page), "page": page,
                                                     "score": 0.9, "origin": "own"}]}}

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", search)
    out = []
    for run in runs:
        replies[:] = list(run)
        body = client.post("/v1/chat/stream", json={"message": user, "history": []},
                           headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
        events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
        assert any(e.get("type") == "start" and e.get("mode") == "driver" for e in events), body[:400]
        assert not replies, "every scripted completion is used"
        out.append(events)
    return out


def _turn(monkeypatch, user, replies, doc):
    return _turns(monkeypatch, user, [replies], doc)[0]


CASES = [
    (DOC_A, "What is the gas pipe rate and amount?", REPLY_END, ["550", "2,604,800"], "174"),
    (DOC_B, "What is the 150 mm duct priced at?", REPLY_MID, ["85", "12,750"], "22"),
]


def _check_whole(events, figures, page, doc):
    end = next(e for e in events if e.get("type") == "end")
    lead = end.get("content") or ""
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    for fig in figures:
        assert fig in lead, (lead, end.get("details"))
    # One whole citation: the section names the page, never a bare "p".
    cites = end.get("citations") or []
    assert any(str(c.get("section")).strip() == f"p. {page}" for c in cites), cites
    assert not any(str(c.get("section")).strip() == "p" for c in cites), cites
    # No stray tail of a split citation ("174]." standing alone).
    assert f"{page}]." not in tokens.replace(f"p. {page}].", "")
    return end, tokens


@pytest.mark.parametrize("doc,user,reply", [
    (DOC_A, "Say two things about the gas line.",
     "The gas line is in the first bill. It is laid in a trench."),
    (DOC_B, "Say two things about the ducts.",
     "The ducts are in one section. They are laid under the road."),
])
def test_an_answer_with_no_citation_streams_as_before(monkeypatch, doc, user, reply):
    events = _turn(monkeypatch, user, [_search_call("line"), _text(reply, range(4, len(reply), 4))], doc)
    tokens = [e["content"] for e in events if e.get("type") == "token"]
    assert "".join(tokens).strip() == reply
    end = next(e for e in events if e.get("type") == "end")
    assert end.get("content", "").strip() == reply


# ── the Note a check adds: after the reply, once ────────────────────────────

def _noting(monkeypatch, line):
    """figure_provenance adds ``line`` for every piece it checks (as its
    competing-figure rule does), so where it lands can be seen."""
    from app.agents import citation_provenance as cp

    real = cp.figure_provenance

    def noted(text, rag, msgs, *, enforce=True, tool_passages=False, notes=None):
        out, trail = real(text, rag, msgs, enforce=enforce, tool_passages=tool_passages, notes=notes)
        if enforce and text.strip():
            if notes is None:
                out = out.rstrip() + "\n\n" + line
            else:
                notes.append(line)
        return out, trail

    monkeypatch.setattr(cp, "figure_provenance", noted)


@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
def test_a_checks_note_goes_after_the_reply_once(monkeypatch, doc, user, reply, figures, page):
    line = f"Note: the clause's figure is {figures[0]} — as {doc} states it."
    _noting(monkeypatch, line)
    events = _turn(monkeypatch, user, [_search_call("rate"), _text(reply, range(3, len(reply), 3))], doc)
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert tokens.count(line) == 1, tokens
    assert tokens.rstrip().endswith(line) or tokens.index(line) > tokens.index(reply.split("\n\n")[-1][:20])
    # The reply itself is whole, in order, before it.
    head = tokens[:tokens.index(line)]
    for part in reply.split("\n\n"):
        assert part[:30] in head
    _check_whole(events, figures, page, doc)


@pytest.mark.parametrize("user,answer,note", [
    ("How long is the wall? It is 12 m.", "The wall is 12 m long.", "Note: synthetic wall."),
    ("How deep is the pit? It is 9 m.", "The pit is 9 m deep.", "Note: synthetic pit."),
])
def test_exit_check_hands_its_notes_back_apart(monkeypatch, user, answer, note):
    _noting(monkeypatch, note)
    msgs = [{"role": "user", "content": user}]
    out, _, report = loop.exit_check(answer, msgs)
    assert "Note:" not in out and report["notes"] == [note]
    assert out.strip() == answer
    # The platform's own words pass no figure check, so no Note is added.
    _, _, platform = loop.exit_check(answer, msgs, platform=True)
    assert platform["notes"] == []


@pytest.mark.parametrize("doc,user,reply,preamble", [
    (CASES[0][0], CASES[0][1], CASES[0][2], "Checking. Searching now. On it. "),
    (CASES[1][0], CASES[1][1], CASES[1][2], "Looking. One sec. Going. "),
])
def test_a_note_about_a_piece_never_shown_is_not_added(monkeypatch, doc, user, reply, preamble):
    # Each Note names the piece it was added for. A preamble written beside
    # tool calls and shorter than computed_answer.SHORT_REPLY_CHARS is never
    # shown (three sentences: the first is released into the held opening,
    # the second held back), so its Note is not shown
    # either; the reply's
    # own Notes still are, after it.
    from app.agents import citation_provenance as cp

    real = cp.figure_provenance

    def noted(text, rag, msgs, *, enforce=True, tool_passages=False, notes=None):
        out, trail = real(text, rag, msgs, enforce=enforce, tool_passages=tool_passages, notes=notes)
        if enforce and text.strip() and notes is not None:
            notes.append("Note: about " + text.strip()[:24])
        return out, trail

    monkeypatch.setattr(cp, "figure_provenance", noted)
    first = _text(preamble, range(5, len(preamble), 5))[:-1] + _search_call("rate")
    events = _turn(monkeypatch, user, [first, _text(reply, range(6, len(reply), 6))], doc)
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert preamble.split(".")[0] not in tokens
    assert "Note: about " + preamble.strip()[:24] not in tokens, tokens
    assert "Note: about " + reply[:24] in tokens, tokens
    assert tokens.index("Note: about ") > tokens.index(reply.split("\n\n")[-1][:20])


@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
def test_a_note_the_reply_already_carries_is_not_added_again(monkeypatch, doc, user, reply, figures, page):
    # The reply's own closing sentence stands in for a Note line the check
    # would add: it is shown once, where the model wrote it.
    line = reply.split("\n\n")[-1]
    _noting(monkeypatch, line)
    events = _turn(monkeypatch, user, [_search_call("rate"), _text(reply, range(4, len(reply), 4))], doc)
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert tokens.count(line) == 1, tokens


# ── the real competing-figure Note (no stub) ────────────────────────────────

def _searched(user, passage, doc, page):
    call = {"id": "s1", "type": "function",
            "function": {"name": "search_project_documents", "arguments": json.dumps({"query": "q"})}}
    hit = {"text": passage, "doc_name": doc, "filename": doc, "document_id": "d1", "page": page,
           "score": 0.9, "origin": "own"}
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "s1", "name": "search_project_documents",
             "content": json.dumps({"ok": True, "result": {"results": [hit]}})}]


COMPETING = [
    ("What is the gas pipe length?", "Gas pipe length is 4,736 m. Water main length is 1,500 m.",
     "The gas pipe length is 1,500 m.", "The gas pipe length is 4,736 m.", "4,736 m"),
    ("What is the cable duct depth?", "Cable duct depth is 900 mm. Drain depth is 1,200 mm.",
     "The cable duct depth is 1,200 mm.", "The cable duct depth is 900 mm.", "900 mm"),
]


@pytest.mark.parametrize("user,passage,wrong,right,figure", COMPETING)
def test_the_clauses_own_figure_note_is_handed_back_not_written_into_the_piece(user, passage, wrong, right,
                                                                              figure):
    # The figure the ask's subject names better in the same passage is
    # surfaced as a Note (figure_provenance's competing-figure rule). Given a
    # list, the Note goes there and the piece is left as it was.
    msgs = _searched(user, passage, "Synthetic bill.pdf", 4)
    out, _, report = loop.exit_check(wrong, msgs, shared=True)
    assert out.strip() == wrong
    assert len(report["notes"]) == 1 and report["notes"][0].startswith(f"Note: the clause's figure is {figure}")
    # The figure the subject names: no Note.
    out_right, _, report_right = loop.exit_check(right, msgs, shared=True)
    assert out_right.strip() == right and report_right["notes"] == []
    # Without a list the Note is written after the text, as before.
    from app.agents import citation_provenance as cp

    whole, _ = cp.figure_provenance(wrong, None, msgs, enforce=True, tool_passages=True)
    assert whole.startswith(wrong) and whole.rstrip().endswith(report["notes"][0])


@pytest.mark.parametrize("answer", ["The wall is 12 m long.", "The pit is 9 m deep."])
@pytest.mark.parametrize("shared,with_exit", [(True, True), (False, False)])
def test_exit_check_runs_the_shared_exit_on_model_words_only(answer, shared, with_exit):
    msgs = [{"role": "user", "content": answer}]
    _, _, report = loop.exit_check(answer, msgs, shared=shared)
    assert ("answer_exit" in [name for name, _ in report["stages"]]) is with_exit


@pytest.mark.parametrize("line,expected", [
    ("Width 5 m. 12 bars", ["Width 5 m.", " 12 bars"]),
    ("See p. 12 here. Then the rest", ["See p. 12 here.", " Then the rest"]),
])
def test_a_finished_line_keeps_its_last_unstopped_sentence(line, expected):
    assert answer_contract._sentences(line) == expected


# ── a Note passes the exit's last steps, as the reply does ──────────────────
# The exit tidies empty brackets and names a library file by its title, never
# by its stored file name. A Note handed back apart is shown to the user too,
# so it passes the same steps.

def _hit_msgs(user, hit):
    call = {"id": "s1", "type": "function",
            "function": {"name": "search_project_documents", "arguments": json.dumps({"query": "q"})}}
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "s1", "name": "search_project_documents",
             "content": json.dumps({"ok": True, "result": {"results": [hit]}})}]


def _library_hit(passage, stored, title, origin="general_knowledge"):
    return {"text": passage, "doc_name": stored, "filename": stored, "title": title,
            "document_id": "lib-1", "page": 3, "score": 0.9, "origin": origin}


LIBRARY = [
    ("What is the gas pipe length?",
     "Gas pipe length is 4,736 m ( ) as listed in std_lib_0042.pdf. Water main length is 1,500 m.",
     "std_lib_0042.pdf", "Pipe Standard", "The gas pipe length is 1,500 m.", "4,736 m"),
    ("What is the cable duct depth?",
     "Cable duct depth is 900 mm [ ] per lib_ref_0917.pdf. Drain depth is 1,200 mm.",
     "lib_ref_0917.pdf", "Duct Code", "The cable duct depth is 1,200 mm.", "900 mm"),
]


@pytest.mark.parametrize("user,passage,stored,title,wrong,figure", LIBRARY)
def test_a_note_names_a_library_file_by_its_title_and_has_no_empty_brackets(user, passage, stored, title,
                                                                           wrong, figure):
    msgs = _hit_msgs(user, _library_hit(passage, stored, title))
    out, _, report = loop.exit_check(wrong, msgs, shared=True)
    assert out.strip() == wrong
    assert len(report["notes"]) == 1, report["notes"]
    note = report["notes"][0]
    assert note.startswith(f"Note: the clause's figure is {figure}"), note
    assert title in note and stored not in note, note
    assert "( )" not in note and "[ ]" not in note, note
    # The reply that names the stored file itself passes the same steps.
    named = f"The figure is {figure} ( ), as {stored} states."
    out_named, _, _ = loop.exit_check(named, msgs, shared=True)
    assert title in out_named and stored not in out_named and "( )" not in out_named, out_named


@pytest.mark.parametrize("user,passage,stored,title,wrong,figure", LIBRARY)
def test_a_note_from_the_users_own_document_keeps_its_file_name(user, passage, stored, title, wrong, figure):
    # Only a library file is renamed: a user's own document keeps the name its
    # owner gave it. The empty brackets still go.
    msgs = _hit_msgs(user, _library_hit(passage, stored, title, origin="own"))
    _, _, report = loop.exit_check(wrong, msgs, shared=True)
    assert len(report["notes"]) == 1, report["notes"]
    note = report["notes"][0]
    assert stored in note and title not in note, note
    assert "( )" not in note and "[ ]" not in note, note


@pytest.mark.parametrize("user,passage,stored,title,wrong,figure", LIBRARY)
def test_the_streamed_note_names_the_library_file_by_its_title(monkeypatch, user, passage, stored, title,
                                                               wrong, figure):
    from app.agents.runtime import Agent

    client = _APP["client"]
    replies = [_search_call("length"), _text(wrong, range(4, len(wrong), 4))]

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        for line in replies.pop(0):
            yield line
        yield "data: [DONE]"

    async def search(self, call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"results": [_library_hit(passage, stored, title)]}}

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", search)
    body = client.post("/v1/chat/stream", json={"message": user, "history": []},
                       headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
    events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
    assert not replies, "every scripted completion is used"
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    end = next(e for e in events if e.get("type") == "end")
    assert f"Note: the clause's figure is {figure}" in tokens, tokens
    assert title in tokens, tokens
    for shown in (tokens, json.dumps(end.get("details") or "")):
        assert stored not in shown, shown
        assert "( )" not in shown and "[ ]" not in shown, shown


# ── every exit of the turn: a later round that fails ────────────────────────

def _failing_turn(monkeypatch, caplog, user, passage, doc, page, rounds):
    """POST /v1/chat/stream in driver mode: the search returns ``passage``;
    each entry of ``rounds`` is one provider completion, and ``None`` is a
    round where the provider fails (llm_client.ProviderStreamError)."""
    import logging

    from app.agents.runtime import Agent

    client = _APP["client"]
    replies = list(rounds)

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        lines = replies.pop(0)
        if lines is None:
            raise llm_client.ProviderStreamError(503, "invented outage")
        for line in lines:
            yield line
        yield "data: [DONE]"

    async def search(self, call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"results": [{"text": passage, "doc_name": doc, "filename": doc,
                                                     "document_id": "d-" + str(page), "page": page,
                                                     "score": 0.9, "origin": "own"}]}}

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", search)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=loop.__name__):
        body = client.post("/v1/chat/stream", json={"message": user, "history": []},
                           headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
    events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
    assert not replies, "every scripted completion is used"
    return events


#: A shown sentence whose figure the cited passage contradicts, then a round
#: that fails: (user, passage, doc, page, shown sentence, the passage's figure).
CONTRADICTED = [
    ("How long is the gas pipe?", "Gas pipe length is 4,736 m. Water main length is 1,500 m.",
     "Pipe schedule A.pdf", 4, "The gas pipe length is 1,500 m [Source: Pipe schedule A.pdf, p. 4]. ",
     "4,736 m"),
    ("How long is the cable duct?", "Cable duct length is 2,210 m. Drain length is 640 m.",
     "Duct list B.pdf", 9, "The cable duct length is 640 m [Source: Duct list B.pdf, p. 9]. ",
     "2,210 m"),
]
_MORE = "I will check one more source for the fittings. Then I will sum them. "


def _rounds(shown):
    second = _text(shown + _MORE, range(3, len(shown + _MORE), 3))[:-1] + _search_call("fittings")
    return [_search_call("length"), second, None]


@pytest.mark.parametrize("user,passage,doc,page,shown,figure", CONTRADICTED)
def test_a_shown_sentences_note_is_given_when_a_later_round_fails(monkeypatch, caplog, user, passage, doc,
                                                                 page, shown, figure):
    events = _failing_turn(monkeypatch, caplog, user, passage, doc, page, _rounds(shown))
    kinds = [e.get("type") for e in events]
    assert "error" in kinds, kinds
    tokens = [e.get("content", "") for e in events if e.get("type") == "token"]
    text = "".join(tokens)
    note = f"Note: the clause's figure is {figure}"
    assert shown.split(" [")[0] in text, text
    assert text.count(note) == 1, text
    # After the sentence it is about, and before the error.
    assert text.index(note) > text.index(shown.split(" [")[0])
    note_at = next(i for i, e in enumerate(events) if note in (e.get("content") or ""))
    assert note_at < kinds.index("error"), kinds


@pytest.mark.parametrize("user,passage,doc,page,shown,figure", [
    (c[0], c[1], c[2], c[3], c[4].replace(c[4].split(" length is ")[1].split(" [")[0], c[5]), c[5])
    for c in CONTRADICTED
])
def test_a_later_round_that_fails_adds_no_note_when_the_shown_figure_agrees(monkeypatch, caplog, user, passage,
                                                                          doc, page, shown, figure):
    events = _failing_turn(monkeypatch, caplog, user, passage, doc, page, _rounds(shown))
    assert "error" in [e.get("type") for e in events]
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert figure in text, text
    assert "Note:" not in text, text
    # With no Note to give, nothing is added: no blank token after the reply.
    tokens = [e.get("content", "") for e in events if e.get("type") == "token"]
    assert all(t.strip() for t in tokens), tokens


@pytest.mark.parametrize("doc,user,reply", [
    (DOC_A, "Say two things about the gas line.",
     "The gas line is in the first bill. It is laid in a trench.\n\nNo other gas line is billed."),
    (DOC_B, "Say two things about the ducts.",
     "The ducts are in one section.\n\nThey are laid under the road. Nothing else is said."),
])
def test_a_blank_line_between_paragraphs_is_shown_as_written(monkeypatch, doc, user, reply):
    # A piece that is layout only (the blank line of a paragraph break) is
    # handed out as it is, unchecked: the reply's paragraphs stay apart.
    events = _turn(monkeypatch, user, [_search_call("line"), _text(reply, range(5, len(reply), 5))], doc)
    tokens = "".join(e["content"] for e in events if e.get("type") == "token")
    assert tokens.strip() == reply, repr(tokens)


@pytest.mark.parametrize("user,passage,doc,page,shown,figure", CONTRADICTED)
def test_the_end_note_is_counted_in_what_the_turn_showed(monkeypatch, caplog, user, passage, doc, page,
                                                        shown, figure):
    # The turn's record of what it said (DRIVER_TURN shown_chars) holds the
    # Note given after the reply: every token the user saw, no more, no less.
    reply = shown + "That is the whole length."
    events = _failing_turn(monkeypatch, caplog, user, passage, doc, page,
                           [_search_call("length"), _text(reply, range(4, len(reply), 4))])
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert f"Note: the clause's figure is {figure}" in text, text
    logged = [json.loads(r.getMessage().split("DRIVER_TURN ", 1)[1])
              for r in caplog.records if r.getMessage().startswith("DRIVER_TURN ")]
    assert len(logged) == 1, [r.getMessage()[:80] for r in caplog.records]
    assert logged[0]["shown_chars"] == len(text), (logged[0]["shown_chars"], len(text))


@pytest.mark.parametrize("text,cut", [
    ('He said "Use 12 bars. Not ten." Then he', 32),
    ('Mark "Type A. Grade B" is used. Next', 32),
])
def test_a_straight_quote_holds_the_cut_until_it_closes(text, cut):
    assert answer_contract.stream_cut(text) == cut
    # Still open: nothing inside it ends a piece.
    assert answer_contract.stream_cut(text[:text.index('"', text.index('"') + 1) - 3]) is None


# ── slowest last: every break point, every delta size, through the route ─

@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
def test_a_cited_sentence_stays_whole_in_the_visible_lead_at_every_break(monkeypatch, doc, user, reply,
                                                                        figures, page):
    first = reply.split("\n\n")[0]
    runs = [[_search_call("rate"), _text(reply, [at])] for at in range(1, len(first) + 1)]
    for events in _turns(monkeypatch, user, runs, doc):
        _check_whole(events, figures, page, doc)


@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
@pytest.mark.parametrize("size", [1, 2, 3, 5, 7])
def test_a_cited_sentence_stays_whole_when_the_reply_arrives_in_small_deltas(monkeypatch, doc, user, reply,
                                                                            figures, page, size):
    events = _turn(monkeypatch, user, [_search_call("rate"), _text(reply, range(size, len(reply), size))], doc)
    end, _ = _check_whole(events, figures, page, doc)


# ── the closing step: a sheet step's default is said on every exit ──────────

def _tool_call(name, args, cid):
    return [_sse({"delta": {"tool_calls": [{"index": 0, "id": cid, "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}]}}),
            _sse({"delta": {}, "finish_reason": "tool_calls"})]


def _sheet_turn(monkeypatch, length, shown, last, *, max_rounds=None, seconds_end_after=None, third_call=None,
                then=(), ask_more="", hits=()):
    """POST /v1/chat/stream for a project on the catalogue path: the model
    plans one footing step that takes the formula's waste default, runs it,
    writes ``shown`` beside its next tool call (a search, or ``third_call``),
    then ``last`` (``None``: the provider fails) and each completion in
    ``then``. ``max_rounds`` sets the sheet's round ceiling;
    ``seconds_end_after``: the seconds ceiling is reached once that many
    completions have been served."""
    from app.agents import driver
    from app.agents.runtime import Agent

    plan = {"givens": [{"id": "g1", "what": "length", "value": length, "unit": "m", "source": "user"},
                       {"id": "g2", "what": "width", "value": 2.5, "unit": "m", "source": "user"},
                       {"id": "g3", "what": "depth", "value": 0.6, "unit": "m", "source": "user"}],
            "plan": [{"id": "s1", "entry": "formula:concrete_volume",
                      "inputs": {"length_m": "g1", "width_m": "g2", "thickness_m": "g3"},
                      "output": "volume_m3"}]}
    said = shown + _MORE if shown else ""  # the opening is held until it is long enough to show
    third = (_text(said, range(4, len(said), 4))[:-1] if said else []) + (third_call or _tool_call(
        "search_project_documents", {"query": "pour notes"}, "c3"))
    replies = [_tool_call("sheet_update", plan, "c1"), _tool_call("run_step", {"step": "s1"}, "c2"), third, last,
               *then]
    real = Agent._run_tool_call
    served = [0]
    if seconds_end_after:
        monkeypatch.setattr(driver, "sheet_max_seconds",
                            lambda: -1.0 if served[0] >= seconds_end_after else 3600.0)

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        lines = replies.pop(0)
        served[0] += 1
        if lines is None:
            raise llm_client.ProviderStreamError(503, "invented outage")
        for line in lines:
            yield line
        yield "data: [DONE]"

    async def tool(self, call, *a, **k):
        if call["function"]["name"] == "search_project_documents":
            return {"ok": True, "result": {"results": list(hits)}}
        return await real(self, call, *a, **k)

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", tool)
    monkeypatch.setattr(driver, "catalogue_path", lambda pid, uid=None: True)
    if max_rounds:
        monkeypatch.setenv("DRIVER_SHEET_MAX_ROUNDS", str(max_rounds))
    body = _APP["client"].post(
        "/v1/chat/stream", json={"message": f"footing {length:g} x 2.5 x 0.6 m: the concrete{ask_more}",
                                 "history": [],
                                 "project_id": f"sheet-close-{length:g}-{len(shown)}-{len(then)}"
                                               f"-{seconds_end_after or 0}-{len(ask_more)}"},
        headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
    events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
    assert any(e.get("type") == "start" and e.get("mode") == "driver" for e in events), body[:400]
    assert not replies, "every scripted completion is used"
    return events


_LINE = "Assumed, not given, for the volume:"


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_a_shown_figures_assumption_line_is_given_when_a_later_round_fails(monkeypatch, length):
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    events = _sheet_turn(monkeypatch, length, f"The footing takes {volume} m3 of concrete. ", None)
    kinds = [e.get("type") for e in events]
    assert "error" in kinds, kinds
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert volume in text, text
    assert text.count(_LINE) == 1 and "waste allowance 0.05" in text, text
    # After the figure it is about, and before the error.
    assert text.index(_LINE) > text.index(volume)
    line_at = next(i for i, e in enumerate(events) if _LINE in (e.get("content") or ""))
    assert line_at < kinds.index("error"), kinds


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_a_round_that_fails_before_anything_was_shown_adds_no_assumption_line(monkeypatch, length):
    events = _sheet_turn(monkeypatch, length, "", None)
    assert "error" in [e.get("type") for e in events]
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert "Assumed, not given" not in text and not text.strip(), text


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_a_shown_figures_assumption_line_is_given_when_the_closing_call_fails(monkeypatch, length):
    # Three rounds is the ceiling: the closing call (no tools) is the fourth
    # completion, and it fails after the figure was shown.
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    events = _sheet_turn(monkeypatch, length, f"The footing takes {volume} m3 of concrete. ", None, max_rounds=3)
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert volume in text and text.count(_LINE) == 1, text
    assert text.index(_LINE) > text.index(volume)
    assert events[-1].get("type") == "end"


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_a_closing_call_that_fails_with_nothing_shown_adds_no_assumption_line(monkeypatch, length):
    # The platform's stand-in for the missing reply is not the answer: it
    # does not make the sheet's defaults owed.
    events = _sheet_turn(monkeypatch, length, "", None, max_rounds=3)
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert text.strip() and "Assumed, not given" not in text, text
    assert events[-1].get("type") == "end"


# ── the end event: the closing step's lines are the platform's, kept whole ──
# The client shows the end event's ``content`` in place of the streamed text,
# and the turn is stored from it. The lines the closing step sent (a check's
# Note, a sheet default's line) ride on the event under ``closing``; the exit
# takes them out before its rules for the model's wording run and puts them
# back at the end of ``content``. Named by the driver from what it sent --
# never recognised by their words.

PLATFORM_LINES = [
    ("The gas pipe runs along the main road. It is laid in a trench.",
     "Note: the clause's figure is 4,736 m — Gas pipe length is 4,736 m."),
    ("The cable duct sits under the footpath. It is laid in sand.",
     "Note: the clause's figure is 900 mm — Cable duct depth is 900 mm."),
]


@pytest.mark.parametrize("named,lines", [
    (["\n\nNote: a.\n", "\nAssumed, not given: b.\n"], ["Note: a.", "Assumed, not given: b."]),
    (("Note: c.", None, "  ", 7, "Note: d.\n\nNote: e.\n"), ["Note: c.", "Note: d.\n\nNote: e."]),
])
def test_closing_lines_are_the_pieces_the_event_names_without_their_layout(named, lines):
    assert _closing_lines({"type": "end", "closing": named}) == lines


@pytest.mark.parametrize("named", [None, "Note: alone.", 7, {}, [], [None, 7, "", "  \n"], ("",)])
def test_a_closing_that_is_not_a_list_of_text_names_no_line(named):
    assert _closing_lines({"type": "end", "closing": named}) == []
    assert _closing_lines({"type": "end"}) == []
    reply = PLATFORM_LINES[0][0]
    assert check_end_event({"type": "end", "closing": named}, reply)["content"] == \
        check_end_event({"type": "end"}, reply)["content"]


@pytest.mark.parametrize("text,lines,left,found", [
    ("Reply one.\n\nNote: a.\n", ["Note: a."], "Reply one.", ["Note: a."]),
    # Something the platform sent after it (a calculator credit) stays, a paragraph on.
    ("Reply one.\n\nNote: a.\n\nCredit line.", ["Note: a."], "Reply one.\n\nCredit line.", ["Note: a."]),
    # The model wrote the same words earlier: the last occurrence is the closing step's.
    ("Line x.\n\nMore.\n\nLine x.\n", ["Line x."], "Line x.\n\nMore.", ["Line x."]),
    # Two lines: both taken, and returned in the order the closing step sent them.
    ("R.\n\nNote: a.\n\nNote: ab.\n", ["Note: a.", "Note: ab."], "R.", ["Note: a.", "Note: ab."]),
    ("R.\n\nAssumed: c\n\nAssumed: c d\n\nCredit line.", ["Assumed: c", "Assumed: c d"], "R.\n\nCredit line.",
     ["Assumed: c", "Assumed: c d"]),
    ("Note: a.\n", ["Note: a."], "", ["Note: a."]),
    ("\n\nNote: a.\n\nCredit line.", ["Note: a."], "Credit line.", ["Note: a."]),
    # A line is taken only where it stands on lines of its own: more words
    # after it, or before it, on the same line are another sentence.
    ("R.\n\nNote: a and more.\n", ["Note: a"], "R.\n\nNote: a and more.\n", []),
    ("R.\n\nSee Note: a\n", ["Note: a"], "R.\n\nSee Note: a\n", []),
    ("R. Note: a and more.\n\nNote: a\n", ["Note: a"], "R. Note: a and more.", ["Note: a"]),
    # The LAST occurrence is part of a longer line: the one before it, on lines of its own, is the closing step's.
    ("R.\n\nNote: a\n\nlater Note: a and more\n", ["Note: a"], "R.\n\nlater Note: a and more", ["Note: a"]),
    ("Note: b\nx Note: b\n", ["Note: b"], "x Note: b", ["Note: b"]),
    # The text holds one of two: only that one is taken and returned.
    ("R.\n\nNote: b.\n", ["Note: a.", "Note: b."], "R.", ["Note: b."]),
    # Text that holds none of them, and what is not text, come back as they were, holding none.
    ("Reply two.", ["Note: a."], "Reply two.", []),
    ("Reply two.", [], "Reply two.", []),
    (None, ["Note: a."], None, []),
    (7, ["Note: a."], 7, []),
])
def test_without_closing_takes_the_lines_the_text_holds_and_says_which(text, lines, left, found):
    assert _without_closing(text, lines) == (left, found)


@pytest.mark.parametrize("env,lines,content", [
    ({"content": "Reply.\n"}, ["Note: a."], "Reply.\n\nNote: a."),
    ({"content": "Lead.", "details": "Rest."}, ["Note: a.", "Assumed: b."], "Lead.\n\nNote: a.\n\nAssumed: b."),
    ({}, ["Note: a."], "Note: a."),
    ({"content": None, "details": "Rest."}, ["Note: c."], "Note: c."),
])
def test_with_closing_puts_the_lines_at_the_end_of_the_part_seen_first(env, lines, content):
    out = _with_closing(dict(env), lines)
    assert out["content"] == content
    assert out.get("details") == env.get("details")  # never moved under the fold


@pytest.mark.parametrize("env", [{"content": "Reply."}, {"details": "Rest."}, {}])
def test_with_closing_changes_nothing_when_there_is_no_line(env):
    assert _with_closing(dict(env), []) == env


@pytest.mark.parametrize("reply,note", PLATFORM_LINES)
def test_check_end_event_keeps_a_named_closing_line_the_padding_rule_drops(reply, note):
    streamed = reply + "\n\n" + note + "\n"
    # Not named as the platform's: in the model's own text a short line that
    # opens on "Note" is a notes heading, and it goes as before.
    plain = check_end_event({"type": "end"}, streamed)
    assert note not in plain["content"] and note not in (plain.get("details") or "")
    kept = check_end_event({"type": "end", "closing": ["\n\n" + note + "\n"]}, streamed)
    content = kept["content"]
    assert content.count(note) == 1 and content.endswith(note), kept
    assert note not in (kept.get("details") or "")
    # The reply is still read by the same rules, and comes first.
    assert content[: content.index(note)].strip() == plain["content"].strip()
    # A second pass over the event the first left (the agent's own check,
    # then the route's) leaves the same event.
    assert check_end_event(kept, streamed) == kept
    assert check_end_event(kept) == kept


@pytest.mark.parametrize("reply,note", PLATFORM_LINES)
def test_check_end_event_never_adds_a_closing_line_the_text_does_not_hold(reply, note):
    # The field marks lines in the text; it carries none to the screen. A
    # line the text does not hold was withheld from the stream (the emit
    # leak guard reads tokens, never this field), and it stays withheld.
    for event in ({"type": "end", "closing": [note]}, {"type": "end", "content": reply, "closing": [note]}):
        out = check_end_event(event, reply)
        assert note not in out["content"] and note not in (out.get("details") or ""), out
        assert out["content"] == check_end_event({"type": "end"}, reply)["content"]
    # Two named, one shown: only the one the stream showed is in the answer.
    other = "Assumed, not given, for the volume: waste allowance 0.05."
    out = check_end_event({"type": "end", "closing": [other, note]}, reply + "\n\n" + other + "\n")
    assert out["content"].endswith(other) and note not in out["content"], out


@pytest.mark.parametrize("line", [PLATFORM_LINES[0][1], "Assumed, not given, for the volume: waste allowance 0.05."])
def test_no_closing_line_stands_beside_the_empty_turn_reply(line):
    # Nothing of the turn is left to show: the lines were about an answer that is not there.
    from app.agents.runtime import _EMPTY_RESPONSE_FALLBACK

    out = check_end_event({"type": "end", "closing": [line]}, _EMPTY_RESPONSE_FALLBACK + "\n\n" + line + "\n")
    assert out["content"].strip() == _EMPTY_RESPONSE_FALLBACK, out
    # Beside a reply that stands, the same line is kept.
    kept = check_end_event({"type": "end", "closing": [line]}, PLATFORM_LINES[0][0] + "\n\n" + line + "\n")
    assert kept["content"].endswith(line), kept


@pytest.mark.parametrize("doc,user,reply", [
    (DOC_A, "Say two things about the gas line.", "The gas line is in the first bill. It is laid in a trench."),
    (DOC_B, "Say two things about the ducts.", "The ducts are in one section. They are laid under the road."),
])
def test_an_end_event_names_no_closing_lines_when_the_closing_step_sent_none(monkeypatch, doc, user, reply):
    events = _turn(monkeypatch, user, [_search_call("line"), _text(reply, range(4, len(reply), 4))], doc)
    end = next(e for e in events if e.get("type") == "end")
    assert "closing" not in end, end.get("closing")
    assert end.get("content", "").strip() == reply


def _asked(monkeypatch, user, replies, hit):
    """One turn through POST /v1/chat/stream whose search returns ``hit``."""
    from app.agents.runtime import Agent

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        for line in replies.pop(0):
            yield line
        yield "data: [DONE]"

    async def search(self, call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"results": [hit]}}

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", search)
    body = _APP["client"].post("/v1/chat/stream", json={"message": user, "history": []},
                               headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
    events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
    assert any(e.get("type") == "start" and e.get("mode") == "driver" for e in events), body[:400]
    assert not replies, "every scripted completion is used"
    return events


#: The real competing-figure Note (no stub): the reply states the other
#: figure of the passage, then goes on for two more sentences.
END_NOTE = [
    (COMPETING[0][0], COMPETING[0][1],
     "The gas pipe length is 1,500 m. It runs along the main road. Ask if you need more.", "4,736 m"),
    (COMPETING[1][0], COMPETING[1][1],
     "The cable duct depth is 1,200 mm. It sits under the footpath. Ask if you need more.", "900 mm"),
]


@pytest.mark.parametrize("user,passage,reply,figure", END_NOTE)
@pytest.mark.parametrize("size", [3, 50])
def test_the_end_event_keeps_the_real_note_the_stream_showed(monkeypatch, user, passage, reply, figure, size):
    hit = {"text": passage, "doc_name": DOC_A, "filename": DOC_A, "document_id": "d1", "page": 2,
           "score": 0.9, "origin": "own"}
    events = _asked(monkeypatch, user, [_search_call("length"), _text(reply, range(size, len(reply), size))], hit)
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    end = next(e for e in events if e.get("type") == "end")
    note = next(line for line in tokens.split("\n") if line.startswith("Note: the clause's figure is " + figure))
    assert tokens.count(note) == 1, tokens
    # What the client shows in place of the stream, and what is stored.
    content = end["content"]
    assert content.count(note) == 1 and content.rstrip().endswith(note), (content, end.get("details"))
    assert note not in (end.get("details") or "")
    assert [piece.strip() for piece in end["closing"]] == [note]
    # The reply's own sentence comes before it.
    assert content.index("It ") < content.index(note)


@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
def test_a_note_is_never_moved_under_the_fold(monkeypatch, doc, user, reply, figures, page):
    # A reply of two paragraphs with a source leaves folded: the lead in
    # ``content``, the rest one click away in ``details``. The Note stays
    # with the lead.
    line = f"Note: the clause's figure is {figures[0]} — as {doc} states it."
    _noting(monkeypatch, line)
    events = _turn(monkeypatch, user, [_search_call("rate"), _text(reply, range(5, len(reply), 5))], doc)
    end, tokens = _check_whole(events, figures, page, doc)
    assert tokens.count(line) == 1, tokens
    assert end.get("folded") is True and end.get("details"), end
    assert end["content"].count(line) == 1 and end["content"].rstrip().endswith(line), end["content"]
    assert line not in end["details"]


# ── a sheet turn's other exits: the default's line is in the end event too ──

@pytest.mark.parametrize("length", [5.0, 4.0])
@pytest.mark.parametrize("closing_call_answers", [True, False])
def test_a_sheet_defaults_line_is_given_once_when_the_seconds_run_out(monkeypatch, length,
                                                                      closing_call_answers):
    # The seconds ceiling is reached after the third completion; the closing
    # call (no tools) is the fourth, and it answers or fails.
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    last = _text("That is the whole pour.", [9]) if closing_call_answers else None
    events = _sheet_turn(monkeypatch, length, f"The footing takes {volume} m3 of concrete. ", last,
                         seconds_end_after=3)
    end = events[-1]
    assert end.get("type") == "end" and end.get("ended") == "ceiling", end.get("ended")
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    for text in (tokens, end["content"]):
        assert text.count(_LINE) == 1 and "waste allowance 0.05" in text, text
        assert text.index(_LINE) > text.index(volume)
    assert any(_LINE in piece for piece in end["closing"])


@pytest.mark.parametrize("length,workflow,missing", [
    (5.0, "invented_pour_plan", "the value is missing."),
    (4.0, "invented_pour_sequence", "the start and the duration are missing."),
])
def test_a_sheet_defaults_line_follows_the_platforms_request_for_a_workflows_input(monkeypatch, length,
                                                                                 workflow, missing):
    # The model calls a workflow that refuses for a missing input, then
    # answers twice without calling it again: the turn ends on the
    # platform's request. The figure was shown and its step took a default,
    # so the line is owed: once, after the request.
    from app.agents.driver import routes

    async def refuse(args, user_message, project_id, user_id, conversation_id):
        return {"ok": False, "missing": missing}

    monkeypatch.setattr(routes, "run", refuse)
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    by_hand = "Here is the plan written out by hand for you."
    events = _sheet_turn(
        monkeypatch, length, f"The footing takes {volume} m3 of concrete. ", _text(by_hand, [12]),
        third_call=_tool_call(routes.RUN_WORKFLOW, {"workflow": workflow, "params": {}}, "c3"),
        then=[_text(by_hand, [20])])
    end = events[-1]
    assert end.get("type") == "end", end
    request = routes.input_request(workflow, {"missing": missing})
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    for text in (tokens, end["content"]):
        assert by_hand not in text, text  # a reply held while the workflow is open is never shown
        assert text.count(request) == 1 and text.count(_LINE) == 1, text
        assert text.index(volume) < text.index(request) < text.index(_LINE)


# ── the closing step's order: the default's line, then a check's Note ───────

PIPE_DOC = "Synthetic pipe schedule.pdf"
_PIPE_HIT = {"text": COMPETING[0][1], "doc_name": PIPE_DOC, "filename": PIPE_DOC, "document_id": "d-pipe",
             "page": 4, "score": 0.9, "origin": "own"}
_PIPE_ASK = ", and how long is the gas pipe?"
_PIPE_NOTE = "Note: the clause's figure is 4,736 m"


def _footing_and_pipe(volume):
    return (f"The footing takes {volume} m3 of concrete. "
            f"The gas pipe length is 1,500 m [Source: {PIPE_DOC}, p. 4]. ")


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_the_defaults_line_comes_before_a_checks_note_at_the_replys_end(monkeypatch, length):
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    reply = _footing_and_pipe(volume) + "That is all the notes hold."
    events = _sheet_turn(monkeypatch, length, "", _text(reply, range(6, len(reply), 6)),
                         ask_more=_PIPE_ASK, hits=[_PIPE_HIT])
    end = events[-1]
    assert end.get("type") == "end", end
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    for text in (tokens, end["content"]):
        assert text.count(_LINE) == 1 and text.count(_PIPE_NOTE) == 1, text
        assert text.index(volume) < text.index(_LINE) < text.index(_PIPE_NOTE)
    # Both ride the end event as the closing step's lines, in the order sent.
    assert [(_LINE in piece, _PIPE_NOTE in piece) for piece in end["closing"]] == [(True, False), (False, True)]


@pytest.mark.parametrize("length", [5.0, 4.0])
def test_the_defaults_line_comes_before_a_checks_note_when_a_later_round_fails(monkeypatch, length):
    # The search has run (round 3); round 4 shows the figure and the wrong
    # pipe length beside one more search; round 5 fails.
    volume = f"{length * 2.5 * 0.6 * 1.05:g}"
    said = _footing_and_pipe(volume) + _MORE
    fourth = _text(said, range(4, len(said), 4))[:-1] + _tool_call(
        "search_project_documents", {"query": "fittings"}, "c4")
    events = _sheet_turn(monkeypatch, length, "", fourth, then=[None], ask_more=_PIPE_ASK, hits=[_PIPE_HIT])
    kinds = [e.get("type") for e in events]
    assert "error" in kinds and "end" not in kinds, kinds
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert tokens.count(_LINE) == 1 and tokens.count(_PIPE_NOTE) == 1, tokens
    assert tokens.index(volume) < tokens.index(_LINE) < tokens.index(_PIPE_NOTE)
    assert max(i for i, kind in enumerate(kinds) if kind == "token") < kinds.index("error")


# ── the closing field marks, it never carries: a line a guard withheld stays withheld ──

GUARDED = [
    (COMPETING[0][0], "Gas pipe length is 4,736 m [doc_id=d1 chunk=3 score=0.9]. Water main length is 1,500 m.",
     END_NOTE[0][2], "[doc_id=d1 chunk=3 score=0.9]"),
    (COMPETING[1][0], "Cable duct depth is 900 mm AUTHORITATIVE REFERENCE CONTEXT. Drain depth is 1,200 mm.",
     END_NOTE[1][2], "AUTHORITATIVE REFERENCE CONTEXT"),
]


@pytest.mark.parametrize("user,passage,reply,marker", GUARDED)
def test_a_note_the_streams_guard_withheld_is_not_put_back_by_the_end_event(monkeypatch, user, passage, reply,
                                                                            marker):
    """The dcef6b1 grade: the check's Note quotes the passage's sentence, which
    here holds platform context. The emit leak guard withholds that token.
    The end event must not show it either: ``closing`` named the Note, and at
    dcef6b1 the exit appended every named line to ``content``."""
    hit = {"text": passage, "doc_name": DOC_A, "filename": DOC_A, "document_id": "d1", "page": 2,
           "score": 0.9, "origin": "own"}
    events = _asked(monkeypatch, user, [_search_call("length"), _text(reply, range(3, len(reply), 3))], hit)
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    end = next(e for e in events if e.get("type") == "end")
    shown = (end.get("content") or "") + "\n" + (end.get("details") or "")
    assert marker not in tokens and marker not in shown, (tokens, shown)
    # The Note's token was withheld whole, so the end event shows no Note at all.
    assert "Note: the clause's figure" not in tokens and "Note: the clause's figure" not in shown, shown
    # The reply itself is still there.
    assert "It " in shown


@pytest.mark.parametrize("length,workflow,missing", [
    (5.0, "invented_pour_plan", "the pour dates are missing."),
    (4.0, "invented_pour_sequence", "the start and the duration are missing."),
])
def test_a_workflows_request_alone_owes_no_defaults_line(monkeypatch, length, workflow, missing):
    """The eb26969 grade (reviewer 1): the model shows nothing of its own, a
    workflow refuses for a missing input, and the turn ends on the platform's
    request. The request is no answer: no "Assumed, not given" line follows
    it, about a volume no answer gave. Main shows the request alone."""
    from app.agents.driver import routes

    async def refuse(args, user_message, project_id, user_id, conversation_id):
        return {"ok": False, "missing": missing}

    monkeypatch.setattr(routes, "run", refuse)
    by_hand = "Here is the plan written out by hand for you."
    events = _sheet_turn(
        monkeypatch, length, "", _text(by_hand, [12]),
        third_call=_tool_call(routes.RUN_WORKFLOW, {"workflow": workflow, "params": {}}, "c3"),
        then=[_text(by_hand, [20])])
    end = events[-1]
    assert end.get("type") == "end", end
    request = routes.input_request(workflow, {"missing": missing})
    tokens = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    for text in (tokens, end["content"]):
        assert text.strip() == request, text
    assert "closing" not in end
