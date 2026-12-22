"""The driver streams a reply in pieces, each checked on its own; it cuts
them where the answer contract ends a sentence (answer_contract.stream_cut),
never at the point of a reference ("Bill No. 10", "p. 174") or inside a
bracket still open. Line-break cuts (list items, table rows) are as before.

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


@pytest.mark.parametrize("line,first", [
    ("Is it ok? 12 bars are used.", "Is it ok?"),
    ("Stop now! 3 are left.", "Stop now!"),
])
def test_only_a_single_point_can_name_a_place(line, first):
    # A short word, a question or exclamation mark, then a number: that mark
    # still ends the sentence (``p. 12`` is a point, never ``ok? 12``).
    assert answer_contract._sentences(line)[0] == first
    assert answer_contract.stream_cut(line, []) == len(first) + 1


# ── a growing reply is read once (the caller's ``scan``) ────────────────────

#: Replies that exercise every way a cut is held or made: references, a
#: bracket and a straight quote closed after a stop, one left open, stops in
#: a run, a line break, a stop then spaces at the very end.
GROWING = [
    'He said "Use 12 bars. Not ten." Then he left (see p. 12). Done!! Next\nRow two is 6 m. Fin. ',
    "Open [never closed. still going. Bill No. 10 is it.\nTotal (incl. VAT) is due?) Pay. Width 5 m. 12 bars.  ",
]


def _fed(text, size, scan):
    # As the driver loop feeds it: deltas appended, a cut sliced off at once.
    cuts, buffer, done = [], "", 0
    for s in range(0, len(text), size):
        buffer += text[s:s + size]
        while (cut := answer_contract.stream_cut(buffer, scan)) is not None:
            cuts.append(done + cut)
            done, buffer = done + cut, buffer[cut:]
    return cuts


@pytest.mark.parametrize("text", GROWING, ids=["quote", "open-bracket"])
@pytest.mark.parametrize("size", [1, 2, 3, 7])
def test_small_deltas_with_a_scan_cut_where_the_whole_text_cuts(text, size):
    pieces, _ = _pieces(text)
    whole = [sum(len(p) for p in pieces[:k + 1]) for k in range(len(pieces))]
    assert len(whole) >= 4
    assert _fed(text, size, []) == _fed(text, size, None) == whole


@pytest.mark.parametrize("text,held,cut", [("Plain one. Plain", 10, 11), ("Row 4 m\nRow", 5, 8)])
def test_a_cut_empties_the_scan_and_no_cut_keeps_where_it_stopped(text, held, cut):
    # Nothing finished: the scan keeps where it stopped (a stop at the very
    # end is read again once the next character is here).
    scan = []
    assert answer_contract.stream_cut(text[:held], scan) is None
    assert scan[0] in (held - 1, held)
    assert answer_contract.stream_cut(text, scan) == cut
    assert scan == []


class _Counted(str):
    """A reply whose every character read by the cut is counted."""
    read = 0

    def __getitem__(self, k):
        out = str.__getitem__(self, k)
        _Counted.read += len(out)
        return out

    def find(self, sub, start=0, *rest):
        out = str.find(self, sub, start, *rest)
        _Counted.read += (len(self) if out < 0 else out + 1) - start
        return out


@pytest.mark.parametrize("line", [
    "Rate [" + "word and more. " * 533,   # a bracket that never closes
    "See p. 12 and " * 570,              # a reference point every few words
    "Plain sentence here. " * 380,       # a cut every sentence
], ids=["open-bracket", "references", "plain"])
@pytest.mark.parametrize("size", [1, 4])
def test_a_delta_costs_reads_in_proportion_to_the_delta(line, size):
    # About 8,000 characters. Read again from the start on every delta, the
    # cut read millions of characters here; with the scan, at most six per character.
    scan, buffer, _Counted.read = [], "", 0
    for s in range(0, len(line), size):
        buffer = _Counted(buffer + line[s:s + size])
        while (cut := answer_contract.stream_cut(buffer, scan)) is not None:
            buffer = _Counted(str.__getitem__(buffer, slice(cut, None)))
    assert 7_900 < len(line) and _Counted.read <= 6 * len(line), _Counted.read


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

    # Every turn here is the driver's: the route runs loop.stream, the
    # function whose cut these tests read.
    driven: list = []
    real_stream = loop.stream

    def stream(*args, **kwargs):
        driven.append(1)
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    monkeypatch.setattr(Agent, "_run_tool_call", search)
    monkeypatch.setattr(loop, "stream", stream)
    out = []
    for run in runs:
        replies[:] = list(run)
        driven.clear()
        body = client.post("/v1/chat/stream", json={"message": user, "history": []},
                           headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
        events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
        assert any(e.get("type") == "start" and e.get("mode") == "driver" for e in events), body[:400]
        assert not replies, "every scripted completion is used"
        assert driven == [1], "the turn ran the driver's loop.stream once"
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


@pytest.mark.parametrize("line,expected", [
    ("Width 5 m. 12 bars", ["Width 5 m.", " 12 bars"]),
    ("See p. 12 here. Then the rest", ["See p. 12 here.", " Then the rest"]),
])
def test_a_finished_line_keeps_its_last_unstopped_sentence(line, expected):
    assert answer_contract._sentences(line) == expected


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


@pytest.mark.parametrize("doc,user,reply,figures,page", CASES)
@pytest.mark.parametrize("size", [1, 3])
def test_the_closing_call_after_the_step_ceiling_cuts_the_same_way(monkeypatch, doc, user, reply, figures,
                                                                  page, size):
    # One tool round is the whole allowance: the turn is out of steps after
    # the search, and its closing call (no tools) streams the reply. That
    # call's pieces are cut by the same rule.
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", "1")
    events = _turn(monkeypatch, user, [_search_call("rate"), _text(reply, range(size, len(reply), size))], doc)
    _check_whole(events, figures, page, doc)
