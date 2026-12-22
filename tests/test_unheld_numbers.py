"""Record only: the exit check counts the answer's bare numbers that the
turn's evidence does not hold, and writes them to the trace. Nothing is
removed. Synthetic inputs; a scripted model for the whole turn."""
from __future__ import annotations

import json
import logging

import pytest

from app.agents import unheld_numbers as un
from tests.lane5_core_support import answer_text, drive, install_driver_stream


def _passage(snippet, filename):
    return {"role": "tool", "tool_call_id": "s1", "name": "search_documents",
            "content": json.dumps({"ok": True, "result": {"results": [
                {"snippet": snippet, "filename": filename, "page": 4}]}})}


# -- what counts as a bare number ------------------------------------------

@pytest.mark.parametrize("answer, expected", [
    ("So 278,900 on your figures.", ["278,900"]),
    ("The cap is reached after 100.", ["100"]),
    # "100 calendar days" is a figure with its unit (Tester D-e on #963), so the
    # exit check holds it to its evidence instead of recording it as bare
    ("The cap is reached after 100 calendar days.", []),
])
def test_a_bare_number_no_evidence_holds_is_recorded(answer, expected):
    assert un.unheld(answer, []) == expected


@pytest.mark.parametrize("answer, expected", [
    ("1. What the contract says\n2. The notice period\n", []),
    ("3. Third point only\n", []),  # a list that starts at 3
    ("Item 7 is open.\n", ["7"]),  # the same digit as words is counted
    ("Rows 4 and 9 differ.\n", ["4", "9"]),
])
def test_an_ordered_list_marker_is_structure_not_a_number(answer, expected):
    assert un.unheld(answer, []) == expected


@pytest.mark.parametrize("answer, expected", [
    ("Volume 7.5 m3 and cost USD 450.", []),  # unit / currency: the figure check's
    ("Volume 7.5 and cost 450.", ["7.5", "450"]),
])
def test_a_number_with_a_unit_or_currency_is_not_bare(answer, expected):
    assert un.unheld(answer, []) == expected


@pytest.mark.parametrize("answer, expected", [
    ("[the drawing](http://host/doc/99)", []),  # a link target is not text
    ("the drawing 99", ["99"]),
    ("```\n12345\n```", ["12345"]),  # code a reader sees is text
    ("`6060`", ["6060"]),
])
def test_only_what_the_reader_sees_is_read(answer, expected):
    assert un.unheld(answer, []) == expected


# -- a citation's locator is not content -----------------------------------

@pytest.mark.parametrize("answer, expected", [
    ("Area is 640 [1].", ["640"]),  # an index marker is structure
    ("Area is 512 [2, 3].", ["512"]),
    ("Area is 640 [x].", ["640"]),  # brackets without a number: nothing to skip
    ("Bays [4 rows] differ.", ["4"]),  # a number with words in brackets is content
])
def test_an_index_marker_is_structure_not_a_number(answer, expected):
    assert un.unheld(answer, []) == expected


@pytest.mark.parametrize("answer, page, expected", [
    ("Total 640 m2 (spec_slab.pdf, p. 4).", 4, []),  # the passage's own page
    ("Total 640 m2 (spec_slab.pdf, page 8).", 8, []),
    ("Total 640 m2 (spec_slab.pdf, p. 9).", 4, ["p. 9"]),  # no record carries it
    ("Total 640 m2 (spec_slab.pdf, pages 4-5).", 4, ["pages 4-5"]),  # 5 is not carried
    ("Total 640 m2 (spec_slab.pdf, page 8).", None, ["page 8"]),  # a passage with no page
])
def test_a_cited_page_is_held_by_a_record_that_carries_it(answer, page, expected):
    passage = {"role": "tool", "tool_call_id": "s1", "name": "search_documents",
               "content": json.dumps({"ok": True, "result": {"results": [
                   {"snippet": "Total 640 m2.", "filename": "spec_slab.pdf", "page": page}]}})}
    msgs = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "s1", "type": "function", "function": {"name": "search_documents", "arguments": "{}"}}]},
        passage]
    assert un.unheld(answer, msgs) == expected


@pytest.mark.parametrize("answer, expected", [
    ("Total 640 m2 [doc_id=ab12 chunk=7].", ["chunk=7"]),  # no record carries chunk 7
    ("Row 12 [doc_id=ab12 chunk=3].", ["12", "chunk=3"]),
])
def test_a_cited_chunk_no_record_carries_is_recorded_as_written(answer, expected):
    assert un.unheld(answer, []) == expected


@pytest.mark.parametrize("answer, chunk, expected", [
    ("Total 640 m2 [doc_id=ab12 chunk=7].", 7, []),  # the passage's own chunk
    ("Total 640 m2 [doc_id=ab12 chunk=3].", 3, []),
    ("Total 640 m2 [doc_id=ab12 chunk=3].", 7, ["chunk=3"]),
])
def test_a_cited_chunk_is_held_by_a_record_that_carries_it(answer, chunk, expected):
    msgs = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "s1", "type": "function", "function": {"name": "search_documents", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s1", "name": "search_documents",
         "content": json.dumps({"ok": True, "result": {"results": [
             {"snippet": "Total 640 m2.", "filename": "spec_slab.pdf", "chunk_index": chunk}]}})}]
    assert un.unheld(answer, msgs) == expected


@pytest.mark.parametrize("answer, expected", [
    ("A [1] (f.pdf, p. 3) and [doc_id=ab12 chunk=5].", [("page", "p. 3", [3]), ("chunk", "chunk=5", [5])]),
    ("C [4] (g.pdf, p. 17) then [doc_id=cd34 chunk=9].", [("page", "p. 17", [17]), ("chunk", "chunk=9", [9])]),
    ("B [2, 3] only.", []),
    ("D [7] and [8, 9] alone.", []),
])
def test_locators_lists_pages_and_chunks_not_index_markers(answer, expected):
    assert un.locators(answer) == expected


@pytest.mark.parametrize("answer", ["", "   ", None, "No numbers here."])
def test_nothing_to_count(answer):
    assert un.unheld(answer, [{"role": "user", "content": "12"}]) == []


# -- what holds a number ---------------------------------------------------

@pytest.mark.parametrize("user, answer, expected", [
    ("Total for 890 m at 310?", "310 per metre gives 278,900.", ["278,900"]),
    ("Rate 85 over 2,100 m2?", "At 85 that is 178,500 and 2100 in all.", ["178,500"]),  # 2100 == 2,100
])
def test_the_users_words_hold_a_number(user, answer, expected):
    assert un.unheld(answer, [{"role": "user", "content": user}]) == expected


@pytest.mark.parametrize("answer, expected", [
    ("Milestone 10 is in QX-1987-406.", []),  # passage holds 10, its name 1987 and 406
    ("Milestone 11 is in QX-1987-405.", ["11", "405"]),
])
def test_a_passage_and_its_document_name_hold_a_number(answer, expected):
    msgs = [{"role": "user", "content": "Which milestone?"},
            _passage("Milestone 10: substructure complete", "QX-1987-406_Vol 3.pdf")]
    assert un.unheld(answer, msgs) == expected


class _Rec:
    def __init__(self, text, source_name):
        self.text, self.source_name, self.page, self.chunk_index = text, source_name, None, None


@pytest.mark.parametrize("text, name, holds, not_held", [
    ("", "QX-1987-406_Vol 3.pdf", {1987.0, 406.0}, {10.0}),
    ("no figures here", "Annex 52.pdf", {52.0}, {1987.0}),
    ("Milestone 10", "", {10.0}, {52.0}),
])
def test_a_records_document_name_holds_its_numbers(text, name, holds, not_held):
    # _values_of reads the record's document name as well as its text.
    held = un._values_of([_Rec(text, name)])
    assert holds <= held
    assert not (not_held & held)


@pytest.mark.parametrize("arg, answer, expected", [
    (4242, "The figure is 4242.", ["4242"]),
    (5151, "The figure is 5151 and 31.", ["5151"]),  # the result holds 31
])
def test_the_models_own_tool_arguments_hold_nothing(arg, answer, expected):
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "construction_calc", "arguments": json.dumps({"a": arg})}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "construction_calc",
             "content": json.dumps({"ok": True, "result": {"value": 31}})}]
    assert un.unheld(answer, msgs) == expected


# -- the exit check records it and removes nothing ----------------------------

@pytest.mark.parametrize("answer, expected", [
    ("So 278,900 on your figures.", ["278,900"]),
    ("1. Read the notice clause.\n", []),
])
def test_exit_check_reports_and_keeps_the_answer(answer, expected):
    from app.agents.driver import loop

    out, _trail, report = loop.exit_check(answer, [{"role": "user", "content": "890 at 310"}])
    assert report["bare_numbers_unheld"] == expected
    assert out.strip() == answer.strip()  # record only: nothing removed


def test_exit_check_records_a_failed_count_as_not_checked(monkeypatch):
    from app.agents.driver import loop

    def boom(answer, msgs):
        raise RuntimeError("reader broke")

    monkeypatch.setattr(un, "unheld", boom)
    out, _trail, report = loop.exit_check("So 278,900 on your figures.", [])
    assert report["bare_numbers_unheld"] is None  # not checked, never []
    assert "278,900" in out


# -- one whole turn (loop.stream, each piece through _release): the end
# event and the trace line ------------------------------------------------

class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _turn(monkeypatch, user, reply, finish_reason=""):
    from app.agents.driver import llm, loop

    install_driver_stream(monkeypatch)
    plain = llm.stream

    async def stream(*args, **kwargs):
        async for kind, value in plain(*args, **kwargs):
            yield kind, ({**value, "finish_reason": finish_reason} if kind == "done" and finish_reason else value)

    monkeypatch.setattr(llm, "stream", stream)
    log = logging.getLogger(loop.__name__)
    monkeypatch.setattr(log, "disabled", False)
    seen = _Lines()
    log.addHandler(seen)
    log.setLevel(logging.INFO)
    try:
        events, _ = drive(monkeypatch, user, [{"content": reply}])
    finally:
        log.removeHandler(seen)
    end = [e for e in events if e.get("type") == "end"][-1]
    lines = [l for l in seen.lines if l.startswith("DRIVER_TURN ")]
    assert len(lines) == 1
    return events, end, json.loads(lines[0][len("DRIVER_TURN "):])


@pytest.mark.parametrize("user, reply, expected", [
    ("Total of 890 at 310?", "That is 278,900 on your figures.", ["278,900"]),
    ("Points to check?", "1. The notice clause.\n2. Rows 890 and 900 differ.\n", ["890", "900"]),
    # A blank line between paragraphs is its own piece: layout, kept, never counted.
    ("Which rows?", "Row 890 first.\n\nThen row 900.", ["890", "900"]),
])
def test_a_turn_writes_the_count_to_the_trace_and_shows_the_answer(monkeypatch, user, reply, expected):
    events, end, trace = _turn(monkeypatch, user, reply)
    want = [n for n in expected if n not in user]
    assert end["exit_check"]["bare_numbers_unheld"] == want
    assert trace["bare_numbers_unheld"] == {"count": len(want), "numbers": want, "pieces_not_checked": 0}
    for n in expected:
        assert n in answer_text(events)  # nothing removed
    assert answer_text(events).strip() == reply.strip()  # layout kept, nothing cut


@pytest.mark.parametrize("reply, shown", [
    ("That is 278,900 on your figures.", "278,900"),
    ("Rows 890 and 900 differ.", "900"),
])
def test_a_turn_whose_count_fails_says_not_checked(monkeypatch, reply, shown):
    def boom(answer, msgs):
        raise RuntimeError("reader broke")

    monkeypatch.setattr(un, "unheld", boom)
    events, end, trace = _turn(monkeypatch, "Total?", reply)
    assert trace["bare_numbers_unheld"]["count"] == 0
    assert trace["bare_numbers_unheld"]["pieces_not_checked"] >= 1
    assert "bare_numbers_unheld" not in end["exit_check"]  # not checked is not "none found"
    assert shown in answer_text(events)


@pytest.mark.parametrize("answer", ["No numbers here.", "1. a list item\n2. another\n",
                                    "See the passage [1]."])  # an index marker is not checked
def test_unheld_reads_no_evidence_when_the_answer_has_nothing_to_check(monkeypatch, answer):
    def boom(messages, rag_sys_msg=None):
        raise AssertionError("evidence read for an answer with nothing to check")

    monkeypatch.setattr(un, "_records", boom)
    assert un.unheld(answer, [{"role": "user", "content": "5"}]) == []


@pytest.mark.parametrize("answer, expected", [("Row 5 [1].", []), ("Row 6 (f.pdf, p. 5).", ["6", "p. 5"])])
def test_unheld_reads_the_evidence_when_there_is_something_to_check(monkeypatch, answer, expected):
    reads = []

    def records(messages, rag_sys_msg=None):
        reads.append(1)
        return [type("R", (), {"text": "5", "source_name": "", "page": None, "chunk_index": None})()]

    monkeypatch.setattr(un, "_records", records)
    assert un.unheld(answer, []) == expected and reads == [1]


@pytest.mark.parametrize("shared, staged", [(True, True), (False, False)])
def test_exit_check_runs_the_shared_exit_only_on_model_words(shared, staged):
    from app.agents.driver import loop

    _out, _trail, report = loop.exit_check("So 278,900 on your figures.", [], shared=shared)
    assert ("answer_exit" in [name for name, _n in report["stages"]]) is staged
    assert report["bare_numbers_unheld"] == ["278,900"]


# -- a number's own notation -----------------------------------------------

@pytest.mark.parametrize("answer, pool, expected", [
    ("About 4e2 (approx).", "", ["4e2"]),  # never its mantissa 4
    ("About 4e2 (approx).", "the passage says 400", []),  # 4e2 is 400
    ("About 1.2E-3 here.", "the passage says 1.2E-3", []),
    ("About 3e1 here.", "the passage says 3", ["3e1"]),  # 3 is not 30
    # Last in its sentence: the full stop ends the sentence, the exponent is read.
    ("Volume is 4e2.", "the passage says 400", []),
    ("Volume is 4e2.", "the passage says 4", ["4e2"]),
    ("Big 1e15.", "the passage says 1000000000000000", []),
    # A negative exponent's digits are not a number of their own.
    ("It is 1.2E-3 now.", "the passage says 0.0012", []),
    ("It is 1.2E-3.", "the passage says 0.0012", []),
    ("It is 1.2E-3.", "the passage says 3", ["1.2E-3"]),
])
def test_bare_numbers_reads_an_exponent_whole(answer, pool, expected):
    msgs = [{"role": "user", "content": "x"}] + ([_passage(pool, "spec.pdf")] if pool else [])
    assert un.unheld(answer, msgs) == expected


@pytest.mark.parametrize("answer, expected", [
    ("Counts 0, 5 and 6.", ["0", "5", "6"]),  # the clause comma is not part of 0
    ("Counts 1,850 and 7.", ["1,850", "7"]),  # a thousands comma is
])
def test_bare_numbers_leaves_a_clause_comma_off(answer, expected):
    assert un.bare_numbers(answer) == expected


@pytest.mark.parametrize("answer, expected", [
    ("It is 1.2E-3.", ["1.2E-3"]),  # the 3 is the exponent's, read with it
    ("Go 2e-1, then 9.", ["2e-1", "9"]),  # a number after the exponent is its own
    ("Total 7e3 and 12.", ["7e3", "12"]),
    ("Rate 4.5e2.5 here.", ["4.5"]),  # a full stop and a digit: not an exponent
    ("Rate 6e1.7 here.", ["6"]),
])
def test_bare_numbers_reads_an_exponent_once(answer, expected):
    assert un.bare_numbers(answer) == expected


@pytest.mark.parametrize("reply", ["Row 890 first.\n\nThen row 900.", "Row 5.\n\n\nRow 6.\n"])
def test_release_counts_no_layout_only_piece(monkeypatch, reply):
    """_release hands a blank piece (a line break between paragraphs) out as
    layout: the exit check, and with it the count, never reads it."""
    real = un.unheld
    read: list = []

    def recorder(answer, msgs):
        read.append(answer)
        return real(answer, msgs)

    monkeypatch.setattr(un, "unheld", recorder)
    events, _end, trace = _turn(monkeypatch, "Which rows?", reply)
    assert read and all(piece.strip() for piece in read)
    assert answer_text(events).strip() == reply.strip()
    assert trace["bare_numbers_unheld"]["count"] == 2


# -- the other answer path: runtime._record_figure_provenance --------------

@pytest.mark.parametrize("passage, answer, expected", [
    ("[Excerpt 1] Milestone 10: substructure complete", "Milestone 10, then 278,900.", ["278,900"]),
    ("[Excerpt 1] Milestone 12: roof complete", "Milestone 10, then 12.", ["10"]),
])
def test_record_figure_provenance_writes_the_count_to_the_audit_record(passage, answer, expected):
    from app.agents import runtime

    audit: dict = {}
    rag = {"role": "system", "content": passage}
    out = runtime._record_figure_provenance(answer, rag, [{"role": "user", "content": "Which?"}], audit)
    assert out == answer  # record only
    assert audit["bare_numbers_unheld"] == expected


@pytest.mark.parametrize("audit", [None, "not a record"])
def test_record_figure_provenance_without_an_audit_record_writes_nothing(audit):
    from app.agents import runtime

    out = runtime._record_figure_provenance("Then 278,900.", None, [], audit)
    assert out == "Then 278,900."


@pytest.mark.parametrize("answer", ["Then 278,900.", "Rows 4 and 9."])
def test_record_figure_provenance_records_a_failed_count_as_not_checked(monkeypatch, answer):
    from app.agents import runtime

    def boom(answer, msgs, rag=None):
        raise RuntimeError("reader broke")

    monkeypatch.setattr(un, "unheld", boom)
    audit: dict = {}
    assert runtime._record_figure_provenance(answer, None, [], audit) == answer
    assert audit["bare_numbers_unheld"] is None


@pytest.mark.parametrize("user, reply", [
    ("Concrete for a 30 x 20 raft, 1.5 deep?", "Then 945 with waste."),
    ("Tiles for a 12 x 4 floor?", "Then 77 boxes with waste."),
])
def test_stream_records_no_number_of_a_withheld_reply(monkeypatch, user, reply):
    # loop.stream / _release / _settle: a held opening that is withheld (here
    # a short one the provider cut off) was never shown, so none of its
    # numbers is recorded as shown.
    events, end, trace = _turn(monkeypatch, user, reply, finish_reason="length")
    shown = answer_text(events)
    assert trace["withheld"].get("reason") == "unfinished"
    assert "945" not in shown and "77" not in shown
    assert end["exit_check"].get("bare_numbers_unheld", []) == []
    assert trace["bare_numbers_unheld"] == {"count": 0, "numbers": [], "pieces_not_checked": 0}


@pytest.mark.parametrize("reply, held", [
    ("Row 5.\n\nThen row 900 of the bill, which is the last row.", ["5", "900"]),
    ("Item 8.\n\nThen item 31 of the list, which closes it out.", ["8", "31"]),
])
def test_stream_records_a_held_opening_once_it_is_shown(monkeypatch, reply, held):
    # _flush: the short opening is held, then shown with the next piece; its
    # numbers are recorded then, once each, in the order shown.
    events, end, trace = _turn(monkeypatch, "Which rows?", reply)
    assert not trace["withheld"]
    for n in held:
        assert n in answer_text(events)
    assert end["exit_check"]["bare_numbers_unheld"] == held
    assert trace["bare_numbers_unheld"]["count"] == len(held)


@pytest.mark.parametrize("user, preamble, answer, recorded", [
    ("Which row?", "Bill 2. Row 14. One moment.",
     "The notes list nothing more for this question, so there is nothing further to add here.", []),
    ("Which row?", "Item 5. Row 9. Checking.",
     "Row 31 of the list closes the bill, so nothing further is needed here.", ["31"]),
])
def test_stream_records_no_number_of_a_preamble_cleared_by_tool_calls(monkeypatch, user, preamble, answer, recorded):
    # _drop_opening: a short preamble beside tool calls is held, never shown,
    # and dropped with its counts; the next round's shown answer is recorded alone.
    from tests.lane5_core_support import call

    install_driver_stream(monkeypatch)
    from app.agents.driver import loop

    log = logging.getLogger(loop.__name__)
    monkeypatch.setattr(log, "disabled", False)
    seen = _Lines()
    log.addHandler(seen)
    log.setLevel(logging.INFO)
    try:
        events, _ = drive(monkeypatch, user, [
            {"content": preamble, "tool_calls": [call("select_hat", {"hat": "planning"}, "c1")]},
            {"content": answer},
        ])
    finally:
        log.removeHandler(seen)
    shown = answer_text(events)
    assert preamble.split(".")[0] not in shown  # the preamble was never shown
    assert shown.strip() == answer
    end = [e for e in events if e.get("type") == "end"][-1]
    assert end["exit_check"].get("bare_numbers_unheld", []) == recorded
    line = [l for l in seen.lines if l.startswith("DRIVER_TURN ")][-1]
    trace = json.loads(line[len("DRIVER_TURN "):])
    assert trace["bare_numbers_unheld"]["numbers"] == recorded
