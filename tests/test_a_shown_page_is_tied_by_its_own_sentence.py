"""The pieces that tie a figure to a page the model was shown as an image.

The record of a shown page is the page tool's reply (``sources.pages_shown``).
Each such page is a holder of kind ``page_image`` that holds no number
(``figure_sources.shown_pages``). A figure is tied to it only when the figure's
own sentence, or the bracket that closes it (``_figure_sentence``), names that
document and that page number (``_cited_page``). A cited page that was shown is
held (``unheld_numbers.unheld``). Invented words only.
"""
from __future__ import annotations

import json

import pytest

from app.agents import citation_provenance as cp
from app.agents import figure_sources as fs
from app.agents import provenance_trail as pt
from app.agents import unheld_numbers
from app.agents.driver import sources


def _round(call_id, name, args, reply):
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "name": name, "tool_call_id": call_id, "content": json.dumps(reply)}]


def _shown(call_id, doc_id, filename, page, pages):
    return _round(call_id, "look_at_page", {"document_id": doc_id, "page": page},
                  {"name": "look_at_page", "ok": True,
                   "result": {"document_id": doc_id, "filename": filename, "page": page, "pages": pages}})


TURN = ([{"role": "system", "content": "s"}, {"role": "user", "content": "What do the sheets show?"}]
        + _shown("c1", "d-plan", "plan_level_2.pdf", 3, 9)
        + _round("c2", "fetch_document", {"document_id": "d-deck"},   # names a page, shows none
                 {"name": "fetch_document", "ok": True, "result": {"filename": "deck-sched.pdf", "page": 5}})
        + _round("c3", "look_at_page", {"document_id": "d-deck", "page": 40},   # refused: shows nothing
                 {"name": "look_at_page", "ok": False, "result": {"error": "deck-sched.pdf has 4 pages"}})
        + [{"role": "tool", "name": "look_at_page", "tool_call_id": "c9", "content": "not json"}]
        + _shown("c4", "d-deck", "deck-sched.pdf", 2, 4))


@pytest.mark.parametrize("msgs, want", [
    (TURN, [{"document_id": "d-plan", "filename": "plan_level_2.pdf", "page": 3, "call_id": "c1"},
            {"document_id": "d-deck", "filename": "deck-sched.pdf", "page": 2, "call_id": "c4"}]),
    (TURN[:2] + TURN[4:6], []),                                    # only the reader: no page shown
    (TURN[:4], [{"document_id": "d-plan", "filename": "plan_level_2.pdf", "page": 3, "call_id": "c1"}]),
])
def test_the_pages_shown_are_read_from_the_page_tools_replies(msgs, want):
    assert sources.page_view_tools() == frozenset({"look_at_page"})
    assert sources.pages_shown(msgs) == want


@pytest.mark.parametrize("msgs, want", [
    (TURN, [("d-plan", "plan_level_2.pdf", 3, "c1"), ("d-deck", "deck-sched.pdf", 2, "c4")]),
    (TURN[:4], [("d-plan", "plan_level_2.pdf", 3, "c1")]),
    (None, []),
])
def test_a_shown_page_is_a_holder_that_holds_no_number(msgs, want):
    held = fs.shown_pages(msgs)
    assert [(h.entry["doc_id"], h.entry["doc_name"], h.entry["page"], h.entry["traces_to"]) for h in held] == want
    assert all(h.kind == "page_image" and h.entry["source"] == pt.SOURCE_PAGE_IMAGE for h in held)
    assert all(h.returned == () and h.loose == [] and h.written == [] for h in held)
    assert all(h.entry["doc_name"].lower() in h.names for h in held)
    assert fs.CHECKED["page_image"] == pt.SOURCE_PAGE_IMAGE != fs.CHECKED["passage"]


@pytest.mark.parametrize("text, i, ends", [
    ("It is 6 m. Then", 9, True), ("It is 6 m!\nThen", 9, True), ("It is 6 m?", 9, True),
    ("see p. 3 here", 5, False), ("as e.g. a rule", 6, False), ("plan.pdf, page", 4, False),
    ("It is 6 m, then", 9, False),
])
def test_a_sentence_ends_where_no_word_goes_on(text, i, ends):
    assert fs._ends_sentence(text, i) is ends


@pytest.mark.parametrize("text, want", [
    ("Bay A is 6 m. The joists are at 450 mm centres (plan.pdf, page 3). Next one.",
     "The joists are at 450 mm centres (plan.pdf, page 3)."),
    ("The joists are at 450 mm centres. [source: plan.pdf, p. 3] Other text.",
     "The joists are at 450 mm centres. [source: plan.pdf, p. 3]"),
    ("See plan.pdf p. 3: 450 mm centres. The rest.", "See plan.pdf p. 3: 450 mm centres."),
    ("From plan.pdf, page 3:\nThe joists are 450 mm apart.", "The joists are 450 mm apart."),
    ("Spans are 4 m. (plan.pdf, p. 3) shows 450 mm. The rest.", "(plan.pdf, p. 3) shows 450 mm."),
    ("| 450 mm | (plan.pdf, page 3) |\n| 600 mm | other |", "| 450 mm | (plan.pdf, page 3) |"),
])
def test_a_figures_sentence_runs_to_the_bracket_that_closes_it(text, want):
    at = text.index("450 mm")
    assert fs._figure_sentence(text, at, at + len("450 mm")) == want


@pytest.mark.parametrize("sentence, call_id", [
    ("The joists are 450 mm apart (plan_level_2.pdf, page 3).", "c1"),
    ("The planks are 38 mm thick. [source: deck-sched.pdf, p. 2]", "c4"),
    ("The joists are 450 mm apart (plan_level_2, pp. 2-4).", "c1"),      # its stem, and a range holding 3
    ("The joists are 450 mm apart (plan_level_2.pdf, page 2).", None),   # a page of it not shown
    ("The joists are 450 mm apart (deck-sched.pdf, page 3).", None),     # another document's number
    ("The joists are 450 mm apart (page 3).", None),                     # no document
    ("The joists are 450 mm apart (plan_level_2.pdf).", None),           # no page
])
def test_a_page_is_cited_when_its_sentence_names_its_document_and_its_number(sentence, call_id):
    found = fs._cited_page(sentence, fs.shown_pages(TURN))
    assert (found.entry["traces_to"] if found is not None else None) == call_id


@pytest.mark.parametrize("cited, page, unheld", [
    ("page 3", 3, []), ("p. 2", 2, []), ("page 4", 3, ["page 4"]), ("p. 7", 2, ["p. 7"]),
])
def test_a_cited_page_that_was_shown_is_held(cited, page, unheld):
    msgs = [{"role": "user", "content": "What does the sheet show?"}] + _shown("c1", "d", "plan.pdf", page, 9)
    assert unheld_numbers.unheld(f"The joists are 450 mm apart (plan.pdf, {cited}).", msgs) == unheld


@pytest.mark.parametrize("answer, source, flag", [
    ("The joists are 450 mm apart (plan_level_2.pdf, page 3).", pt.SOURCE_PAGE_IMAGE, pt.FLAG_PAGE_IMAGE),
    ("The planks are 38 mm thick (deck-sched.pdf, page 2).", pt.SOURCE_PAGE_IMAGE, pt.FLAG_PAGE_IMAGE),
    ("The joists are 450 mm apart (plan_level_2.pdf, page 4).", None, pt.FLAG_NONE),
])
def test_the_turn_hands_its_shown_pages_to_the_figure_marks(answer, source, flag):
    turn = cp._turn_figures(None, TURN, tool_passages=True)
    assert [h.entry["traces_to"] for h in turn.pages] == ["c1", "c4"]
    (entry,) = fs.mark(answer, turn, fs.used_by(answer, turn))
    assert (entry["source"], entry["flag"]) == (source, flag)
    assert entry["traces_to"] == ({"plan": "c1", "deck": "c4"}[answer.split("(")[1][:4]] if source else None)
