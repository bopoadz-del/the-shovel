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
    ("see No. 3 here", 6, True), ("as e.g. a rule", 6, False), ("plan.pdf, page", 4, False),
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
    ("Spans are 4 m; (plan.pdf, p. 3) shows 450 mm. The rest.", "Spans are 4 m; (plan.pdf, p. 3) shows 450 mm."),
    ("| 450 mm | (plan.pdf, page 3) |\n| 600 mm | other |", "| 450 mm | (plan.pdf, page 3) |"),
    # a list marker's ")" is no bracket: the full stop before it still ends a sentence
    ("Two points: 1) the slab follows plan.pdf, page 3. 2) the joists are at 450 mm centres.",
     "2) the joists are at 450 mm centres."),
    # a bracket never closed is no bracket either
    ("Spacing is 450 mm (see plan.pdf. Beam on page 3.", "Spacing is 450 mm (see plan.pdf."),
    # the bracket that closes one sentence is no part of the next
    ("Joists are 6 m. (plan.pdf, page 3) Planks are 450 mm thick. The rest.", "Planks are 450 mm thick."),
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
    # the page written beside the document's name is its own, not another number in the sentence
    ("The joists are 450 mm apart (plan_level_2.pdf, page 4), as the notes on page 3 confirm.", None),
    ("The joists are 450 mm apart (plan_level_2.pdf, page 2; deck-sched.pdf, page 3).", None),
    ("The joists are 450 mm apart, as page 3 of plan_level_2.pdf shows.", "c1"),
    ("The joists are 450 mm apart (deck-sched.pdf, page 7; plan_level_2.pdf, page 3).", "c1"),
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


@pytest.mark.parametrize("text, pairs", [
    ("(a) [b]", {0: 2, 4: 6}), ("1) a (b [c])", {5: 11, 8: 10}),
    ("(a\nb)", {}), ("(a] b)", {0: 5}), ("no brackets", {}),
])
def test_only_a_bracket_closed_on_its_own_line_is_a_bracket(text, pairs):
    assert fs._bracket_pairs(text) == pairs


@pytest.mark.parametrize("text, at, closes", [
    ("End. (p. 3) more", 4, 10), ("End.\t[x] more", 4, 7), ("End. more (x)", 4, None), ("End.", 4, None),
])
def test_a_bracket_right_after_a_sentence_is_the_one_that_closes_it(text, at, closes):
    assert fs._closing_bracket(text, at, fs._bracket_pairs(text)) == closes


def _row(row_id, value, unit, source):
    return fs.Row(row_id, value, (unit,), source)


@pytest.mark.parametrize("row, answer, want", [
    # a given of the sheet nobody gave holds nothing: the page it cites is its source
    (_row("g1", 450.0, "mm", {"source": None, "stated": "plan_level_2.pdf, page 3"}),
     "The joists are at 450 mm centres (plan_level_2.pdf, page 3).", (pt.SOURCE_PAGE_IMAGE, "c1", "g1")),
    (_row("g2", 38.0, "mm", {"source": None, "stated": "the deck schedule"}),
     "The planks are 38 mm thick (deck-sched.pdf, page 2).", (pt.SOURCE_PAGE_IMAGE, "c4", "g2")),
    # a given someone gave keeps its source; a step's result stays traced to its step
    (_row("g3", 450.0, "mm", {"source": pt.SOURCE_USER, "kind": "user"}),
     "The joists are at 450 mm centres (plan_level_2.pdf, page 3).", (pt.SOURCE_USER, None, "g3")),
    (_row("s1", 38.0, "mm", {"source": None, "traces_to": "s1"}),
     "The planks are 38 mm thick (deck-sched.pdf, page 2).", (None, "s1", None)),
])
def test_a_given_nobody_gave_does_not_keep_a_figure_from_the_page_it_cites(row, answer, want):
    turn = fs.Turn([], [row], "", False, [], fs.shown_pages(TURN))
    (entry,) = fs.mark(answer, turn, [])
    assert (entry["source"], entry["traces_to"], entry.get("given")) == want
    assert (entry["flag"] == pt.FLAG_PAGE_IMAGE) is (want[0] == pt.SOURCE_PAGE_IMAGE)
