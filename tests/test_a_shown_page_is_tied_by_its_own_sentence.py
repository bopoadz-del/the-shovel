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
    # a tool call that is no mapping, or whose function is none, and a reply that is no text, are skipped
    ([{"role": "assistant", "tool_calls": ["c0", {"id": "c5", "function": "look_at_page"}]},
      {"role": "tool", "tool_call_id": "c5", "content": None}] + TURN[2:4],
     [{"document_id": "d-plan", "filename": "plan_level_2.pdf", "page": 3, "call_id": "c1"}]),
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
    ("see No. 3 here", 6, True), ("as e.g. a rule", 6, True), ("plan.pdf, page", 4, False),
    ("It is 6 m, then", 9, False), ("\u0627\u0644\u0628\u0639\u062f 6 m\u061f \u062b\u0645", 9, True),
])
def test_a_sentence_ends_at_a_stop_with_a_space_after_it(text, i, ends):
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
    # a file name written small after a full stop starts the next sentence
    ("Joists are 450 mm apart. plan.pdf, page 3 shows the planks.", "Joists are 450 mm apart."),
    ("\u0627\u0644\u062a\u0628\u0627\u0639\u062f 450 mm\u061f \u0627\u0646\u0638\u0631 plan.pdf p. 3",
     "\u0627\u0644\u062a\u0628\u0627\u0639\u062f 450 mm\u061f"),
])
def test_a_figures_sentence_runs_to_the_bracket_that_closes_it(text, want):
    at = text.index("450 mm")
    left, stop, right = fs._figure_sentence(text, at, at + len("450 mm"))
    assert left <= at < stop <= right
    assert text[left:right].strip() == want


@pytest.mark.parametrize("text, figure, call_id", [
    ("The joists are 450 mm apart (plan_level_2.pdf, page 3).", "450 mm", "c1"),
    ("The planks are 38 mm thick. [source: deck-sched.pdf, p. 2]", "38 mm", "c4"),
    ("The joists are 450 mm apart (plan_level_2, pp. 2-4).", "450 mm", "c1"),      # its stem; a range holding 3
    ("The joists are 450 mm apart (plan_level_2.pdf, page 2).", "450 mm", None),   # a page of it not shown
    ("The joists are 450 mm apart (deck-sched.pdf, page 3).", "450 mm", None),     # another document's number
    ("The joists are 450 mm apart (page 3).", "450 mm", None),                     # no document
    ("The joists are 450 mm apart (plan_level_2.pdf).", "450 mm", None),           # no page
    # the page written right beside the document's name is its own; no other number of the sentence is
    ("The joists are 450 mm apart (plan_level_2.pdf, page 4), as the notes on page 3 confirm.", "450 mm", None),
    ("The joists are 450 mm apart (plan_level_2.pdf, page 2; deck-sched.pdf, page 3).", "450 mm", None),
    ("The slab is 450 mm thick (deck-sched.pdf, page 3; plan_level_2.pdf).", "450 mm", None),
    ("The slab is 450 mm thick (plan_level_2.pdf; deck-sched.pdf, page 3).", "450 mm", None),
    ("The plan_level_2 agrees; the spec (spec.pdf, page 3) gives 450 mm cover.", "450 mm", None),
    ("The joists are 450 mm apart, as page 3 of plan_level_2.pdf shows.", "450 mm", "c1"),
    ("The joists are 450 mm apart (deck-sched.pdf, page 7; plan_level_2.pdf, page 3).", "450 mm", "c1"),
    # a count written after the page is no page
    ("Per plan_level_2.pdf page 7, 3 piles of 450 mm each.", "450 mm", None),
    ("Per deck-sched.pdf page 2, 4 planks of 38 mm each.", "38 mm", "c4"),
    # only the figure's own sentence
    ("The joists are 450 mm apart. plan_level_2.pdf, page 3 shows the planks.", "450 mm", None),
    ("\u0627\u0644\u062a\u0628\u0627\u0639\u062f 450 mm\u061f \u0627\u0646\u0638\u0631 plan_level_2.pdf p. 3",
     "450 mm", None),
    # two figures in one sentence: each its own citation
    ("The beam is 450 mm deep (plan_level_2.pdf p. 3) and the slab is 38 mm thick (deck-sched.pdf p. 2).",
     "450 mm", "c1"),
    ("The beam is 450 mm deep (plan_level_2.pdf p. 3) and the slab is 38 mm thick (deck-sched.pdf p. 2).",
     "38 mm", "c4"),
    ("The beam is 450 mm deep (plan_level_2.pdf p. 3) and the slab is 38 mm thick (deck-sched.pdf p. 9).",
     "38 mm", None),
    ("The beam is 450 mm deep (plan_level_2.pdf p. 3) and the slab is 38 mm thick.", "38 mm", None),
    # a citation before every figure of the sentence, or closing it, is each figure's
    ("Per plan_level_2.pdf p. 3, the beam is 600 mm deep and the joists 450 mm apart.", "450 mm", "c1"),
    ("The beam is 600 mm deep and the planks 38 mm thick. (deck-sched.pdf, page 2)", "38 mm", "c4"),
    # one citation in a bracket after two figures is the last one's
    ("The beam is 600 mm deep and 450 mm wide (plan_level_2.pdf, p. 3).", "600 mm", None),
    ("The beam is 600 mm deep and 450 mm wide (plan_level_2.pdf, p. 3).", "450 mm", "c1"),
    # a citation before its figure, in its own clause, is that figure's only
    ("Per plan_level_2.pdf, page 3, the beam is 450 mm; per deck-sched.pdf, page 9, the slab is 38 mm.",
     "450 mm", "c1"),
    ("Per plan_level_2.pdf, page 3, the beam is 450 mm; per deck-sched.pdf, page 9, the slab is 38 mm.",
     "38 mm", None),
    ("From plan_level_2.pdf, page 3: beam 450 mm, and from deck-sched.pdf, page 9: slab 38 mm.", "38 mm", None),
    # the document named on another line is not named in the figure's sentence
    ("From plan_level_2.pdf:\n- page 3: joists at 450 mm centres.", "450 mm", None),
    ("Sheets read: plan_level_2.pdf\nPage 3 gives joists at 450 mm centres.", "450 mm", None),
    # a citation written in markdown, or with its page in a bracket
    ("The joists are 450 mm apart, per **plan_level_2.pdf**, page 3.", "450 mm", "c1"),
    ("The joists are 450 mm apart, per `plan_level_2.pdf` (page 3).", "450 mm", "c1"),
    ("The planks are 38 mm thick, as page 2 of the deck-sched.pdf shows.", "38 mm", "c4"),
    # a figure's own citation is its citation, whatever else the sentence cites
    ("Per plan_level_2.pdf p. 3, the beam is 450 mm (deck-sched.pdf p. 9).", "450 mm", None),
    ("The beam is 450 mm (deck-sched.pdf p. 9). (plan_level_2.pdf, page 3)", "450 mm", None),
    ("Per deck-sched.pdf p. 9, the beam is 450 mm (plan_level_2.pdf p. 3).", "450 mm", "c1"),
    # a citation unbracketed between two figures could be either's and is neither's
    ("The slab is 38 mm and, per plan_level_2.pdf p. 3, the beam is 450 mm.", "38 mm", None),
    ("The beam is 450 mm per spec.pdf, while plan_level_2.pdf p. 3 shows a slab of 38 mm.", "450 mm", None),
    ("From plan_level_2.pdf p. 3: beam 450 mm, and from deck-sched.pdf p. 2: slab 38 mm.", "450 mm", "c1"),
    ("From plan_level_2.pdf p. 3: beam 450 mm, and from deck-sched.pdf p. 2: slab 38 mm.", "38 mm", "c4"),
    # a figure cited to another document takes no later figure's citation
    ("Beam 450 mm (spec.pdf) and slab 38 mm (deck-sched.pdf, p. 2).", "450 mm", None),
    ("Beam 450 mm from spec.pdf, slab 38 mm from deck-sched.pdf p. 2.", "450 mm", None),
    ("1) Beam 450 mm (spec.pdf p. 3), 2) plan_level_2.pdf p. 3", "450 mm", None),
    # a page written of another document is that document's
    ("Beam 450 mm (plan_level_2.pdf; page 3 of spec.pdf).", "450 mm", None),
    ("Beam 450 mm (plan_level_2.pdf, page 3 of spec.pdf).", "450 mm", None),
    ("Slab 38 mm is per plan_level_2.pdf; p. 3 of spec.pdf gives a beam of 450 mm.", "450 mm", None),
    # a number joined on to the page that a word follows is no page
    ("Beam 450 mm (plan_level_2.pdf page 2 - 3 m).", "450 mm", None),
    ("Beam 450 mm (plan_level_2.pdf, page 5 and 3 slabs).", "450 mm", None),
    # a name joined on to another word is that other name
    ("Beam 450 mm (site-plan_level_2.pdf, p. 3).", "450 mm", None),
    ("Planks 38 mm (old-deck-sched.pdf, p. 2).", "38 mm", None),
    # a bracket after a figure is its citation, with a page or without
    ("The beam is 450 mm deep (spec.pdf, clause 4), and plan_level_2.pdf p. 3 shows the layout.", "450 mm", None),
    ("Per plan_level_2.pdf p. 3, the slab is 450 mm thick (spec.pdf).", "450 mm", None),
    ("The beam is 450 mm deep (spec.pdf). (plan_level_2.pdf, p. 3)", "450 mm", None),
    ("The beam is 450 mm deep [plan_level_2.pdf, p. 3] and 600 mm wide.", "450 mm", "c1"),
    # a number written against a unit after the page is a figure
    ("The slab is 450 mm (plan_level_2.pdf p. 2, 3m clear height).", "450 mm", None),
    ("The slab is 450 mm (plan_level_2.pdf p. 2, 3.5 m high).", "450 mm", None),
    ("The planks are 38 mm (deck-sched.pdf pp. 1, 2).", "38 mm", "c4"),
    # only the first bracket after a figure is its citation
    ("The slab is 450 mm (spec.pdf p. 2), and the grid (plan_level_2.pdf p. 3).", "450 mm", None),
    ("The beam is 450 mm deep (spec.pdf) and the slab is as drawn (plan_level_2.pdf, p. 3).", "450 mm", None),
    ("The slab is 450 mm (spec.pdf) and plan_level_2.pdf (p. 3) shows the grid.", "450 mm", None),
    # a figure written inside a bracket is read within that bracket only
    ("Note (the slab is 450 mm (spec.pdf), and plan_level_2.pdf p. 3 shows the grid).", "450 mm", None),
    ("The beam depth (450 mm, spec.pdf) is checked against plan_level_2.pdf p. 3.", "450 mm", None),
    ("The beam (450 mm, plan_level_2.pdf p. 3) is as drawn.", "450 mm", "c1"),
    ("(The planks are 38 mm thick [deck-sched.pdf, p. 2].)", "38 mm", "c4"),
    # one place is the citation: the nearest locator, not any of the clause
    ("The slab is 450 mm per plan_level_2.pdf p. 2, and the grid is on plan_level_2.pdf p. 3.", "450 mm", None),
    ("plan_level_2.pdf p. 3 is the grid, but plan_level_2.pdf p. 2 sets the slab at 450 mm.", "450 mm", None),
    ("plan_level_2.pdf p. 2 is the grid, but plan_level_2.pdf p. 3 sets the slab at 450 mm.", "450 mm", "c1"),
    # a bracket before a figure is the citation of what stands before it
    ("The door is 2100 high (plan_level_2.pdf p. 3) and the window is 450 mm wide.", "450 mm", None),
    ("The slab (see plan_level_2.pdf p. 3) differs from the beam, which is 450 mm deep.", "450 mm", None),
    ("The beam on plan_level_2.pdf p. 3 is 450 mm deep.", "450 mm", "c1"),
    # a closing bracket with a figure of its own is that figure's citation
    ("The beam is 450 mm. (The slab is 200 mm per plan_level_2.pdf p. 3.)", "450 mm", None),
    ("The beam is 450 mm. (The slab is 200 mm per plan_level_2.pdf p. 3.)", "200 mm", "c1"),
])
def test_a_page_is_cited_where_its_documents_name_stands_beside_its_number(text, figure, call_id):
    at = text.index(figure)
    found = fs._cited_page(text, at, at + len(figure), fs.shown_pages(TURN))
    assert (found.entry["traces_to"] if found is not None else None) == call_id


@pytest.mark.parametrize("text, pages", [
    ("see page 3 and p. 4-6", [{3}, {4, 5, 6}]), ("page 7, 4 piles", [{7}]),
    ("pages 7, 4 and page 2", [{7, 4}, {2}]), ("pages 7, 4 of plan.pdf", [{7, 4}]),
    ("p. 7, 2 beams", [{7}]), ("page 2 - 3 m", [{2}]), ("page 5 and 3 slabs", [{5}]),
    ("pages 2-4 of it", [{2, 3, 4}]), ("p. 2, 3m", [{2}]), ("p. 2, 3.5 m", [{2}]), ("page 2, 3%", [{2}]),
    ("(p. 2, 3)", [{2, 3}]), ("pages 2 and 3.", [{2, 3}]), ("pages 2 and 3\nnext", [{2, 3}]), ("no page here", []),
])
def test_a_count_written_after_a_page_is_no_page(text, pages):
    assert [t[2] for t in fs._page_tokens(text)] == pages


@pytest.mark.parametrize("pieces, want", [
    (["The beam is 450 mm deep. ", "(plan_level_2.pdf, page 3) The slab is 38 mm thick."],
     [("450 mm", pt.SOURCE_PAGE_IMAGE, "c1"), ("38 mm", None, None)]),
    (["The planks are 38 mm thick. ", "(deck-sched.pdf, p. 2)"], [("38 mm", pt.SOURCE_PAGE_IMAGE, "c4")]),
])
def test_an_answer_marked_in_pieces_is_tied_by_its_whole_text(pieces, want):
    marks = cp.figure_marks(pieces, TURN)
    assert [(e["figure"], e["source"], e.get("traces_to")) for e in marks] == want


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
    (_row("g2", 38.0, "mm", {"source": None, "stated": "deck-sched.pdf"}),
     "The planks are 38 mm thick (deck-sched.pdf, page 2).", (pt.SOURCE_PAGE_IMAGE, "c4", "g2")),
    # a given whose working names another document keeps saying so
    (_row("g4", 450.0, "mm", {"source": None, "stated": "spec.pdf clause 4.2"}),
     "The joists are at 450 mm centres (plan_level_2.pdf, page 3).", (None, None, "g4")),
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


@pytest.mark.parametrize("text, at, clause", [
    ("a 4 m; b 450 mm; c", 9, (6, 15)), ("a (x; y) 450 mm", 10, (0, 15)), ("450 mm only", 0, (0, 11)),
])
def test_a_clause_runs_between_the_semicolons_outside_a_bracket(text, at, clause):
    assert fs._clause(text, 0, len(text), at) == clause


@pytest.mark.parametrize("text, tokens, shut", [
    ("Joists (plan.pdf, p. 3) are 450 mm.", [(18, 22, {3})], (7, 23)),
    ("See page 2 and 4.", [(4, 16, {2, 4})], (4, 16)),
])
def test_a_text_is_read_once_for_every_figure_of_it(text, tokens, shut):
    fs._read.cache_clear()
    read = fs._read(text)
    assert read.tokens == tokens and read.low == text.lower()
    assert [i for i, b in enumerate(read.shut) if b] == list(range(*shut))
    assert fs._read(text) is read and fs._read.cache_info().hits == 1
