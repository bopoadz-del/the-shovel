"""scripts/placement_check.py: each count on inputs the test builds itself."""
from __future__ import annotations

import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "placement_check.py")
_spec = importlib.util.spec_from_file_location("placement_check", _PATH)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def _turn(system, blocks, tool_text="", tools=()):
    return {"system": system, "named": pc.spans(system, blocks), "tool_text": tool_text, "tools": list(tools)}


# -- position -------------------------------------------------------------------------

@pytest.mark.parametrize("at,start,end,want", [
    (0, 0, 100, "first tenth"), (9, 0, 100, "first tenth"), (10, 0, 100, "middle"),
    (89, 0, 100, "middle"), (90, 0, 100, "last tenth"), (99, 0, 100, "last tenth"),
    (204, 200, 250, "first tenth"), (205, 200, 250, "middle"), (245, 200, 250, "last tenth"), (230, 200, 250, "middle"),
])
def test_position_tenths(at, start, end, want):
    assert pc.position(at, start, end) == want


@pytest.mark.parametrize("at,start,end", [(100, 0, 100), (-1, 0, 100), (5, 10, 20), (0, 0, 0)])
def test_position_outside_or_empty_block_is_refused(at, start, end):
    with pytest.raises(ValueError):
        pc.position(at, start, end)


# -- shares ---------------------------------------------------------------------------

def test_shares_count_named_unnamed_and_tools():
    system = "intro\n\nAAAAAAAAAA\n\nBBBBB"
    rows = {r["block"]: r for r in pc.shares(system, "x" * 7, pc.spans(system, [("a", "AAAAAAAAAA"), ("b", "BBBBB")]))}
    total = len(system) + 7
    assert rows["a"]["chars"] == 10 and rows["b"]["chars"] == 5 and rows[pc.TOOLS]["chars"] == 7
    assert rows[pc.UNNAMED]["chars"] == len(system) - 15
    assert rows["a"]["share"] == round(10 / total, 4)
    assert sum(r["chars"] for r in rows.values()) == total


def test_shares_second_input_and_block_not_found():
    system = "QQQ rest"
    rows = {r["block"]: r for r in pc.shares(system, "", pc.spans(system, [("q", "QQQ"), ("missing", "ZZZ")]))}
    assert "missing" not in rows
    assert rows["q"]["share"] == round(3 / 8, 4) and rows[pc.UNNAMED]["chars"] == 5
    assert rows[pc.TOOLS]["chars"] == 0


def test_shares_empty_input_is_zero_not_error():
    assert all(r["share"] == 0.0 for r in pc.shares("", "", []))


# -- place ----------------------------------------------------------------------------

def test_place_finds_block_and_tenth_across_line_breaks():
    block = "head line\n" + "filler words here\n" * 10 + "MID marker\n" + "filler words here\n" * 10 + "the last teaching\nsentence"
    system = "lead\n\n" + block
    turn = _turn(system, [("blk", block)])
    assert pc.place("head line", turn["system"], turn["named"], []) == ("blk", "first tenth")
    assert pc.place("the last teaching sentence", turn["system"], turn["named"], []) == ("blk", "last tenth")
    assert pc.place("MID marker", turn["system"], turn["named"], []) == ("blk", "middle")


def test_place_in_tool_unnamed_and_absent():
    system = "only lead text here"
    tools = [("calc", "a calculator that does sums of many things")]
    assert pc.place("does sums", system, [], tools) == ("tool calc", "middle")
    assert pc.place("only lead", system, [], tools) == (pc.UNNAMED, "first tenth")
    assert pc.place("not here at all", system, [], tools) == ("-", "absent")
    assert pc.place("   ", system, [], tools) == ("-", "absent")


# -- cut lines ------------------------------------------------------------------------

def test_cut_lines_counted_per_block():
    block = "x | one whole line.\ny | a line cut short…\nz | another cut...  "
    system = "intro ends here…\n\n" + block
    counts = pc.cut_lines(system, pc.spans(system, [("index", block)]))
    assert counts == {"total": 3, pc.UNNAMED: 1, "index": 2}


def test_cut_lines_none_when_no_mark():
    system = "a full sentence.\nanother one\n… mark at the start only"
    assert pc.cut_lines(system, []) == {"total": 0}


# -- lead -----------------------------------------------------------------------------

def test_lead_names_the_block_each_turn_differs_in():
    blocks = [("rules", "RULES"), ("hat a", "HAT A"), ("hat b", "HAT B"), ("profile", "PROFILE")]
    turns = {"none": _turn("RULES\n\nPROFILE", blocks, "T"),
             "a": _turn("RULES\n\nHAT A\n\nPROFILE", blocks, "T"),
             "b": _turn("RULES\n\nHAT B\n\nPROFILE", blocks, "U")}
    got = pc.lead(turns)
    assert got["shared_chars"] == len("RULES\n\n")
    assert got["first_differs_in"] == {"none": "profile", "a": "hat a", "b": "hat b"}
    assert got["tools_identical"] is False


def test_lead_identical_turns_and_a_prefix_turn():
    same = {"x": _turn("ONE TWO", [("one", "ONE")], "T"), "y": _turn("ONE TWO", [("one", "ONE")], "T")}
    got = pc.lead(same)
    assert got["shared_chars"] == 7 and got["tools_identical"] is True
    assert set(got["first_differs_in"].values()) == {"(no difference)"}
    short = {"x": _turn("ONE", [("one", "ONE")]), "y": _turn("ONE TWO", [("one", "ONE")])}
    got = pc.lead(short)
    assert got["first_differs_in"] == {"x": "(ends inside the lead)", "y": pc.UNNAMED}


# -- report ---------------------------------------------------------------------------

def test_report_rows_per_part_and_turn():
    blocks = [("rules", "RULES first words then more")]
    turns = {"t1": _turn("RULES first words then more", blocks, "T"),
             "t2": _turn("lead\n\nRULES first words then more", blocks, "T")}
    items = [{"id": "k1", "parts": [("purpose", "RULES first"), ("step 1", "absent words")]}]
    rep = pc.report(turns, items)
    assert rep["positions"] == [
        {"item": "k1", "part": "purpose", "t1": "rules / first tenth", "t2": "rules / first tenth"},
        {"item": "k1", "part": "step 1", "t1": "- / absent", "t2": "- / absent"}]
    assert rep["lead"]["first_differs_in"] == {"t1": "rules", "t2": pc.UNNAMED}
    text = pc.markdown(rep, "head test")
    assert "| k1 | purpose | rules / first tenth | rules / first tenth |" in text
