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
    (204, 200, 250, "first tenth"), (205, 200, 250, "middle"), (245, 200, 250, "last tenth"),
    (230, 200, 250, "middle"),
])
def test_position_tenths(at, start, end, want):
    assert pc.position(at, start, end) == want


@pytest.mark.parametrize("at,start,end", [(100, 0, 100), (-1, 0, 100), (5, 10, 20), (0, 0, 0)])
def test_position_outside_or_empty_block_is_refused(at, start, end):
    with pytest.raises(ValueError):
        pc.position(at, start, end)


# -- shares ---------------------------------------------------------------------------

@pytest.mark.parametrize("system,tool_text,blocks,want", [
    ("intro\n\nAAAAAAAAAA\n\nBBBBB", "x" * 7, [("a", "AAAAAAAAAA"), ("b", "BBBBB")],
     {"a": 10, "b": 5, pc.UNNAMED: 9, pc.TOOLS: 7}),
    ("QQQ rest", "", [("q", "QQQ"), ("missing", "ZZZ")], {"q": 3, pc.UNNAMED: 5, pc.TOOLS: 0}),
])
def test_shares_count_named_unnamed_and_tools(system, tool_text, blocks, want):
    rows = {r["block"]: r for r in pc.shares(system, tool_text, pc.spans(system, blocks))}
    total = len(system) + len(tool_text)
    assert {k: r["chars"] for k, r in rows.items()} == want  # a block not found has no row
    assert all(r["share"] == round(want[k] / total, 4) for k, r in rows.items())
    assert sum(r["chars"] for r in rows.values()) == total


@pytest.mark.parametrize("blocks", [[], [("a", "A")]])
def test_shares_empty_input_is_zero_not_error(blocks):
    assert all(r["share"] == 0.0 for r in pc.shares("", "", pc.spans("", blocks)))


# -- place ----------------------------------------------------------------------------

_BLOCK = ("head line\n" + "filler words here\n" * 10 + "MID marker\n" + "filler words here\n" * 10
          + "the last teaching\nsentence")


@pytest.mark.parametrize("lead", ["lead\n\n", "a much longer lead before the block\n\n"])
@pytest.mark.parametrize("part,want", [("head line", "first tenth"), ("MID marker", "middle"),
                                       ("the last teaching sentence", "last tenth")])
def test_place_finds_block_and_tenth_across_line_breaks(lead, part, want):
    turn = _turn(lead + _BLOCK, [("blk", _BLOCK)])
    assert pc.place(part, turn["system"], turn["named"], []) == ("blk", want)


@pytest.mark.parametrize("part,want", [
    ("does sums", ("tool calc", "middle")), ("only lead", (pc.UNNAMED, "first tenth")),
    ("not here at all", ("-", "absent")), ("   ", ("-", "absent"))])
def test_place_in_tool_unnamed_and_absent(part, want):
    system = "only lead text here"
    tools = [("calc", "a calculator that does sums of many things")]
    assert pc.place(part, system, [], tools) == want


# -- cut lines ------------------------------------------------------------------------

@pytest.mark.parametrize("system,blocks,want", [
    ("intro ends here…\n\nx | one whole line.\ny | a line cut short…\nz | another cut...  ",
     [("index", "x | one whole line.\ny | a line cut short…\nz | another cut...")],
     {"total": 3, pc.UNNAMED: 1, "index": 2}),
    ("rules\nr | cut…\n\nhat | whole.", [("rules", "rules\nr | cut…")], {"total": 1, "rules": 1}),
    ("a full sentence.\nanother one\n… mark at the start only", [], {"total": 0}),
])
def test_cut_lines_counted_per_block(system, blocks, want):
    assert pc.cut_lines(system, pc.spans(system, blocks)) == want


# -- lead -----------------------------------------------------------------------------

_LB = [("rules", "RULES"), ("hat a", "HAT A"), ("hat b", "HAT B"), ("profile", "PROFILE")]


@pytest.mark.parametrize("turns,shared,differs,same_tools", [
    ({"none": ("RULES\n\nPROFILE", "T"), "a": ("RULES\n\nHAT A\n\nPROFILE", "T"),
      "b": ("RULES\n\nHAT B\n\nPROFILE", "U")},
     7, {"none": "profile", "a": "hat a", "b": "hat b"}, False),
    ({"x": ("RULES TWO", "T"), "y": ("RULES TWO", "T")}, 9,
     {"x": "(no difference)", "y": "(no difference)"}, True),
    ({"x": ("RULES", "T"), "y": ("RULES TWO", "T")}, 5,
     {"x": "(ends inside the lead)", "y": pc.UNNAMED}, True),
])
def test_lead_names_the_block_each_turn_differs_in(turns, shared, differs, same_tools):
    got = pc.lead({k: _turn(s, _LB, t) for k, (s, t) in turns.items()})
    assert got == {"shared_chars": shared, "first_differs_in": differs, "tools_identical": same_tools}


# -- report ---------------------------------------------------------------------------

@pytest.mark.parametrize("lead,second", [("", "(no difference)"), ("lead\n\n", pc.UNNAMED)])
def test_report_rows_per_part_and_turn(lead, second):
    blocks = [("rules", "RULES first words then more")]
    turns = {"t1": _turn("RULES first words then more", blocks, "T"),
             "t2": _turn(lead + "RULES first words then more", blocks, "T")}
    items = [{"id": "k1", "parts": [("purpose", "RULES first"), ("step 1", "absent words")]}]
    rep = pc.report(turns, items)
    assert rep["positions"] == [
        {"item": "k1", "part": "purpose", "t1": "rules / first tenth", "t2": "rules / first tenth"},
        {"item": "k1", "part": "step 1", "t1": "- / absent", "t2": "- / absent"}]
    assert rep["lead"]["first_differs_in"]["t2"] == second
    assert "| k1 | purpose | rules / first tenth | rules / first tenth |" in pc.markdown(rep, "head test")
