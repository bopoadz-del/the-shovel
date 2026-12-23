"""Every row a calculation worked out reaches the model.

The renderer used to give the first eight rows of each list, and hid a table
worked out under its input's own name: an activity network of fifteen came
back as eight working lines, with no dates and no float table. Now every row
is given; only past the size any tool result is held to does each list say
which of its rows were left out. Synthetic rows and calculators only.
"""
from __future__ import annotations

import pytest

from app.agents.driver import loop, render
from app.agents.driver.render import (
    _figures_written,
    _first_rows,
    _items,
    _mapping_rows,
    _most_rows,
    _outputs,
    _record_table,
    _result_rows,
    carried,
    render_calculation,
    result_lines,
)
from tests.conftest import requires_construction_kit
from tests.lane5_core_support import Param, call, drive, install_driver_stream, registered

_SHAPES = {
    "list": lambda n: [f"line {i} of the work" for i in range(1, n + 1)],
    "mapping": lambda n: {f"stage_{i}": 10 + i for i in range(1, n + 1)},
    "records": lambda n: [{"plot": f"Plot {i}", "area": 100 + i} for i in range(1, n + 1)],
}


def _env(result):
    return {"status": "success", "calculation": "no_such_calculation", "result": result}


def _last(shape: str, n: int) -> str:
    return {"list": f"- line {n} of the work", "mapping": f"- Stage {n}: {10 + n}",
            "records": f"| Plot {n} | {100 + n} |"}[shape]


@pytest.mark.parametrize("count", [9, 40])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_render_calculation_gives_every_row(shape, count):
    lines = render_calculation(_env({"rows": _SHAPES[shape](count)})).splitlines()
    assert _last(shape, count) in lines
    head = shape == "records"  # the table's own head starts as its rows do
    assert len([ln for ln in lines if ln.startswith(("- ", "| Plot "))]) == count + head


@pytest.mark.parametrize("count", [9, 40])
def test_render_calculation_gives_every_note(count):
    notes = [f"Note {i}." for i in range(1, count + 1)]
    assert render_calculation(_env({"total": 5, "notes": notes})).splitlines()[-count:] == notes


@pytest.mark.parametrize("rows,notes,cut", [(5, 1000, "Notes"), (1000, 5, "Rows")])
def test_render_calculation_holds_notes_and_rows_to_one_limit(rows, notes, cut):
    env = _env({"rows": _SHAPES["list"](rows), "notes": [f"Note {i} of the work." for i in range(1, notes + 1)]})
    text = render_calculation(env, limit=4000)
    lines = text.splitlines()
    assert 2000 < len(text) <= 4000
    assert [ln.split(":")[0] for ln in lines if "left out" in ln] == [f"- {cut}"]
    short = [ln for ln in lines if ln.startswith("- line" if cut == "Notes" else "Note ")]
    assert len(short) == 5  # the list that fits is given whole


@pytest.mark.parametrize("shape,longest", [("list", 12), ("records", 14)])
def test_result_rows_builds_as_many_rows_as_it_is_asked_for(shape, longest):
    build, most = _result_rows(_env({"rows": _SHAPES[shape](12)}), {})
    assert most == longest
    assert _last(shape, 12) in build(most) and _last(shape, 3) in build(3) and _last(shape, 4) not in build(3)


@pytest.mark.parametrize("shape,limit", [("list", 1500), ("mapping", 900), ("records", 1200)])
def test_result_lines_past_the_limit_name_the_rows_left_out(shape, limit):
    lines = result_lines(_env({"rows": _SHAPES[shape](500), "short": ["one", "two"]}), {}, limit)
    assert limit // 2 < len("\n".join(lines)) <= limit
    said = [ln for ln in lines if "left out" in ln]
    shown = len([ln for ln in lines if ln.startswith(("- line", "- Stage", "| Plot "))]) - (shape == "records")
    assert shown > 8
    assert said == [f"- Rows: rows {shown + 1} to 500 of 500 left out, the result is too long to show whole"]
    assert "- two" in lines  # a list that fits is given whole


@pytest.mark.parametrize("most,kept", [(5, 5), (3, 5), (2, 4), (0, 2)])
def test_first_rows_keeps_the_head_and_counts_rows_only(most, kept):
    rows = ["head", "rule", "a", "b", "c"]
    out = _first_rows(rows, 2, most, "Plots")
    assert out[:kept] == rows[:kept] and len(out) == kept + (most < 3)


@pytest.mark.parametrize("limit,rows", [(None, 100), (1000, 100), (90, 10), (5, 0)])
def test_most_rows_finds_the_most_that_fit(limit, rows):
    # 8 characters a row and the line break between two of them.
    assert len(_most_rows(lambda n: ["x" * 8] * n, 100, limit)) == rows


@pytest.mark.parametrize("value,rows", [
    (list(range(1, 13)), [str(i) for i in range(1, 13)]), (["a", " ", {"b": 1}, "c"], ["a", "c"]), ("text", []),
])
def test_items_gives_each_plain_value(value, rows):
    assert _items(value) == rows


@pytest.mark.parametrize("value,count", [(_SHAPES["mapping"](12), 12), ({"a": 1, "b": [2]}, 1), ([1], 0)])
def test_mapping_rows_gives_each_entry(value, count):
    assert len(_mapping_rows(value)) == count


@pytest.mark.parametrize("value,lines", [
    (_SHAPES["records"](12), 14), ([{"a": 1}] * 10 + [{"b": 2}], 13), ([{"a": []}], 0), ([], 0), ([1], 0),
])
def test_record_table_has_every_record_and_every_column(value, lines):
    table = _record_table(value)
    assert len(table) == lines
    if value and lines == 13:  # a column only a late record holds is a column too
        assert table[0] == "| A | B |" and table[-1] == "|  | 2 |"


@pytest.mark.parametrize("shape", ["mapping", "records"])
@pytest.mark.parametrize("count", [9, 30])
def test_figures_written_asks_for_every_row(shape, count):
    rows = _SHAPES[shape](count)
    text = "\n".join(_mapping_rows(rows) or _record_table(rows)).lower()
    assert _figures_written(rows, render._numbers(text), text)
    short = text.rsplit("\n", 1)[0]
    assert not _figures_written(rows, render._numbers(short), short)


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_carried_is_false_when_a_late_row_is_missing(shape):
    env = _env({"rows": _SHAPES[shape](12)})
    text = render_calculation(env)
    assert carried(env, {}, text)
    assert not carried(env, {}, text.replace(_last(shape, 12), ""))


_NAME = "lane5_plot_table"
_PLOTS = [{"plot": "P1", "side": 3}, {"plot": "P2", "side": 5}]


def _areas(plots) -> dict:
    return {"plots": [{**p, "area": p["side"] ** 2} for p in plots], "count": len(plots)}


@pytest.mark.parametrize("back,shown", [
    ([{"plot": "P1", "side": 3, "area": 9}], True), (_PLOTS, False),
])
def test_outputs_hold_a_table_worked_out_under_its_inputs_name(back, shown):
    with registered(_NAME, _areas, "Plot table", {"plots": Param("-", label="plots")}, {"plots": "-", "count": "-"}):
        outputs, _labels, _units = _outputs({"calculation": _NAME, "result": {"plots": back, "count": 2}},
                                            {"plots": _PLOTS})
    assert ("plots" in outputs) is shown and outputs["count"] == 2


@pytest.mark.parametrize("count,whole", [(30, True), (3000, False)])
def test_stream_gives_the_model_the_table_within_the_tool_result_limit(monkeypatch, count, whole):
    install_driver_stream(monkeypatch)
    plots = [{"plot": f"P{i}", "side": i % 7 + 1} for i in range(1, count + 1)]
    with registered(_NAME, _areas, "Plot table", {"plots": Param("-", label="plots")}, {"plots": "-", "count": "-"}):
        _events, seen = drive(monkeypatch, "work out the plot areas", [
            {"content": "", "tool_calls": [call("construction_calc", {"calculation": _NAME, "params": {
                "plots": plots}}, "c1")]},
            {"content": "Done as asked."},
        ])
    told = [m["content"] for m in seen[1]["messages"] if m.get("role") == "tool"][-1]
    assert "| P20 | 7 | 49 |" in told
    assert len(told) <= loop._TOOL_RESULT_CHARS
    assert ("left out" not in told) is whole and (f"| P{count} |" in told) is whole


@requires_construction_kit
@pytest.mark.parametrize("length", [9, 15])
def test_a_network_gives_each_activity_its_dates_and_float(length):
    from app.lib.construction_formulas import run_calculation

    acts = [{"id": f"T{i}", "name": f"Task {i}", "duration": 2, "predecessors": [f"T{i - 1}"] if i > 1 else []}
            for i in range(1, length + 1)]
    text = render_calculation(run_calculation("cpm_network", {"activities": acts}), {"activities": acts})
    head = next(ln for ln in text.splitlines() if ln.startswith("| Id |"))
    assert all(c in head for c in ("Early start", "Late finish", "Total float", "Free float"))
    assert f"| T{length} | Task {length} | 2 | {2 * length - 2} | {2 * length} |" in text
