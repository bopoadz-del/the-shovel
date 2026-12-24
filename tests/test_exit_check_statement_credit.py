"""The exit check credits a figure a tool's own registered statement states.

``citation_provenance.figure_provenance`` reads each tool run's result. A tool
that declares ``statement=`` (``tool_registry``) states the figures its result
holds; a figure it states with the source rows behind it is a tool's figure,
and the driver's exit check (``loop.exit_check``) keeps it in the answer. A
figure no tool returned is still removed and listed in ``figures_unsourced``.

The bill result here is produced by the REAL ``bill_rows_aggregate`` tool on a
workbook the test writes and stores the way the store writes a derived sheet;
nothing hand-built stands in for the tool's result. The rows are invented.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import pytest

from app.agents.driver import loop
from app.core import bill_aggregate as agg
from app.core import bill_table_geometry as g
from app.core import file_crypto

_PATH = ("Earthworks", "Excavation")


def _row(page, ref, desc, unit, qty, amount):
    return g.BillRow(section=_PATH[-1], source_page=page,
                     fields={"description": desc, "unit": unit, "quantity": qty, "total": amount},
                     extra={"Item": ref}, path=_PATH)


#: Two selections, each two rows: quantities sum to 3545 / 2507 m3, amounts
#: to 177250 / 250700. Rows E5-E6 carry no amount.
ROWS = [
    _row(1, "E1", "Excavate topsoil", "m3", "1200", "60000"),
    _row(1, "E2", "Excavate to reduce levels", "m3", "2345", "117250"),
    _row(2, "E3", "Excavate trenches", "m3", "615", "61500"),
    _row(2, "E4", "Excavate pits", "m3", "1892", "189200"),
    _row(3, "E5", "Disposal on site", "m3", "430", ""),
    _row(3, "E6", "Disposal off site", "m3", "377", ""),
]


def _store(tmp_path, name, data: bytes) -> str:
    path = tmp_path / name
    file_crypto.write_document(str(path), data)
    return str(path)


def _workbook(tmp_path) -> str:
    plain = tmp_path / "plain.xlsx"
    g.write_bill_workbook(ROWS, str(plain))
    return _store(tmp_path, "bill.bill.xlsx", plain.read_bytes())


def _derived(doc_id, path):
    from app.core import bill_derived

    return {"id": doc_id, "original_name": f"{doc_id}.bill.xlsx", "path": path,
            "metadata": {"derivation": bill_derived.DERIVATION, "derived_from": f"src-{doc_id}"}}


def _project(monkeypatch, docs):
    from app.core import projects

    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])


def _ids(path, refs) -> list[str]:
    items = agg.join_page_continuations(agg.read_sheet_rows(path))
    fp = agg.bill_fingerprint(items)
    return [f"{fp}-{sec.number}.{n}" for sec in agg.sections(items)
            for n, i in enumerate(sec.rows, start=1) if items[i].ref in refs]


def _turn(result: dict, args: dict) -> list[dict]:
    """The turn's messages as the driver hands them to the exit check: the
    user's words, the model's call, and the tool's whole result."""
    return [
        {"role": "user", "content": "What do the named excavation rows total?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a1", "type": "function",
             "function": {"name": "bill_rows_aggregate", "arguments": json.dumps(args)}}]},
        {"role": "tool", "name": "bill_rows_aggregate", "tool_call_id": "a1",
         "content": json.dumps(result, default=str)},
    ]


def _aggregate(monkeypatch, docs, args) -> list[dict]:
    """Run the real tool on the stored bill(s) and return the turn's messages."""
    from app.agents.runtime import Agent

    _project(monkeypatch, docs)
    agent = Agent(name="test-agent", description="t", system_prompt="t", allowed_blocks=[])
    call = {"function": {"name": "bill_rows_aggregate", "arguments": json.dumps(args)}}
    result = asyncio.run(agent._run_tool_call(call, project_id="p"))
    return _turn(result, args)


@pytest.fixture(autouse=True)
def _plain_store(monkeypatch):
    monkeypatch.delenv("DATA_ENCRYPTION_KEY", raising=False)


SELECTIONS = [({"E1", "E2"}, "3,545", "3545", "177,250"), ({"E3", "E4"}, "2,507", "2507", "250,700")]


@pytest.mark.parametrize("refs, with_sep, bare, _amount", SELECTIONS)
def test_the_aggregates_sum_stays_with_or_without_the_separator(
        tmp_path, monkeypatch, refs, with_sep, bare, _amount):
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, refs)})
    for written in (with_sep, bare):
        answer = f"The named rows total {written} m3."
        out, trail, report = loop.exit_check(answer, msgs)
        assert f"{written} m3" in out
        assert report["figures_unsourced"] == []
        credited = [e for e in trail if e.get("figure") == f"{written} m3"]
        assert credited and credited[0]["source"] == "calculator"
        assert credited[0]["formula"] == "Bill row count and total"


@pytest.mark.parametrize("refs, made_up", [({"E1", "E2"}, "8,111"), ({"E3", "E4"}, "6,023")])
def test_a_total_no_tool_returned_is_shown_and_listed(tmp_path, monkeypatch, refs, made_up):
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, refs)})
    out, _trail, report = loop.exit_check(f"The named rows total {made_up} m3.", msgs)
    assert made_up in out
    assert report["figures_unsourced"] == [f"{made_up} m3"]


def _not_a_workbook(tmp_path):
    return _store(tmp_path, "bad.bill.xlsx", b"these bytes are not a workbook")


def _truncated(tmp_path):
    good = _workbook(tmp_path)
    with open(good, "rb") as fh:
        return _store(tmp_path, "cut.bill.xlsx", fh.read()[:300])


@pytest.mark.parametrize("make_bad", [_not_a_workbook, _truncated], ids=["not-a-workbook", "truncated"])
def test_a_bill_that_did_not_return_credits_nothing(tmp_path, monkeypatch, make_bad):
    good = _workbook(tmp_path)
    ids = _ids(good, {"E1", "E2"})
    msgs = _aggregate(monkeypatch, [_derived("bad", make_bad(tmp_path))], {"row_ids": ids})
    bills = json.loads(msgs[-1]["content"])["result"]["bills"]
    assert [b["status"] for b in bills] == ["error"]
    out, _trail, report = loop.exit_check("The named rows total 3,545 m3.", msgs)
    assert "3,545" in out
    assert report["figures_unsourced"] == ["3,545 m3"]


@pytest.mark.parametrize("refs, _q, _b, amount", SELECTIONS)
def test_the_other_measures_sum_is_credited_where_the_statement_states_it(
        tmp_path, monkeypatch, refs, _q, _b, amount):
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, refs)})
    out, _trail, report = loop.exit_check(f"Their amount is AED {amount}.", msgs)
    assert amount in out and report["figures_unsourced"] == []


@pytest.mark.parametrize("amount", ["AED 64,560", "AED 177,250"])
def test_no_other_measure_sum_is_credited_when_no_row_carries_it(tmp_path, monkeypatch, amount):
    """Rows E5-E6 carry no amount: the result states no amount total, so an
    amount written for them (an invented one, or another selection's
    amount) is not credited."""
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, {"E5", "E6"})})
    other = json.loads(msgs[-1]["content"])["result"]["bills"][0]["other_measure"]
    assert other.get("sum") is None
    out, _trail, report = loop.exit_check(f"Their amount is {amount}.", msgs)
    assert report["figures_unsourced"] == [amount]
    kept, _t, kept_report = loop.exit_check("They total 807 m3.", msgs)
    assert "807 m3" in kept and kept_report["figures_unsourced"] == []


def test_a_row_figure_the_statement_states_is_credited(tmp_path, monkeypatch):
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, {"E3", "E4"})})
    for row_figure in ("615 m3", "1,892 m3"):
        out, _trail, report = loop.exit_check(f"One row holds {row_figure}.", msgs)
        assert row_figure in out and report["figures_unsourced"] == []


# The tools that already have their own credit path are credited exactly as
# before: these pass on main without the change and with it.

def _tool_turn(name: str, args: dict, result: dict, ask: str) -> list[dict]:
    return [
        {"role": "user", "content": ask},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "name": name, "tool_call_id": "t1", "content": json.dumps(result)},
    ]


@pytest.mark.parametrize("runner", ["formula_executor_v2", "formula_executor"])
@pytest.mark.parametrize("value, written", [(4.75, "4.75 m3"), (1310.0, "1,310 m3")])
def test_an_improvised_result_on_numbers_nobody_gave_is_not_credited(runner, value, written):
    result = {"name": runner, "ok": True,
              "result": {"status": "success", "result": value, "task": "volume of the pit"}}
    msgs = _tool_turn(runner, {"task": "volume of the pit"}, result, "What is the pit volume?")
    out, _trail, report = loop.exit_check(f"The pit holds {written}.", msgs)
    assert written in out
    assert report["figures_unsourced"] == [written]


@pytest.mark.parametrize("dims, written", [
    ({"length_m": 12, "width_m": 8, "thickness_m": 0.2}, "19.2 m3"),
    ({"length_m": 5, "width_m": 4, "thickness_m": 0.25}, "5 m3"),
])
def test_a_calculators_result_is_credited_as_before(dims, written):
    from app.lib import construction_formulas as cf

    args = {"calculation": "concrete_volume", **dims}
    result = {"name": "construction_calc", "ok": True,
              "result": cf.run_calculation("concrete_volume", dims)}
    ask = f"slab {dims['length_m']} m by {dims['width_m']} m, {dims['thickness_m']} m thick"
    msgs = _tool_turn("construction_calc", args, result, ask)
    out, _trail, report = loop.exit_check(f"Net volume is {written}.", msgs)
    assert written in out and report["figures_unsourced"] == []
    gone, _t, gone_report = loop.exit_check("Net volume is 77.7 m3.", msgs)
    assert "77.7" in gone and gone_report["figures_unsourced"] == ["77.7 m3"]


# ``_statement_credits`` on its own: what a declared statement credits.

def _declared(monkeypatch, statements, name="a_declared_tool"):
    from app.agents.core import tool_registry

    spec = tool_registry.ResultSpec(name=name, owner="test", display_name="A declared tool",
                                    kind="computed", statement=lambda _result: statements)
    real = tool_registry.result_spec
    monkeypatch.setattr(tool_registry, "result_spec",
                        lambda n: spec if n == name else real(n))
    return name


@pytest.mark.parametrize("figure, rows", [(12.5, ("r1",)), (980.0, ("r1", "r2"))])
def test_statement_credits_a_figure_stated_with_its_rows(monkeypatch, figure, rows):
    from app.agents.citation_provenance import _statement_credits
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(figure=figure, what="quantity", rows=rows,
                                             row_figures=(3.0,) + (None,) * (len(rows) - 1))])
    credits = _statement_credits(name, {}, "calculator")
    assert credits == [({figure, 3.0}, {"source": "calculator", "formula": "A declared tool",
                                         "inputs": {}})]


@pytest.mark.parametrize("statement_kwargs", [
    {"figure": 12.5, "rows": ("r1",), "failure": "unreadable_sheet"},
    {"figure": None, "rows": ("r1",)},
    {"figure": 12.5, "rows": ()},
], ids=["failure", "no-figure", "no-rows"])
def test_statement_credits_nothing_for_a_failure_no_figure_or_no_rows(monkeypatch, statement_kwargs):
    from app.agents.citation_provenance import _statement_credits
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(what="quantity", **statement_kwargs)])
    assert _statement_credits(name, {}, "calculator") == []


@pytest.mark.parametrize("tool", ["search_project_documents", "no_such_tool", None])
def test_statement_credits_nothing_for_a_tool_without_a_statement(tool):
    from app.agents.citation_provenance import _statement_credits

    assert _statement_credits(tool, {"result": {"bills": []}}, "calculator") == []


@pytest.mark.parametrize("error", [TypeError, KeyError, OverflowError])
def test_statement_credits_nothing_when_the_statement_cannot_read_the_result(monkeypatch, error):
    from app.agents.citation_provenance import _statement_credits
    from app.agents.core import tool_registry

    class _Spec:
        display_name = "A declared tool"

        @staticmethod
        def statement(_result):
            raise error("unreadable")

    real = tool_registry.result_spec
    monkeypatch.setattr(tool_registry, "result_spec", lambda n: _Spec if n == "x" else real(n))
    assert _statement_credits("x", {}, "calculator") == []


# A statement whose figure is not a plain number. The exit check runs on every
# answer: nothing raises, the answer leaves, and a figure that is not a finite
# number credits nothing (a stated one takes its statement's row figures with
# it; a row one is left out).

def _declared_turn(name: str) -> list[dict]:
    return _tool_turn(name, {"row_ids": ["r1"]}, {"ok": True, "result": {"rows": 1}},
                      "What do the named rows total?")


@pytest.mark.parametrize("figure, written, credited", [
    ("4,756", "4,756 m3", False),
    ("4756", "4,756 m3", False),
    (Decimal("4756"), "4,756 m3", True),
    (Decimal("615.5"), "615.5 m3", True),
    (True, "1 m3", False),
    (False, "0 m3", False),
], ids=["text-sep", "text-bare", "decimal-a", "decimal-b", "true", "false"])
def test_exit_check_a_stated_figure_that_is_not_a_plain_number(
        monkeypatch, figure, written, credited):
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(figure=figure, what="quantity", rows=("r1",))])
    out, _trail, report = loop.exit_check(f"The rows were read. The named rows total {written}.",
                                          _declared_turn(name))
    assert isinstance(out, str) and out.startswith("The rows were read.")
    if credited:
        assert written in out and report["figures_unsourced"] == []
    else:
        assert written in out and report["figures_unsourced"] == [written]


@pytest.mark.parametrize("figure", [float("nan"), float("inf"), -float("inf"), 10**400,
                                    Decimal("NaN"), Decimal("sNaN"), Decimal("1E+400")],
                         ids=["nan", "inf", "-inf", "int-10e400", "decimal-nan", "decimal-snan",
                              "decimal-overflow"])
def test_exit_check_a_stated_figure_that_is_not_finite_credits_its_rows_nothing(monkeypatch, figure):
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(figure=figure, what="quantity", rows=("r1", "r2"),
                                             row_figures=(615.0, 1892.0))])
    for written in ("615 m3", "1,892 m3"):
        out, _trail, report = loop.exit_check(f"The rows were read. One row holds {written}.",
                                              _declared_turn(name))
        assert out.startswith("The rows were read.")
        assert written in out and report["figures_unsourced"] == [written]


@pytest.mark.parametrize("row_figures, kept, removed", [
    ([None, "777", float("nan"), 1892.0], "1,892 m3", "777 m3"),
    ((float("inf"), None, "1,234", 615.0, True), "615 m3", "1,234 m3"),
], ids=["list", "tuple"])
def test_exit_check_row_figures_that_are_not_finite_numbers_are_left_out(
        monkeypatch, row_figures, kept, removed):
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(figure=2507.0, what="quantity", rows=("r1",) * 4,
                                             row_figures=row_figures)])
    out, _trail, report = loop.exit_check(f"The rows total 2,507 m3; one holds {kept}.",
                                          _declared_turn(name))
    assert "2,507 m3" in out and kept in out and report["figures_unsourced"] == []
    gone, _t, gone_report = loop.exit_check(f"The rows were read. One row holds {removed}.",
                                            _declared_turn(name))
    assert gone.startswith("The rows were read.")
    assert removed in gone and gone_report["figures_unsourced"] == [removed]


@pytest.mark.parametrize("row_figures, expected", [
    ([None, "615", float("nan"), 1892.0, True, 10**400], {2507.0, 1892.0}),
    ((Decimal("615"), float("-inf"), "x", 3.5), {2507.0, 615.0, 3.5}),
    (None, {2507.0}),
    (7, {2507.0}),
], ids=["list", "tuple", "none", "not-a-sequence"])
def test_statement_credits_pools_only_finite_figures(monkeypatch, row_figures, expected):
    from app.agents.citation_provenance import _statement_credits
    from app.agents.core.tool_registry import Statement

    name = _declared(monkeypatch, [Statement(figure=2507, what="quantity", rows=("r1",),
                                             row_figures=row_figures)])
    [(nums, _meta)] = _statement_credits(name, {}, "calculator")
    assert nums == expected


@pytest.mark.parametrize("total", [10**400, -(10**400)], ids=["plus", "minus"])
def test_exit_check_a_bill_sum_too_large_for_a_float_credits_nothing(total):
    """The real bill statement reads the sum with float(): an int beyond a
    float raises there, and the turn still leaves with nothing credited."""
    result = {"ok": True, "result": {"bills": [
        {"status": "success", "filename": "b.bill.xlsx", "measure": "quantity",
         "rows": [{"ref": "E1", "quantity": 1200, "unit": "m3"}], "sum_by_unit": {"m3": total}}]}}
    msgs = _tool_turn("bill_rows_aggregate", {"row_ids": ["x"]}, result, "What do they total?")
    out, _trail, report = loop.exit_check("The rows were read. The named rows total 1,200 m3.", msgs)
    assert out.startswith("The rows were read.")
    assert report["figures_unsourced"] == ["1,200 m3"]


# A stated figure is credited by a direct match and by nothing else. The
# calculator's pairwise working is built from the same pool as on main, so a
# bill aggregate in the same turn, of any size, changes nothing the working
# keeps or removes.

def _bill_of(tmp_path, n: int) -> str:
    """A stored bill of ``n`` invented rows (quantities 101, 108, 115, ...)."""
    rows = [_row(1 + i // 20, f"R{i + 1}", f"Item {i + 1}", "m3", str(101 + 7 * i), "")
            for i in range(n)]
    plain = tmp_path / f"plain{n}.xlsx"
    g.write_bill_workbook(rows, str(plain))
    return _store(tmp_path, f"bill{n}.bill.xlsx", plain.read_bytes())


def _calc_and_bill_turn(tmp_path, monkeypatch, ordered: str, n: int) -> list[dict]:
    """A concrete_volume run (12 x 8 x 0.2 = 19.2 m3) with the user's ordered
    quantity and, for ``n`` > 0, the real bill aggregate over ``n`` rows."""
    from app.lib import construction_formulas as cf

    dims = {"length_m": 12, "width_m": 8, "thickness_m": 0.2}
    calc = {"name": "construction_calc", "ok": True,
            "result": cf.run_calculation("concrete_volume", dims)}
    ask = f"slab 12 m by 8 m, 0.2 m thick. {ordered} m3 is ordered. How much more do I need?"
    msgs = _tool_turn("construction_calc", {"calculation": "concrete_volume", **dims}, calc, ask)
    if n:
        path = _bill_of(tmp_path, n)
        refs = {f"R{i + 1}" for i in range(n)}
        msgs += _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, refs)})[1:]
    return msgs


@pytest.mark.parametrize("n", [0, 10, 20, 30, 200])
@pytest.mark.parametrize("ordered, short", [("15", "4.2"), ("11", "8.2")])
def test_a_bill_aggregate_beside_a_calculator_changes_no_source_of_the_others(
        tmp_path, monkeypatch, n, ordered, short):
    msgs = _calc_and_bill_turn(tmp_path, monkeypatch, ordered, n)
    answer = f"You need 19.2 m3, which is {short} m3 more than the {ordered} m3 ordered."
    out, _trail, report = loop.exit_check(answer, msgs)
    # The calculator's result and the user's own figure keep their sources; what
    # the reply works from the two is shown, and no calculation gave it.
    assert f"{short} m3" in out and report["figures_unsourced"] == [f"{short} m3"]
    kept, _t, kept_report = loop.exit_check("Both together are 31.2 m3.",
                                            _calc_and_bill_turn(tmp_path, monkeypatch, "12", n))
    assert "31.2 m3" in kept and kept_report["figures_unsourced"] == ["31.2 m3"]
    # A figure neither the calculator, the user nor the working gave.
    gone, _t, gone_report = loop.exit_check(f"You need {short}7 m3 more.", msgs)
    assert gone_report["figures_unsourced"] == [f"{short}7 m3"]


#: (refs, stated total, two row figures, their sum, an invented total)
BILL_ONLY = [
    ({"E1", "E2", "E3", "E4"}, "6,052", ("615 m3", "1,892 m3"), "1,815 m3", "6,111 m3"),
    ({"E1", "E2", "E3"}, "4,160", ("1,200 m3", "2,345 m3"), "2,960 m3", "4,190 m3"),
]


@pytest.mark.parametrize("refs, total, rows, two_row_sum, invented", BILL_ONLY)
def test_a_bill_only_turn_credits_what_the_statement_states_and_no_working(
        tmp_path, monkeypatch, refs, total, rows, two_row_sum, invented):
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, refs)})
    count = len(refs)
    out, _t, report = loop.exit_check(f"The {count} rows total {total} m3.", msgs)
    assert f"{total} m3" in out and report["figures_unsourced"] == []
    for row_figure in rows:
        out, _t, report = loop.exit_check(f"One row holds {row_figure}.", msgs)
        assert row_figure in out and report["figures_unsourced"] == []
    # A sum of two row figures is the model's own arithmetic: no source.
    for made in (two_row_sum, invented):
        out, _t, report = loop.exit_check(f"Those rows come to {made}.", msgs)
        assert made in out and report["figures_unsourced"] == [made]


@pytest.mark.parametrize("given, worked", [(("500", "300"), "800 m3"), (("450", "120"), "570 m3")])
def test_a_bill_only_turn_does_not_work_the_users_own_figures(tmp_path, monkeypatch, given, worked):
    """The bill's statement turns no pairwise working on: a sum of two
    figures the user gave is the model's arithmetic, with no source."""
    path = _workbook(tmp_path)
    msgs = _aggregate(monkeypatch, [_derived("b1", path)], {"row_ids": _ids(path, {"E1", "E2"})})
    msgs[0] = {"role": "user", "content": (f"{given[0]} m3 and {given[1]} m3 are already dug. "
                                           "What do the named excavation rows total?")}
    out, _t, report = loop.exit_check("The rows total 3,545 m3.", msgs)
    assert "3,545 m3" in out and report["figures_unsourced"] == []
    out, _t, report = loop.exit_check(f"Together you dug {worked}.", msgs)
    assert worked in out and report["figures_unsourced"] == [worked]
    # The user's own figure is still the user's.
    out, _t, report = loop.exit_check(f"You dug {given[0]} m3.", msgs)
    assert f"{given[0]} m3" in out and report["figures_unsourced"] == []
