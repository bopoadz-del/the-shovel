"""A table a calculator call passes is an operand when it holds a figure.

The defaulted-run guard refuses a call that gives the calculator no figure
of its own. A list or dict input used to count as no figure whatever it
held, so a calculator whose inputs are tables never ran from the tool path.
These chains go through the tool handler the driver calls, with a real ask.
"""
from __future__ import annotations

import asyncio

import pytest

from app.agents.base.tools import handle_construction_calc
from app.agents.core.tool_registry import ToolCall
from app.agents.runtime import _defaulted_run_refusal
from app.lib.construction_formulas import _operand_value, run_carries_operand

ASK = (
    "Procurement: score two bids with weights price {p}%, programme {g}%, "
    "safety {s}%. Bidder A scores 80, 70, 90. Bidder B scores 90, 60, 70. "
    "Which one wins?"
)


def _run(calculation, params, ask):
    call = ToolCall(agent=None, name="construction_calc",
                    args={"calculation": calculation, "params": params},
                    user_message=ask, history=[])
    return asyncio.run(handle_construction_calc(call))


def _bid_params(p, g, s):
    return {
        "weights": {"price": p, "programme": g, "safety": s},
        "bidders": [
            {"name": "Bidder A", "price": 80, "programme": 70, "safety": 90},
            {"name": "Bidder B", "price": 90, "programme": 60, "safety": 70},
        ],
    }


@pytest.mark.parametrize("p,g,s,total", [(60, 30, 20, 110), (50, 40, 30, 120)])
def test_weights_not_adding_to_100_reach_the_formulas_own_refusal(p, g, s, total):
    out = _run("bid_weighted_totals", _bid_params(p, g, s), ASK.format(p=p, g=g, s=s))
    result = out["result"]
    assert result.get("status") != "not_run", result
    assert f"The weights add to {total}, not 100" in result.get("error", ""), result


@pytest.mark.parametrize("p,g,s,a_total,b_total", [
    (60, 25, 15, 79.0, 79.5),
    (50, 30, 20, 79.0, 77.0),
])
def test_weights_adding_to_100_return_the_totals(p, g, s, a_total, b_total):
    out = _run("bid_weighted_totals", _bid_params(p, g, s), ASK.format(p=p, g=g, s=s))
    result = out["result"]
    assert result.get("status") == "success", result
    totals = {row["name"]: row["weighted_total"] for row in result["result"]["totals"]}
    assert totals == {"Bidder A": a_total, "Bidder B": b_total}


@pytest.mark.parametrize("params", [
    {"weights": {}, "bidders": []},
    {"weights": {"price": ""}, "bidders": [[]]},
    {"weights": [None], "bidders": [{"name": " "}]},
    {"weights": [True, False], "bidders": [[[]], {}]},
])
def test_a_table_holding_no_figure_is_still_not_run(params):
    out = _run("bid_weighted_totals", params, ASK.format(p=60, g=30, s=20))
    assert out["result"].get("status") == "not_run", out["result"]


@pytest.mark.parametrize("calculation,param,default,given", [
    ("bim_clash_tolerance", "lod", 350, 300),
    ("concrete_curing_time", "target_strength_fraction", 0.7, 0.5),
])
def test_scalar_calculator_defaulted_and_given_runs_are_as_before(
        calculation, param, default, given):
    ask = ASK.format(p=60, g=30, s=20)
    assert _run(calculation, {param: default}, ask)["result"].get("status") == "not_run"
    assert _run(calculation, {param: given}, ask)["result"].get("status") != "not_run"


@pytest.mark.parametrize("table,holds", [
    ({"x": [None, 7]}, True),
    ({"x": [None, "", []]}, False),
    ([[["12"]]], True),
    ([[[" "]]], False),
    ((None, 3.5), True),
    ((None, False), False),
])
def test_a_table_is_an_operand_only_when_some_value_inside_is_one(table, holds):
    assert _operand_value(table) is None  # the scalar reader is main's, unchanged
    assert run_carries_operand("bid_weighted_totals", {"weights": table}) is holds


def _nest(leaf, depth):
    for _ in range(depth):
        leaf = [leaf]
    return leaf


@pytest.mark.parametrize("leaf,holds", [
    (10 ** 400, True),
    ("1" + "0" * 400, True),
    (None, False),
    ([], False),
], ids=["int_1e400", "text_1e400", "none", "empty_list"])
def test_deep_and_huge_tables_do_not_raise(leaf, holds):
    for table in (_nest(leaf, 50), {"a": _nest({"b": leaf}, 50)}, _nest(leaf, 5000)):
        assert run_carries_operand("bid_weighted_totals", {"bidders": table}) is holds


@pytest.mark.parametrize("leaf,status_is_not_run", [(5, False), (None, True)])
def test_a_table_5000_deep_through_the_tool_handler_does_not_raise(leaf, status_is_not_run):
    params = {"weights": _nest(leaf, 5000), "bidders": []}
    out = _run("bid_weighted_totals", params, ASK.format(p=60, g=30, s=20))
    assert (out["result"].get("status") == "not_run") is status_is_not_run, out["result"]


@pytest.mark.parametrize("figure", [4, "4"])
def test_a_table_that_holds_itself_ends_the_walk(figure):
    empty: list = []
    empty.append(empty)
    held: list = [empty]
    held.append(figure)
    assert run_carries_operand("bid_weighted_totals", {"weights": empty}) is False
    assert run_carries_operand("bid_weighted_totals", {"weights": held}) is True


# A default wrapped in a table is still that default: each leaf is compared
# with the key's own signature default, as a scalar is.
NO_FIGURE_ASKS = [
    "What does the specification say about curing of the slab concrete?",
    "Summarise the BIM execution plan for the tower.",
]


@pytest.mark.parametrize("ask", NO_FIGURE_ASKS)
@pytest.mark.parametrize("calculation,param,wrapped", [
    ("concrete_curing_time", "target_strength_fraction", [0.7]),
    ("concrete_curing_time", "target_strength_fraction", (0.7,)),
    ("concrete_curing_time", "target_strength_fraction", ["0.7"]),
    ("concrete_curing_time", "target_strength_fraction", [[0.7]]),
    ("concrete_curing_time", "target_strength_fraction", {"v": [0.7]}),
    ("bim_clash_tolerance", "lod", [350]),
    ("bim_clash_tolerance", "lod", (350,)),
])
def test_a_default_wrapped_in_a_table_is_still_not_run(ask, calculation, param, wrapped):
    out = _run(calculation, {param: wrapped}, ask)
    assert out["result"].get("status") == "not_run", out["result"]


@pytest.mark.parametrize("wrapped", [[12], (12,), [[12]], ["12"]])
@pytest.mark.parametrize("ask", [
    "When can I strike the wall formwork?",
    "What does the method statement say about formwork to the columns?",
])
def test_the_runtime_guard_refuses_a_wrapped_default_the_user_never_wrote(wrapped, ask):
    refused = _defaulted_run_refusal("formwork_striking_time",
                                     {"bs8110_minimum_hours": wrapped}, ask)
    assert refused is not None and refused["status"] == "not_run"


@pytest.mark.parametrize("wrapped", [[12], (12,), [[12]], ["12"]])
@pytest.mark.parametrize("ask", [
    "Wall pour, minimum 12 h before striking, want to strike at 8 h - ok?",
    "The specification asks for 12 h; can we strike the wall now?",
])
def test_a_wrapped_default_the_user_wrote_runs(wrapped, ask):
    assert run_carries_operand("formwork_striking_time",
                               {"bs8110_minimum_hours": wrapped}, stated=ask) is True
    assert _defaulted_run_refusal("formwork_striking_time",
                                  {"bs8110_minimum_hours": wrapped}, ask) is None


@pytest.mark.parametrize("calculation,param,wrapped,ask", [
    ("concrete_curing_time", "target_strength_fraction", [0.7],
     "Days of curing to reach 0.7 of the 28-day strength?"),
    ("concrete_curing_time", "target_strength_fraction", ("0.7",),
     "How long until the slab is at 0.7 of design strength?"),
    ("bim_clash_tolerance", "lod", [350],
     "What clash tolerance applies at LOD 350?"),
    ("bim_clash_tolerance", "lod", [[350]],
     "Model is at 350 LOD - clash tolerance please."),
])
def test_a_wrapped_default_the_ask_writes_runs(calculation, param, wrapped, ask):
    assert run_carries_operand(calculation, {param: wrapped}, stated=ask) is True
    out = _run(calculation, {param: wrapped}, ask)
    assert out["result"].get("status") != "not_run", out["result"]


@pytest.mark.parametrize("ask", NO_FIGURE_ASKS)
@pytest.mark.parametrize("calculation,param,wrapped", [
    ("concrete_curing_time", "target_strength_fraction", [0.5]),
    ("concrete_curing_time", "target_strength_fraction", (0.8,)),
    ("bim_clash_tolerance", "lod", [300]),
    ("bim_clash_tolerance", "lod", [[400]]),
])
def test_a_wrapped_non_default_runs(ask, calculation, param, wrapped):
    out = _run(calculation, {param: wrapped}, ask)
    assert out["result"].get("status") != "not_run", out["result"]


@pytest.mark.parametrize("mixed", [[0.7, 0.5], (0.8, [0.7])])
@pytest.mark.parametrize("ask", NO_FIGURE_ASKS)
def test_a_table_mixing_a_default_and_a_non_default_leaf_carries_an_operand(mixed, ask):
    assert run_carries_operand("concrete_curing_time",
                               {"target_strength_fraction": mixed}, stated=ask) is True
    assert run_carries_operand("concrete_curing_time",
                               {"target_strength_fraction": [0.7, [0.7]]}, stated=ask) is False


@pytest.mark.parametrize("name,params,known", [
    ("not_a_registered_calculator", {"target_strength_fraction": [0.7]}, False),
    ("  ", {"lod": [350]}, False),
    ("concrete_curing_time", {"target_strength_fraction": [0.7]}, True),
    ("bim_clash_tolerance", {"lod": [350]}, True),
])
def test_run_carries_operand_leaves_an_unknown_calculator_to_run_calculation(
        name, params, known, monkeypatch):
    # An unknown name is not judged here (True) and its signature is never
    # read; a known one given only a wrapped default is judged, and carries
    # no operand.
    import inspect
    import types

    from app.lib import construction_formulas as cf

    read: list = []

    def _signature(fn):
        read.append(fn)
        return inspect.signature(fn)

    stub = types.SimpleNamespace(**{k: getattr(inspect, k) for k in dir(inspect)
                                    if not k.startswith("__")})
    stub.signature = _signature
    monkeypatch.setattr(cf, "_inspect", stub)
    assert run_carries_operand(name, params, stated=NO_FIGURE_ASKS[0]) is (not known)
    assert bool(read) is known


def test_a_calculator_that_takes_no_input_is_never_a_run_on_defaults():
    """A turn asked whether a rail height is allowed and called the calculator
    that states it: refused, twice, as a run on defaults, and told "needs
    input". A calculator that declares no input has none to give."""
    import asyncio

    from app.agents.base.tools import handle_construction_calc
    from app.agents.core.tool_registry import ToolCall
    from app.lib import formula_registry

    fixed = [s.name for s in formula_registry.all_specs() if not formula_registry.parameters(s)]
    assert fixed
    for name in fixed:
        out = asyncio.run(handle_construction_calc(ToolCall(
            agent=None, name="construction_calc", args={"calculation": name, "params": {}},
            user_message="Is the rail we measured on site allowed?")))
        assert out["ok"] is True and out["result"]["status"] == "success", (name, out)


def test_a_refused_run_is_told_its_own_reason_and_not_that_it_needs_input():
    from app.agents.driver import render

    refused = _defaulted_run_refusal("formwork_striking_time", {}, "Who signs the daily report?")
    told = render.render_calculation(refused)
    assert refused["reason"] in told and "needs input" not in told
