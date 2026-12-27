"""The calculator tool is sent on every round of a turn, so it carries how a
calculator is called and the names that can be called, and nothing of each
calculator. Each calculator is in the table of contents once; its inputs
(label, unit, range, which are required, what an optional choice runs on when
not given) and what it gives are its catalogue entry as the lookup opens it;
and a call that leaves an input out or names one it does not have is answered
with the inputs it takes.

What the owner's packs switch off is one switch for all of it: not in the
table of contents, not among the names, and a call or a sheet step on it is
answered that it is switched off.
"""
from __future__ import annotations

import json

import pytest

from app.agents.driver import catalogue, sheet, tools
from app.lib import formula_registry
from app.lib.construction_formulas import run_calculation

HATS = [None, "design", "commercial", "planning"]


def _names(hat=None):
    return tools.calculator_schema(hat)["function"]["parameters"]["properties"]["calculation"]["enum"]


def _some(n: int, required: bool = False):
    """``n`` registered calculators spread over the registry (those with a
    required input when ``required``)."""
    specs = [s for s in formula_registry.all_specs()
             if not required or any(p.required for p in formula_registry.parameters(s).values())]
    step = max(1, len(specs) // n)
    return [s.name for s in specs[::step]][:n]


# --- the tool: how to call, and the names ---------------------------------------

@pytest.mark.parametrize("hat", HATS)
def test_the_tool_names_every_calculator_and_lists_none(hat):
    schema = tools.calculator_schema(hat)
    said = schema["function"]["description"]
    assert set(_names(hat)) == {s.name for s in formula_registry.all_specs()}
    assert catalogue.LOOKUP in said and "table of contents" in said
    for spec in formula_registry.all_specs():
        assert tools.calculator_line(spec) not in said and f"- {spec.name}:" not in said
        assert tools.calculator_line(spec) in tools.calculator_catalogue(hat)[1]


@pytest.mark.parametrize("hat", HATS)
def test_the_tool_is_a_small_part_of_what_it_was(hat):
    listed = "\n".join(tools.calculator_catalogue(hat)[1])
    assert len(json.dumps(tools.calculator_schema(hat))) * 10 < len(listed)


# --- the list: once, in the table of contents -----------------------------------

@pytest.mark.parametrize("name", _some(12))
def test_every_calculator_is_in_the_table_of_contents_once(name):
    table = catalogue.master_table()
    rows = [row for row in table.splitlines() if row.strip().startswith(f"{catalogue.FORMULA}:{name} |")]
    assert len(rows) == 1
    assert formula_registry.get(name).display_name[:40] in rows[0]


# --- the inputs: on the entry the lookup opens -----------------------------------

@pytest.mark.parametrize("name", _some(12))
def test_an_opened_calculator_gives_every_input_as_the_registry_declares_it(name):
    spec = formula_registry.get(name)
    entry = catalogue.lookup([f"{catalogue.FORMULA}:{name}"])["entries"][0]
    told = {i["name"]: i for i in entry["inputs"]}
    declared = formula_registry.parameters(spec)
    assert list(told) == list(declared)
    for key, p in declared.items():
        assert told[key]["required"] is bool(p.required)
        assert told[key]["label"] == (p.label or key.replace("_", " "))
        assert (catalogue.WHEN_NOT_GIVEN in told[key]) is (not p.required and bool(getattr(p, "choices", ())))


def _with_an_optional_choice(n: int):
    return [s.name for s in formula_registry.all_specs()
            if any(not p.required and getattr(p, "choices", ()) for p in formula_registry.parameters(s).values())][:n]


@pytest.mark.parametrize("name", _with_an_optional_choice(6))
def test_an_optional_choice_says_what_the_calculator_runs_on_when_not_given(name):
    declared = formula_registry.parameters(formula_registry.get(name))
    registered = next(e for e in catalogue.entries() if e["id"] == f"{catalogue.FORMULA}:{name}")
    opened = catalogue.with_defaults(registered)
    for given in opened["inputs"]:
        p = declared[given["name"]]
        if not p.required and getattr(p, "choices", ()):
            assert given[catalogue.WHEN_NOT_GIVEN] == p.default
    # Added when the entry is read: the entry the packs are stamped against is as it was.
    assert all(catalogue.WHEN_NOT_GIVEN not in i for i in registered["inputs"])


@pytest.mark.parametrize("entry", [{"id": "workflow:payment_certificate", "inputs": [{"name": "x"}]},
                                   {"id": "formula:no_such_calculator_here", "inputs": [{"name": "x"}]},
                                   {"id": ""}, {}])
def test_only_a_calculator_is_given_its_defaults(entry):
    assert catalogue.with_defaults(entry) == entry


@pytest.mark.parametrize("name", _with_an_optional_choice(3))
@pytest.mark.parametrize("kind", ["workflow", "tool"])
def test_an_entry_of_another_kind_named_like_a_calculator_is_left_as_it_is(kind, name):
    registered = next(e for e in catalogue.entries() if e["id"] == f"{catalogue.FORMULA}:{name}")
    other = dict(registered, id=f"{kind}:{name}", kind=kind)
    assert catalogue.with_defaults(other) == other
    assert catalogue.with_defaults(registered) != registered


# --- the correction: in the calculator's own reply -------------------------------

@pytest.mark.parametrize("name", _some(12, required=True))
def test_a_call_with_nothing_given_is_answered_with_the_inputs_it_needs(name):
    out = run_calculation(name, {})
    assert out.get("status") != "success"
    told = json.dumps(out, default=str)
    for key, declared in formula_registry.parameters(formula_registry.get(name)).items():
        if declared.required:
            assert key in told


@pytest.mark.parametrize("name", _some(12))
def test_a_call_with_an_input_it_does_not_have_says_so(name):
    out = run_calculation(name, {"zz_not_an_input": "3 m"})
    assert "zz_not_an_input" in json.dumps(out, default=str)


# --- the owner's switch ----------------------------------------------------------

@pytest.fixture
def switched(monkeypatch):
    """Switch calculators off as a pack line with no approval does."""
    def off(*names):
        ids = frozenset(f"{catalogue.FORMULA}:{n}" for n in names)
        monkeypatch.setattr(catalogue, "switched_off", lambda: ids)
    return off


@pytest.mark.parametrize("off", [_some(2), _some(5)[2:]])
def test_a_switched_off_calculator_is_not_named_and_not_listed(switched, off):
    before = _names()
    switched(*off)
    assert _names() == [n for n in before if n not in off]
    table = catalogue.master_table()
    for name in off:
        assert f"{catalogue.FORMULA}:{name} |" not in table
    kept = next(n for n in before if n not in off)
    assert f"{catalogue.FORMULA}:{kept} |" in table


@pytest.mark.parametrize("off", [_some(2), _some(5)[2:]])
def test_a_call_on_a_switched_off_calculator_is_answered_that_it_is_off(switched, off):
    switched(*off)
    for name in off:
        assert tools.calculator_is_off(name) is True
        told = tools.unsupported_calculation(name)
        assert told == {"ok": False, "result": tools.switched_off_calculator(name)}
        assert told["result"]["status"] == "switched_off" and name in told["result"]["error"]
        assert tools.refusal_code(told) == "switched_off"
    on = next(s.name for s in formula_registry.all_specs() if s.name not in off)
    assert tools.calculator_is_off(on) is False and tools.unsupported_calculation(on) is None
    assert tools.refused_calculator(on) is None and tools.refusal_code(None) == "registered"


@pytest.mark.parametrize("name", ["no_such_calculator_here", "another_name_nothing_holds"])
def test_a_name_the_registry_does_not_hold_is_still_answered_as_before(name):
    told = tools.unsupported_calculation(name)
    assert told == {"ok": False, "result": tools.no_such_calculator(name)}
    assert tools.refused_calculator(name) == tools.no_such_calculator(name)
    assert tools.refusal_code(told) == tools.UNKNOWN_FORMULA
    assert tools.unsupported_calculation("  ") is None and tools.unsupported_calculation(None) is None


@pytest.mark.parametrize("off", [_some(2)[:1], _some(5)[3:4]])
def test_a_sheet_step_on_a_switched_off_calculator_does_not_run(switched, off):
    name = off[0]
    work = sheet.new_sheet("t1", "an ask")
    work, problems = sheet.apply_update(work, {"plan": [{"id": "s1", "entry": f"{sheet.FORMULA_ENTRY}:{name}", "inputs": {}}]})
    assert not problems
    switched(name)
    ran = sheet.run_step(work, "s1", "c1")
    step = next(s for s in ran["steps"] if s["id"] == "s1")
    assert step["status"] == "failed" and "switched off" in step["error"] and step["use"]
