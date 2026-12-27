"""The workflow tool is sent on every round of a turn, so it carries how a
workflow is run and the names that can be run, and no line of any workflow.
Each workflow is in the table of contents once; what it produces, when to use
it, what it needs and every input it is said to take (its card's, then every
Param its same-named registry tool declares: ``routes.card_inputs``) are its
catalogue entry as the lookup opens it.

What the owner's packs switch off is one switch for all of it: not among the
names and not in the table of contents.
"""
from __future__ import annotations

import json

import pytest

from app.agents.driver import catalogue, routes, tools
from tests.conftest import requires_construction_kit

HATS = [None, "design", "commercial", "planning"]


def _offered_tools(hat=None):
    from tests.test_driver_mode import _agent

    return tools.offered(_agent(), None, hat, [hat] if hat else ["design"])


def _workflow_tool(hat=None):
    return next(t for t in _offered_tools(hat) if t["function"]["name"] == routes.RUN_WORKFLOW)


def _offered():
    off = catalogue.switched_off()
    return [w for w in routes.catalogue() if f"{catalogue.WORKFLOW}:{w}" not in off]


def _opened(name):
    return catalogue.lookup([f"{catalogue.WORKFLOW}:{name}"])["entries"][0]


def _with_inputs(n):
    """The ``n``-th offered workflow that is said to take an input."""
    return [w for w in _offered() if routes.card_inputs(w)][n]


# --- the tool: how to run, and the names ------------------------------------------

@pytest.mark.parametrize("hat", HATS)
def test_the_tool_names_every_offered_workflow_and_holds_no_line_of_any(hat):
    tool = _workflow_tool(hat)
    said = tool["function"]["description"]
    assert tool["function"]["parameters"]["properties"]["workflow"]["enum"] == _offered()
    assert catalogue.LOOKUP in said and "table of contents" in said
    assert "goes to that calculator, not to a workflow" in said
    for name in _offered():
        assert routes._entry(name) not in said and f"- {name}:" not in said


@requires_construction_kit
@pytest.mark.parametrize("hat", HATS)
def test_the_tool_is_under_a_tenth_of_the_lines_it_carried(hat):
    """Every workflow (32 with the construction kit) once had its own line here."""
    lines = "\n".join(routes._entry(w) for w in routes.catalogue())
    assert len(json.dumps(_workflow_tool(hat))) * 10 < len(lines)


@pytest.mark.parametrize("workflows", [[], ()])
def test_no_workflow_offered_is_no_tool(workflows):
    assert routes.schema(workflows) is None


# --- the list: once, in the table of contents -------------------------------------

@pytest.mark.parametrize("pick", [0, -1])
def test_every_offered_workflow_is_in_the_table_of_contents_once(pick):
    table = catalogue.master_table().splitlines()
    names = _offered()
    for name in names:
        rows = [r for r in table if r.strip().startswith(f"{catalogue.WORKFLOW}:{name} |")]
        assert len(rows) == 1, name
    assert routes.display_name(names[pick])[:40] in next(
        r for r in table if r.strip().startswith(f"{catalogue.WORKFLOW}:{names[pick]} |"))


# --- the entry: its card and every input, as the lookup opens it ------------------

@pytest.mark.parametrize("half", [0, 1])
def test_an_opened_workflow_holds_its_card_and_every_input_in_order(half):
    names = _offered()[half::2]
    assert names
    stored = {e["id"]: e for e in catalogue.entries()}
    for name in names:
        entry, kept = _opened(name), stored[f"{catalogue.WORKFLOW}:{name}"]
        # What it produces, when to use it and what it needs: the entry's own
        # (the card's, or an approved hint's), unchanged by the opening.
        for field in ("for", "when_to_use", "needs"):
            assert entry.get(field) and entry[field] == kept[field], (name, field)
        told = routes.card_inputs(name)
        assert [i["name"] for i in entry["inputs"]] == list(told), name
        assert [i["label"] for i in entry["inputs"]] == list(told.values()), name


@pytest.mark.parametrize("least", [1, 2])
def test_the_inputs_a_card_leaves_out_are_on_the_opened_entry(least):
    """A same-named registry tool declares inputs the card does not list:
    the stored entry (what the packs are stamped against) leaves them out,
    the opened one carries them."""
    stored = {e["id"]: e for e in catalogue.entries()}
    added = [w for w in _offered()
             if len(stored[f"{catalogue.WORKFLOW}:{w}"]["inputs"]) < len(routes.card_inputs(w))]
    assert len(added) >= least
    for name in added:
        assert [i["name"] for i in _opened(name)["inputs"]] == list(routes.card_inputs(name)), name


@pytest.mark.parametrize("pick", [0, 1])
def test_an_entry_that_lists_every_input_is_returned_as_it_is(pick):
    name = _with_inputs(pick)
    whole = {"id": f"{catalogue.WORKFLOW}:{name}",
             "inputs": [{"name": k, "label": v} for k, v in routes.card_inputs(name).items()]}
    assert catalogue.with_inputs(whole) is whole
    bare = dict(whole, inputs=[])
    assert [i["name"] for i in catalogue.with_inputs(bare)["inputs"]] == list(routes.card_inputs(name))
    assert bare["inputs"] == []


@pytest.mark.parametrize("kind", [catalogue.FORMULA, "tool"])
def test_an_entry_of_another_kind_named_like_a_workflow_is_returned_as_it_is(kind):
    entry = {"id": f"{kind}:{_with_inputs(0)}", "inputs": []}
    assert catalogue.with_inputs(entry) is entry


@pytest.mark.parametrize("entry", [{"id": f"{catalogue.WORKFLOW}:", "inputs": []},
                                   {"id": "chain_one", "text": "a chain"}])
def test_an_entry_with_no_workflow_name_is_returned_as_it_is(entry):
    assert catalogue.with_inputs(entry) is entry


# --- the switch: one for the name and the table of contents -----------------------

@pytest.mark.parametrize("pick", [0, -1])
def test_a_switched_off_workflow_is_not_named_and_not_in_the_table_of_contents(monkeypatch, pick):
    name = _offered()[pick]
    off = frozenset({f"{catalogue.WORKFLOW}:{name}"})
    monkeypatch.setattr(catalogue, "switched_off", lambda: off)
    names = _workflow_tool()["function"]["parameters"]["properties"]["workflow"]["enum"]
    assert name not in names and len(names) == len(routes.catalogue()) - 1
    table = catalogue.master_table().splitlines()
    assert not any(r.strip().startswith(f"{catalogue.WORKFLOW}:{name} |") for r in table)
