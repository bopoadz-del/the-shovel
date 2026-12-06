"""Every door the model-led path declares completes a round trip through
the product loop: a scripted model asks for it by name, the loop runs it, and
its result comes back to the model as the tool message of that call.

No model is called. This is the build-time half of the door rule: a tool,
workflow or calculator that is declared to the model and cannot be reached
fails here. Whether a real model CHOOSES a door is behaviour, measured on a
deploy from the trace, never here.

A calculator whose catalogue file carries a worked example is also run on
that example and must give the example's figures. A calculator without one
is only shown to be reached; ``test_count_of_calculators_never_run`` keeps
that number from growing unseen.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import catalogue_files, context, llm, loop, routes
from app.agents.driver import tools as driver_tools
from app.agents.runtime import Agent
from app.lib import formula_registry

#: Calculators with no runnable example in their catalogue file on the day
#: this test was written. The number may only go down.
NEVER_RUN_CEILING = 99


def _agent():
    return Agent(name="door-probe", description="probe", system_prompt="", allowed_blocks=[])


def _declared_tools():
    disciplines = [h["discipline"] for h in context.hats()]
    return sorted(t["function"]["name"] for t in driver_tools.offered(_agent(), "synthetic-proj", None, disciplines))


def _workflows():
    return sorted(routes.catalogue())


def _calculators():
    return sorted(s.name for s in formula_registry.all_specs())


def _examples():
    """(calculator name, the call its file names, the example's outputs) for
    every formula file with a runnable example."""
    out = []
    for entry_id, doc in sorted(catalogue_files.load().items()):
        example = doc["hints"].get("example") or {}
        if doc["kind"] == "formula" and example.get("inputs"):
            out.append((entry_id, catalogue_files.call_for(doc, example["inputs"]), example["outputs"]))
    return out


def _round_trip(monkeypatch, name, arguments):
    """One scripted turn: the model asks for ``name`` once, then answers.
    Returns the tool messages the model was handed back on its next round."""
    replies = [{"content": "", "tool_calls": [{"id": "door-1", "type": "function",
                                               "function": {"name": name, "arguments": json.dumps(arguments)}}]},
               {"content": "Done."}]
    seen = []

    async def scripted(agent, messages, offered, model="", timeout=120.0):
        seen.append(messages)
        yield "done", {"status": "success", "message": replies.pop(0) if replies else {"content": "Done."}}

    async def no_model(*args, **kwargs):
        return "scripted"

    monkeypatch.setattr(llm, "stream", scripted)
    # A workflow may write its text with a model call of its own: scripted too.
    from app.core import llm_client
    monkeypatch.setattr(llm_client, "complete", no_model)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="probe", project_id="synthetic-proj")]

    asyncio.run(go())
    assert len(seen) >= 2, f"{name}: the model was not given a second round"
    return [m for m in seen[1] if m.get("role") == "tool" and m.get("tool_call_id") == "door-1"]


def _reached(back, name):
    assert len(back) == 1, f"{name}: no tool message came back for the call"
    text = back[0]["content"]
    assert text.strip(), name
    assert "Unknown block" not in text, f"{name}: declared to the model but not runnable: {text[:200]}"
    return text


def test_there_are_doors_of_every_kind():
    assert len(_declared_tools()) >= 2 and len(_workflows()) >= 2 and len(_calculators()) >= 2


@pytest.mark.parametrize("name", ["no_such_door_one", "no_such_door_two"])
def test_an_undeclared_name_is_refused_as_unknown(monkeypatch, name):
    back = _round_trip(monkeypatch, name, {})
    assert len(back) == 1 and "Unknown block" in back[0]["content"]


@pytest.mark.parametrize("name", _declared_tools())
def test_every_declared_tool_round_trips(monkeypatch, name):
    _reached(_round_trip(monkeypatch, name, {}), name)


@pytest.mark.parametrize("name", _workflows())
def test_every_workflow_round_trips(monkeypatch, name):
    text = _reached(_round_trip(monkeypatch, "run_workflow", {"workflow": name, "inputs": {}}), name)
    assert name in text


@pytest.mark.parametrize("name", _calculators())
def test_every_calculator_is_reached_by_name(monkeypatch, name):
    spec = formula_registry.get(name)
    text = _reached(_round_trip(monkeypatch, "construction_calc", {"calculation": name, "params": {}}), name)
    assert spec.display_name in text, f"{name}: the reply is not this calculator's: {text[:200]}"


@pytest.mark.parametrize("entry_id,call,outputs", _examples(), ids=[e[0] for e in _examples()])
def test_a_calculator_with_an_example_gives_the_examples_figures(monkeypatch, entry_id, call, outputs):
    text = _reached(_round_trip(monkeypatch, call["tool"], call["arguments"]), entry_id)
    for key, value in outputs.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        shown = (str(int(value)) if float(value).is_integer() else repr(float(value))) if number else str(value)
        assert shown in text.replace(",", ""), f"{entry_id}: {key} = {shown} not in the reply: {text[:300]}"


def test_count_of_calculators_never_run():
    never = len(_calculators()) - len(_examples())
    assert never <= NEVER_RUN_CEILING, f"{never} calculators have no runnable example; the ceiling is {NEVER_RUN_CEILING}"
