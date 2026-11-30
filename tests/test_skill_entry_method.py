"""A skill entry carries its procedure's method -- the steps, when it is
done, and the hat's binding rules -- as the manifest holds them, and a model
that looks the skill up through the driver loop receives them whole."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import catalogue, llm, loop


def _hats_with_procedures():
    from app.agents import catalog

    return [h for h in sorted(catalog.list_hats(), key=lambda h: h.discipline.value)
            if h.playbook and h.playbook.procedures]


def _two_hats():
    """One real procedure of two different hats: the first hat's first
    procedure and the last hat's last one."""
    hats = _hats_with_procedures()
    assert len(hats) >= 2
    return [(hats[0], hats[0].playbook.procedures[0]), (hats[-1], hats[-1].playbook.procedures[-1])]


def _skill_id(hat, proc):
    return f"skill:{hat.discipline.value}.{proc.id}"


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="skill-method-probe", description="probe", system_prompt="", allowed_blocks=[])


@pytest.fixture
def _stream_through_call(monkeypatch):
    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            if text:
                yield "content", text
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)


def _looked_up_through_the_loop(monkeypatch, ids):
    """What the model is handed when it calls the lookup with ``ids``, as
    the loop runs that call."""
    seen = []
    replies = [{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": catalogue.LOOKUP, "arguments": json.dumps({"ids": ids})}}]},
        {"content": "Read it."}]

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="How is this done?")]
    asyncio.run(go())
    assert len(seen) == 2
    return json.loads(seen[1][-1]["content"])


@pytest.mark.parametrize("reverse", [False, True])
def test_a_looked_up_skill_hands_the_model_its_steps_done_when_and_rules(monkeypatch, _stream_through_call,
                                                                          reverse):
    pairs = _two_hats()[::-1] if reverse else _two_hats()
    assert pairs[0][0].discipline != pairs[1][0].discipline
    told = _looked_up_through_the_loop(monkeypatch, [_skill_id(h, p) for h, p in pairs])
    assert [e["id"] for e in told["entries"]] == [_skill_id(h, p) for h, p in pairs]
    for (hat, proc), entry in zip(pairs, told["entries"]):
        # The manifest's own steps, every one, in its order, word for word.
        assert entry["steps"] == list(proc.steps) and entry["steps"]
        assert entry["done_when"] == proc.done_when.strip() and entry["done_when"]
        assert entry["rules"] == hat.playbook.rules.strip() and entry["rules"]
    # Two hats, two different sets of binding rules.
    assert told["entries"][0]["rules"] != told["entries"][1]["rules"]


@pytest.mark.parametrize("pick", [0, -1])
def test_the_index_line_of_a_skill_does_not_grow_with_its_method(pick):
    hat, proc = _two_hats()[pick]
    entry = next(e for e in catalogue.entries() if e["id"] == _skill_id(hat, proc))
    line = catalogue.index_line(entry)
    assert line == " | ".join((entry["id"], "skill", catalogue._one_line(entry["name"], 80), entry["for"]))
    assert all(step not in line for step in proc.steps)
    assert proc.done_when.strip() not in line


def _one_hat(monkeypatch, playbook):
    """The hats are one real hat with ``playbook`` in place of its own."""
    from app.agents import catalog

    hat = _hats_with_procedures()[0].model_copy(update={"playbook": playbook})
    monkeypatch.setattr(catalog, "list_hats", lambda: [hat])
    return hat


@pytest.mark.parametrize("procedures", ["no playbook", None, []])
def test_a_hat_without_a_playbook_gives_no_skill_entry(monkeypatch, procedures):
    real = _hats_with_procedures()[0].playbook
    _one_hat(monkeypatch, None if procedures == "no playbook" else real.model_copy(update={"procedures": procedures}))
    assert catalogue._skill_entries() == []


@pytest.mark.parametrize("rules,want", [(None, ""), ("  Bind every step.  ", "Bind every step.")])
def test_a_procedure_with_no_steps_gives_an_empty_method_not_a_raise(monkeypatch, rules, want):
    real = _hats_with_procedures()[0].playbook
    proc = real.procedures[0].model_copy(update={"steps": [], "done_when": "  "})
    _one_hat(monkeypatch, real.model_copy(update={"procedures": [proc], "rules": rules}))
    [entry] = catalogue._skill_entries()
    assert (entry["steps"], entry["done_when"], entry["rules"]) == ([], "", want)


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_playbook_switch_does_not_empty_a_looked_up_entry(monkeypatch, _stream_through_call, switch):
    """``SKILL_PLAYBOOKS`` switches the old prompt block (procedures.py); the
    entry is read only when the model looks it up, so it holds the method
    with the switch on or off."""
    monkeypatch.setenv("SKILL_PLAYBOOKS", switch)
    hat, proc = _two_hats()[-1]
    [entry] = _looked_up_through_the_loop(monkeypatch, [_skill_id(hat, proc)])["entries"]
    assert entry["steps"] == list(proc.steps)
    assert entry["rules"] == hat.playbook.rules.strip()


def test_the_largest_skill_entry_fits_one_lookup():
    sizes = [len(json.dumps(e, default=str)) for e in catalogue.entries() if e["kind"] == "skill"]
    assert sizes and max(sizes) <= catalogue.LOOKUP_CHARS
