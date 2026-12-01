"""A procedure states, as data in its hat's manifest, the registered
calculators whose use it governs (``formulas``). The catalogue links the two
entries from that data: the skill ``feeds`` each formula and the formula is
``fed_by`` the skill, as a model reads them through ``catalogue_lookup`` in
the driver loop. A procedure that states none links nothing; a name the
formula registry does not hold links nothing, raises nothing, and the pack
checker reports it."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import catalogue, kernel_packs, llm, loop


def _hats_with_procedures():
    from app.agents import catalog

    return [h for h in sorted(catalog.list_hats(), key=lambda h: h.discipline.value)
            if h.playbook and h.playbook.procedures]


def _registered(n):
    """Two different registered calculators (by registry name), first and last."""
    from app.lib import formula_registry

    names = sorted(s.name for s in formula_registry.all_specs())
    return [names[0], names[-1]][:n]


def _skill_id(hat, proc):
    return f"skill:{hat.discipline.value}.{proc.id}"


def _hats_stating(monkeypatch, stated):
    """Two real hats, each with only its first procedure, that procedure
    stating ``stated[i]`` as its formulas. Returns (hat, procedure) pairs."""
    from app.agents import catalog

    hats = _hats_with_procedures()
    assert len(hats) >= 2
    pairs = []
    for hat, names in zip((hats[0], hats[-1]), stated):
        proc = hat.playbook.procedures[0].model_copy(update={"formulas": list(names)})
        pairs.append((hat.model_copy(update={"playbook": hat.playbook.model_copy(
            update={"procedures": [proc]})}), proc))
    monkeypatch.setattr(catalog, "list_hats", lambda: [h for h, _ in pairs])
    return pairs


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="governs-probe", description="probe", system_prompt="", allowed_blocks=[])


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


def _looked_up(monkeypatch, ids):
    """The entries the model is handed when it calls the lookup with ``ids``,
    as the loop runs that call, by id."""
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
    return {e["id"]: e for e in json.loads(seen[1][-1]["content"])["entries"]}


@pytest.mark.parametrize("skill_first", [True, False])
def test_the_shipped_p4_and_its_calculator_name_each_other_through_the_loop(monkeypatch, _stream_through_call,
                                                                             skill_first):
    from app.agents import catalog

    [hat] = [h for h in catalog.list_hats()
             if h.playbook and any(p.formulas for p in h.playbook.procedures or [])]
    [proc] = [p for p in hat.playbook.procedures if p.formulas]
    skill = _skill_id(hat, proc)
    formulas = [f"formula:{n}" for n in proc.formulas]
    told = _looked_up(monkeypatch, [skill] + formulas if skill_first else formulas + [skill])
    assert told[skill]["feeds"] == sorted(formulas)
    for f in formulas:
        assert skill in told[f]["fed_by"]


@pytest.mark.parametrize("swap", [False, True])
def test_each_procedure_links_only_the_formulas_it_states(monkeypatch, _stream_through_call, swap):
    a, b = _registered(2)
    stated = [[b], [a]] if swap else [[a], [b]]
    pairs = _hats_stating(monkeypatch, stated)
    skills = [_skill_id(h, p) for h, p in pairs]
    told = _looked_up(monkeypatch, skills + [f"formula:{a}", f"formula:{b}"])
    for skill, names in zip(skills, stated):
        assert told[skill]["feeds"] == [f"formula:{n}" for n in names]
    for skill, names in zip(skills, stated):
        other = a if names == [b] else b
        assert skill in told[f"formula:{names[0]}"]["fed_by"]
        assert skill not in told[f"formula:{other}"]["fed_by"]


@pytest.mark.parametrize("pick", [0, 1])
def test_a_procedure_that_states_none_links_nothing(monkeypatch, _stream_through_call, pick):
    name = _registered(2)[pick]
    pairs = _hats_stating(monkeypatch, [[name], []])
    quiet = _skill_id(*pairs[1])
    told = _looked_up(monkeypatch, [quiet, f"formula:{name}"])
    assert told[quiet]["feeds"] == []
    assert quiet not in told[f"formula:{name}"]["fed_by"]
    assert _skill_id(*pairs[0]) in told[f"formula:{name}"]["fed_by"]


@pytest.mark.parametrize("unknown", ["zz_no_such_calculator", "formula:also_not_registered"])
def test_an_unregistered_name_links_nothing_and_does_not_raise(monkeypatch, _stream_through_call, unknown):
    known = _registered(1)[0]
    pairs = _hats_stating(monkeypatch, [[unknown, known], [unknown]])
    told = _looked_up(monkeypatch, [_skill_id(*pairs[0]), _skill_id(*pairs[1])])
    assert told[_skill_id(*pairs[0])]["feeds"] == [f"formula:{known}"]
    assert told[_skill_id(*pairs[1])]["feeds"] == []


def _procurement_pack_with(monkeypatch, stated):
    """The shipped procurement pack checked against hats whose procedure
    behind its skill line states ``stated``."""
    from app.agents import catalog

    pack = kernel_packs.load()["kernel:procurement"]
    [line] = pack["skills"]
    hats = []
    for hat in catalog.list_hats():
        if hat.playbook and hat.playbook.procedures:
            procs = [p.model_copy(update={"formulas": list(stated)}) if _skill_id(hat, p) == line["id"] else p
                     for p in hat.playbook.procedures]
            hat = hat.model_copy(update={"playbook": hat.playbook.model_copy(update={"procedures": procs})})
        hats.append(hat)
    monkeypatch.setattr(catalog, "list_hats", lambda: hats)
    return pack, line["id"]


@pytest.mark.parametrize("unknown", ["zz_no_such_calculator", "zz_another_missing"])
def test_the_pack_checker_names_a_governed_formula_the_registry_does_not_hold(monkeypatch, unknown):
    known = _registered(1)[0]
    pack, skill = _procurement_pack_with(monkeypatch, [known, unknown])
    found = kernel_packs.problems(pack)
    assert f"skills/{skill}: governs {unknown!r}, which is not a registered formula" in found
    assert not any(repr(known) in p for p in found)


@pytest.mark.parametrize("pick", [0, 1])
def test_the_pack_checker_is_quiet_when_every_governed_formula_is_registered(monkeypatch, pick):
    pack, _ = _procurement_pack_with(monkeypatch, [_registered(2)[pick]])
    assert not any("governs" in p for p in kernel_packs.problems(pack))


@pytest.mark.parametrize("pick", [0, 1])
def test_a_procedure_stating_no_formula_is_fingerprinted_as_before_the_field(monkeypatch, pick):
    # Stamped lines of procedures that state nothing stay current: the
    # procedure behind them carries no ``formulas`` key; one that states a
    # formula carries it.
    pairs = _hats_stating(monkeypatch, [[], [_registered(2)[pick]]])
    quiet = next(e for e in catalogue.entries() if e["id"] == _skill_id(*pairs[0]))
    stating = next(e for e in catalogue.entries() if e["id"] == _skill_id(*pairs[1]))
    assert "formulas" not in kernel_packs.procedure_behind(quiet)
    assert kernel_packs.procedure_behind(stating)["formulas"] == [_registered(2)[pick]]


# -- the builders, called directly -------------------------------------------------

def _bare(kind, key, feeds=()):
    return catalogue._entry(kind, key, feeds=list(feeds))


@pytest.mark.parametrize("names", [["f_one"], ["f_two", "f_one"]])
def test_link_skills_keeps_registered_formulas_and_links_back(names):
    formulas = [_bare("formula", n) for n in ("f_one", "f_two")]
    skill = _bare("skill", "hat.s1", [f"formula:{n}" for n in names] + ["formula:f_missing"])
    catalogue._link_skills(formulas + [skill])
    assert skill["feeds"] == sorted(f"formula:{n}" for n in names)
    assert formulas[1]["fed_by"] == (["skill:hat.s1"] if "f_two" in names else [])
    for f in formulas:
        assert f["fed_by"] == (["skill:hat.s1"] if f["id"] in skill["feeds"] else [])


@pytest.mark.parametrize("kind", ["tool", "knowledge"])
def test_link_skills_links_only_what_a_skill_states(kind):
    # Another kind's feeds are not this rule's: they are left as they are and
    # give the formula no fed_by.
    target = _bare("formula", "f_one")
    other = _bare(kind, "x", ["formula:f_one", "formula:f_missing"])
    catalogue._link_skills([target, other])
    assert target["fed_by"] == []
    assert other["feeds"] == ["formula:f_one", "formula:f_missing"]


@pytest.mark.parametrize("target_kind", ["skill", "tool"])
def test_link_skills_never_links_a_skill_to_a_non_formula(target_kind):
    target = _bare(target_kind, "t")
    skill = _bare("skill", "hat.s1", [f"{target_kind}:t"])
    catalogue._link_skills([target, skill])
    assert skill["feeds"] == [] and target["fed_by"] == []


@pytest.mark.parametrize("stated", [["a_calc"], ["b_calc", "a_calc"]])
def test_skill_entries_carry_the_formulas_the_procedure_states(monkeypatch, stated):
    pairs = _hats_stating(monkeypatch, [stated, []])
    by_id = {e["id"]: e for e in catalogue._skill_entries()}
    assert by_id[_skill_id(*pairs[0])]["feeds"] == [f"formula:{n}" for n in stated]
    assert by_id[_skill_id(*pairs[1])]["feeds"] == []
