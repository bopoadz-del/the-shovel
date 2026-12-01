"""The hat the model wears on the driver path carries that hat's own rules:
its guidance, binding rules, procedures (the same render_procedures the
hatted agents' prompts use) and its flows as the manifest states them.
Hats are picked by what their manifests hold, never by name."""
from __future__ import annotations

import pytest

from app.agents import catalog, procedures
from app.agents.driver import context as ctx

_HATS = sorted(catalog.list_hats(), key=lambda h: h.discipline.value)
_WITH_PROCS = [h for h in _HATS if h.playbook.procedures]
_WITH_FLOWS = [h for h in _HATS if h.playbook.flows]
_BARE = [h for h in _HATS if not h.playbook.procedures and not h.playbook.flows
         and (h.system_prompt_guidance or "").strip()]


def _hat_part(discipline: str) -> str:
    content = ctx.system_message(None, None, discipline)["content"]
    start = content.index(f"You are wearing the {discipline} hat.")
    return content[start:content.index("No project is open", start)]


def _in_order(text: str, items) -> bool:
    pos = 0
    for item in items:
        pos = text.find(item, pos)
        if pos < 0:
            return False
        pos += len(item)
    return True


def test_catalogue_has_two_hats_of_each_kind():
    assert len(_WITH_PROCS) >= 2 and len(_WITH_FLOWS) >= 2 and _BARE


@pytest.mark.parametrize("hat", _WITH_PROCS[:2], ids=lambda h: h.discipline.value)
def test_procedures_and_binding_rules_reach_the_driver(hat, monkeypatch):
    monkeypatch.delenv("SKILL_PLAYBOOKS", raising=False)
    part = _hat_part(hat.discipline.value)
    assert (hat.system_prompt_guidance or "").strip() in part
    assert hat.playbook.rules and f"Binding rules: {hat.playbook.rules}" in part
    for proc in hat.playbook.procedures:
        assert _in_order(part, [f"### {proc.id}. {proc.title}", *proc.steps, proc.done_when])


@pytest.mark.parametrize("hat", _WITH_FLOWS[:2], ids=lambda h: h.discipline.value)
def test_flows_reach_the_driver_in_their_own_order(hat):
    part = _hat_part(hat.discipline.value)
    assert "## Flows" in part
    for flow in hat.playbook.flows:
        assert _in_order(part, [f"### {flow.id}. {flow.description}",
                                *[f"{i + 1}. {s}" for i, s in enumerate(flow.steps)]])


def test_another_hats_rules_are_not_shown():
    a, b = _WITH_PROCS[0], _WITH_PROCS[1]
    part = _hat_part(a.discipline.value)
    assert all(f"### {p.id}. {p.title}" not in part for p in b.playbook.procedures)


def _stripped(hat):
    bare = hat.model_copy(deep=True)
    bare.playbook.procedures, bare.playbook.flows, bare.playbook.rules = [], None, None
    return bare


@pytest.mark.parametrize("hat", [_BARE[0], _stripped(_WITH_PROCS[0])], ids=["bare", "stripped"])
def test_hat_with_no_playbook_gets_its_guidance_only(hat, monkeypatch):
    d = hat.discipline.value
    monkeypatch.setattr(ctx, "_hat", lambda discipline: hat if discipline == d else None)
    part = _hat_part(d)
    assert "## Procedures" not in part and "## Flows" not in part
    assert part.strip() == f"You are wearing the {d} hat.\n{hat.system_prompt_guidance.strip()}"
    assert ctx.hat_guidance(d) == hat.system_prompt_guidance


@pytest.mark.parametrize("hat", _WITH_FLOWS[:2], ids=lambda h: h.discipline.value)
def test_render_flows_states_each_flow_as_the_manifest_does(hat):
    text = procedures.render_flows(hat)
    assert text.startswith("\n\n## Flows\n\n")
    for flow in hat.playbook.flows:
        block = "\n".join([f"### {flow.id}. {flow.description}",
                           *[f"{i + 1}. {s}" for i, s in enumerate(flow.steps)]])
        assert block in text
    assert procedures.render_flows(_stripped(hat)) == "" and procedures.render_flows(None) == ""


@pytest.mark.parametrize("hat", _WITH_PROCS[:2], ids=lambda h: h.discipline.value)
def test_switch_off_drops_procedures_as_on_the_old_path(hat, monkeypatch):
    monkeypatch.setenv("SKILL_PLAYBOOKS", "0")
    part = _hat_part(hat.discipline.value)
    assert "## Procedures" not in part and "Binding rules:" not in part
    assert all(f"### {p.id}. {p.title}" not in part for p in hat.playbook.procedures)
    assert (hat.system_prompt_guidance or "").strip() in part


@pytest.mark.parametrize("hat", [None, "no-such-discipline"])
def test_no_hat_and_unknown_hat_carry_no_rules(hat):
    if hat:
        assert ctx.hat_rules(hat) == "" and ctx.hat_guidance(hat) is None
    content = ctx.system_message(None, None, hat)["content"]
    assert "You are wearing" not in content and "## Procedures" not in content
