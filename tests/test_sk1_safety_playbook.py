"""
S-K1 -- the safety hat's skill playbooks (S4 incident record, S5 job safety
analysis, S6 toolbox talk), imported through the loader #507 merged.

Two kinds of test:

* The safety block renders exactly the advisor's playbook text (every
  heading, purpose, refusal, step in order, output, done-when and credit
  line), so a dropped or reordered clause is red. The expected text lives
  here, in the test, never in product code.
* Hat-agnostic: a procedure step that names a calculator as
  ``construction_calc:<name>`` must name a registered formula that the hat
  allows and that every agent wearing the hat can reach through its
  ``construction`` block -- and that calculator asks for its inputs instead
  of computing when none are given (the binding rule "a number not given is
  UNKNOWN, never estimated"). This replaces the old step that sent the model
  to the uncertified free-form executor for a frequency rate.
"""
from __future__ import annotations

import re

import pytest

import app.lib.construction_formulas  # noqa: F401  (registers the formulas)
from app.agents import catalog
from app.agents.models import Discipline
from app.agents.procedures import render_procedures
from app.lib import formula_registry
from app.lib.construction_formulas import run_calculation

_CALC_REF = re.compile(r"\bconstruction_calc:([a-z0-9_]+)")

_CC_BY = "Attribution: CC BY 4.0 -- Constructelligence (https://creativecommons.org/licenses/by/4.0/)"

_RULES = (
    "Binding rules: records are contemporaneous and factual; a number not given "
    "is UNKNOWN, never estimated; acceptance criteria are quoted from the "
    "specification in the index or marked UNKNOWN; no individual is blamed in a "
    "record; reportable events are flagged for the statutory process first."
)

_EXPECTED = {
    "s4": "\n".join([
        "### s4. Incident record",
        "Purpose: a factual first record of an incident or near miss for the statutory and contractual processes.",
        "Refusals: assigning cause or fault; computing rates from incomplete hours; delaying the statutory flag.",
        "Steps:",
        "1. flag reportable classes first with the plan's citation or UNKNOWN",
        "2. chronology with times",
        "3. conditions as recorded",
        "4. immediate actions",
        "5. evidence preserved",
        "6. open questions for the investigation",
        "7. statistics (frequency rates) only from supplied hours, counts and base hours "
        "via construction_calc:case_rate_per_hours_worked, with the formula shown",
        "Output: the record, the reportable flag, the investigation questions.",
        "Done when: no cause is asserted, the reportable flag is explicit.",
    ]),
    "s5": "\n".join([
        "### s5. Job safety analysis from a task description",
        "Purpose: a step-by-step hazard analysis with controls in hierarchy order and stop-work triggers.",
        "Refusals: inventing exposure limits or distances; generic hazards unrelated to the described steps.",
        "Steps:",
        "1. break the task into steps",
        "2. hazards per step",
        "3. controls ordered eliminate, substitute, engineer, administer, protect",
        "4. a stop-work trigger per high-risk step",
        "5. permits and competencies required with citation or UNKNOWN",
        "Output: the step table, the stop-work list, the permits list.",
        "Done when: every control is tied to a step and ordered by hierarchy.",
        _CC_BY,
    ]),
    "s6": "\n".join([
        "### s6. Toolbox talk from a near miss",
        "Purpose: a five-minute talk built from a specific near miss, without naming individuals.",
        "Refusals: naming or implying a person; moralising; inventing statistics.",
        "Steps:",
        "1. what happened in three sentences",
        "2. why it matters for this crew's next task",
        "3. the one control everyone applies from today",
        "4. the question to ask the crew",
        "5. the sign-in block",
        "Output: the talk sheet with the sign-in block.",
        "Done when: no individual is identifiable, one control is named.",
        _CC_BY,
    ]),
}


def _safety():
    return catalog.get_hat(Discipline.SAFETY)


def _hats_with_procedures():
    return [h for h in catalog.list_hats() if h.playbook.procedures]


def _named_calculators(hat) -> list[str]:
    names: list[str] = []
    for proc in hat.playbook.procedures:
        for text in [proc.purpose, proc.refusals, *proc.steps]:
            names.extend(_CALC_REF.findall(text or ""))
    return names


def _agents_wearing(hat_id: str):
    from app.agents.runtime import load_agents

    return [a for a in load_agents().values() if hat_id in a.hats]


@pytest.mark.parametrize("hat", _hats_with_procedures(), ids=lambda h: h.id)
def test_binding_rules_render_once_before_the_first_procedure(hat):
    out = render_procedures(hat)
    rules = f"Binding rules: {hat.playbook.rules}"
    assert out.count(rules) == 1
    assert out.index(rules) < out.index("### ")


@pytest.mark.parametrize("key", ["rules", *sorted(_EXPECTED)])
def test_each_safety_block_renders_the_playbook_text_whole(key):
    out = render_procedures(_safety())
    block = _RULES if key == "rules" else _EXPECTED[key]
    assert block in out, f"{key} differs from the playbook text"
    # The block ends where the next one (or the prompt) begins: nothing extra
    # is appended to it.
    end = out.index(block) + len(block)
    assert out[end:end + 2] in ("", "\n\n")
    # Only the playbook's procedures ship on the safety hat.
    assert out.count("\n### ") == len(_EXPECTED)


@pytest.mark.parametrize("hat", _hats_with_procedures(), ids=lambda h: h.id)
def test_procedures_render_in_manifest_order(hat):
    out = render_procedures(hat)
    starts = [out.index(f"### {p.id}. {p.title}") for p in hat.playbook.procedures]
    assert starts == sorted(starts)
    if hat.id == _safety().id:
        assert [p.id for p in hat.playbook.procedures] == ["s4", "s5", "s6"]


@pytest.mark.parametrize("off, on", [("0", "1"), ("false", "true"), ("False", "yes")])
def test_safety_procedures_are_off_with_the_kill_switch(monkeypatch, off, on):
    monkeypatch.setenv("SKILL_PLAYBOOKS", off)
    assert render_procedures(_safety()) == ""
    monkeypatch.setenv("SKILL_PLAYBOOKS", on)
    assert "### s4. Incident record" in render_procedures(_safety())


def test_some_procedure_step_names_a_calculator():
    # Guards the hat-agnostic tests below from passing on an empty set.
    named = {n for h in _hats_with_procedures() for n in _named_calculators(h)}
    assert "case_rate_per_hours_worked" in named


def test_no_safety_step_sends_the_model_to_the_free_form_executor():
    for proc in _safety().playbook.procedures:
        for text in [proc.purpose, proc.refusals, *proc.steps]:
            assert "executor" not in text.lower(), f"{proc.id}: {text!r}"


@pytest.mark.parametrize("hat", _hats_with_procedures(), ids=lambda h: h.id)
def test_a_calculator_a_step_names_is_registered_and_allowed_by_the_hat(hat):
    for name in _named_calculators(hat):
        assert formula_registry.get(name) is not None, f"{hat.id}: {name} is not a registered formula"
        assert f"construction_calc:{name}" in hat.allowed_actions, f"{hat.id}: {name} not in allowed_actions"


@pytest.mark.parametrize("hat", _hats_with_procedures(), ids=lambda h: h.id)
def test_every_agent_wearing_the_hat_can_reach_the_named_calculator(hat):
    if not _named_calculators(hat):
        return
    agents = _agents_wearing(hat.id)
    assert agents, f"no agent wears {hat.id}"
    for agent in agents:
        assert "construction" in agent.allowed_blocks, f"{agent.name} wears {hat.id} without the construction block"


@pytest.mark.parametrize("hat", _hats_with_procedures(), ids=lambda h: h.id)
def test_a_named_calculator_asks_for_its_inputs_rather_than_computing(hat):
    for name in _named_calculators(hat):
        out = run_calculation(name, {})
        assert out["status"] == "needs_input", f"{name}: {out.get('status')}"
        assert "result" not in out


@pytest.mark.parametrize(
    "timesheets, cases, base, rate",
    [
        # Two timesheet totals summed, then the rate on the US base.
        ((130_000, 110_000), 3, 200_000, 2.5),
        # The same two figures on the ILO base give a different rate.
        ((130_000, 110_000), 3, 1_000_000, 12.5),
        # Different hours and cases on the ILO base.
        ((300_000, 200_000), 2, 1_000_000, 4.0),
    ],
)
def test_step_seven_chain_hours_total_to_rate_to_comparison(timesheets, cases, base, rate):
    (name,) = set(_named_calculators(_safety()))
    hours = sum(timesheets)
    out = run_calculation(name, {"cases": cases, "hours_worked": hours, "base_hours": base})
    assert out["status"] == "success"
    assert out["result"]["rate"] == pytest.approx(rate)
    # The working is shown with the base the user gave.
    assert f"{base:,}" in out["result"]["note"]
    # Comparison step: the same cases over twice the hours halve the rate.
    doubled = run_calculation(name, {"cases": cases, "hours_worked": 2 * hours, "base_hours": base})
    assert doubled["result"]["rate"] == pytest.approx(rate / 2)


@pytest.mark.parametrize(
    "params, missing",
    [
        ({"cases": 3, "hours_worked": 240_000}, "base_hours"),
        ({"cases": 2, "base_hours": 1_000_000}, "hours_worked"),
    ],
)
def test_step_seven_with_a_figure_not_given_asks_for_it(params, missing):
    (name,) = set(_named_calculators(_safety()))
    out = run_calculation(name, dict(params))
    assert out["status"] == "needs_input"
    assert missing in out["error"]
    assert "result" not in out
