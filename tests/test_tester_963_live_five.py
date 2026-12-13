"""The Tester's five live findings on PR 963 (TESTER_963_live_44521d9), each
held here on two or more inputs. Every figure below is invented for the test
or is the pack's own example.

- D-a: a figure inside a machine name in a tool call (a rule id such as
  ``asphalt.compaction_trial_30m``) is part of the name, not a figure the
  call was given, so the tool's own figure is credited.
- D-b is held in tests/test_tester_963_manhours.py, with its own change.
- D-c: a step whose formula names the inputs it still needs is refused
  naming them by their labels, as the calculator path asks.
- D-d: "20 m2 a day" is a rate, as "20 m2 per day" is.
- D-e: a figure in working days is a figure: one no step returned is
  removed, one the step returned is shown.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents import citation_provenance as cp
from app.agents.base.formulas.construction_formulas_planning import parse_unit
from app.agents.driver import loop
from app.agents.driver import sheet as ws


def _sheet_turn(user, givens, plan):
    """The turn's messages as the catalogue path leaves them: the user's
    words, then the model's run_step call and the step's result with the
    sheet."""
    messages = [{"role": "user", "content": user}]
    work, problems = ws.apply_update(ws.new_sheet("t1", user), {"givens": givens, "plan": plan})
    assert problems == []
    work = ws.run_step(ws.mark_given(work, cp.given_check(messages)), "s1", "c1")
    step = ws._step(work, "s1")
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "run_step", "arguments": "{\"step\": \"s1\"}"}}]},
        {"role": "tool", "name": "run_step", "tool_call_id": "c1",
         "content": json.dumps({"ok": step.get("status") == "done", "step": step, "sheet": work})},
    ]
    return messages, work, step


# --- D-a: a figure inside a machine name is part of the name ---------------------

@pytest.mark.parametrize("name", ["asphalt.compaction_trial_30m", "formula:slab_depth_150mm",
                                  "earthworks.layer_300mm_max"])
def test_a_machine_name_holds_no_figure(name):
    found: list = []
    cp._json_quantities({"rule_id": name, "query": "trial length"}, found)
    assert found == []


@pytest.mark.parametrize("text,quantity", [("30 m", (30.0, "m")), ("a 150 mm slab", (150.0, "mm")),
                                           ("trial30m", (30.0, "m"))])
def test_a_figure_written_in_words_is_still_read(text, quantity):
    found: list = []
    cp._json_quantities({"query": text}, found)
    assert found == [quantity]


def _advisor_turn(args):
    from app.agents.runtime import Agent

    agent = Agent(name="t", description="t", system_prompt="t", allowed_blocks=[])
    call = {"function": {"name": "construction_advisor", "arguments": json.dumps(args)}}
    result = asyncio.run(agent._run_tool_call(call, project_id="p"))
    return [
        {"role": "user", "content": args["query"]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a1", "type": "function",
             "function": {"name": "construction_advisor", "arguments": json.dumps(args)}}]},
        {"role": "tool", "name": "construction_advisor", "tool_call_id": "a1",
         "content": json.dumps(result, default=str)},
    ]


@pytest.mark.parametrize("answer,kept", [("The trial section is at least 30 m long.", True),
                                         ("The trial section is at least 45 m long.", False)])
def test_the_advisors_figure_is_credited_when_the_call_names_its_rule_id(answer, kept, monkeypatch):
    import app.blocks as blocks
    from app.blocks.construction_advisor import ConstructionAdvisorBlock

    # The advisor is offered only where its block is installed; install it
    # here so the check does not depend on which domain kits the run loads.
    monkeypatch.setitem(blocks.BLOCK_REGISTRY, "construction_advisor", ConstructionAdvisorBlock)
    messages = _advisor_turn({"query": "How long should the asphalt compaction trial section be?",
                              "rule_id": "asphalt.compaction_trial_30m"})
    assert "30 m" in messages[-1]["content"]
    out, _trail, report = loop.exit_check(answer, messages)
    assert (answer in out) is kept
    assert report["figures_removed"] == ([] if kept else ["45 m"])


# --- D-c: the inputs a formula still needs are named -----------------------------

@pytest.mark.parametrize("people,months", [(50, 12), (30, 6)])
def test_a_step_short_of_project_rates_names_each_rate(people, months):
    s, problems = ws.apply_update(ws.new_sheet("t1", "q"), {"givens": [
        {"id": "g1", "value": people, "unit": "count"}, {"id": "g2", "value": months, "unit": "month"},
        {"id": "g3", "value": 1, "unit": "factor"}], "plan": [
        {"id": "s1", "entry": "formula:mobilization_cost_estimate", "output": "total_cost",
         "inputs": {"num_personnel": "g1", "duration_months": "g2", "remote_area_factor": "g3"}}]})
    assert problems == []
    step = ws._step(ws.run_step(s, "s1", "c1"), "s1")
    assert step["status"] == "failed"
    assert step["error"].startswith("project rates not given. ")
    for label in ("office cost per person per month", "camp set-up cost", "demobilisation cost"):
        assert label in step["error"]


# --- D-d: "a day" after a unit is "per day" --------------------------------------

@pytest.mark.parametrize("written,same_as", [("m2 a day", "m2/day"), ("t an hour", "t/hour"),
                                             ("m3 a week", "m3/week")])
def test_a_or_an_between_two_units_reads_as_per(written, same_as):
    assert parse_unit(written) == parse_unit(same_as)


@pytest.mark.parametrize("written", ["m2 a crew", "a day", "m2 an"])
def test_a_or_an_before_a_word_that_is_no_unit_is_not_a_rate(written):
    assert parse_unit(written) is None


@pytest.mark.parametrize("rate,quantity,unit,days", [(20, 200, "m2", 10), (25, 250, "m2", 10), (5, 40, "t", 8)])
def test_a_rate_written_a_day_backs_the_steps_crew_days(rate, quantity, unit, days):
    per = "an hour" if unit == "t" else "a day"
    rate_unit = f"{unit}/h" if unit == "t" else f"{unit}/d"
    messages, work, step = _sheet_turn(
        f"A crew does {rate} {unit} {per} on {quantity} {unit} at a day rate of 100, plant fraction 0. "
        "How many crew-days?",
        [{"id": "g1", "value": quantity, "unit": unit}, {"id": "g2", "value": rate, "unit": rate_unit},
         {"id": "g3", "value": 100, "unit": "currency/d"}, {"id": "g4", "value": 0, "unit": "ratio"}],
        [{"id": "s1", "entry": "formula:resource_line_cost", "output": "crew_days",
          "inputs": {"quantity": "g1", "daily_output": "g2", "day_rate": "g3", "plant_fraction_of_labour": "g4"}}])
    assert step["status"] == "done" and step["result"]["value"] == pytest.approx(days)
    assert all(g.get("checked") for g in work["givens"])
    answer = f"The line takes {days} days."
    out, _trail, report = loop.exit_check(answer, messages)
    assert out == answer and report["figures_removed"] == []


# --- D-e: a figure in working days is checked ------------------------------------

def _network(b_days):
    acts = [{"id": "A", "duration": 5}, {"id": "B", "duration": b_days, "predecessors": ["A"]},
            {"id": "C", "duration": 3, "predecessors": ["A"]}, {"id": "D", "duration": 4, "predecessors": ["B", "C"]}]
    return _sheet_turn(
        f"Four activities: A 5 days; B {b_days} days and C 3 days, each after A; D 4 days after B and C. "
        "How long is the network?", [],
        [{"id": "s1", "entry": "formula:cpm_network", "output": "project_duration",
          "inputs": {"activities": acts}}])


@pytest.mark.parametrize("b_days,duration", [(8, 17), (9, 18)])
def test_the_steps_working_days_are_shown(b_days, duration):
    messages, _work, step = _network(b_days)
    assert step["result"] == {"name": "project_duration", "value": float(duration), "unit": "working days"}
    answer = f"The network runs {duration} working days."
    out, _trail, report = loop.exit_check(answer, messages)
    assert out == answer and report["figures_removed"] == []


@pytest.mark.parametrize("b_days,wrong", [(8, 19), (9, 21)])
def test_working_days_no_step_returned_are_removed(b_days, wrong):
    messages, _work, _step = _network(b_days)
    out, _trail, report = loop.exit_check(f"The network runs {wrong} working days.", messages)
    assert f"{wrong} working days" not in out
    assert report["figures_removed"] == [f"{wrong} working days"]


@pytest.mark.parametrize("text,unit", [("19 working days", "working days"), ("4 calendar weeks", "calendar weeks"),
                                       ("12 working hours", "working hours")])
def test_a_qualified_time_unit_is_part_of_the_figure(text, unit):
    mentions = cp._figure_mentions(f"It runs {text}.")
    assert [m.group("post").strip() for m, _n in mentions] == [unit]
