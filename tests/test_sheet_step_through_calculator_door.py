"""A working-sheet step runs through the calculator door (run_calculation):
the step is that door's envelope mapped onto the sheet, and the success
envelope states the inputs the calculator ran on."""
from __future__ import annotations

import pytest

from app.agents.driver import sheet as ws
from app.lib import construction_formulas


def _one_step(inputs, entry="formula:excavation_volume", output="bank_volume_m3"):
    work, problems = ws.apply_update(ws.new_sheet("t1", "q"), {
        "givens": [{"id": "g1", "value": 40, "unit": "m"}],
        "plan": [{"id": "s1", "entry": entry, "output": output, "inputs": inputs}]})
    assert problems == []
    return work


def _ran(monkeypatch, envelope):
    calls = []

    def door(name, params=None):
        calls.append((name, dict(params or {})))
        return envelope

    monkeypatch.setattr(construction_formulas, "run_calculation", door)
    out = ws.run_step(_one_step({"length_m": "g1", "width_m": "2 m", "depth_m": "1 m"}), "s1", "c1")
    return out["steps"][0], calls


@pytest.mark.parametrize("value", [3.5, 12.0])
def test_a_step_is_the_doors_result_and_keeps_the_inputs_the_door_ran_on(monkeypatch, value):
    env = {"status": "success", "calculation": "excavation_volume",
           "result": {"bank_volume_m3": value}, "inputs": {"length_m": value, "width_m": 1.0}}
    step, calls = _ran(monkeypatch, env)
    assert [c[0] for c in calls] == ["excavation_volume"]
    assert step["status"] == "done" and step["result"]["value"] == value
    assert step["inputs"] == {"length_m": value, "width_m": 1.0}


@pytest.mark.parametrize("missing,label", [(["depth_m"], "depth"), (["width_m"], "width")])
def test_an_absent_input_the_door_asks_for_leaves_the_step_waiting_with_its_label(monkeypatch, missing, label):
    env = {"status": "needs_input", "needs_input": True, "calculation": "excavation_volume",
           "error": "x", "missing": missing}
    step, _ = _ran(monkeypatch, env)
    assert step["status"] == "waiting_input" and "result" not in step
    assert len(step["needs"]) == 1 and label in step["needs"][0].lower()
    assert missing[0] not in step["needs"]          # the label, not the key


@pytest.mark.parametrize("status", ["error", "needs_input"])
def test_a_refused_value_fails_the_step_with_its_label_and_reason_never_waits(monkeypatch, status):
    env = {"status": status, "needs_input": True, "calculation": "excavation_volume", "error": "q",
           "rejected": [{"parameter": "depth_m", "label": "Depth", "reason": "below 0"}],
           "missing": ["width_m"]}
    step, _ = _ran(monkeypatch, env)
    assert step["status"] == "failed" and step["error"] == "Depth: below 0"


@pytest.mark.parametrize("env,error", [
    ({"status": "error", "error": "excavation_volume failed: boom", "raised": True},
     "excavation_volume failed: boom"),
    ({"status": "error", "error": "Unknown calculation 'x'."}, "Unknown calculation 'x'."),
    ({"status": "needs_input", "missing": []}, "excavation_volume did not run"),
    ({"status": "error", "missing": ["depth_m"], "error": "bad"}, "bad"),
])
def test_any_other_unrun_envelope_fails_the_step_with_the_doors_words(monkeypatch, env, error):
    step, _ = _ran(monkeypatch, env)
    assert step["status"] == "failed" and step["error"] == error and "result" not in step


@pytest.mark.parametrize("value", ["x", None])
def test_a_success_whose_output_is_not_a_number_fails_the_step(monkeypatch, value):
    env = {"status": "success", "result": {"bank_volume_m3": value}, "inputs": {}}
    step, _ = _ran(monkeypatch, env)
    assert step["status"] == "failed" and "not a number" in step["error"]


@pytest.mark.parametrize("rows,expected", [
    ([{"parameter": "bulking_factor", "value": 1.25}], ["bulking_factor"]),
    ([{"parameter": "bulking_factor", "value": 1.3}, {"parameter": "x", "value": 1}], ["bulking_factor"]),
    ([{"parameter": "not_an_input", "value": 3}], []),
    ([], []),
    (None, []),
    ("bulking_factor", []),
])
def test_defaults_the_door_reports_travel_with_the_step(monkeypatch, rows, expected):
    env = {"status": "success", "result": {"bank_volume_m3": 9.0, "defaults_used": rows}, "inputs": {}}
    step, _ = _ran(monkeypatch, env)
    assert [r["parameter"] for r in step.get("defaults_used") or []] == expected


@pytest.mark.parametrize("dims_mm", [(2000, 2500, 3000), (12000, 4000, 1500)])
def test_the_doors_success_envelope_states_the_inputs_it_ran_on(dims_mm):
    keys = ("length_m", "width_m", "depth_m")
    env = construction_formulas.run_calculation(
        "excavation_volume", {k: f"{v} mm" for k, v in zip(keys, dims_mm)})
    assert env["status"] == "success", env
    assert [env["inputs"][k] for k in keys] == pytest.approx([v / 1000 for v in dims_mm])


@pytest.mark.parametrize("params", [{"length_m": 4}, {}])
def test_an_unrun_envelope_states_no_inputs(params):
    env = construction_formulas.run_calculation("excavation_volume", params)
    assert env["status"] != "success" and "inputs" not in env


@pytest.mark.parametrize("params", [5, "abc", 3.5])
def test_params_that_are_not_keyword_arguments_are_refused_by_the_door(params):
    env = construction_formulas.run_calculation("excavation_volume", params)
    assert env == {"status": "error", "error": "params must be an object of keyword arguments."}
