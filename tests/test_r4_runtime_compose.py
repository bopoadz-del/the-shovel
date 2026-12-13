"""The concrete-volume line the runtime writes, and the guard that keeps it off
answers to asks that are not a concrete volume."""
import json

import pytest

from app.agents.runtime import _format_construction_calc, _graft_composed_concrete_volume
from app.lib import construction_formulas
from app.lib.construction_formulas_quantities import compose_concrete_volume_from_ask

# 12 m x 6 m x 0.25 m = 18 m3 net; + 5 percent = 18 x 1.05 = 18.9 m3.
_SLAB = {"volume_m3": 18.9, "net_volume_m3": 18.0, "waste_percent": 5}


@pytest.mark.parametrize("payload, line", [
    ({"calculation": "concrete_volume", "result": _SLAB},
     "Concrete volume including documented 5% waste: 18.9 m³ (net 18 × 1.05)."),
    ({"volume_m3": 12.5}, "Concrete volume: 12.5 m³."),
    ({"calculation": "concrete_volume",
      "result": {"volume_m3": 18.0, "net_volume_m3": 18.0, "waste_not_given": True}},
     "Concrete volume: 18 m³ net (no waste percent was given, and none is assumed)."),
    ({"calculation": "excavation_volume", "result": {"volume_m3": 144}}, ""),
])
def test_format_construction_calc_writes_the_volume_line(payload, line):
    assert _format_construction_calc(payload) == line


@pytest.mark.parametrize("ask, answer", [
    ("What are the delay damages for 30 days late?",
     "Delay damages are 30 days at the daily rate in the Contract Data."),
    ("How many crews for 5000 m2 of plaster in 40 days?",
     "Seven crews of two finish 5000 m2 in 36 days."),
])
def test_graft_leaves_an_answer_to_another_ask_alone(ask, answer):
    # A concrete-volume tool result from earlier in the turn is no reason to
    # put a concrete line on an answer to a question that is not one.
    tool = {"role": "tool", "content": json.dumps({"calculation": "concrete_volume", "result": _SLAB})}
    messages = [{"role": "user", "content": ask}, tool]
    assert _graft_composed_concrete_volume(answer, messages) == answer
    assert messages == [{"role": "user", "content": ask}, tool]


@pytest.mark.parametrize("ask, answer", [
    ("Volume of a 12 m x 6 m x 0.25 m concrete slab with 5% waste", "Here is the slab."),
    ("Raft 12 m x 6 m x 0.25 m, add 5% waste: how much concrete?", "Working on it."),
])
def test_graft_puts_the_composed_line_on_a_concrete_ask(ask, answer):
    out = _graft_composed_concrete_volume(answer, [{"role": "user", "content": ask}])
    assert out == ("Concrete volume including documented 5% waste: 18.9 m³ (net 18 × 1.05).\n\n"
                   + answer)


@pytest.mark.parametrize("ask", [
    "Excavation of a 12 m x 6 m x 2 m pit",
    "Volume of a 12 m x 6 m x 0.25 m pour with 5% waste",
])
def test_compose_runs_no_calculator_for_an_ask_that_is_not_a_concrete_one(ask, monkeypatch):
    calls = []
    real = construction_formulas.run_calculation

    def spy(name, params=None):
        calls.append((name, params))
        return real(name, params)

    monkeypatch.setattr(construction_formulas, "run_calculation", spy)
    assert compose_concrete_volume_from_ask(ask) is None
    assert calls == []
