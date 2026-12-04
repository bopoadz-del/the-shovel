"""Answer-exit assertion gate (app/agents/driver/assertion_gate.py): an
answer may name a registered formula/kernel only when this turn's own
calculator run or catalogue lookup backs the name; an unevidenced assertion
loses its sentence, is counted in the exit report, and emits a gate event.
Names are read from the registry itself; every message is synthetic."""
from __future__ import annotations

import json
import os

import pytest

from app.agents.driver import assertion_gate, loop
from app.core import jsonl_events
from app.lib import formula_registry


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


def _two_names():
    names = sorted(s.name for s in formula_registry.all_specs() if "_" in s.name)
    assert len(names) >= 2, "registry must hold at least two identifier-shaped names"
    return names[0], names[-1]


def _calc_evidence(name, status="success"):
    return {"role": "tool", "name": "construction_calc",
            "content": json.dumps({"ok": True, "result": {"status": status, "calculation": name}})}


def _catalogue_evidence(name):
    return {"role": "tool", "name": "catalogue_lookup",
            "content": json.dumps({"ok": True, "result": {"entries": [{"id": name}]}})}


def _events():
    path = jsonl_events.gate_events_path()
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.mark.parametrize("which", [0, 1])
def test_unevidenced_assertion_loses_its_sentence_and_emits_refuse(which):
    name = _two_names()[which]
    answer = f"The cover is adequate. I used {name} for this. Anything else?"
    out, removed = assertion_gate.enforce(answer, [])
    assert removed == [name]
    assert name not in out
    assert "The cover is adequate." in out
    assert "Anything else?" in out
    (event,) = [e for e in _events() if e["gate_id"] == assertion_gate.GATE_ID]
    assert event["decision"] == "refuse"
    assert event["reason_code"] == "no_same_turn_evidence"
    assert event["role"] == "answerer"


@pytest.mark.parametrize("which", [0, 1])
def test_calculator_success_is_same_turn_evidence_and_emits_allow(which):
    name = _two_names()[which]
    answer = f"I used {name} for this."
    out, removed = assertion_gate.enforce(answer, [_calc_evidence(name)])
    assert removed == []
    assert out == answer
    (event,) = [e for e in _events() if e["gate_id"] == assertion_gate.GATE_ID]
    assert event["decision"] == "allow"
    assert event["reason_code"] == "same_turn_evidence"


@pytest.mark.parametrize("which", [0, 1])
def test_catalogue_lookup_entry_is_same_turn_evidence(which):
    name = _two_names()[which]
    out, removed = assertion_gate.enforce(f"See {name}.", [_catalogue_evidence(name)])
    assert removed == []
    assert name in out


@pytest.mark.parametrize("status", ["needs_input", "error"])
def test_a_run_that_did_not_succeed_is_not_evidence(status):
    name = _two_names()[0]
    out, removed = assertion_gate.enforce(f"I used {name}.", [_calc_evidence(name, status=status)])
    assert removed == [name]
    assert name not in out


@pytest.mark.parametrize("first_idx", [0, 1])
def test_evidence_for_another_name_does_not_cover_this_one(first_idx):
    names = _two_names()
    first, second = names[first_idx], names[1 - first_idx]
    out, removed = assertion_gate.enforce(f"I used {first}.", [_calc_evidence(second)])
    assert removed == [first]
    assert first not in out


@pytest.mark.parametrize("which", [0, 1])
def test_a_name_inside_a_longer_word_is_not_an_assertion(which):
    name = _two_names()[which]
    answer = f"The field {name}_extra and prefix_{name} are untouched."
    out, removed = assertion_gate.enforce(answer, [])
    assert removed == []
    assert out == answer
    assert _events() == []


@pytest.mark.parametrize("answer", [
    "The slab is 150 mm thick and the cover is 40 mm.",
    "Two lifts are planned; the crane arrives on Tuesday.",
])
def test_no_registered_name_leaves_the_answer_untouched(answer):
    out, removed = assertion_gate.enforce(answer, [])
    assert out == answer
    assert removed == []
    assert _events() == []


@pytest.mark.parametrize("which", [0, 1])
def test_backticked_name_is_still_an_assertion(which):
    name = _two_names()[which]
    out, removed = assertion_gate.enforce(f"Computed with `{name}`.", [])
    assert removed == [name]
    assert name not in out


@pytest.mark.parametrize("evidenced_idx", [0, 1])
def test_only_the_offending_sentence_is_removed(evidenced_idx):
    names = _two_names()
    second, first = names[evidenced_idx], names[1 - evidenced_idx]
    answer = f"{second} gave the volume. I also used {first} here. The end."
    out, removed = assertion_gate.enforce(answer, [_calc_evidence(second)])
    assert removed == [first]
    assert f"{second} gave the volume." in out
    assert "The end." in out
    assert first not in out
    decisions = {e["decision"] for e in _events()}
    assert decisions == {"allow", "refuse"}


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_only_tool_messages_count_as_evidence(role):
    name = _two_names()[0]
    fake = {"role": role, "content": _calc_evidence(name)["content"]}
    out, removed = assertion_gate.enforce(f"I used {name}.", [fake])
    assert removed == [name]
    assert name not in out


@pytest.mark.parametrize("which", [0, 1])
def test_telemetry_failure_never_blocks_the_answer(monkeypatch, which):
    name = _two_names()[which]

    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(jsonl_events, "_append_jsonl", _boom)
    out, removed = assertion_gate.enforce(f"I used {name}.", [])
    assert removed == [name]
    assert name not in out


@pytest.mark.parametrize("which", [0, 1])
def test_exit_check_reports_removed_assertions_and_gates_model_text_only(which):
    name = _two_names()[which]
    msgs = [{"role": "user", "content": "how much?"}]
    out, _trail, report = loop.exit_check(f"The volume follows. I used {name}.", msgs)
    assert name not in out
    assert report["assertions_removed"] == [name]
    assert any(stage[0] == "assertion_gate" for stage in report["stages"])
    # The platform's own words (a rendered result) are the evidence itself:
    # never gated.
    out_p, _t, report_p = loop.exit_check(f"Computed with {name}.", msgs, platform=True)
    assert name in out_p or report_p["assertions_removed"] == []
    assert report_p["assertions_removed"] == []
