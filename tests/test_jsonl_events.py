"""Direct tests for the JSONL event sinks (app/core/jsonl_events.py):
schema-validated atomic append, hash-only question storage, and the
never-raises contract. Every input is synthetic."""
from __future__ import annotations

import json
import os
from datetime import datetime

import pytest

from app.core import jsonl_events


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


def _lines(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_now_is_an_iso_utc_timestamp():
    parsed = datetime.fromisoformat(jsonl_events._now())
    assert parsed.tzinfo is not None


@pytest.mark.parametrize("missing_id,question", [
    ("syn_absent_alpha", "what is the alpha widget area?"),
    ("syn_absent_beta", "and the beta widget load?"),
])
def test_record_unsupported_formula_appends_one_schema_valid_line(missing_id, question):
    ok = jsonl_events.record_unsupported_formula(
        question=question, project_id="proj-syn", user_id="user-syn",
        missing_id=missing_id, model_version="syn-model-1")
    assert ok is True
    (record,) = _lines(jsonl_events.operator_queue_path())
    assert record["schema"] == "operator_queue/unsupported_formula/v1"
    assert record["kind"] == "unsupported_formula"
    assert record["missing_id"] == missing_id
    assert record["question_hash"] == jsonl_events.question_hash(question)
    assert question not in json.dumps(record)
    assert record["created_at"]


@pytest.mark.parametrize("bad_missing_id", ["", None])
def test_record_unsupported_formula_refuses_a_blank_missing_id(bad_missing_id):
    ok = jsonl_events.record_unsupported_formula(
        question="q", project_id=None, user_id=None, missing_id=bad_missing_id)
    assert ok is False
    assert _lines(jsonl_events.operator_queue_path()) == []


@pytest.mark.parametrize("gate_id,decision,reason", [
    ("plan_time_formula", "refuse", "unknown_formula"),
    ("plan_time_formula", "allow", "registered"),
])
def test_emit_gate_event_appends_one_schema_valid_line(gate_id, decision, reason):
    ok = jsonl_events.emit_gate_event(
        gate_id=gate_id, role="planner", decision=decision, reason_code=reason,
        model_version="syn-model-2", turn_id="syn-turn")
    assert ok is True
    (event,) = _lines(jsonl_events.gate_events_path())
    assert event["schema"] == "gate_event/v1"
    assert event["gate_id"] == gate_id and event["decision"] == decision
    assert event["reason_code"] == reason and event["turn_id"] == "syn-turn"
    assert event["created_at"]


@pytest.mark.parametrize("bad_gate_id", ["", None])
def test_emit_gate_event_refuses_a_blank_gate_id(bad_gate_id):
    ok = jsonl_events.emit_gate_event(
        gate_id=bad_gate_id, role="planner", decision="refuse", reason_code="x")
    assert ok is False
    assert _lines(jsonl_events.gate_events_path()) == []


@pytest.mark.parametrize("broken_dir", ["sink-blocked-one", "sink-blocked-two"])
def test_emit_never_raises_when_the_path_is_unwritable(_data_dir, broken_dir):
    blocker = _data_dir / broken_dir
    blocker.write_text("a file where the sink needs a directory", encoding="utf-8")
    os.environ["DATA_DIR"] = str(blocker)  # every sink path under it is unwritable
    assert jsonl_events.emit_gate_event(
        gate_id="g", role="planner", decision="refuse", reason_code="x") is False
    assert jsonl_events.record_unsupported_formula(
        question="q", project_id=None, user_id=None, missing_id="syn_x") is False


@pytest.mark.parametrize("gate_id,role", [("g-one", "planner"), ("g-two", "assertion_gate")])
def test_emit_validates_before_it_writes(_data_dir, gate_id, role):
    ok = jsonl_events._emit(jsonl_events.gate_events_path(), jsonl_events.GateEvent, {
        "schema": "gate_event/v1", "gate_id": gate_id, "role": role,
        "decision": "refuse", "reason_code": "r", "created_at": jsonl_events._now(),
    })
    assert ok is True
    bad = jsonl_events._emit(jsonl_events.gate_events_path(), jsonl_events.GateEvent, {
        "schema": "gate_event/v1", "gate_id": gate_id, "role": role,
    })
    assert bad is False
    assert len(_lines(jsonl_events.gate_events_path())) == 1
