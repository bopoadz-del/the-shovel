"""The trace record becomes a real, exportable training row (S100).

Three things are tested, each through its real entry: the full turn kept beside
the masked ``rounds`` (built in the driver's turn loop), the stamp door a tester
run or a user uses (``trace_store.stamp``, persisted), and the one export
(``trace_store.export_rows``) that writes provider-neutral rows and refuses a
gated-out record, naming the gate. Every project, figure and answer is invented
for the test; the model is scripted.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json

import pytest

from app.agents.driver import llm, loop, trace_record, trace_store
from tests.lane5_core_support import install_driver_stream


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DRIVER_MODE", raising=False)
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    yield
    trace_store.forget_held()


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="sheet-probe", description="probe", system_prompt="", allowed_blocks=[])


def _call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _scripted(monkeypatch, replies):
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append({"messages": [dict(m) for m in messages],
                     "tools": [t["function"]["name"] for t in offered]})
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)
    return seen


def _run(**kw):
    async def go():
        return [e async for e in loop.stream(_agent(), **kw)]
    return asyncio.run(go())


def _today():
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


def _assistant_calls(full):
    """The assistant messages of a full turn that carried tool calls, in order."""
    return [m for m in full["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]


# --- part 1: the full turn kept beside the masked rounds --------------------

@pytest.mark.parametrize("total,area,shown", [(2059200, 3000, "686.4"), (450000, 1200, "375")])
def test_the_full_turn_holds_the_system_tools_real_calls_and_answer(monkeypatch, total, area, shown):
    """Through the real loop: the record's ``full`` field holds the system
    message (by its hash, kept once in the store), the tools offered, every
    message in order with the model's real tool arguments, and the final
    answer last. The masked ``rounds`` stay masked -- the two forms differ."""
    givens = [{"id": "g1", "what": "total", "value": total, "unit": "currency", "source": "user"},
              {"id": "g2", "what": "area", "value": area, "unit": "m2", "source": "user"}]
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("sheet_update", {
            "givens": givens,
            "plan": [{"id": "s1", "entry": "formula:arithmetic_step",
                      "inputs": {"operator": "divide", "a": "g1", "b": "g2"}}]}, "c1")]},
        {"content": "", "tool_calls": [_call("run_step", {"step": "s1"}, "c2")]},
        {"content": f"The rate is {shown} currency/m2."},
    ])
    events = _run(user_message="what is the rate", conversation_id="ws-tr1-1", project_id=None,
                  sheet_mode=True)
    row = trace_store.records(_today(), "ws-tr1-1")[0]
    full = row["full"]

    # The system message: a hash reference, resolved from the store to the
    # exact message the model was handed (the first message of the last round).
    assert full["messages"][0] == {"role": "system", "ref": full["system"]}
    system_text = seen[-1]["messages"][0]["content"]
    assert trace_record.system_digest(system_text) == full["system"]
    assert trace_store.get_system(full["system"]) == system_text

    # The tools offered this turn, by name, include the sheet tools.
    names = {(t.get("function") or {}).get("name") for t in full["tools"]}
    assert {"sheet_update", "run_step"} <= names

    # Every message in order: the user question, then the model's real calls.
    assert {"role": "user", "content": "what is the rate"} in full["messages"]
    calls = _assistant_calls(full)
    assert calls[0]["tool_calls"] == [{"tool": "sheet_update", "args": {
        "givens": givens,
        "plan": [{"id": "s1", "entry": "formula:arithmetic_step",
                  "inputs": {"operator": "divide", "a": "g1", "b": "g2"}}]}}]
    assert calls[1]["tool_calls"] == [{"tool": "run_step", "args": {"step": "s1"}}]
    # The final answer is the closing message.
    assert full["messages"][-1] == {"role": "assistant", "content": f"The rate is {shown} currency/m2."}

    # The masked form still masks: the sheet_update text/list arguments are not
    # carried, and run_step's step value is "text", never "s1".
    masked_first = row["rounds"][0]["calls"][0]
    assert masked_first["tool"] == "sheet_update" and "givens" not in masked_first["args"]
    assert row["rounds"][1]["calls"][0].get("step") == "s1"  # the trace's own field
    # The masked call args drop the list/text arguments entirely; the full form
    # keeps the real values beside them.
    assert masked_first["args"] == {}
    assert "total" in json.dumps(calls[0]["tool_calls"])


@pytest.mark.parametrize("other,bad", [("OTHER SYSTEM", "../secrets"),
                                       ("A DIFFERENT SYSTEM PROMPT", "zz")])
def test_the_system_message_is_kept_once_by_its_hash(monkeypatch, other, bad):
    """Two turns that share a system message reference one hash, and the store
    keeps the message once; a different message is a different hash. Negative:
    a value that is not a 64-hex hash is never read from the store (no path
    escapes the store directory)."""
    import os
    from pathlib import Path

    def one_turn(conv):
        _scripted(monkeypatch, [{"content": "Answer."}])
        _run(user_message="hi", conversation_id=conv, project_id=None, sheet_mode=True)
        return trace_store.records(_today(), conv)[0]

    a = one_turn("ws-sys-a")
    b = one_turn("ws-sys-b")
    assert a["full"]["system"] == b["full"]["system"]  # same system -> same hash
    kept = sorted(Path(os.environ["DATA_DIR"], "trace_records", "system_messages").glob("*.txt"))
    assert len(kept) == 1  # kept once, not per record

    # A different system message hashes differently and is stored beside it.
    trace_store.put_system(trace_record.system_digest(other), other)
    kept2 = list(Path(os.environ["DATA_DIR"], "trace_records", "system_messages").glob("*.txt"))
    assert len(kept2) == 2
    assert trace_store.get_system(trace_record.system_digest(other)) == other
    # Negative: not a hash -> nothing is read, nothing escapes the store dir.
    assert trace_store.get_system(bad) is None

    # The hash guard is load-bearing, not cosmetic: a non-hash name is refused
    # BEFORE the filesystem, even when a file of that name sits in the store
    # (get_system reads no such file), and put_system writes nothing under it.
    sysdir = Path(os.environ["DATA_DIR"], "trace_records", "system_messages")
    sysdir.mkdir(parents=True, exist_ok=True)
    (sysdir / "notahash.txt").write_text("LEAK", encoding="utf-8")
    assert trace_store.get_system("notahash") is None  # not the file's contents
    trace_store.put_system("notahash2", "X")
    assert not (sysdir / "notahash2.txt").exists()


# --- part 2: the stamp door (tester run or user), persisted -----------------

def _saved(figures_sourced=True, question_set="teaching"):
    """A saved, unverified record whose other gates are met."""
    figs = [{"source": "tool_result"}] if figures_sourced else [{"source": None}]
    rec = trace_record.build(turn="t", question="q", rounds=[], final_answer="A",
                             figures=figs, ended="answer", question_set=question_set,
                             seconds=1.0, provider="p", model="m", system="SYS",
                             messages=[{"role": "user", "content": "q"}], target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    return trace_store.save(rec, "conv-stamp", user_id="u1", project_id="pr1")


@pytest.mark.parametrize("by", ["tester:run9", "user:u42"])
def test_the_stamp_door_stamps_and_persists_for_a_tester_or_a_user(by):
    """``trace_store.stamp`` stamps one saved record by a tester run or a user,
    with ``path_right``, and the stamp survives a reload. Negative: the model
    cannot stamp, and a missing record is None, not a stamp."""
    rid = _saved()
    day = rid.split("/")[0]
    stamped = trace_store.stamp(rid, by, True)
    assert stamped["verified"]["by"] == by and stamped["path_right"] is True

    trace_store.forget_held()  # read back from the file, as after a restart
    on_disk = [r for r in trace_store.records(day) if r["record_id"] == rid][0]
    assert on_disk["verified"]["by"] == by and on_disk["path_right"] is True
    assert trace_record.exportable(on_disk) is True

    # Negative: the model that wrote the answer can never stamp it, whether or
    # not the record is there; a non-bool path_right is refused.
    with pytest.raises(ValueError):
        trace_store.stamp(rid, "model:gpt", True)
    with pytest.raises(ValueError):
        trace_store.stamp("2020-01-01/deadbeef", "model:x", True)
    with pytest.raises(ValueError):
        trace_store.stamp(rid, "tester:r", "yes")
    # A valid verifier but no such record changes nothing.
    assert trace_store.stamp(day + "/0000", "tester:r", True) is None
    # A well-formed id whose day has no file at all is None, not a crash.
    assert trace_store.stamp("2099-12-31/abcdef", "tester:r", True) is None
    trace_store.forget_held()
    assert [r for r in trace_store.records(day) if r["record_id"] == rid][0]["verified"]["by"] == by


# --- the full turn never leaves on the ungated scorer download --------------

@pytest.mark.parametrize("question_set,doc_secret", [
    ("held_back", "CONFIDENTIAL penalty clause 7.3"),
    ("unset", "TENANT-ONLY cost breakdown"),
])
def test_masked_records_strips_the_full_turn_from_the_scorer_download(question_set, doc_secret):
    """The scorer download (`masked_records`) carries the masked form only: the
    full turn -- here a document's text handed back in a tool result -- is
    stripped, even for a gated-out record. Only the gated export puts it back.
    The full record (`records`) still carries it for that export."""
    rec = trace_record.build(turn="t", question="what is the budget",
                             rounds=[{"calls": [{"tool": "fetch"}]}], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set=question_set, seconds=1.0, provider="p", model="m",
                             system="SYS",
                             messages=[{"role": "user", "content": "what is the budget"},
                                       {"role": "tool", "name": "fetch", "content": doc_secret}],
                             target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    rid = trace_store.save(rec, "conv-leak", user_id="u1", project_id="pr1")
    day = rid.split("/")[0]

    masked = trace_store.masked_records(day)
    assert len(masked) == 1
    assert "full" not in masked[0]  # the full turn is gone from the download
    # the document text the full turn carried does not ride out in the masked form
    assert doc_secret not in json.dumps(masked[0])
    # the masked form is otherwise intact (its own fields stay)
    assert masked[0]["rounds"] == [{"calls": [{"tool": "fetch"}]}]
    assert masked[0]["question_set"] == question_set

    # The full record is still there for the gated export, which refuses this
    # gated-out record rather than leaking it.
    assert "full" in trace_store.records(day)[0]
    out = trace_store.export_rows(trace_store.records(day))
    assert out["rows"] == [] and out["refused"][0]["record_id"] == rid


# --- part 3: the one export, refusing gated-out records ---------------------

@pytest.mark.parametrize("question_set", ["teaching", "frozen"])
def test_the_export_writes_a_provider_neutral_row_for_a_verified_record(question_set):
    """An exportable record becomes one row: the messages (system message put
    back from the store), the tools, and the target calls -- the model's real
    arguments. Nothing in the row names a provider."""
    rec = trace_record.build(turn="t7", question="q", rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set=question_set, seconds=1.0, provider="p", model="m",
                             system="SYS-MSG",
                             tools_offered=[{"type": "function", "function": {"name": "calc"}}],
                             messages=[{"role": "user", "content": "q"},
                                       {"role": "assistant", "content": "",
                                        "tool_calls": [{"id": "1", "function": {"name": "calc",
                                                                                "arguments": "{}"}}]},
                                       {"role": "tool", "name": "calc", "content": "42"}],
                             target_calls=[{"tool": "calc", "args": {"n": 3, "text": "hello"}}])
    trace_store.put_system(rec["full"]["system"], "SYS-MSG")
    rid = trace_store.save(rec, "conv-exp", user_id="u1", project_id="pr1")
    day = rid.split("/")[0]
    trace_store.stamp(rid, "tester:run1", True)

    out = trace_store.export_rows(trace_store.records(day))
    assert out["refused"] == [] and len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["schema"] == "training_row/1" and row["from_turn"] == "t7"
    assert row["messages"][0] == {"role": "system", "content": "SYS-MSG"}
    assert {"role": "tool", "name": "calc", "content": "42"} in row["messages"]
    assert row["tools"] == [{"type": "function", "function": {"name": "calc"}}]
    assert row["target_calls"] == [{"tool": "calc", "args": {"n": 3, "text": "hello"}}]
    assert "provider" not in row and "model" not in row

    # A non-dict in the records stream is skipped, not crashed on: the one row
    # still comes out.
    mixed = trace_store.export_rows(trace_store.records(day) + ["garbage", None])
    assert len(mixed["rows"]) == 1 and mixed["refused"] == []


@pytest.mark.parametrize("question_set,gate", [("held_back", "question_set"), ("unset", "question_set")])
def test_the_export_refuses_a_gated_out_record_naming_the_gate(question_set, gate):
    """Every record that fails a gate is refused, with the gate named -- a
    held-back or unset question, and an unverified record, never a row."""
    rec = trace_record.build(turn="t", question="q", rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set=question_set, seconds=1.0, provider="p", model="m",
                             system="SYS", messages=[], target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    rid = trace_store.save(rec, "conv-ref", user_id="u1", project_id="pr1")
    day = rid.split("/")[0]
    # Even a stamped held-back/unset record is refused on the question-set gate.
    trace_store.stamp(rid, "tester:run1", True)

    out = trace_store.export_rows(trace_store.records(day))
    assert out["rows"] == []
    assert len(out["refused"]) == 1
    refusal = out["refused"][0]
    assert refusal["record_id"] == rid and gate in refusal["gates"]

    # Negative within the rule: an unverified teaching record names the verified
    # and path_right gates, and never produces a row.
    rec2 = trace_record.build(turn="t2", question="q", rounds=[], final_answer="A",
                              figures=[{"source": "tool_result"}], ended="answer",
                              question_set="teaching", seconds=1.0, provider="p", model="m",
                              system="SYS", messages=[], target_calls=[])
    trace_store.save(rec2, "conv-ref2", user_id="u1", project_id="pr1")
    out2 = trace_store.export_rows(trace_store.records(day))
    unverified = [r for r in out2["refused"] if r["record_id"].endswith("")]
    assert out2["rows"] == []
    assert any(set(r["gates"]) >= {"verified", "path_right"} for r in out2["refused"])


@pytest.mark.parametrize("source,verified,path_right,qset,expected", [
    ("tool_result", None, None, "teaching", ["verified", "path_right"]),
    (None, {"by": "tester:r", "at": "x"}, True, "teaching", ["figures_from_tools"]),
    ("tool_result", {"by": "user:u", "at": "x"}, False, "held_back", ["path_right", "question_set"]),
    ("tool_result", {"by": "tester:r", "at": "x"}, True, "frozen", []),
])
def test_gate_failures_names_each_unmet_gate_and_exportable_agrees(source, verified, path_right,
                                                                   qset, expected):
    """Direct test of ``trace_record.gate_failures``, ``exportable`` and
    ``training_row``: each unmet gate is named, in order; ``exportable`` is
    true only when none is unmet. Negative: a record with an unmet gate is
    never a row -- ``training_row`` raises, naming the gate."""
    rec = trace_record.build(turn="t", question="q", rounds=[], final_answer="A", ended="answer",
                             question_set=qset, seconds=1.0, provider="p", model="m",
                             figures=[{"source": source}])
    rec["verified"], rec["path_right"] = verified, path_right
    assert trace_record.gate_failures(rec) == expected
    assert trace_record.exportable(rec) is (expected == [])
    if expected:
        with pytest.raises(ValueError, match=expected[0]):
            trace_record.training_row(rec, "")
    else:
        assert trace_record.training_row(rec, "")["schema"] == "training_row/1"


# --- the admin doors a tester run reaches ----------------------------------

@pytest.mark.parametrize("by", ["tester:nightly", "user:cp-user"])
def test_the_admin_stamp_and_export_routes(monkeypatch, by):
    """Through the real route a tester run reaches: stamp one record, then the
    export writes its provider-neutral row. The model has no route here, and a
    non-admin is refused."""
    from fastapi.testclient import TestClient

    from app.core import jwt_auth
    from app.core import projects as store
    from app.core import users as users_store
    from app.main import app

    def headers(uid, role):
        users_store.ensure_user_exists(uid, role=role, email=f"{uid}@local")
        return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}

    # The caller at the doors is the project owner AND an admin, so it may open
    # the chat; a separate non-admin covers the 403 path.
    admin, other = headers("cp-user", "admin"), headers("cp-other", "user")
    on = store.create_project("sheet project", user_id="cp-user")["id"]
    _scripted(monkeypatch, [{"content": "Sheet answer."}])
    conv = f"ws-{on}-1700000000000"
    with TestClient(app) as client:
        assert client.put(f"/v1/admin/projects/{on}/profile",
                          json={"answer_path": "catalogue", "question_set": "teaching"},
                          headers=admin).status_code == 200
        client.post("/v1/agents/project-assistant/chat/stream",
                    json={"message": "hello", "project_id": on, "conversation_id": conv},
                    headers=admin)
        rid = trace_store.records(_today(), conv)[0]["record_id"]

        # A non-admin cannot reach the door; the model never could.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": rid, "by": by, "path_right": True},
                           headers=other).status_code == 403
        # The model is refused by the verifier rule even with admin auth.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": rid, "by": "model:x", "path_right": True},
                           headers=admin).status_code == 422
        # A missing record is a 404.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": _today() + "/0000", "by": by, "path_right": True},
                           headers=admin).status_code == 404

        r = client.post("/v1/admin/trace-records/stamp",
                        json={"record_id": rid, "by": by, "path_right": True}, headers=admin)
        assert r.status_code == 200 and r.json()["verified"]["by"] == by
        assert r.json()["exportable"] is True

        # The export writes the row; a non-admin cannot download it.
        assert client.get(f"/v1/admin/trace-records/export?day={_today()}",
                          headers=other).status_code == 403
        assert client.get("/v1/admin/trace-records/export?day=not-a-day",
                          headers=admin).status_code == 422
        exp = client.get(f"/v1/admin/trace-records/export?day={_today()}&conversation_id={conv}",
                         headers=admin)
        assert exp.status_code == 200 and "attachment" in exp.headers["content-disposition"]
        body = exp.json()
        assert body["exported"] == 1 and body["refused"] == []
        assert body["rows"][0]["messages"][0]["role"] == "system"
        assert body["rows"][0]["messages"][0]["content"]  # the system message put back
