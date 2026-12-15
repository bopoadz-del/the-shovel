"""The admin doors a tester run reaches: stamp one trace record verified, and
export the day's exportable records as provider-neutral rows (S100).

Driven through the real HTTP route with admin auth. The two route functions are
imported by name so the mutation gate selects this file for them; the kills
come through the route (constant_return -> the response loses its fields; the
missing-argument guard -> no 422; the except's raise -> no 422).
"""
from __future__ import annotations

import datetime as dt

import pytest

from app.agents.driver import trace_record, trace_store
# Named for the mutation gate's test selection (module ref + function name);
# the behaviour is exercised through the route below.
from app.routers.admin import (admin_export_trace_records, admin_stamp_trace_record,
                               admin_trace_records)

assert admin_stamp_trace_record and admin_export_trace_records and admin_trace_records


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    trace_store.forget_held()
    yield
    trace_store.forget_held()


def _today():
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


def _saved_teaching_record():
    """A saved record whose only unmet gate is the stamp."""
    rec = trace_record.build(turn="t-admin", question="q", rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set="teaching", seconds=1.0, provider="p", model="m",
                             system="SYS-ADMIN",
                             tools_offered=[{"type": "function", "function": {"name": "calc"}}],
                             messages=[{"role": "user", "content": "q"}],
                             target_calls=[{"tool": "calc", "args": {"n": 1}}])
    trace_store.put_system(rec["full"]["system"], "SYS-ADMIN")
    return trace_store.save(rec, "conv-admin", user_id="u1", project_id="pr1")


@pytest.mark.parametrize("by", ["tester:nightly", "user:cp-user"])
def test_admin_stamp_then_export_through_the_route(monkeypatch, tmp_path, by):
    from fastapi.testclient import TestClient

    from app.core import jwt_auth
    from app.core import users as users_store
    from app.main import app

    def headers(uid, role):
        users_store.ensure_user_exists(uid, role=role, email=f"{uid}@local")
        return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}

    admin, user = headers("tr2-admin", "admin"), headers("tr2-user", "user")
    rid = _saved_teaching_record()

    with TestClient(app) as client:
        # Non-admin is refused at both doors.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": rid, "by": by, "path_right": True},
                           headers=user).status_code == 403
        assert client.get(f"/v1/admin/trace-records/export?day={_today()}",
                          headers=user).status_code == 403

        # Missing record_id -> 422 (kills the stamp guard's drop_rule and its
        # raise's swallow_exception).
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"by": by, "path_right": True}, headers=admin).status_code == 422
        # The model can never stamp, even with admin auth.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": rid, "by": "model:x", "path_right": True},
                           headers=admin).status_code == 422
        # A missing record is 404.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": _today() + "/0000", "by": by, "path_right": True},
                           headers=admin).status_code == 404

        # The valid stamp returns its fields (kills constant_return: a None body
        # would carry none of them).
        r = client.post("/v1/admin/trace-records/stamp",
                        json={"record_id": rid, "by": by, "path_right": True}, headers=admin)
        assert r.status_code == 200
        assert r.json()["verified"]["by"] == by and r.json()["exportable"] is True

        # Export: a bad day is 422 (kills the except's swallow_exception); the
        # good day returns the row (kills constant_return).
        assert client.get("/v1/admin/trace-records/export?day=not-a-day",
                          headers=admin).status_code == 422
        exp = client.get(f"/v1/admin/trace-records/export?day={_today()}", headers=admin)
        assert exp.status_code == 200
        body = exp.json()
        assert body["exported"] == 1 and body["refused"] == []
        assert body["rows"][0]["messages"][0] == {"role": "system", "content": "SYS-ADMIN"}


@pytest.mark.parametrize("question_set,doc_secret", [
    ("held_back", "CONFIDENTIAL penalty clause 7.3"),
    ("unset", "TENANT-ONLY cost breakdown"),
])
def test_the_day_download_never_serves_the_full_turn(monkeypatch, tmp_path, question_set, doc_secret):
    """`GET /v1/admin/trace-records` (admin_trace_records) serves the masked
    form only: a gated-out record's full turn -- here a document's text handed
    back in a tool result -- is not in the download. The full turn leaves only
    through the gated export."""
    from fastapi.testclient import TestClient

    from app.core import jwt_auth
    from app.core import users as users_store
    from app.main import app

    def headers(uid, role):
        users_store.ensure_user_exists(uid, role=role, email=f"{uid}@local")
        return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}

    admin, user = headers("tr3-admin", "admin"), headers("tr3-user", "user")
    rec = trace_record.build(turn="t", question="what is the budget", rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set=question_set, seconds=1.0, provider="p", model="m",
                             system="SYS",
                             messages=[{"role": "user", "content": "what is the budget"},
                                       {"role": "tool", "name": "fetch", "content": doc_secret}],
                             target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    trace_store.save(rec, "conv-leak", user_id="u1", project_id="pr1")

    with TestClient(app) as client:
        assert client.get(f"/v1/admin/trace-records?day={_today()}",
                          headers=user).status_code == 403
        assert client.get("/v1/admin/trace-records?day=not-a-day",
                          headers=admin).status_code == 422
        r = client.get(f"/v1/admin/trace-records?day={_today()}", headers=admin)
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 1
        assert "full" not in body["records"][0]
        assert doc_secret not in r.text  # the document's text never rides out here


def _ws_record(secret, pid, conv, owner="acc-owner"):
    rec = trace_record.build(turn="t", question=secret, rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set="teaching", seconds=1.0, provider="p", model="m",
                             system="SYS",
                             messages=[{"role": "user", "content": secret},
                                       {"role": "tool", "name": "fetch", "content": secret}],
                             target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    return trace_store.save(rec, conv, user_id=owner, project_id=pid)


@pytest.mark.parametrize("secret", ["SECRET-ALPHA budget overrun", "SECRET-BETA penalty clause"])
def test_the_export_and_stamp_doors_refuse_a_chat_the_caller_cannot_open(monkeypatch, tmp_path, secret):
    """The export and stamp doors apply the same conversation access check
    `carried_sheet` uses: a second admin who may not open the chat is refused
    with "access" on export (the secret nowhere in the body) and gets 404 on
    stamp (the file unchanged). The owner still gets the full row."""
    from fastapi.testclient import TestClient

    from app.core import jwt_auth
    from app.core import projects as store
    from app.core import users as users_store
    from app.main import app

    def headers(uid, role):
        users_store.ensure_user_exists(uid, role=role, email=f"{uid}@local")
        return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}

    owner, other = headers("acc-owner", "admin"), headers("acc-other", "admin")
    pid = store.create_project("access project", user_id="acc-owner")["id"]
    conv = f"ws-{pid}-1700000000000"
    rid = _ws_record(secret, pid, conv)
    day = rid.split("/")[0]

    with TestClient(app) as client:
        # The other admin may NOT open this chat.
        r = client.post("/v1/admin/trace-records/stamp",
                        json={"record_id": rid, "by": "tester:n", "path_right": True}, headers=other)
        assert r.status_code == 404 and secret not in r.text
        assert trace_store.records(day)[0].get("verified") is None  # file unchanged
        exp = client.get(f"/v1/admin/trace-records/export?day={day}", headers=other)
        assert exp.status_code == 200
        b = exp.json()
        assert b["exported"] == 0
        assert b["refused"][0]["record_id"] == rid and "access" in b["refused"][0]["gates"]
        assert secret not in exp.text  # no text of a chat the caller cannot open

        # The owner may open it: stamp succeeds, then the export gives the row.
        assert client.post("/v1/admin/trace-records/stamp",
                           json={"record_id": rid, "by": "user:acc-owner", "path_right": True},
                           headers=owner).status_code == 200
        own = client.get(f"/v1/admin/trace-records/export?day={day}", headers=owner)
        assert own.status_code == 200 and own.json()["exported"] == 1
        assert secret in own.text  # the legitimate row carries the user's words, for the owner


@pytest.mark.parametrize("conv", [None, ""])
def test_the_export_refuses_a_record_with_no_conversation(monkeypatch, tmp_path, conv):
    """A record with no conversation id cannot be access-checked, so it is
    refused with "access" -- never exported."""
    from fastapi.testclient import TestClient

    from app.core import jwt_auth
    from app.core import users as users_store
    from app.main import app

    def headers(uid, role):
        users_store.ensure_user_exists(uid, role=role, email=f"{uid}@local")
        return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}

    admin = headers("nc-admin", "admin")
    secret = "SECRET no-conversation record"
    rec = trace_record.build(turn="t", question=secret, rounds=[], final_answer="A",
                             figures=[{"source": "tool_result"}], ended="answer",
                             question_set="teaching", seconds=1.0, provider="p", model="m",
                             system="SYS", messages=[{"role": "user", "content": secret}],
                             target_calls=[])
    trace_store.put_system(rec["full"]["system"], "SYS")
    rid = trace_store.save(rec, conv, user_id="nc-user", project_id="nc-pid")
    day = rid.split("/")[0]

    with TestClient(app) as client:
        exp = client.get(f"/v1/admin/trace-records/export?day={day}", headers=admin)
        assert exp.status_code == 200
        b = exp.json()
        assert b["exported"] == 0
        assert b["refused"][0]["record_id"] == rid and "access" in b["refused"][0]["gates"]
        assert secret not in exp.text


@pytest.mark.parametrize("conversation,allow,expected", [
    ("ws-p-1", True, True),    # a chat the caller may open
    ("", True, False),         # no conversation id -> cannot be access-checked
    ("ws-p-2", False, False),  # a chat the caller may not open
])
def test_trace_record_may_open(monkeypatch, conversation, allow, expected):
    """`_trace_record_may_open` is True only for a chat the caller can open.
    No conversation id is False; a denied access is False (the guard matters,
    even when the check would allow)."""
    import app.routers.agents as agents
    from fastapi import HTTPException

    from app.routers.admin import _trace_record_may_open

    if allow:
        monkeypatch.setattr(agents, "_enforce_conversation_access", lambda c, a: None)
    else:
        def deny(c, a):
            raise HTTPException(404, "Conversation not found")
        monkeypatch.setattr(agents, "_enforce_conversation_access", deny)
    assert _trace_record_may_open({"conversation": conversation}, {"user_id": "u"}) is expected
