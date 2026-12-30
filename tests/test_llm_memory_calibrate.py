"""The owner calibrates the model's own notes: keep or discard each one.

A discarded note stays in the table, marked, and the model's read_memory /
list_memory no longer return it; a kept note is still returned; every
decision is recorded with the content it was made on; code never edits a
note's content. Through the public chat route with a scripted model and the
admin routes; every test builds its own projects and notes and runs two
different inputs."""
from __future__ import annotations

import json
import uuid

import pytest
import sqlalchemy as sa

from app.core import llm_memory
from app.dependencies import require_api_key
from app.main import app
from tests.test_llm_json_memory import _driver, _project, _run_one, _user, client  # noqa: F401

NOTES = [
    ("paths", {"ask_first": "which bill", "tool_for": {"rates": "bill_rows_aggregate"}}),
    ("how-to.json", [{"kind": "schedule", "start_with": "list_project_documents"}]),
]


def _stem(name):
    return name[:-5] if name.endswith(".json") else name


class _Admin:
    """Admin auth on the routes for the length of a ``with`` block."""

    def __init__(self, user_id="owner-1"):
        self.user_id = user_id

    def __enter__(self):
        app.dependency_overrides[require_api_key] = lambda: {"user_id": self.user_id, "role": "admin"}

    def __exit__(self, *exc):
        app.dependency_overrides.pop(require_api_key, None)


def _write(client, monkeypatch, h, pid, name, data):
    wrote, _ = _run_one(client, monkeypatch, h, pid, "write_memory",
                        {"name": name, "data": json.dumps(data)})
    assert wrote["ok"] is True, wrote


def _admin_notes(client, pid):
    got = client.get(f"/v1/admin/projects/{pid}/memory")
    assert got.status_code == 200, got.text
    return {n["name"]: n for n in got.json()["notes"]}


def _decide(client, pid, name, decision, version=None):
    """POST a decision on the version the owner reads now (the admin list),
    or on ``version`` when given."""
    if version is None:
        version = _admin_notes(client, pid).get(_stem(name), {}).get("version") or "unseen"
    return client.post(f"/v1/admin/projects/{pid}/memory/{name}/review",
                       json={"decision": decision, "version": version})


def _ver(pid, name):
    return {n["name"]: n for n in llm_memory.listing(pid, with_review=True)}[_stem(name)]["version"]


@pytest.mark.parametrize("name,data", NOTES)
def test_a_discarded_note_is_no_longer_returned_to_the_model_but_stays_in_the_table(
        client, monkeypatch, name, data):
    h = _user(client, "disc")
    pid = _project(client, h, "Calibrate discard")
    _write(client, monkeypatch, h, pid, name, data)
    with _Admin():
        r = _decide(client, pid, _stem(name), "discard")
        assert r.status_code == 200, r.text
        assert r.json()["review"] == "discarded"
        notes = _admin_notes(client, pid)
    # Kept in the table, marked, content untouched.
    assert notes[_stem(name)]["review"] == "discarded"
    assert notes[_stem(name)]["data"] == data
    got, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": name})
    assert got["ok"] is False and "no note named" in got["result"]["error"]
    listed, _ = _run_one(client, monkeypatch, h, pid, "list_memory", {})
    assert listed["result"]["notes"] == []


@pytest.mark.parametrize("name,data", NOTES)
def test_a_kept_note_is_still_returned_to_the_model(client, monkeypatch, name, data):
    h = _user(client, "keep")
    pid = _project(client, h, "Calibrate keep")
    _write(client, monkeypatch, h, pid, name, data)
    with _Admin():
        r = _decide(client, pid, name, "keep")
        assert r.status_code == 200, r.text
        assert _admin_notes(client, pid)[_stem(name)]["review"] == "kept"
    got, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": name})
    assert got["ok"] is True and got["result"]["data"] == data
    listed, _ = _run_one(client, monkeypatch, h, pid, "list_memory", {})
    assert [n["name"] for n in listed["result"]["notes"]] == [_stem(name)]


@pytest.mark.parametrize("name,data", NOTES)
def test_every_decision_is_recorded_with_the_content_it_was_made_on(client, monkeypatch, name, data):
    h = _user(client, "log")
    pid = _project(client, h, "Calibrate log")
    _write(client, monkeypatch, h, pid, name, data)
    with _Admin("owner-a"):
        assert _decide(client, pid, _stem(name), "keep").status_code == 200
    with _Admin("owner-b"):
        assert _decide(client, pid, _stem(name), "discard").status_code == 200
    # The model writes the note again: a new version, unmarked, readable.
    newer = {"replaced": data}
    _write(client, monkeypatch, h, pid, name, newer)
    got, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": name})
    assert got["ok"] is True and got["result"]["data"] == newer
    with _Admin():
        assert _admin_notes(client, pid)[_stem(name)]["review"] == ""
        log = client.get(f"/v1/admin/projects/{pid}/memory/reviews").json()
    assert log["count"] == 2
    assert [(e["decision"], e["decided_by"]) for e in log["reviews"]] == [
        ("keep", "owner-a"), ("discard", "owner-b")]
    # The record still holds what was thrown away, not the newer version.
    assert all(e["data"] == data for e in log["reviews"])
    assert all(e["note_written_by_turn"].endswith("#1") for e in log["reviews"])


@pytest.mark.parametrize("path,body", [
    ("memory/paths/review", {"decision": "discard", "version": "any"}),
    ("memory/reviews", None),
])
def test_only_an_admin_can_review_or_read_the_decisions(client, monkeypatch, path, body):
    h = _user(client, "nonadm", role="user")
    pid = _project(client, h, "Calibrate auth")
    _write(client, monkeypatch, h, pid, "paths", {"a": 1})
    url = f"/v1/admin/projects/{pid}/{path}"
    r = client.post(url, json=body, headers=h) if body else client.get(url, headers=h)
    assert r.status_code == 403
    # The project's owner was refused: the note is still the model's.
    got, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": "paths"})
    assert got["ok"] is True


@pytest.mark.parametrize("decision", ["delete", "Keep", "", "edit"])
def test_a_decision_other_than_keep_or_discard_is_refused_and_leaves_no_record(
        client, monkeypatch, decision):
    h = _user(client, "baddec")
    pid = _project(client, h, "Calibrate bad decision")
    _write(client, monkeypatch, h, pid, "paths", {"a": decision})
    with _Admin():
        assert _decide(client, pid, "paths", decision).status_code == 422
        assert _admin_notes(client, pid)["paths"]["review"] == ""
        assert client.get(f"/v1/admin/projects/{pid}/memory/reviews").json()["count"] == 0


@pytest.mark.parametrize("name,status", [
    ("never-written", 404),
    ("bad name!", 422),
    ("x" * 65, 422),
])
def test_an_unknown_or_badly_named_note_cannot_be_reviewed(client, monkeypatch, name, status):
    h = _user(client, "unk")
    pid = _project(client, h, "Calibrate unknown")
    _write(client, monkeypatch, h, pid, "paths", {"a": 1})
    with _Admin():
        assert _decide(client, pid, name, "discard").status_code == status
        assert client.get(f"/v1/admin/projects/{pid}/memory/reviews").json()["count"] == 0


@pytest.mark.parametrize("name,data", NOTES)
def test_a_decision_on_one_project_never_marks_another_projects_note(client, monkeypatch, name, data):
    h = _user(client, "cross")
    mine, other = _project(client, h, "Calibrate A"), _project(client, h, "Calibrate B")
    _write(client, monkeypatch, h, mine, name, data)
    _write(client, monkeypatch, h, other, name, data)
    with _Admin():
        assert _decide(client, mine, _stem(name), "discard").status_code == 200
        assert _admin_notes(client, other)[_stem(name)]["review"] == ""
        assert client.get(f"/v1/admin/projects/{other}/memory/reviews").json()["count"] == 0
    got, _ = _run_one(client, monkeypatch, h, other, "read_memory", {"name": name})
    assert got["ok"] is True and got["result"]["data"] == data


@pytest.mark.parametrize("limit", [1, 2])
def test_a_discarded_note_does_not_take_a_place_under_the_count_limit(client, monkeypatch, limit):
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    h = _user(client, "cap")
    pid = _project(client, h, "Calibrate cap")
    for i in range(limit):
        _write(client, monkeypatch, h, pid, f"n{i}", {"i": i})
    # Full: one more is refused.
    over, _ = _run_one(client, monkeypatch, h, pid, "write_memory",
                       {"name": "extra", "data": json.dumps({"x": 1})})
    assert over["ok"] is False and "limit" in over["result"]["error"]
    with _Admin():
        assert _decide(client, pid, "n0", "discard").status_code == 200
    # A kept note still takes its place; a discarded one does not.
    _write(client, monkeypatch, h, pid, "extra", {"x": limit})
    with _Admin():
        notes = _admin_notes(client, pid)
    assert notes["n0"]["review"] == "discarded" and notes["extra"]["data"] == {"x": limit}


@pytest.mark.parametrize("name,data", NOTES)
def test_the_store_marks_and_records_without_touching_the_content(name, data):
    pid = f"cal-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, name, json.dumps(data), "c#3")
    before = llm_memory.listing(pid, with_data=True, with_review=True)[0]
    done = llm_memory.review(pid, name, "discard", _ver(pid, name), by="u1")
    assert done == {"name": _stem(name), "decision": "discard", "review": "discarded",
                    "decided_at": done["decided_at"], "decided_by": "u1"}
    after = llm_memory.listing(pid, with_data=True, with_review=True)[0]
    assert after["data"] == before["data"] == data
    assert after["written_at"] == before["written_at"]
    assert (after["review"], after["reviewed_by"]) == ("discarded", "u1")
    assert llm_memory.listing(pid) == []
    with pytest.raises(llm_memory.MemoryRefused):
        llm_memory.read(pid, name)
    llm_memory.review(pid, name, "keep", _ver(pid, name), by="u2")
    assert llm_memory.read(pid, name)["data"] == data
    assert [r["decision"] for r in llm_memory.reviews(pid)] == ["discard", "keep"]


@pytest.mark.parametrize("pid", ["", None])
def test_a_review_without_a_project_is_refused(pid):
    with pytest.raises(llm_memory.MemoryRefused):
        llm_memory.review(pid, "paths", "keep", "v")


@pytest.mark.parametrize("present", [(), ("review",), ("review", "reviewed_at", "reviewed_by")])
def test_init_db_adds_the_mark_columns_a_table_lacks(monkeypatch, tmp_path, present):
    """A database whose llm_memory table predates the mark gets the columns
    it lacks, and its notes read as not reviewed."""
    url = f"sqlite:///{tmp_path / 'old.db'}"
    eng = sa.create_engine(url)
    extra = "".join(f", {c} VARCHAR NOT NULL DEFAULT ''" for c in present)
    with eng.begin() as conn:
        conn.execute(sa.text(
            "CREATE TABLE llm_memory (project_id VARCHAR NOT NULL, name VARCHAR NOT NULL, "
            "data TEXT NOT NULL, size_bytes INTEGER NOT NULL, written_at VARCHAR NOT NULL, "
            f"written_by_turn VARCHAR NOT NULL DEFAULT ''{extra}, PRIMARY KEY (project_id, name))"))
        conn.execute(sa.text("INSERT INTO llm_memory (project_id, name, data, size_bytes, written_at) "
                             "VALUES ('p', 'old', '{\"a\": 1}', 8, '2026-11-01T00:00:00+00:00')"))
    from sqlalchemy.orm import sessionmaker
    monkeypatch.setattr(llm_memory, "engine", eng)
    monkeypatch.setattr(llm_memory, "SessionLocal", sessionmaker(bind=eng))
    monkeypatch.setattr(llm_memory, "get_database_url", lambda: url)
    monkeypatch.setattr(llm_memory, "_initialized_for_url", None)
    llm_memory.init_db()
    cols = {c["name"] for c in sa.inspect(eng).get_columns("llm_memory")}
    assert {"review", "reviewed_at", "reviewed_by"} <= cols
    assert "llm_memory_review" in sa.inspect(eng).get_table_names()
    assert llm_memory.listing("p", with_review=True)[0]["review"] == ""
    assert llm_memory.read("p", "old")["data"] == {"a": 1}


@pytest.mark.parametrize("name,data", NOTES)
def test_the_review_route_functions_mark_record_and_refuse(name, data):
    """The two admin route functions called directly: a decision returns the
    mark it left; the record lists it; a bad decision and an unknown note
    raise 422 / 404; a non-admin is refused."""
    from fastapi import HTTPException

    from app.routers.admin import (MemoryReviewBody, admin_project_memory_reviews,
                                   admin_review_project_memory)
    pid = f"cal-route-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, name, json.dumps(data), "c#2")
    admin = {"user_id": "boss", "role": "admin"}
    ver = _ver(pid, name)
    done = admin_review_project_memory(pid, name, MemoryReviewBody(decision="discard", version=ver),
                                       auth=admin)
    assert (done["name"], done["review"], done["decided_by"]) == (_stem(name), "discarded", "boss")
    log = admin_project_memory_reviews(pid, auth=admin)
    assert log["project_id"] == pid and log["count"] == 1
    assert log["reviews"][0]["data"] == data
    for decision, target, version, status in (("drop", name, ver, 422), ("keep", "absent-note", ver, 404),
                                              ("keep", name, "0" * 16, 409)):
        with pytest.raises(HTTPException) as refused:
            admin_review_project_memory(pid, target, MemoryReviewBody(decision=decision, version=version),
                                        auth=admin)
        assert refused.value.status_code == status
    for call in (lambda a: admin_review_project_memory(pid, name, MemoryReviewBody(decision="keep", version=ver),
                                                       auth=a),
                 lambda a: admin_project_memory_reviews(pid, auth=a)):
        with pytest.raises(HTTPException) as refused:
            call({"user_id": "u", "role": "user"})
        assert refused.value.status_code == 403
    assert admin_project_memory_reviews(pid, auth=admin)["count"] == 1


@pytest.mark.parametrize("decision", ["keep", "discard"])
def test_a_decision_on_a_version_the_owner_never_saw_is_refused(client, monkeypatch, decision):
    """The owner opens the list on version A; the model writes B; the click
    made on A is refused (409), nothing is marked or recorded; a decision on
    the version now shown lands and records B."""
    h = _user(client, "stale")
    pid = _project(client, h, "Calibrate stale")
    _write(client, monkeypatch, h, pid, "paths", {"v": "A"})
    with _Admin():
        seen = _admin_notes(client, pid)["paths"]
    _write(client, monkeypatch, h, pid, "paths", {"v": "B"})
    with _Admin():
        r = _decide(client, pid, "paths", decision, version=seen["version"])
        assert r.status_code == 409, r.text
        assert "written again" in r.json()["detail"]
        now = _admin_notes(client, pid)["paths"]
        assert (now["data"], now["review"]) == ({"v": "B"}, "")
        assert now["version"] != seen["version"]
        assert client.get(f"/v1/admin/projects/{pid}/memory/reviews").json()["count"] == 0
        assert _decide(client, pid, "paths", decision, version=now["version"]).status_code == 200
        log = client.get(f"/v1/admin/projects/{pid}/memory/reviews").json()["reviews"]
    assert [(e["decision"], e["data"]) for e in log] == [(decision, {"v": "B"})]


@pytest.mark.parametrize("decision", ["keep", "discard"])
def test_a_write_landing_between_the_read_and_the_mark_leaves_no_mark_and_no_record(
        monkeypatch, decision):
    pid = f"cal-race-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "paths", json.dumps({"v": "A"}), "c#1")
    ver = _ver(pid, "paths")
    real = llm_memory.LlmMemoryReview

    def write_first(**kw):
        llm_memory.write(pid, "paths", json.dumps({"v": "B", "by": decision}), "c#2")
        return real(**kw)

    monkeypatch.setattr(llm_memory, "LlmMemoryReview", write_first)
    with pytest.raises(llm_memory.MemoryConflict):
        llm_memory.review(pid, "paths", decision, ver, by="o")
    monkeypatch.setattr(llm_memory, "LlmMemoryReview", real)
    row = llm_memory.listing(pid, with_data=True, with_review=True)[0]
    assert (row["data"], row["review"], row["reviewed_by"]) == ({"v": "B", "by": decision}, "", "")
    assert llm_memory.reviews(pid) == []


@pytest.mark.parametrize("limit", [1, 2])
def test_writing_a_discarded_note_again_needs_a_place_under_the_count_limit(monkeypatch, limit):
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    pid = f"cal-cap-{uuid.uuid4().hex[:8]}"
    for i in range(limit):
        llm_memory.write(pid, f"n{i}", json.dumps({"i": i}))
    llm_memory.review(pid, "n0", "discard", _ver(pid, "n0"))
    llm_memory.write(pid, "extra", json.dumps({"x": limit}))
    with pytest.raises(llm_memory.MemoryRefused, match="limit"):
        llm_memory.write(pid, "n0", json.dumps({"again": limit}))
    seen = [n["name"] for n in llm_memory.listing(pid)]
    assert len(seen) == limit and "n0" not in seen
    # Must not fire: a note in sight is replaced at the limit, and a
    # discarded note comes back once a place is free.
    llm_memory.write(pid, "extra", json.dumps({"x": -limit}))
    llm_memory.review(pid, "extra", "discard", _ver(pid, "extra"))
    assert llm_memory.write(pid, "n0", json.dumps({"again": limit}))["created"] is False
    assert llm_memory.read(pid, "n0")["data"] == {"again": limit}
    assert len(llm_memory.listing(pid)) == limit


@pytest.mark.parametrize("written,decided", [
    ("2026-11-02T08:00:00+00:00", "2026-11-02T08:00:01+00:00"),
    ("2026-10-30T23:59:59+00:00", "2026-10-31T10:15:00+00:00"),
])
def test_the_record_keeps_when_the_note_was_written_not_when_it_was_decided(
        monkeypatch, written, decided):
    pid = f"cal-at-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(llm_memory, "_now", lambda: written)
    llm_memory.write(pid, "paths", json.dumps({"w": written}), "c#1")
    monkeypatch.setattr(llm_memory, "_now", lambda: decided)
    llm_memory.review(pid, "paths", "keep", _ver(pid, "paths"), by="o")
    (rec,) = llm_memory.reviews(pid)
    assert (rec["note_written_at"], rec["decided_at"]) == (written, decided)


@pytest.mark.parametrize("decision,version", [
    (["keep"], "v"), ({"d": 1}, "v"), (None, "v"), (1, "v"),
    ("keep", None), ("discard", ""), ("keep", 5), ("discard", ["v"]),
])
def test_a_decision_or_version_of_the_wrong_type_is_refused(decision, version):
    pid = f"cal-type-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "paths", json.dumps({"a": 1}))
    with pytest.raises(llm_memory.MemoryRefused):
        llm_memory.review(pid, "paths", decision, version)
    assert llm_memory.reviews(pid) == []
    assert llm_memory.listing(pid, with_review=True)[0]["review"] == ""


@pytest.mark.parametrize("first,second", [({"a": 1}, {"a": 2}), ([1], [1, 2])])
def test_the_version_changes_with_each_write_and_holds_across_reads(first, second):
    pid = f"cal-ver-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "paths", json.dumps(first), "c#1")
    v1 = _ver(pid, "paths")
    assert _ver(pid, "paths") == v1 and len(v1) == 16
    llm_memory.write(pid, "paths", json.dumps(second), "c#1")
    v2 = _ver(pid, "paths")
    assert v2 != v1
    # A decision does not change the version: the note's content is the same.
    llm_memory.review(pid, "paths", "keep", v2)
    assert _ver(pid, "paths") == v2


def _put_conversation(conv_id, project_id, title):
    """The conversation row as the app keeps it; created when the route kept none."""
    from app.core.db import SessionLocal
    from app.core.models import Conversation
    with SessionLocal() as s:
        row = s.get(Conversation, conv_id)
        if row is None:
            row = Conversation(id=conv_id, agent_name="project-assistant", project_id=project_id,
                               created_at="2026-11-27T00:00:00+00:00",
                               updated_at="2026-11-27T00:00:00+00:00")
            s.add(row)
        row.project_id, row.title = project_id, title
        s.commit()


@pytest.mark.parametrize("name,data,title", [
    ("paths", {"ask_first": "which bill"}, "Bill rates check"),
    ("how-to.json", [{"start_with": "list_project_documents"}], "Pour dates"),
])
def test_the_owner_reads_the_turn_as_conversation_title_and_message_never_the_stored_id(
        client, monkeypatch, name, data, title):
    h = _user(client, "turnlbl")
    pid = _project(client, h, "Calibrate turn label")
    _write(client, monkeypatch, h, pid, name, data)
    with _Admin():
        ref = _admin_notes(client, pid)[_stem(name)]["written_by_turn"]
        conv_id = ref.rpartition("#")[0]
        assert conv_id.startswith(f"ws-{pid}-"), ref
        _put_conversation(conv_id, pid, title)
        note = _admin_notes(client, pid)[_stem(name)]
        assert note["turn"] == {"conversation": title, "message": 1}
        assert conv_id not in json.dumps(note["turn"])
        # The same conversation id, filed under another project: its title is not shown here.
        _put_conversation(conv_id, f"other-{uuid.uuid4().hex[:8]}", title)
        assert _admin_notes(client, pid)[_stem(name)]["turn"] == {"conversation": None, "message": 1}


@pytest.mark.parametrize("ref,message", [
    ("", None), ("no-number-here", None), ("c#0", None), ("c#x", None), ("c#-2", None),
    ("c#3", 3), ("ws-p-1#12", 12), ("#4", 4), ("a#b#7", 7),
])
def test_a_turn_label_reads_only_a_positive_message_number(ref, message):
    from app.core.db import SessionLocal
    with SessionLocal() as s:
        assert llm_memory.turn_label(s, "proj-x", ref) == {"conversation": None, "message": message}


@pytest.mark.parametrize("title,shown", [("  Night pour  ", "Night pour"), ("   ", None), (None, None)])
def test_a_blank_conversation_title_is_no_title(title, shown):
    from app.core.db import SessionLocal
    pid, conv_id = f"p-{uuid.uuid4().hex[:8]}", f"ws-x-{uuid.uuid4().int % 10**13}"
    llm_memory.init_db()
    _put_conversation(conv_id, pid, title)
    with SessionLocal() as s:
        assert llm_memory.turn_label(s, pid, f"{conv_id}#2") == {"conversation": shown, "message": 2}
        assert llm_memory.turn_label(s, "another", f"{conv_id}#2") == {"conversation": None, "message": 2}


@pytest.mark.parametrize("limit", [1, 2])
def test_the_owners_keep_on_a_discarded_note_needs_a_place_under_the_count_limit(
        client, monkeypatch, limit):
    """Through the chat and admin routes: the model fills the project, the
    owner discards n0, the model writes a new note into the freed place; the
    owner's Keep on n0 would put limit + 1 notes in the model's sight, so it
    is refused (422), nothing is marked or recorded, and the model still sees
    exactly ``limit`` notes. Must not fire: Keep on a note in sight at the
    limit, and Keep on n0 once a place is free (exactly at the limit)."""
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    h = _user(client, "keepcap")
    pid = _project(client, h, "Calibrate keep cap")
    for i in range(limit):
        _write(client, monkeypatch, h, pid, f"n{i}", {"i": i})
    with _Admin():
        assert _decide(client, pid, "n0", "discard").status_code == 200
    _write(client, monkeypatch, h, pid, "extra", {"x": limit})
    with _Admin():
        refused = _decide(client, pid, "n0", "keep")
        assert refused.status_code == 422, refused.text
        assert f"the limit is {limit}" in refused.json()["detail"]
        notes = _admin_notes(client, pid)
        assert notes["n0"]["review"] == "discarded"
        assert [e["decision"] for e in client.get(f"/v1/admin/projects/{pid}/memory/reviews")
                .json()["reviews"]] == ["discard"]
        # Must not fire: a note already in sight is kept at the limit.
        assert _decide(client, pid, "extra", "keep").status_code == 200
    listed, _ = _run_one(client, monkeypatch, h, pid, "list_memory", {})
    seen = sorted(n["name"] for n in listed["result"]["notes"])
    assert len(seen) == limit and "n0" not in seen
    # Must not fire: once a place is free, Keep brings n0 back (count == limit).
    with _Admin():
        assert _decide(client, pid, "extra", "discard").status_code == 200
        assert _decide(client, pid, "n0", "keep").status_code == 200
        assert _admin_notes(client, pid)["n0"]["review"] == "kept"
    read, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": "n0"})
    assert read["ok"] is True and read["result"]["data"] == {"i": 0}
    assert len(llm_memory.listing(pid)) == limit


@pytest.mark.parametrize("pid_a,pid_b", [("cal-lk-a", "cal-lk-b"), ("cal-lk-c", "cal-lk-d")])
def test_only_a_keep_that_brings_a_note_back_takes_the_new_note_lock(monkeypatch, pid_a, pid_b):
    """The Keep on a discarded note takes the same per-project lock as a new
    note (so its count is the count it is made against on Postgres); a Keep
    on a note in sight and a Discard take no lock."""
    taken = []
    real = llm_memory._one_new_note_at_a_time
    monkeypatch.setattr(llm_memory, "_one_new_note_at_a_time",
                        lambda s, project_id: (taken.append(project_id), real(s, project_id)))
    for pid in (pid_a, pid_b):
        pid = f"{pid}-{uuid.uuid4().hex[:6]}"
        llm_memory.write(pid, "paths", json.dumps({"p": pid}), "c#1")
        taken.clear()
        llm_memory.review(pid, "paths", "keep", _ver(pid, "paths"))
        llm_memory.review(pid, "paths", "discard", _ver(pid, "paths"))
        assert taken == []
        llm_memory.review(pid, "paths", "keep", _ver(pid, "paths"))
        assert taken == [pid]


@pytest.mark.parametrize("decision", ["keep", "discard"])
def test_a_rewrite_with_the_same_time_and_turn_but_new_content_leaves_no_mark(monkeypatch, decision):
    """The model rewrites the note in the same second and turn, with other
    content, between the owner's read and the mark: only the content tells
    the two versions apart, and the mark does not land."""
    monkeypatch.setattr(llm_memory, "_now", lambda: "2026-11-27T09:00:00+00:00")
    pid = f"cal-same-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "paths", json.dumps({"v": "A"}), "c#4")
    ver = _ver(pid, "paths")
    real = llm_memory.LlmMemoryReview

    def write_first(**kw):
        llm_memory.write(pid, "paths", json.dumps({"v": "B", "by": decision}), "c#4")
        return real(**kw)

    monkeypatch.setattr(llm_memory, "LlmMemoryReview", write_first)
    with pytest.raises(llm_memory.MemoryConflict):
        llm_memory.review(pid, "paths", decision, ver, by="o")
    monkeypatch.setattr(llm_memory, "LlmMemoryReview", real)
    row = llm_memory.listing(pid, with_data=True, with_review=True)[0]
    assert (row["data"], row["review"]) == ({"v": "B", "by": decision}, "")
    assert llm_memory.reviews(pid) == []


@pytest.mark.parametrize("changed", ["turn", "time"])
def test_the_same_content_rewritten_in_another_turn_or_time_is_a_new_version(monkeypatch, changed):
    """Same content, only the turn (or only the time) differs: a new version,
    so a decision on the old one is refused and nothing is recorded."""
    clock = {"now": "2026-11-27T09:00:00+00:00"}
    monkeypatch.setattr(llm_memory, "_now", lambda: clock["now"])
    pid = f"cal-v-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "paths", json.dumps({"same": changed}), "c#1")
    old = _ver(pid, "paths")
    if changed == "time":
        clock["now"] = "2026-11-27T09:00:05+00:00"
    llm_memory.write(pid, "paths", json.dumps({"same": changed}), "c#2" if changed == "turn" else "c#1")
    assert _ver(pid, "paths") != old
    with pytest.raises(llm_memory.MemoryConflict):
        llm_memory.review(pid, "paths", "discard", old)
    assert llm_memory.reviews(pid) == []
    assert llm_memory.listing(pid, with_review=True)[0]["review"] == ""


def _lock_then_row(monkeypatch):
    """Records, in order, each taking of the project lock ("lock") and each
    UPDATE of a note row ("row") made through the store's own session."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    seen = []
    real = llm_memory._one_new_note_at_a_time
    monkeypatch.setattr(llm_memory, "_one_new_note_at_a_time",
                        lambda s, project_id: (seen.append("lock"), real(s, project_id))[1])

    def on_execute(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("UPDATE") and "llm_memory" in statement and "llm_memory_review" not in statement:
            seen.append("row")

    event.listen(Engine, "before_cursor_execute", on_execute)
    return seen, lambda: event.remove(Engine, "before_cursor_execute", on_execute)


@pytest.mark.parametrize("name,data", NOTES)
def test_a_keep_that_brings_a_note_back_takes_the_project_lock_before_it_touches_the_row(monkeypatch, name, data):
    """The owner's Keep on a discarded note and the model's rewrite of that
    note take the same two locks. Both take the project lock FIRST and the
    row second, so on Postgres neither can hold the one the other waits for."""
    pid = f"cal-ord-{uuid.uuid4().hex[:8]}"
    stem = _stem(name)
    llm_memory.write(pid, stem, json.dumps(data), "c#1")
    llm_memory.review(pid, stem, "discard", _ver(pid, stem))
    seen, stop = _lock_then_row(monkeypatch)
    try:
        llm_memory.review(pid, stem, "keep", _ver(pid, stem))
        keep = list(seen)
        llm_memory.review(pid, stem, "discard", _ver(pid, stem))
        seen.clear()
        llm_memory.write(pid, stem, json.dumps({"again": True}), "c#2")
        revive = list(seen)
    finally:
        stop()
    assert keep == ["lock", "row"]                       # the Keep: project lock, then the mark
    assert revive[0] == "row" and revive[1] == "lock"    # the write: a replace that matches nothing takes no row lock
    assert revive.index("lock") < len(revive) - 1 and set(revive[revive.index("lock") + 1:]) == {"row"}


@pytest.mark.parametrize("rounds,limit", [(12, 50), (12, 1)])
def test_a_keep_and_a_rewrite_of_the_same_discarded_note_at_the_same_moment_both_end(monkeypatch, rounds, limit):
    """Two connections at once, one keeping a discarded note and one writing
    it again. Each ends: the Keep lands, or is told the note was written
    again, or (at the limit) is refused; the write lands or is refused for
    the limit. Neither is left waiting and neither fails with a database
    error. (SQLite lets one writer in at a time; the Postgres shards are
    where the two really meet.)"""
    import threading

    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    pid = f"cal-race-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "n0", json.dumps({"round": -1}), "c#0")
    for i in range(rounds):
        llm_memory.review(pid, "n0", "discard", _ver(pid, "n0"))
        version = _ver(pid, "n0")
        start = threading.Barrier(2)
        outcome = {}

        def keep():
            start.wait(timeout=20)
            try:
                llm_memory.review(pid, "n0", "keep", version)
                outcome["keep"] = "kept"
            except (llm_memory.MemoryConflict, llm_memory.MemoryRefused) as exc:
                outcome["keep"] = type(exc).__name__
            except Exception as exc:  # noqa: BLE001 -- the failure this test exists to catch
                outcome["keep"] = f"ERROR {type(exc).__name__}"

        def rewrite():
            start.wait(timeout=20)
            try:
                llm_memory.write_retrying(pid, "n0", json.dumps({"round": i}), f"c#{i + 1}")
                outcome["write"] = "written"
            except llm_memory.MemoryRefused:
                outcome["write"] = "MemoryRefused"
            except Exception as exc:  # noqa: BLE001
                outcome["write"] = f"ERROR {type(exc).__name__}"

        threads = [threading.Thread(target=keep), threading.Thread(target=rewrite)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not any(t.is_alive() for t in threads), f"round {i}: left waiting"
        assert outcome["keep"] in ("kept", "MemoryConflict", "MemoryRefused"), outcome
        assert outcome["write"] in ("written", "MemoryRefused"), outcome
        # Whatever the order, the note is whole and in the model's sight again.
        assert llm_memory.read(pid, "n0")["data"] in ({"round": i}, {"round": i - 1}, {"round": -1})
        assert len(llm_memory.listing(pid)) == 1

