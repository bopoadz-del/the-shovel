"""Whose note it is: an admin's turn writes the project's notes, any other
user's turn writes that user's own, and a turn reads the project's notes and
its own user's, nothing else. An admin's Keep makes a user's note the
project's. Through the tools and the index as a turn runs them (the caller
set as the signed-in request sets it), the store, the admin routes and the
migration; every test runs two different inputs."""
from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import json
import pathlib
import uuid

import pytest
import sqlalchemy as sa
from fastapi import HTTPException
from sqlalchemy.orm import sessionmaker

from app.agents.base import memory
from app.agents.core.tool_registry import ToolCall
from app.agents.driver import context
from app.core import llm_memory, privileges, users
from app.routers.admin import (MemoryReviewBody, admin_project_memory, admin_project_memory_reviews,
                               admin_review_project_memory)
from tests.test_llm_json_memory import _driver, _project, _run_one, _user, client  # noqa: F401

ADMIN = {"user_id": "boss", "role": "admin"}


@pytest.fixture()
def pid():
    return f"scope-{uuid.uuid4().hex[:10]}"


def _as(user, role, fn, *args):
    """``fn`` run on a turn of ``user``."""
    def go():
        privileges.set_caller_user(user)
        privileges.set_caller_role(role)
        out = fn(*args)
        return asyncio.run(out) if asyncio.iscoroutine(out) else out
    return contextvars.copy_context().run(go)


def _call(user, pid, tool, args=None, role="user"):
    handler = {"write_memory": memory.handle_write_memory, "read_memory": memory.handle_read_memory,
               "list_memory": memory.handle_list_memory}[tool]
    return _as(user, role, handler, ToolCall(agent=None, name=tool, args=args or {}, project_id=pid,
                                             conversation_id="conv-a", user_message="go"))


def _write(user, pid, name, data, role="user"):
    return _call(user, pid, "write_memory", {"name": name, "data": json.dumps(data)}, role)


def _seen(user, pid, role="user"):
    """The notes a turn of ``user`` lists: name -> whose."""
    got = _call(user, pid, "list_memory", role=role)
    assert got["ok"] is True
    return {n["name"]: n["whose"] for n in got["result"]["notes"]}


def _read(user, pid, name, role="user"):
    got = _call(user, pid, "read_memory", {"name": name}, role)
    return got["result"]["data"] if got["ok"] else None


def _index(user, pid, role="user"):
    return _as(user, role, context.notes_index, pid)


def _stored(pid):
    """Every row of the project, as the admin's list gives it, by owner and name."""
    return {(n["owner"], n["name"]): n for n in llm_memory.listing(pid, with_data=True, with_review=True)}


def _decide(pid, owner, name, decision):
    version = _stored(pid)[(owner, name)]["version"]
    return admin_review_project_memory(pid, name, MemoryReviewBody(decision=decision, version=version, owner=owner),
                                       auth=ADMIN)


@pytest.mark.parametrize("writer,reader", [("u1", "u2"), ("u2", "u1")])
def test_a_users_note_is_out_of_another_users_sight(pid, writer, reader):
    wrote = _write(writer, pid, "paths", {"by": writer})
    assert wrote["ok"] is True and wrote["result"]["kept_for"] == "this user: read on this user's turns only"
    assert _seen(writer, pid) == {"paths": "yours"}
    assert _read(writer, pid, "paths") == {"by": writer}
    assert "- paths | " in _index(writer, pid) and "| yours | not verified" in _index(writer, pid)
    # Another user, an admin's turn and a turn with no user see none of it.
    for user, role in ((reader, "user"), ("boss", "admin"), (None, None)):
        assert _seen(user, pid, role) == {}
        assert _read(user, pid, "paths", role) is None
        assert _index(user, pid, role) == ""


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_an_admins_note_is_in_every_users_sight(pid, name, data):
    wrote = _write("boss", pid, name, data, role="admin")
    assert wrote["ok"] is True and wrote["result"]["kept_for"] == "the project: read on every user's turn"
    for user, role in (("u1", "user"), ("u2", "user"), ("boss", "admin"), ("boss-2", "admin"), (None, None)):
        assert _seen(user, pid, role) == {name: "project"}
        assert _read(user, pid, name, role) == data
        assert f"- {name} | " in _index(user, pid, role) and "| project | not verified" in _index(user, pid, role)


@pytest.mark.parametrize("writer,reader", [("u1", "u2"), ("u2", "u1")])
def test_two_users_under_one_name_have_two_notes(pid, writer, reader):
    _write(writer, pid, "paths", {"by": writer})
    _write(reader, pid, "paths", {"by": reader})
    assert set(_stored(pid)) == {(writer, "paths"), (reader, "paths")}
    assert _read(writer, pid, "paths") == {"by": writer}
    assert _read(reader, pid, "paths") == {"by": reader}
    # Each write replaces its own user's note only.
    assert _write(writer, pid, "paths", {"by": writer, "again": True})["result"]["replaced"] is True
    assert _read(reader, pid, "paths") == {"by": reader}


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_a_user_cannot_write_under_a_project_notes_name(pid, name, data):
    _write("boss", pid, name, data, role="admin")
    before = _stored(pid)
    got = _write("u1", pid, name, {"mine": True})
    assert got["ok"] is False
    assert got["result"]["error"] == (f"a note named {name!r} is the project's and only an admin changes it; "
                                      "write what you learned under another name")
    assert _stored(pid) == before
    assert _write("u1", pid, f"{name}-2", {"mine": True})["ok"] is True


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_a_project_note_of_a_users_name_leaves_the_users_note_as_it_was(pid, name, data):
    _write("u1", pid, name, {"mine": 1})
    mine = _stored(pid)[("u1", name)]
    assert _write("boss", pid, name, data, role="admin")["result"]["replaced"] is False
    rows = _stored(pid)
    assert set(rows) == {("", name), ("u1", name)} and rows[("u1", name)] == mine
    assert _seen("u1", pid) == {name: "project"} and _read("u1", pid, name) == data
    assert _index("u1", pid).count(f"- {name} | ") == 1
    # The project note is discarded: the user's own is back in sight.
    _decide(pid, "", name, "discard")
    assert _seen("u1", pid) == {name: "yours"} and _read("u1", pid, name) == {"mine": 1}
    assert _seen("u2", pid) == {}


@pytest.mark.parametrize("limit", [2, 3])
def test_the_limit_counts_what_the_writers_turn_lists(monkeypatch, pid, limit):
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    for i in range(limit):
        assert _write("u1", pid, f"n{i}", {"i": i})["ok"] is True
    full = _write("u1", pid, "extra", {})
    assert full["ok"] is False and f"already read {limit} notes (the limit)" in full["result"]["error"]
    # It names the notes this user can replace, not the project's.
    assert "replace or reuse one of the user's own" in full["result"]["error"]
    # Another user and the project have all their places.
    for i in range(limit - 1):
        assert _write("u2", pid, f"m{i}", {"i": i})["ok"] is True
    # A project note over one of a user's names takes one place, not two; a
    # new project name takes one of every user's.
    assert _write("boss", pid, "m0", {"p": 1}, role="admin")["ok"] is True
    assert _write("u2", pid, "last", {})["ok"] is True
    assert _write("u2", pid, "over", {})["ok"] is False
    assert len(_seen("u2", pid)) == limit
    # At its own limit the project is told of its own notes.
    for i in range(limit - 1):
        assert _write("boss", pid, f"p{i}", {}, role="admin")["ok"] is True
    told = _write("boss", pid, "one-more", {}, role="admin")
    assert told["ok"] is False
    assert f"this project already holds {limit} notes (the limit)" in told["result"]["error"]
    assert "the user's own" not in told["result"]["error"]
    # A write over a note already held needs no place.
    assert _write("u2", pid, "last", {"again": 1})["ok"] is True


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_keep_on_a_users_note_makes_it_verified_and_the_projects(pid, name, data):
    _write("u1", pid, name, data)
    _write("u2", pid, name, {"other": True})
    done = _decide(pid, "u1", name, "keep")
    assert done["review"] == "kept"
    rows = _stored(pid)
    assert set(rows) == {("", name), ("u2", name)}
    assert rows[("", name)]["review"] == "kept" and rows[("", name)]["data"] == data
    assert rows[("u2", name)]["review"] == ""
    for user in ("u1", "u2", "u3"):
        assert _seen(user, pid) == {name: "project"} and _read(user, pid, name) == data
        assert "| project | kept by the owner (verified)" in _index(user, pid)
    (record,) = admin_project_memory_reviews(pid, auth=ADMIN)["reviews"]
    assert (record["decision"], record["note_owner"], record["data"]) == ("keep", "u1", data)


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_keep_on_a_users_note_is_refused_while_the_project_holds_the_name(pid, name, data):
    _write("u1", pid, name, {"mine": 1})
    _write("boss", pid, name, data, role="admin")
    before = _stored(pid)
    with pytest.raises(HTTPException) as refused:
        _decide(pid, "u1", name, "keep")
    assert refused.value.status_code == 422 and "already has a note named" in refused.value.detail
    assert _stored(pid) == before
    assert admin_project_memory_reviews(pid, auth=ADMIN)["count"] == 0
    # A discarded project note gives way; its content stays in the record.
    _decide(pid, "", name, "discard")
    _decide(pid, "u1", name, "keep")
    assert set(_stored(pid)) == {("", name)} and _read("u2", pid, name) == {"mine": 1}
    log = admin_project_memory_reviews(pid, auth=ADMIN)["reviews"]
    assert [(r["decision"], r["note_owner"], r["data"]) for r in log] == [("discard", "", data),
                                                                          ("keep", "u1", {"mine": 1})]


@pytest.mark.parametrize("limit", [1, 2])
def test_keep_on_a_users_note_needs_a_place_among_the_projects(monkeypatch, pid, limit):
    _write("u1", pid, "mine", {"n": limit})
    for i in range(limit):
        _write("boss", pid, f"p{i}", {"i": i}, role="admin")
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    before = _stored(pid)
    with pytest.raises(HTTPException) as refused:
        _decide(pid, "u1", "mine", "keep")
    assert refused.value.status_code == 422 and f"the limit is {limit}" in refused.value.detail
    assert _stored(pid) == before
    _decide(pid, "", "p0", "discard")
    assert _decide(pid, "u1", "mine", "keep")["review"] == "kept"


@pytest.mark.parametrize("writer,reader", [("u1", "u2"), ("u2", "u1")])
def test_discard_on_a_users_note_touches_that_users_only(pid, writer, reader):
    _write(writer, pid, "paths", {"by": writer})
    _write(reader, pid, "paths", {"by": reader})
    _decide(pid, writer, "paths", "discard")
    assert _seen(writer, pid) == {} and _read(writer, pid, "paths") is None
    assert _seen(reader, pid) == {"paths": "yours"}
    assert _stored(pid)[(writer, "paths")]["review"] == "discarded"
    (record,) = admin_project_memory_reviews(pid, auth=ADMIN)["reviews"]
    assert (record["decision"], record["note_owner"]) == ("discard", writer)
    # A decision names its note's owner: the project has none of this name.
    with pytest.raises(HTTPException) as missing:
        admin_review_project_memory(pid, "paths", MemoryReviewBody(decision="keep", version="v"), auth=ADMIN)
    assert missing.value.status_code == 404


@pytest.mark.parametrize("user,role", [(None, None), ("", "user"), (None, "admin")])
def test_a_turn_with_no_known_user_writes_nothing(pid, user, role):
    got = _write(user, pid, "paths", {"a": 1}, role)
    assert got["ok"] is False and "no signed-in user, so it keeps no note" in got["result"]["error"]
    assert got["trace"]["ok"] is False
    assert _stored(pid) == {}


@pytest.mark.parametrize("name,data", [("paths", {"ask_first": "which bill"}), ("how-to", [{"start": "list"}])])
def test_a_turn_with_no_known_user_reads_the_projects_notes_and_no_users(pid, name, data):
    _write("u1", pid, "of-u1", {"mine": 1})
    _write("u2", pid, "of-u2", {"mine": 2})
    _write("boss", pid, name, data, role="admin")
    assert _seen(None, pid, None) == {name: "project"}
    assert _read(None, pid, name, None) == data
    index = _index(None, pid, None)
    assert f"- {name} | " in index
    for theirs in ("of-u1", "of-u2"):
        assert _read(None, pid, theirs, None) is None
        assert theirs not in index


@pytest.mark.parametrize("writer,reader", [("u1", "u2"), ("u2", "u1")])
def test_a_told_figure_is_checked_against_the_same_users_earlier_note_only(pid, writer, reader):
    told = {"told_by_user": True, "level": 418}
    llm_memory.write(pid, "site", told, told_from=["the level is 418"], owner=writer)
    # The writer's own earlier version backs the figure; another user's does not.
    assert llm_memory.write(pid, "site", told, owner=writer)["created"] is False
    with pytest.raises(llm_memory.ToldRefused):
        llm_memory.write(pid, "site", told, owner=reader)
    assert set(_stored(pid)) == {(writer, "site")}


@pytest.mark.parametrize("taken", ["paths", "how-to"])
def test_a_name_the_project_takes_while_a_user_waits_is_refused(monkeypatch, pid, taken):
    """The admin's note becomes visible at the moment the new-note lock is
    granted: the user's note is not written beside it."""
    real = llm_memory._one_new_note_at_a_time

    def admin_commits_first(session, project_id):
        real(session, project_id)
        session.add(llm_memory.LlmMemory(project_id=project_id, name=taken, data="{}", size_bytes=2,
                                         written_at=llm_memory._now(), written_by_turn="boss#1"))
        session.flush()

    monkeypatch.setattr(llm_memory, "_one_new_note_at_a_time", admin_commits_first)
    with pytest.raises(llm_memory.MemoryRefused, match="only an admin"):
        llm_memory.write(pid, taken, {"mine": 1}, owner="u1")


@pytest.mark.parametrize("tag", ["one", "two"])
def test_the_admins_list_says_whose_each_note_is(pid, tag):
    email = f"scope-{tag}-{uuid.uuid4().hex[:8]}@x.com"
    known = f"id-{uuid.uuid4().hex[:8]}"
    users.ensure_user_exists(known, email=email)
    gone = f"gone-{tag}"
    _write(known, pid, "a", {})
    _write(gone, pid, "b", {})
    _write("boss", pid, "c", {}, role="admin")
    got = admin_project_memory(pid, auth=ADMIN)
    assert {n["name"]: (n["owner"], n["owner_label"]) for n in got["notes"]} == {
        "a": (known, email), "b": (gone, f"unknown user {gone}"), "c": ("", "Project")}
    # A note outlives its user, and the admin can still decide on it.
    assert _decide(pid, gone, "b", "keep")["review"] == "kept"


@pytest.mark.parametrize("words", [
    "- When the user stops your answer or corrects it, write a note of how to work before you answer again: "
    "what went wrong and what to do next time, in your own words. A figure goes in a note only when the user "
    "asks you to keep it.",
    "- These rules come before any note. The project's notes come before a user's own notes."])
def test_the_standing_rules_hold_the_owners_two_lines(words):
    lines = context.standing_rules().splitlines()
    assert words in lines[lines.index("Your notes"):]


@pytest.mark.parametrize("words", [
    "A note you write on an admin's turn is the project's and is read on every user's turn.",
    "Notes never leave their project."])
def test_the_one_text_about_notes_says_whose_they_are(words):
    for schema in (memory.WRITE_SCHEMA, memory.READ_SCHEMA, memory.LIST_SCHEMA):
        assert words in schema["function"]["description"]
    assert "Notes belong to this project only" not in memory.NOTES_ARE


@pytest.mark.parametrize("said,note", [("Remember the level is 418.", {"level": 418}),
                                       ("Keep this: 6 day week.", {"days": 6})])
def test_a_users_words_kept_for_everyone_are_not_read_as_the_next_users(pid, said, note):
    told = {"told_by_user": True, "user_asked": said, **note}
    llm_memory.write(pid, "told", told, told_from=[said], owner="u1")
    whose = {user: _call(user, pid, "read_memory", {"name": "told"})["result"].get("whose") for user in ("u1", "u2")}
    assert whose == {"u1": "this user's own", "u2": None}
    _decide(pid, "u1", "told", "keep")
    for user in ("u1", "u2"):
        got = _call(user, pid, "read_memory", {"name": "told"})["result"]
        assert "may be another user of this project" in got["whose"] and got["data"] == told


@pytest.mark.parametrize("role,kept_for", [
    ("user", "this user: read on this user's turns only"), ("admin", "the project: read on every user's turn")])
def test_a_note_written_through_the_chat_belongs_to_the_signed_in_user_or_the_project(
        client, monkeypatch, role, kept_for):  # noqa: F811
    h = _user(client, "scope", role=role)
    pid = _project(client, h, f"Scope {role}")
    wrote, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "paths", "data": '{"a": 1}'})
    assert wrote["ok"] is True and wrote["result"]["kept_for"] == kept_for
    me = client.get("/v1/users/me", headers=h).json()
    (owner, _name), = _stored(pid)
    assert owner == (me["user_id"] if role == "user" else llm_memory.PROJECT)
    read, seen = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": "paths"})
    assert read["result"]["data"] == {"a": 1}
    whose = "yours" if role == "user" else "project"
    assert f"| {whose} | not verified by the owner" in seen[0]["messages"][0]["content"]


# -- the table made before notes had an owner --------------------------------

OLD_NOTES = [("p1", "paths", '{"a": 1}', "kept"), ("p2", "paths", "[2]", "discarded")]
_OLD_COLUMNS = ("project_id VARCHAR NOT NULL, name VARCHAR NOT NULL, data TEXT NOT NULL, size_bytes INTEGER NOT NULL, "
                "written_at VARCHAR NOT NULL, written_by_turn VARCHAR NOT NULL DEFAULT '', "
                "review VARCHAR NOT NULL DEFAULT '', reviewed_at VARCHAR NOT NULL DEFAULT '', "
                "reviewed_by VARCHAR NOT NULL DEFAULT ''")
_OLD_REVIEW = ("CREATE TABLE llm_memory_review (id INTEGER PRIMARY KEY, project_id VARCHAR NOT NULL, "
               "name VARCHAR NOT NULL, decision VARCHAR NOT NULL, data TEXT NOT NULL, note_written_at VARCHAR NOT NULL, "
               "note_written_by_turn VARCHAR NOT NULL DEFAULT '', decided_at VARCHAR NOT NULL, "
               "decided_by VARCHAR NOT NULL DEFAULT '')")


def _old_tables(conn, key):
    conn.execute(sa.text(f"CREATE TABLE llm_memory ({_OLD_COLUMNS}, {key}PRIMARY KEY (project_id, name))"))
    conn.execute(sa.text(_OLD_REVIEW))
    conn.execute(sa.text("INSERT INTO llm_memory_review (id, project_id, name, decision, data, note_written_at, "
                         "decided_at) VALUES (1, 'p1', 'paths', 'keep', '{}', 't0', 't1')"))
    for project, name, data, review in OLD_NOTES:
        conn.execute(sa.text("INSERT INTO llm_memory (project_id, name, data, size_bytes, written_at, review) "
                             "VALUES (:p, :n, :d, 3, 't0', :r)"), {"p": project, "n": name, "d": data, "r": review})


def _shape(conn):
    look = sa.inspect(conn)
    rows = conn.execute(sa.text("SELECT project_id, name, data, review, owner FROM llm_memory ORDER BY project_id"))
    marks = conn.execute(sa.text("SELECT note_owner FROM llm_memory_review"))
    return (look.get_pk_constraint("llm_memory")["constrained_columns"], [tuple(r) for r in rows],
            [r[0] for r in marks])


AFTER = (["project_id", "name", "owner"], [(*note, "") for note in OLD_NOTES], [""])


def _migration():
    path = next((pathlib.Path(__file__).resolve().parents[1] / "alembic" / "versions").glob("*_llm_memory_owner.py"))
    spec = importlib.util.spec_from_file_location("llm_memory_owner_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def old_database(tmp_path):
    """An engine on an empty place of its own: a new SQLite file, or on
    Postgres a schema dropped at the end."""
    from app.core.db import get_database_url, get_engine

    if not get_database_url().startswith("postgresql"):
        made = sa.create_engine(f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
        yield made
        made.dispose()
        return
    schema = f"old_{uuid.uuid4().hex[:10]}"
    with get_engine().begin() as conn:
        conn.execute(sa.text(f"CREATE SCHEMA {schema}"))
    made = sa.create_engine(get_database_url(), connect_args={"options": f"-csearch_path={schema}"})
    try:
        yield made
    finally:
        made.dispose()
        with get_engine().begin() as conn:
            conn.execute(sa.text(f"DROP SCHEMA {schema} CASCADE"))


@pytest.mark.parametrize("key", ["", "CONSTRAINT llm_memory_pkey "])
def test_the_migration_makes_every_note_the_projects_and_runs_twice(old_database, key):
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    module = _migration()
    with old_database.begin() as conn:
        _old_tables(conn, key)
    for _ in range(2):
        with old_database.begin() as conn:
            with Operations.context(MigrationContext.configure(conn)):
                module.upgrade()
            assert _shape(conn) == AFTER
    with old_database.begin() as conn:
        conn.execute(sa.text("INSERT INTO llm_memory (project_id, name, owner, data, size_bytes, written_at) "
                             "VALUES ('p1', 'paths', 'u1', '{}', 2, 't2')"))
    with pytest.raises(RuntimeError, match="not reversible"):
        module.downgrade()


def _open_store_on(monkeypatch, tmp_path, key):
    url = f"sqlite:///{(tmp_path / 'store.db').as_posix()}"
    eng = sa.create_engine(url)
    with eng.begin() as conn:
        _old_tables(conn, key)
    monkeypatch.setattr(llm_memory, "engine", eng)
    monkeypatch.setattr(llm_memory, "SessionLocal", sessionmaker(bind=eng))
    monkeypatch.setattr(llm_memory, "get_database_url", lambda: url)
    monkeypatch.setattr(llm_memory, "_initialized_for_url", None)
    return eng


@pytest.mark.parametrize("key", ["", "CONSTRAINT llm_memory_pkey "])
def test_the_store_rebuilds_an_old_table_under_the_new_key(monkeypatch, tmp_path, key):
    eng = _open_store_on(monkeypatch, tmp_path, key)
    llm_memory.init_db()
    with eng.connect() as conn:
        assert _shape(conn) == AFTER
    assert llm_memory.read("p1", "paths", owner="u1")["data"] == {"a": 1}
    llm_memory.write("p2", "paths", {"mine": 1}, owner="u1")
    assert {n["owner"] for n in llm_memory.listing("p2", with_review=True)} == {"", "u1"}


@pytest.mark.parametrize("key", ["", "CONSTRAINT llm_memory_pkey "])
def test_a_table_already_under_the_new_key_is_not_rebuilt_or_locked(monkeypatch, tmp_path, key):
    eng = _open_store_on(monkeypatch, tmp_path, key)
    ran = []
    sa.event.listen(eng, "before_cursor_execute", lambda conn, cur, statement, *rest: ran.append(statement))
    llm_memory.init_db()
    assert "BEGIN IMMEDIATE" in ran
    ran.clear()
    monkeypatch.setattr(llm_memory, "_initialized_for_url", None)
    llm_memory.init_db()
    assert ran and not [s for s in ran if s.startswith(("BEGIN", "DROP", "INSERT", "CREATE", "ALTER"))]


@pytest.mark.parametrize("breaks_at", ["INSERT INTO llm_memory_new", "ALTER TABLE llm_memory_new"])
def test_a_rebuild_that_breaks_leaves_the_old_table_whole(monkeypatch, tmp_path, breaks_at):
    eng = _open_store_on(monkeypatch, tmp_path, "")

    def _break(conn, cursor, statement, parameters, ctx, executemany):
        if statement.startswith(breaks_at):
            raise RuntimeError("stopped half way")

    sa.event.listen(eng, "before_cursor_execute", _break)
    with pytest.raises(RuntimeError, match="half way"):
        llm_memory.init_db()
    sa.event.remove(eng, "before_cursor_execute", _break)
    look = sa.inspect(eng)
    assert "llm_memory_new" not in look.get_table_names()
    with eng.connect() as conn:
        held = conn.execute(sa.text("SELECT project_id, name, data, review FROM llm_memory ORDER BY project_id"))
        assert [tuple(r) for r in held] == OLD_NOTES
    llm_memory.init_db()
    with eng.connect() as conn:
        assert _shape(conn) == AFTER
