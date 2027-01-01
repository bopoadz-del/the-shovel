"""A chat, an admin-only block and a stored file are refused to a stranger the
same way as one that does not exist, on every way in: HTTP, a chain, a queued
job, an MCP tool call and the assistant's own tool call. The owner and an admin
keep what they had.

Where each is decided:
1. chats: ``app.routers.exports._require_conversation_in_project``;
2. queued jobs: ``app.blocks.async_processor.AsyncProcessorBlock`` (``__init__``
   keeps who queued each job, ``list_jobs`` and the rest read it);
3. files: ``app.core.privileges.without_hidden_files``, called by
   ``UniversalBlock.process_for_caller``. ``app.agents.core.tools._run_tool_call``
   and the MCP server's ``_call_tool`` lead there, and
   ``app.routers.upload.upload_v1`` records whose a file is.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core import agent_memory, byte_store, jwt_auth, privileges, projects
from app.core.conversation_wbs import load_conversation_wbs, stage_conversation_wbs
from app.core.db import SessionLocal
from app.core.models import Document, Project, User
from app.core.privileges import set_caller_role, set_caller_user

SECRETS = ["agreed amount 41", "crane hire closes on Tuesday"]


@pytest.fixture(autouse=True)
def nobody_signed_in():
    _as(None)
    yield
    _as(None)


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


def _as(user_id, role="user"):
    set_caller_user(user_id)
    set_caller_role(role if user_id else None)


def _person(role="user"):
    """A signed-in person: a stored user and a real token."""
    uid = uuid.uuid4().hex[:10]
    with SessionLocal() as s:
        s.add(User(id=uid, email=f"p-{uid}@example.com", role=role, created_at="t",
                   email_verified=True))
        s.commit()
    return SimpleNamespace(id=uid, role=role,
                           headers={"Authorization": f"Bearer {jwt_auth.create_token(uid)}"})


@pytest.fixture
def people(client):
    return SimpleNamespace(owner=_person(), writer=_person(), stranger=_person(),
                           admin=_person("admin"))


def _project(owner, shared=False):
    pid = projects.create_project("Synthetic Quay Works", user_id=owner.id)["id"]
    if shared:
        with SessionLocal() as s:
            s.get(Project, pid).origin = "admin_drive_approved"
            s.commit()
    return pid


# -- 1. a conversation is exported by the people it belongs to -----------------

def _chat(pid, writer, text="the rate is 41", ws=True):
    cid = f"ws-{pid}-{uuid.uuid4().int % 10**12}" if ws else f"chat-{uuid.uuid4().hex}"
    agent_memory.get_or_create_conversation(
        cid, "project-assistant", project_id=pid, owner_id=writer and writer.id)
    agent_memory.append_message(cid, "assistant", text)
    _stage(cid)
    return cid


def _stage(cid):
    stage_conversation_wbs(cid, {"brief": "quay fence", "activities": [
        {"id": "A1", "name": "Quay fence", "duration_days": 5}]})


def _export(client, who, pid, cid, door):
    base = f"/v1/projects/{pid}"
    if door == "brief":
        return client.post(f"{base}/export/schedule-from-brief", headers=who.headers,
                           json={"conversation_id": cid})
    if door == "schedule":
        return client.post(f"{base}/conversations/{cid}/export/schedule", headers=who.headers)
    return client.post(f"{base}/conversations/{cid}/export", headers=who.headers)


DOORS = ["answer", "schedule", "brief"]


@pytest.mark.parametrize("door", DOORS)
def test_a_stranger_exports_a_chat_like_one_that_does_not_exist(client, people, door):
    pid = _project(people.owner, shared=True)
    cid = _chat(pid, people.writer)
    for who in (people.writer, people.owner, people.admin):
        assert _export(client, who, pid, cid, door).status_code == 200
    refused = _export(client, people.stranger, pid, cid, door)
    absent = _export(client, people.stranger, pid, f"ws-{pid}-77", door)
    assert (refused.status_code, refused.json()) == (absent.status_code, absent.json())
    assert refused.status_code == 404


@pytest.mark.parametrize("ws, status", [(True, 404), (False, 200)])
def test_a_chat_with_no_recorded_writer_follows_the_readers_rule(client, people, ws, status):
    """A workspace chat stays with the project's owner; any other is read by
    whoever can open the project, as before."""
    pid = _project(people.owner, shared=True)
    cid = _chat(pid, None, ws=ws)
    assert _export(client, people.stranger, pid, cid, "answer").status_code == status
    assert _export(client, people.owner, pid, cid, "answer").status_code == 200


@pytest.mark.parametrize("end", [agent_memory.delete_conversation, agent_memory.clear_conversation])
def test_a_chat_that_ended_leaves_no_programme_behind(client, people, end):
    pid = _project(people.owner, shared=True)
    cid = _chat(pid, people.writer)
    end(cid)
    assert load_conversation_wbs(cid) is None
    for who in (people.writer, people.stranger, people.owner):
        assert _export(client, who, pid, cid, "schedule").status_code == 404


@pytest.mark.parametrize("door", ["schedule", "brief"])
def test_a_programme_left_by_an_earlier_deletion_stays_with_the_owner(client, people, door):
    pid = _project(people.owner, shared=True)
    cid = f"ws-{pid}-41"
    _stage(cid)
    assert _export(client, people.stranger, pid, cid, door).status_code == 404
    assert _export(client, people.owner, pid, cid, door).status_code == 200


@pytest.mark.parametrize("door", DOORS)
def test_a_chat_is_exported_only_under_its_own_project(client, people, door):
    here, there = _project(people.owner), _project(people.owner)
    cid = _chat(there, people.owner)
    assert _export(client, people.owner, here, cid, door).status_code == 404
    assert _export(client, people.owner, here, f"ws-{there}-9", door).status_code == 404


# -- 2. an admin-only block stays admin-only when it is queued -----------------

def _run(client, who, block, params):
    r = client.post("/v1/execute", headers=who.headers,
                    json={"block": block, "input": None, "params": params})
    assert r.status_code == 200, r.text
    return r.json()


def _queue(client, who, task, args):
    out = _run(client, who, "async_processor", {"action": "dispatch", "task": task, "args": args})
    return out["result"]["job_id"]


def _job(client, who, job_id):
    for _ in range(300):
        got = _run(client, who, "async_processor", {"action": "result", "job_id": job_id})["result"]
        if got.get("ready") or got["status"] == "error":
            return got
        time.sleep(0.02)
    raise AssertionError("the job did not finish")


@pytest.mark.parametrize("task", ["local_drive.list", "ml_loop.export_tables"])
def test_a_queued_admin_only_block_is_not_there_for_a_user(client, people, monkeypatch, task):
    from app.blocks import BLOCK_REGISTRY
    ran = []

    class Probe:
        async def execute(self, *_a):
            ran.append(task)
            return {"result": {"status": "success"}}
    monkeypatch.setitem(BLOCK_REGISTRY, task.split(".")[0], Probe)
    refused = _job(client, people.stranger, _queue(client, people.stranger, task, {}))["result"]
    absent = _job(client, people.stranger, _queue(client, people.stranger, "no_such.list", {}))["result"]
    assert not ran
    assert refused == json.loads(json.dumps(absent).replace("no_such", task.split(".")[0]))
    done = _job(client, people.admin, _queue(client, people.admin, task, {}))["result"]
    assert (ran, done) == ([task], {"status": "success"})


def test_a_queued_listing_does_not_name_a_strangers_file(client, people, monkeypatch, tmp_path):
    # A folder of its own: a listing names 500 files at most, and the folder
    # every test stores in can hold more.
    for folder in ("DOCUMENT_STORE_ROOT", "LOCAL_DRIVE_ROOT"):
        monkeypatch.setenv(folder, str(tmp_path))
    path = _upload(client, people.owner, SECRETS[0])
    name = os.path.basename(path)
    args = {"path": ".", "folder_path": "."}
    seen = _job(client, people.stranger, _queue(client, people.stranger, "local_drive.list", args))
    assert name not in json.dumps(seen)
    assert name in json.dumps(
        _job(client, people.admin, _queue(client, people.admin, "local_drive.list", args)))


@pytest.mark.parametrize("task, user_sent", [("local_drive.list", False), ("file_hasher.hash", True)])
def test_celery_is_not_sent_an_admin_only_block_for_a_user(task, user_sent):
    from app.blocks.async_processor import AsyncProcessorBlock
    queue, sent = AsyncProcessorBlock(), []

    class Celery:
        def send_task(self, name, kwargs):
            sent.append(name)
            return SimpleNamespace(id="1")
    queue._celery = Celery()
    for role, expected in (("user", user_sent), ("admin", True)):
        sent.clear()
        _as("someone", role)
        asyncio.run(queue.dispatch({"task": task}, {}))
        assert bool(sent) is expected, role


@pytest.mark.parametrize("action", ["status", "result", "cancel"])
def test_a_job_is_read_and_cancelled_by_the_person_who_queued_it(client, people, action):
    job = _queue(client, people.writer, "sleep", {"seconds": 0})
    _job(client, people.writer, job)

    def ask(who, job_id):
        return _run(client, who, "async_processor", {"action": action, "job_id": job_id})["result"]

    def listed(who):
        jobs = _run(client, who, "async_processor", {"action": "list"})["result"]["jobs"]
        return job in {j["job_id"] for j in jobs}
    refused, absent = ask(people.stranger, job), ask(people.stranger, "job-none")
    assert refused == {**absent, "job_id": job} and refused["error"] == "Job not found"
    assert not listed(people.stranger)
    for who in (people.writer, people.admin):
        assert "error" not in ask(who, job) and listed(who)


# -- 3. a stored file is opened by the people it belongs to --------------------

def _upload(client, who, text, pid=None):
    """A real upload; the path its bytes were stored at."""
    r = client.post("/v1/upload", headers=who.headers, data={"project_id": pid} if pid else {},
                    files={"file": ("note.txt", io.BytesIO(text.encode()), "text/plain")})
    assert r.status_code == 200, r.text
    return os.path.join(os.path.realpath(byte_store.store_root()), r.json()["stored_as"])


def _document(pid, text, **metadata):
    path = byte_store.allocate_path(f"{uuid.uuid4().hex[:8]}_note.txt")
    byte_store.write_bytes(path, text.encode())
    did = projects.add_document(pid, "note.txt", stored_as=os.path.basename(path), file_path=path,
                                metadata=metadata or None)["id"]
    return did, os.path.realpath(path)


def _preview(did, text):
    path = projects._preview_cache_path({"id": did, "original_name": "note.txt"})
    byte_store.file_crypto.write_document(path, text.encode())
    return os.path.realpath(path)


def _by_http(client, who, path):
    return _run(client, who, "file_hasher", {"file_path": path})["result"]


def _by_chain(client, who, path):
    out = client.post("/chain", headers=who.headers, json={
        "steps": [{"block": "file_hasher", "params": {"file_path": path}}]}).json()
    return out["results"][0]["result"]["result"]


def _by_queue(client, who, path):
    return _job(client, who, _queue(client, who, "file_hasher.hash", {"file_path": path}))["result"]


def _by_mcp(client, who, path):
    return _mcp(who, "file_hasher", {"file_path": path})["result"]


def _mcp(who, tool, params):
    from app.routers import mcp
    if not mcp.mcp_router_available():
        pytest.skip("the MCP package is not installed")
    from mcp.types import CallToolRequest
    server = mcp._build_server({"user_id": who.id, "role": who.role})
    reply = asyncio.run(server.request_handlers[CallToolRequest](CallToolRequest(
        method="tools/call", params={"name": tool, "arguments": {"params": params}})))
    return json.loads(reply.root.content[0].text)


WAYS = [_by_http, _by_chain, _by_queue, _by_mcp]


def _reads(client, way, who, path):
    """True when the file was opened; a refusal must be the missing file's own answer."""
    out = way(client, who, path)
    if out["status"] == "success":
        assert out["hashes"]
        return True
    gone = os.path.join(os.path.dirname(path), "nothing-here.txt")
    absent = json.dumps(way(client, who, gone)).replace("nothing-here.txt", os.path.basename(path))
    assert out == json.loads(absent)
    return False


@pytest.mark.parametrize("copy", ["stored", "preview"])
@pytest.mark.parametrize("way", WAYS)
def test_a_projects_file_is_not_opened_by_its_path_by_a_stranger(client, people, way, copy):
    did, path = _document(_project(people.owner), SECRETS[0])
    if copy == "preview":
        path = _preview(did, SECRETS[0])
    assert _reads(client, way, people.owner, path)
    assert _reads(client, way, people.admin, path)
    assert not _reads(client, way, people.stranger, path)


@pytest.mark.parametrize("way", WAYS)
def test_an_upload_outside_a_project_is_opened_by_its_uploader(client, people, way):
    path = _upload(client, people.writer, SECRETS[1])
    assert _reads(client, way, people.writer, path)
    assert _reads(client, way, people.admin, path)
    assert not _reads(client, way, people.stranger, path)


@pytest.mark.parametrize("shared, reads", [(True, True), (False, False)])
def test_a_shared_projects_file_is_read_by_everyone_who_can_open_it(client, people, shared, reads):
    _did, path = _document(_project(people.owner, shared=shared), SECRETS[1])
    assert _reads(client, _by_http, people.stranger, path) is reads


@pytest.mark.parametrize("who, reads", [("writer", True), ("owner", True), ("stranger", False)])
def test_a_chats_file_is_read_by_its_uploader_and_the_projects_owner(client, people, who, reads):
    pid = _project(people.owner, shared=True)
    _did, path = _document(pid, SECRETS[0], session_id=f"ws-{pid}-1", uploader_id=people.writer.id)
    assert _reads(client, _by_http, getattr(people, who), path) is reads


@pytest.mark.parametrize("name", [".secret_key", "the_fork.db"])
def test_the_apps_own_files_are_not_opened_by_a_user(client, people, name):
    path = os.path.join(os.path.realpath(os.environ["DATA_DIR"]), name)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(b"synthetic")
    assert not _reads(client, _by_http, people.owner, path)


@pytest.mark.parametrize("spelling", ["relative", "dotted", "spaced"])
def test_another_spelling_of_the_path_changes_nothing(people, spelling):
    _did, path = _document(_project(people.owner), SECRETS[0])
    folder, name = os.path.split(path)
    said = {"relative": lambda: os.path.relpath(path),
            "dotted": lambda: os.path.join(folder, "preview_cache", "..", name),
            "spaced": lambda: f" {path} "}
    os.makedirs(os.path.join(folder, "preview_cache"), exist_ok=True)
    asked = {"steps": [{"photos": (said[spelling](),)}], "text": "note.txt"}
    _as(people.stranger.id)
    changed, marked = privileges.without_hidden_files(asked)
    assert marked and not os.path.exists(changed["steps"][0]["photos"][0].strip())
    assert changed["text"] == "note.txt" and privileges.as_asked(changed) == asked
    _as(people.owner.id)
    assert privileges.without_hidden_files(asked) == (asked, False)


@pytest.mark.parametrize("folder", ["store", "preview", "data"])
def test_a_folder_of_the_store_is_not_listed_by_its_path(people, folder):
    did, path = _document(_project(people.owner), SECRETS[0])
    where = {"store": os.path.dirname(path), "preview": os.path.dirname(_preview(did, "x")),
             "data": os.environ["DATA_DIR"]}[folder]
    _as(people.owner.id)
    changed, marked = privileges.without_hidden_files({"folder_path": where})
    assert marked and not os.path.exists(changed["folder_path"])
    _as(people.admin.id, "admin")
    assert privileges.without_hidden_files({"folder_path": where}) == ({"folder_path": where}, False)


@pytest.mark.parametrize("value", ["a plain question", "a\0b", 7, None, ["no such file.pdf"], __file__])
def test_what_is_no_stored_file_reaches_the_block_unchanged(people, value):
    _as(people.stranger.id)
    changed, marked = privileges.without_hidden_files(value)
    assert changed is value and marked is False


@pytest.mark.parametrize("text", SECRETS)
def test_work_outside_a_request_opens_every_stored_file(people, text):
    from app.blocks.file_hasher import FileHasherBlock
    _did, path = _document(_project(people.owner), text)
    _as(None)
    out = asyncio.run(FileHasherBlock().execute(None, {"file_path": path}))
    assert out["result"]["status"] == "success" and out["result"]["size"] >= len(text)


@pytest.mark.parametrize("stored, asked, found", [
    ("stored_as", "note-a.txt", True), ("file_path", "note-b.txt", True), (None, "note-c.txt", False)])
def test_a_stored_file_is_known_by_its_name_or_its_recorded_path(people, tmp_path, stored, asked, found):
    folder = byte_store.store_root() if stored == "stored_as" else str(tmp_path)
    path = os.path.join(folder, f"{uuid.uuid4().hex}-{asked}")
    kept = {"stored_as": os.path.basename(path), "file_path": path}
    pid = _project(people.owner)
    projects.add_document(pid, asked, **({stored: kept[stored]} if stored else {}))
    got = projects.documents_of_stored_file(path)
    assert [d["project_id"] for d in got] == ([pid] if found else [])
    # The same name in another folder is another file.
    assert projects.documents_of_stored_file(str(tmp_path / "other" / os.path.basename(path))) == []


@pytest.mark.parametrize("inside", ["", "preview_cache", "learning/x.json"])
def test_stored_data_is_the_store_and_the_data_folder(monkeypatch, tmp_path, inside):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DOCUMENT_STORE_ROOT", str(tmp_path / "store"))
    for root in ("data", "store"):
        assert projects.in_stored_data(str(tmp_path / root / inside))
    assert not projects.in_stored_data(str(tmp_path / "data-of-another-app" / inside))


@pytest.mark.parametrize("name", ["note.txt", "level_2_plan.pdf"])
def test_an_uploads_mark_names_one_uploader_and_cannot_be_moved(name):
    stored = byte_store.upload_name(name, "first")
    assert stored.endswith(f"_{name}") and stored != byte_store.upload_name(name, "first")
    path = os.path.join(byte_store.store_root(), stored)
    assert byte_store.uploaded_by(path, "first") and not byte_store.uploaded_by(path, "second")
    elsewhere = os.path.join(byte_store.store_root(), "preview_cache", stored)
    assert not byte_store.uploaded_by(elsewhere, "first")
    assert not byte_store.uploaded_by(os.path.join(byte_store.store_root(), name), "first")


def _echo_block(fails):
    """A block whose answer, or error, repeats the path it was given."""
    from app.core.universal_base import UniversalBlock

    class Echo(UniversalBlock):
        name = "echo"
        required_input_fields = ["file_path"]

        async def process(self, input_data, params=None):
            assert not os.path.exists(params["file_path"])
            if fails:
                raise ValueError(f"cannot open {params['file_path']}")
            return {"status": "error", "error": f"File not found: {params['file_path']}"}
    return Echo()


@pytest.mark.parametrize("fails", [True, False])
def test_the_answer_repeats_the_path_as_the_caller_wrote_it(people, fails):
    _did, path = _document(_project(people.owner), SECRETS[0])
    _as(people.stranger.id)
    (marked,), _ = privileges.without_hidden_files([path])
    assert marked != path
    for given in (path, marked):  # a tool resolves the path before the block sees it
        out = asyncio.run(_echo_block(fails).execute(None, {"file_path": given}))
        assert "absent-" not in json.dumps(out)
        assert out["metadata"]["file_path"] == path and path in out["result"]["error"]
        short = asyncio.run(_echo_block(fails).execute({"file_path": " "}, {"other": given}))
        assert short["metadata"]["other"] == path and short["result"]["details"]


# -- the assistant's own tools -------------------------------------------------

def _tool(name, args, pid):
    from app.agents.runtime import Agent
    helper = Agent(name="helper", description="d", system_prompt="s",
                   allowed_blocks=["construction", "file_hasher"])
    return asyncio.run(helper._run_tool_call(
        {"id": "1", "function": {"name": name, "arguments": json.dumps(args)}}, project_id=pid))


@pytest.mark.parametrize("who, opened", [("owner", True), ("stranger", False)])
def test_a_container_tool_gets_no_strangers_file(monkeypatch, people, who, opened):
    from app import dependencies
    from app.core.universal_base import UniversalBlock
    monkeypatch.setenv("SHOVEL_LLM_DRIVES", "0")
    pid = _project(people.owner)
    _did, path = _document(pid, SECRETS[0])
    for fails in (False, True):
        class Container(UniversalBlock):
            name = "construction"

            async def process(self, data, params=None):
                if os.path.exists(data["file_path"]):
                    return {"status": "success"}
                if fails:
                    raise ValueError(f"File not found: {data['file_path']}")
                return {"status": "error", "error": f"File not found: {data['file_path']}"}
        monkeypatch.setattr(dependencies, "get_block_instance", lambda _n, made=Container(): made)
        _as(getattr(people, who).id)
        reply = _tool("boq_cost_analyzer", {"file_path": path}, _project(getattr(people, who)))
        assert reply["ok"] is opened, reply
        assert opened or f"File not found: {path}" in reply["result"]["error"]


@pytest.mark.parametrize("who, opened", [("owner", True), ("stranger", False)])
def test_a_path_a_tool_reads_itself_is_not_a_strangers(people, who, opened):
    from app.agents.runtime import _resolve_file_path
    _did, path = _document(_project(people.owner), SECRETS[1])
    person = getattr(people, who)
    _as(person.id)
    assert os.path.exists(_resolve_file_path(_project(person), path)) is opened
    # A name that is also in the person's own project is their own file.
    mine = _project(person)
    _d, own = _document(mine, SECRETS[0])
    assert os.path.realpath(_resolve_file_path(mine, "note.txt")) == own


@pytest.mark.parametrize("tool, runs", [("local_drive", ["admin"]), ("file_hasher", ["stranger", "admin"]),
                                        ("no_such_tool", [])])
def test_an_mcp_call_carries_who_is_calling(monkeypatch, client, people, tool, runs):
    from app.routers import mcp
    seen = []

    class Probe:
        async def execute(self, _input, _params):
            seen.append((privileges.caller_user(), privileges.caller_role()))
            return {"status": "success"}
    monkeypatch.setattr(mcp, "get_block_instance", lambda _name: Probe())
    for who in ("stranger", "admin"):
        person = getattr(people, who)
        seen.clear()
        try:
            _mcp(person, tool, {})
        except ValueError:  # a refusal is plain text, not JSON
            assert who not in runs
        assert seen == ([(person.id, person.role)] if who in runs else [])


# -- 4. what these functions refuse on their own account ------------------------

@pytest.mark.parametrize("action, error", [
    ("dispatch", "No task name provided"), ("status", "No job_id provided"),
    ("result", "No job_id provided"), ("cancel", "No job_id provided")])
def test_a_queue_call_with_nothing_named_says_what_is_missing(action, error):
    from app.blocks.async_processor import AsyncProcessorBlock
    queue = AsyncProcessorBlock()
    assert asyncio.run(getattr(queue, action)({}, {})) == {"status": "error", "error": error}
    assert queue._jobs == {} and queue._job_users == {}


@pytest.mark.parametrize("status, listed", [("completed", ["a"]), ("pending", ["b"]), (None, ["a", "b"])])
def test_the_job_list_is_cut_to_the_status_asked_for(status, listed):
    from app.blocks.async_processor import AsyncProcessorBlock
    queue = AsyncProcessorBlock()
    queue._jobs = {"a": {"job_id": "a", "status": "completed"}, "b": {"job_id": "b", "status": "pending"}}
    out = asyncio.run(queue.list_jobs({}, {"status": status} if status else {}))
    assert [j["job_id"] for j in out["jobs"]] == listed and out["count"] == len(listed)


@pytest.mark.parametrize("who, role, looked", [("someone", "user", 1), ("boss", "admin", 0), (None, None, 0)])
def test_only_a_limited_callers_paths_are_looked_at(monkeypatch, who, role, looked):
    from app.core.universal_base import UniversalBlock

    class Echo(UniversalBlock):
        name = "echo_probe"

        async def process(self, input_data, params=None):
            return {"status": "success", "said": input_data}

    asked = []
    monkeypatch.setattr(privileges, "without_hidden_files", lambda value: asked.append(value) or (value, False))
    _as(who, role)
    out = asyncio.run(Echo().process_for_caller({"text": "a"}, {}))
    assert out == {"status": "success", "said": {"text": "a"}} and len(asked) == looked


@pytest.mark.parametrize("name", ["plan.txt", "bill.xlsx"])
def test_only_a_limited_callers_answer_is_rewritten(name):
    marked = f"folder/{privileges._NOWHERE}{os.sep}{name}"
    _as("someone")
    assert privileges.as_asked({"path": marked}) == {"path": f"folder/{name}"}
    _as("boss", "admin")
    assert privileges.as_asked({"path": marked}) == {"path": marked}


@pytest.mark.parametrize("given, status, ran", [({"n": 1}, "success", 1), ({"n": "x"}, "error", 0)])
def test_a_block_does_not_run_on_input_its_schema_refuses(given, status, ran):
    from app.core.universal_base import UniversalBlock
    seen = []

    class Block(UniversalBlock):
        name = "counted"
        version = "1"

        def _validate_block_input(self, input_data, params):
            good = isinstance(input_data["n"], int)
            return {"valid": good, "errors": [] if good else ["n is not a count"]}

        async def process(self, input_data, params=None):
            seen.append(input_data)
            return {"status": "success"}
    out = asyncio.run(Block().execute(given, {}))
    assert out["status"] == status and len(seen) == ran
    assert out["result"].get("details", []) == ([] if ran else ["n is not a count"])


@pytest.mark.parametrize("size, status", [(40, 200), (41, 413)])
def test_an_upload_over_the_limit_is_refused_before_it_is_stored(client, people, monkeypatch, size, status):
    from app.routers import upload
    monkeypatch.setattr(upload.upload_limits, "max_upload_bytes", lambda: 40)
    stored, store = [], upload._store_upload
    monkeypatch.setattr(upload, "_store_upload", lambda *a, **k: stored.append(a[0]) or store(*a, **k))
    r = client.post("/v1/upload", headers=people.writer.headers, files={"file": ("a.txt", b"x" * size)})
    assert r.status_code == status and stored == (["a.txt"] if status == 200 else [])
