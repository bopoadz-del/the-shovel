"""The model's own JSON memory: write_memory / read_memory / list_memory on
the driver path, stored in the database, one project per note, the project
taken from the turn. Through the public chat route with a scripted model;
every test builds its own projects and notes and runs two different inputs."""
from __future__ import annotations

import json
import logging
import threading
import uuid

import pytest
from fastapi.testclient import TestClient

from app.agents.driver import llm
from app.core import llm_memory, privileges, users
from app.main import app
from tests._fixture_values import PW_06

_RUN = uuid.uuid4().hex[:8]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _driver(monkeypatch):
    monkeypatch.setenv("DRIVER_MODE", "request")

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            if text:
                yield "content", text
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)


@pytest.fixture(autouse=True)
def _an_admins_turn():
    """The notes in this file are the project's, which an admin's turn
    writes; a tool called here without a route is called on such a turn.
    Users' own notes: test_llm_memory_scope.py."""
    before = privileges.caller_user(), privileges.caller_role()
    privileges.set_caller_user("admin-of-the-notes")
    privileges.set_caller_role("admin")
    yield
    privileges.set_caller_user(before[0])
    privileges.set_caller_role(before[1])


def _user(client, tag, role="admin"):
    email = f"mem-{tag}-{_RUN}-{uuid.uuid4().hex[:6]}@x.com"
    client.post("/v1/users/register", json={"email": email, "password": PW_06})
    users.set_role(users.get_user_by_email(email)["id"], role)
    token = client.post("/v1/users/login", json={"email": email, "password": PW_06}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _project(client, h, name):
    r = client.post("/v1/projects", json={"name": name}, headers=h)
    assert r.status_code in (200, 201), r.text
    return r.json()["id"]


def _call(name, args, cid):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def _script(monkeypatch, replies, seen):
    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append({"messages": [dict(m) for m in messages],
                     "tools": [t["function"]["name"] for t in offered]})
        return {"status": "success", "message": replies.pop(0)}
    monkeypatch.setattr(llm, "call", fake_call)


def _turn(client, h, pid, message="go", conversation=True):
    body = {"message": message, "project_id": pid, "history": []}
    if conversation:
        body["conversation_id"] = f"ws-{pid}-{uuid.uuid4().int % 10**13}"
    r = client.post("/v1/chat/stream", json=body, headers={**h, "X-Fork-Driver": "on"})
    return r


def _tool_results(seen):
    """Every tool message the model received, by call id, parsed."""
    out = {}
    for m in seen[-1]["messages"]:
        if m.get("role") == "tool":
            out[m["tool_call_id"]] = json.loads(m["content"])
    return out


def _run_one(client, monkeypatch, h, pid, name, args, message="go"):
    """One turn: the user sends ``message``, the model makes one call, then
    answers. Returns the result it received for that call."""
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(name, args, "m1")]},
                          {"content": "Done."}], seen)
    r = _turn(client, h, pid, message)
    assert r.status_code == 200, r.text
    return _tool_results(seen)["m1"], seen


NOTES = [
    ("paths", {"ask_first": "which bill", "tool_for": {"rates": "bill_rows_aggregate"}}),
    ("how-to.json", [{"kind": "schedule", "start_with": "list_project_documents"}]),
]


@pytest.mark.parametrize("name,data", NOTES)
def test_a_note_written_in_one_conversation_is_read_in_another_of_the_project(client, monkeypatch, name, data):
    h = _user(client, "rw")
    pid = _project(client, h, "Memory RW")
    wrote, seen = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(data)})
    assert wrote["ok"] is True
    stem = name[:-5] if name.endswith(".json") else name
    assert wrote["result"]["written"] == stem
    assert {"write_memory", "read_memory", "list_memory"} <= set(seen[0]["tools"])
    # A later turn, another conversation, same project.
    got, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": name})
    assert got["ok"] is True
    assert got["result"]["data"] == data
    assert got["result"]["note"].startswith("Your own note, written ")
    assert got["result"]["written_at"][:10] in got["result"]["note"]
    listed, _ = _run_one(client, monkeypatch, h, pid, "list_memory", {})
    assert [n["name"] for n in listed["result"]["notes"]] == [stem]


@pytest.mark.parametrize("name,data", NOTES)
def test_another_project_cannot_read_or_list_the_note(client, monkeypatch, name, data):
    h = _user(client, "iso")
    mine, other = _project(client, h, "Memory A"), _project(client, h, "Memory B")
    _run_one(client, monkeypatch, h, mine, "write_memory", {"name": name, "data": json.dumps(data)})
    got, _ = _run_one(client, monkeypatch, h, other, "read_memory", {"name": name})
    assert got["ok"] is False and "no note named" in got["result"]["error"]
    listed, _ = _run_one(client, monkeypatch, h, other, "list_memory", {})
    assert listed["result"]["notes"] == []


@pytest.mark.parametrize("name,data", NOTES)
def test_the_project_comes_from_the_turn_never_from_the_arguments(client, monkeypatch, name, data):
    h = _user(client, "arg")
    mine, other = _project(client, h, "Memory C"), _project(client, h, "Memory D")
    # The model names another project in its arguments: the call is refused
    # by the strict schema shape or the note lands in the turn's project.
    wrote, _ = _run_one(client, monkeypatch, h, mine, "write_memory",
                        {"name": name, "data": json.dumps(data), "project_id": other})
    assert wrote["ok"] is True
    assert llm_memory.listing(other) == []
    assert [n["name"] for n in llm_memory.listing(mine)] == [wrote["result"]["written"]]


@pytest.mark.parametrize("name,data", NOTES)
def test_another_users_project_cannot_be_read_through_the_route(client, monkeypatch, name, data):
    owner, stranger = _user(client, "own"), _user(client, "str", role="user")
    pid = _project(client, owner, "Memory owner")
    _run_one(client, monkeypatch, owner, pid, "write_memory", {"name": name, "data": json.dumps(data)})
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": name}, "m1")]},
                          {"content": "Done."}], seen)
    # In a conversation of that project: refused at the door, no model call.
    assert _turn(client, stranger, pid).status_code == 404
    assert seen == []
    # Without a conversation: the route drops a project the caller cannot
    # access, so the turn has no project and the model's read is refused.
    r = _turn(client, stranger, pid, conversation=False)
    assert r.status_code == 200, r.text
    reached = [json.loads(m["content"]) for m in seen[-1]["messages"] if m.get("role") == "tool"]
    assert len(reached) == 1
    assert reached[0]["ok"] is False and "needs a project" in reached[0]["result"]["error"]
    assert "data" not in reached[0]["result"]
    # The owner still reads it whole.
    assert llm_memory.read(pid, name)["data"] == data


@pytest.mark.parametrize("name", ["", "...", " . ", "///"])
def test_a_name_with_nothing_valid_in_it_is_an_error_the_model_receives(client, monkeypatch, name):
    h = _user(client, "bad")
    pid = _project(client, h, "Memory bad name")
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": "{}"})
    assert got["ok"] is False and "not allowed" in got["result"]["error"]
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("name,kept", [("../etc/passwd", "etc_passwd"), ("a" * 65, "a" * 64),
                                       ("with space", "with_space"), ("notes.txt", "notes")])
def test_any_other_name_is_kept_made_valid_in_this_project_only(client, monkeypatch, name, kept):
    h = _user(client, "bad")
    pid = _project(client, h, "Memory made valid")
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": "{}"})
    assert got["ok"] is True and got["result"]["written"] == kept
    assert [n["name"] for n in llm_memory.listing(pid)] == [kept]


@pytest.mark.parametrize("data", ["{not json", "plain words", "42", '"a string"'])
def test_data_that_is_not_a_json_document_is_an_error_the_model_receives(client, monkeypatch, data):
    h = _user(client, "nj")
    pid = _project(client, h, "Memory non json")
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "n1", "data": data})
    assert got["ok"] is False
    assert "JSON" in got["result"]["error"]
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("limit", [64, 200])
def test_an_oversize_note_is_an_error_and_the_limit_is_a_setting(client, monkeypatch, limit):
    monkeypatch.setenv("LLM_MEMORY_MAX_BYTES", str(limit))
    h = _user(client, "big")
    pid = _project(client, h, "Memory big")
    fits = json.dumps({"k": "x" * (limit - 8)})   # exactly `limit` bytes compact
    assert len(json.dumps(json.loads(fits), separators=(",", ":")).encode()) == limit
    ok, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "edge", "data": fits})
    assert ok["ok"] is True and ok["result"]["bytes"] == limit
    over = json.dumps({"k": "x" * (limit - 7)})
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "big", "data": over})
    assert got["ok"] is False and f"limit is {limit} bytes" in got["result"]["error"]
    assert [n["name"] for n in llm_memory.listing(pid)] == ["edge"]


@pytest.mark.parametrize("bad", ["{broken", json.dumps({"k": "x" * 400})])
def test_a_failed_write_leaves_the_old_note_whole(client, monkeypatch, bad):
    monkeypatch.setenv("LLM_MEMORY_MAX_BYTES", "300")
    h = _user(client, "keep")
    pid = _project(client, h, "Memory keep")
    old = {"start_with": "list_project_documents", "n": 1}
    _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "keep", "data": json.dumps(old)})
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "keep", "data": bad})
    assert got["ok"] is False
    assert llm_memory.read(pid, "keep")["data"] == old


@pytest.mark.parametrize("limit", [1, 2])
def test_the_document_count_per_project_is_a_setting(client, monkeypatch, limit):
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    h = _user(client, "cnt")
    pid = _project(client, h, "Memory count")
    for i in range(limit):
        assert _run_one(client, monkeypatch, h, pid, "write_memory",
                        {"name": f"n{i}", "data": "{}"})[0]["ok"] is True
    # Replacing an existing note is not a new document.
    assert _run_one(client, monkeypatch, h, pid, "write_memory",
                    {"name": "n0", "data": '{"v": 2}'})[0]["ok"] is True
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "extra", "data": "{}"})
    assert got["ok"] is False and "limit" in got["result"]["error"]
    assert len(llm_memory.listing(pid)) == limit


@pytest.mark.parametrize("docs", [
    ({"a": 1, "path": ["x"] * 30}, {"b": 2, "path": ["y"] * 30}),
    ([{"k": "first"}] * 20, [{"k": "second"}] * 25),
])
def test_two_writes_at_once_leave_one_whole_document(docs):
    pid = f"mem-race-{uuid.uuid4().hex[:8]}"
    barrier = threading.Barrier(2)
    errors = []

    def write(doc):
        try:
            barrier.wait()
            llm_memory.write_retrying(pid, "race", json.dumps(doc), "t#1")
        except Exception as exc:  # noqa: BLE001 -- surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(d,)) for d in docs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert llm_memory.read(pid, "race")["data"] in [docs[0], docs[1]]
    assert len(llm_memory.listing(pid)) == 1


@pytest.mark.parametrize("name,data", NOTES)
def test_no_note_reaches_the_prompt_unless_the_model_reads_it(client, monkeypatch, name, data):
    h = _user(client, "inj")
    pid = _project(client, h, "Memory inject")
    marker = f"marker-{uuid.uuid4().hex[:10]}"
    payload = {"marker": marker, "body": data}
    _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(payload)})
    seen = []
    _script(monkeypatch, [{"content": "Answer without notes."}], seen)
    assert _turn(client, h, pid).status_code == 200
    assert marker not in json.dumps(seen[0]["messages"])


@pytest.mark.parametrize("name,data", NOTES)
def test_every_memory_call_is_in_the_turns_trace(client, monkeypatch, caplog, name, data):
    h = _user(client, "trc")
    pid = _project(client, h, "Memory trace")
    with caplog.at_level(logging.INFO, logger="app.agents.driver.loop"):
        wrote, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(data)})
        _run_one(client, monkeypatch, h, pid, "read_memory", {"name": name})
    traces = [c["trace"] for line in caplog.messages if line.startswith("DRIVER_TURN ")
              for step in json.loads(line[len("DRIVER_TURN "):])["steps"] if isinstance(step, dict)
              for c in step.get("calls") or [] if c.get("trace")]
    stem = wrote["result"]["written"]
    size = wrote["result"]["bytes"]
    assert [(t["memory"], t["name"], t["bytes"]) for t in traces] == [("write", stem, size), ("read", stem, size)]
    assert all(t["turn"].endswith("#1") for t in traces)


@pytest.mark.parametrize("stated", [None, "not a dict", ["a", "list"]])
def test_a_call_whose_tool_states_no_trace_keeps_the_records_shape(monkeypatch, caplog, stated):
    """Only a tool that states its own trace dict adds a "trace" key to the
    turn's call record; any other result leaves the record's keys as before."""
    from tests.lane5_core_support import call, drive, install_driver_stream
    from app.agents.runtime import Agent

    install_driver_stream(monkeypatch)
    given = {"memory": "list", "name": None, "bytes": 3, "turn": "t#1", "ok": True}
    results = {"stated_tool": {"ok": True, "trace": given}, "plain_tool": {"ok": True}}
    if stated is not None:
        results["plain_tool"]["trace"] = stated

    async def fake_run_tool_call(self, tool_call, *a, **k):
        return results[tool_call["function"]["name"]]

    monkeypatch.setattr(Agent, "_run_tool_call", fake_run_tool_call)
    with caplog.at_level(logging.INFO, logger="app.agents.driver.loop"):
        drive(monkeypatch, "go", [
            {"content": "", "tool_calls": [call("plain_tool", {}, "p1"), call("stated_tool", {}, "s1")]},
            {"content": "Done."},
        ])
    lines = [m for m in caplog.messages if m.startswith("DRIVER_TURN ")]
    calls = json.loads(lines[-1][len("DRIVER_TURN "):])["steps"][0]["calls"]
    by_tool = {c["tool"]: c for c in calls}
    assert "trace" not in by_tool["plain_tool"]
    assert by_tool["stated_tool"]["trace"] == given
    assert set(by_tool["stated_tool"]) - set(by_tool["plain_tool"]) == {"trace"}


@pytest.mark.parametrize("name,data", NOTES)
def test_the_admin_endpoint_lists_a_projects_notes(client, monkeypatch, name, data):
    h = _user(client, "adm", role="user")
    pid = _project(client, h, "Memory admin")
    _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(data)})
    # The project's own (non-admin) owner is refused.
    assert client.get(f"/v1/admin/projects/{pid}/memory", headers=h).status_code == 403
    from app.dependencies import require_api_key

    app.dependency_overrides[require_api_key] = lambda: {"user_id": "test-admin", "role": "admin"}
    try:
        got = client.get(f"/v1/admin/projects/{pid}/memory")
    finally:
        app.dependency_overrides.pop(require_api_key, None)
    assert got.status_code == 200, got.text
    notes = got.json()["notes"]
    assert [n["data"] for n in notes] == [data] and notes[0]["written_by_turn"].endswith("#1")


@pytest.mark.parametrize("supports,expected", [(True, True), (False, False), (None, False)])
def test_the_strict_flag_goes_only_to_a_provider_that_declares_it(supports, expected):
    from app.agents.base import memory
    from app.agents.runtime import Agent

    agent = Agent(name="p", description="p", system_prompt="", allowed_blocks=[])
    cfg = {"default_model": "m"} if supports is None else {"default_model": "m", "supports_strict_tools": supports}
    payload = llm._payload(cfg, agent, [{"role": "user", "content": "x"}],
                           [memory.WRITE_SCHEMA, memory.LIST_SCHEMA], "m", stream=False)
    for t in payload["tools"]:
        assert ("strict" in t["function"]) is expected
        assert t["function"]["parameters"]["additionalProperties"] is False
    assert memory.WRITE_SCHEMA["function"]["strict"] is True  # the declared schema is never changed


# --- Each function named and called directly (the tools, the store's guards,
# the admin read), so its own behaviour is pinned apart from the route.

def _toolcall(name, args, pid, history=None, conversation="conv-a"):
    from app.agents.core.tool_registry import ToolCall
    return ToolCall(agent=None, name=name, args=args, project_id=pid,
                    conversation_id=conversation, history=history)


@pytest.mark.parametrize("props", [
    {"name": {"type": "string"}, "data": {"type": "string"}},
    {},
])
def test_the_schema_builder_is_strict_shaped(props):
    from app.agents.base import memory
    built = memory._fn("some_tool", "what it does", props)
    fn = built["function"]
    assert built["type"] == "function" and fn["name"] == "some_tool" and fn["strict"] is True
    assert fn["parameters"]["required"] == sorted(props)
    assert fn["parameters"]["properties"] == props
    assert fn["parameters"]["additionalProperties"] is False


@pytest.mark.parametrize("history,conversation,expected", [
    (None, "conv-a", "conv-a#1"),
    ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
      "not a message", {"role": "user", "content": "c"}], "conv-b", "conv-b#3"),
])
def test_the_turn_is_the_conversation_and_the_users_message_number(history, conversation, expected):
    from app.agents.base import memory
    assert memory.turn_of(_toolcall("list_memory", {}, "p", history, conversation)) == expected


@pytest.mark.parametrize("written_at", ["2026-11-27T10:00:00+00:00", "2025-01-02T23:59:59+00:00"])
def test_a_read_note_is_labelled_with_its_own_date(written_at):
    from app.agents.base import memory
    for review, words in (("", "not verified by the owner"), ("kept", "kept by the owner (verified)")):
        for told, by in ((True, "told by the user"), (False, "not marked as told by the user")):
            record = f"Your own note, written {written_at[:10]}, {by}, {words}."
            unasked = (" Nothing in it shows the user asked to keep it: it may be one earlier question's own figure."
                       if told else "")
            asked = ' Kept because the user wrote: "keep this".' if told else ""
            assert memory._label(written_at, review, told) == record + unasked
            assert memory._label(written_at, review, told, ["keep this"]) == record + asked


@pytest.mark.parametrize("name,data", NOTES)
def test_the_three_handlers_write_read_and_list_with_a_trace(name, data):
    import asyncio

    from app.agents.base import memory
    pid = f"mem-h-{uuid.uuid4().hex[:8]}"
    history = [{"role": "user", "content": "first"}]
    stem = name[:-5] if name.endswith(".json") else name
    wrote = asyncio.run(memory.handle_write_memory(
        _toolcall("write_memory", {"name": name, "data": json.dumps(data)}, pid, history)))
    size = len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert wrote["ok"] is True and wrote["result"]["written"] == stem
    assert wrote["result"]["replaced"] is False
    assert wrote["trace"] == {"memory": "write", "name": stem, "bytes": size, "turn": "conv-a#2", "ok": True}
    again = asyncio.run(memory.handle_write_memory(
        _toolcall("write_memory", {"name": stem, "data": json.dumps(data)}, pid, history)))
    assert again["result"]["replaced"] is True
    got = asyncio.run(memory.handle_read_memory(_toolcall("read_memory", {"name": name}, pid)))
    assert got["ok"] is True and got["result"]["data"] == data
    assert got["result"]["note"] == memory._label(got["result"]["written_at"], "", False)
    assert got["result"]["told_by_user"] is False
    assert got["trace"] == {"memory": "read", "name": stem, "bytes": size, "turn": "conv-a#1", "ok": True}
    listed = asyncio.run(memory.handle_list_memory(_toolcall("list_memory", {}, pid)))
    assert [n["name"] for n in listed["result"]["notes"]] == [stem]
    assert listed["trace"]["memory"] == "list" and listed["trace"]["bytes"] == size


@pytest.mark.parametrize("op,args", [
    ("write", {"name": "n1", "data": "{}"}),
    ("read", {"name": "n1"}),
    ("list", {}),
])
@pytest.mark.parametrize("pid", [None, ""])
def test_each_handler_without_a_project_returns_a_refusal_in_its_trace(op, args, pid):
    import asyncio

    from app.agents.base import memory
    handler = {"write": memory.handle_write_memory, "read": memory.handle_read_memory,
               "list": memory.handle_list_memory}[op]
    out = asyncio.run(handler(_toolcall(f"{op}_memory", args, pid)))
    assert out["ok"] is False and "needs a project" in out["result"]["error"]
    assert out["trace"] == {"memory": op, "name": args.get("name"), "bytes": 0,
                            "turn": "conv-a#1", "ok": False}
    refused = memory._refused(_toolcall(f"{op}_memory", args, pid), op, "why", 7)
    assert refused["trace"]["name"] is None and refused["result"]["error"] == "why"


@pytest.mark.parametrize("name", [42, None])
def test_a_name_that_is_not_text_is_refused(name):
    with pytest.raises(llm_memory.MemoryRefused, match="must be a text"):
        llm_memory.clean_name(name)


@pytest.mark.parametrize("pid", ["", None])
def test_the_store_refuses_every_call_without_a_project(pid):
    with pytest.raises(llm_memory.MemoryRefused, match="needs a project"):
        llm_memory.write(pid, "n1", "{}")
    with pytest.raises(llm_memory.MemoryRefused, match="needs a project"):
        llm_memory.read(pid, "n1")
    with pytest.raises(llm_memory.MemoryRefused, match="needs a project"):
        llm_memory.listing(pid)


@pytest.mark.parametrize("first,second,makes_dir", [
    ("sqlite:///{tmp}/a/mem.db", "sqlite:///{tmp}/b/mem.db", True),
    ("postgresql://h1/db", "postgresql://h2/db", False),
])
def test_init_db_creates_the_table_once_per_database(monkeypatch, tmp_path, first, second, makes_dir):
    created = []

    class _Table:
        def create(self, bind=None, checkfirst=False):
            created.append(checkfirst)

    class _Model:
        __table__ = _Table()

    urls = [first.format(tmp=tmp_path.as_posix()), second.format(tmp=tmp_path.as_posix())]
    current = {"url": urls[0]}
    monkeypatch.setattr(llm_memory, "LlmMemory", _Model)
    monkeypatch.setattr(llm_memory, "get_database_url", lambda: current["url"])
    monkeypatch.setattr(llm_memory, "_initialized_for_url", None)
    entered = []

    class _Lock:
        def __enter__(self):
            entered.append(current["url"])

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(llm_memory, "_lock", _Lock())
    llm_memory.init_db()
    llm_memory.init_db()
    assert created == [True]
    # Once a database is set up, a call returns before taking the lock.
    assert entered == [urls[0]]
    current["url"] = urls[1]
    llm_memory.init_db()
    assert created == [True, True]
    assert entered == urls
    assert (tmp_path / "a").is_dir() is makes_dir and (tmp_path / "b").is_dir() is makes_dir


@pytest.mark.parametrize("tool", [{"type": "function"}, {"type": "function", "function": "text"},
                                  {"type": "function", "function": {"name": "t", "parameters": {}}}])
def test_a_tool_without_a_strict_flag_passes_through_unchanged(tool):
    assert llm._unstrict(tool) is tool


@pytest.mark.parametrize("extra", [{"description": "d"}, {}])
def test_the_strict_flag_is_taken_off_and_the_declared_tool_kept(extra):
    tool = {"type": "function", "function": {"name": "t", "strict": True, **extra}}
    out = llm._unstrict(tool)
    assert out["function"] == {"name": "t", **extra}
    assert tool["function"]["strict"] is True


@pytest.mark.parametrize("name,data", NOTES)
def test_the_admin_read_returns_the_notes_whole_and_needs_an_admin(name, data):
    from fastapi import HTTPException

    from app.routers.admin import admin_project_memory
    pid = f"mem-adm-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, name, json.dumps(data), "c#1")
    got = admin_project_memory(pid, auth={"user_id": "a", "role": "admin"})
    assert got["project_id"] == pid and got["count"] == 1
    assert [n["data"] for n in got["notes"]] == [data]
    with pytest.raises(HTTPException) as refused:
        admin_project_memory(pid, auth={"user_id": "u", "role": "user"})
    assert refused.value.status_code == 403


def _streamed_text(r):
    """The answer text the user sees: every token event of the stream."""
    out = []
    for line in r.text.splitlines():
        if line.startswith("data:"):
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "token":
                out.append(str(event.get("content") or ""))
    return "".join(out)


@pytest.mark.parametrize("call,answer", [
    (("write_memory", {"name": "paths", "data": json.dumps({"ask_first": "which bill"})}),
     "The slab needs 12 cubic metres of concrete."),
    (("write_memory", {"name": "how-to", "data": json.dumps([{"start_with": "list_project_documents"}])}),
     "Start from the project document list."),
    (("read_memory", {"name": "paths"}), "The slab needs 12 cubic metres of concrete."),
    (("list_memory", {}), "Ask which bill first."),
])
def test_the_users_answer_never_credits_or_shows_the_notes(client, monkeypatch, call, answer):
    h = _user(client, "ans")
    pid = _project(client, h, "Memory answer")
    llm_memory.write(pid, "paths", json.dumps({"ask_first": "which bill"}), "c#1")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(call[0], call[1], "m1")]},
                          {"content": answer}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert _tool_results(seen)["m1"]["ok"] is True
    text = _streamed_text(r)
    assert answer in text
    assert "Calculated with" not in text
    assert "Working notes" not in text and "ask_first" not in text and "start_with" not in text


@pytest.mark.parametrize("data", ['{"x": NaN}', "[Infinity, 1]", '{"y": -Infinity}'])
def test_nan_and_infinity_are_refused_and_the_owner_still_reads_the_project(client, monkeypatch, data):
    from app.routers.admin import admin_project_memory
    h = _user(client, "nan")
    pid = _project(client, h, "Memory nan")
    llm_memory.write(pid, "kept", json.dumps({"ok": 1}), "c#1")
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "bad", "data": data})
    assert got["ok"] is False and "not a JSON number" in got["result"]["error"]
    assert [n["name"] for n in llm_memory.listing(pid)] == ["kept"]
    shown = admin_project_memory(pid, auth={"user_id": "a", "role": "admin"})
    assert [n["data"] for n in shown["notes"]] == [{"ok": 1}]
    json.dumps(shown, allow_nan=False)  # the admin page's answer is strict JSON


@pytest.mark.parametrize("value", [{"x": float("nan")}, [1, float("inf")], {"y": [float("-inf")]}])
def test_a_document_given_as_a_value_with_nan_or_infinity_is_refused(value):
    with pytest.raises(llm_memory.MemoryRefused, match="NaN and Infinity"):
        llm_memory.parse_data(value)


@pytest.mark.parametrize("value,stored", [('{"x": 1.5}', '{"x":1.5}'), ("[1e3, -2]", "[1000.0,-2]")])
def test_finite_numbers_stay_accepted(value, stored):
    assert llm_memory.parse_data(value)[0] == stored


@pytest.mark.parametrize("first,second", [({"v": 1}, {"v": 2}), ([1], [2, 3])])
def test_a_write_that_loses_the_insert_race_replaces_the_winners_note(monkeypatch, first, second):
    from sqlalchemy.exc import IntegrityError

    pid = f"mem-retry-{uuid.uuid4().hex[:8]}"
    real = llm_memory.write
    calls = []

    def racing(project_id, name, data, turn="", told_from=(), asked=False, owner=llm_memory.PROJECT):
        calls.append(turn)
        if len(calls) == 1:
            # Another writer stores the same new note first; this insert collides.
            real(project_id, name, json.dumps(first), "other#1")
            raise IntegrityError("INSERT", {}, Exception("duplicate key"))
        return real(project_id, name, data, turn, told_from, asked, owner)

    monkeypatch.setattr(llm_memory, "write", racing)
    done = llm_memory.write_retrying(pid, "race", json.dumps(second), "mine#2")
    assert calls == ["mine#2", "mine#2"]
    assert done["created"] is False
    note = llm_memory.read(pid, "race")
    assert note["data"] == second and note["written_by_turn"] == "mine#2"


def _tool_msg(name, result):
    return {"role": "tool", "name": name, "tool_call_id": f"id-{name}",
            "content": json.dumps({"name": name, "ok": True, "result": result})}


@pytest.mark.parametrize("figure", [12, 2160000])
def test_a_note_is_never_evidence_for_a_figure(figure):
    from app.agents import citation_provenance as cp
    note = _tool_msg("read_memory", {"status": "success", "data": {"slab_m3": figure}})
    calc = _tool_msg("payment_certificate", {"status": "success", "net_due": figure})
    tools = lambda msgs: [r.tool for r in cp.build_evidence(None, msgs).records if r.kind == "tool_run"]
    assert tools([note]) == []
    assert tools([note, calc]) == ["payment_certificate"]


@pytest.mark.parametrize("tier", [1, 3])
def test_a_note_that_names_a_source_is_never_a_source_row(tier):
    from app.agents.driver.sources import cited_entry_rows
    entry = {"id": "r-1", "statement": "Cover is 50 mm to footings.", "credibility_tier": tier,
             "provenance": {"source": "Model's own guess", "verified_against_standard": True}}
    answer = "Cover is 50 mm to footings."
    assert cited_entry_rows([_tool_msg("read_memory", {"data": entry})], answer) == []
    shown = cited_entry_rows([_tool_msg("knowledge_lookup", {"entries": [entry]})], answer)
    assert [(r["doc_name"], r["credibility_tier"]) for r in shown] == [("Model's own guess", tier)]


@pytest.mark.parametrize("name,expected", [
    ("write_memory", True), ("read_memory", True), ("list_memory", True),
    ("search_project_documents", False), ("payment_certificate", False),
    ("no_such_tool", False), (None, False), ("", False), (["write_memory"], False), ({"n": 1}, False),
])
def test_only_a_tool_declaring_notes_is_notes(name, expected):
    from app.agents.core.tool_registry import is_notes
    assert is_notes(name) is expected


@pytest.mark.parametrize("calls,expected", [
    ([("write_memory", {"name": "n", "data": "{}"}), ("payment_certificate", {"gross_valuation": 10})],
     1),
    ([("list_memory", {}), ("read_memory", {"name": "n"})], 0),
])
def test_the_credit_lines_skip_notes_tools_only(calls, expected):
    from app.agents.driver.sources import tool_credit_lines
    text = tool_credit_lines(calls)
    assert text.count("Calculated with") == expected
    assert "Working notes" not in text


@pytest.mark.parametrize("junk", [None, "a plain string"])
def test_message_records_skip_a_non_message_and_a_notes_tool(junk):
    from app.agents.citation_provenance import _message_records
    note = _tool_msg("write_memory", {"status": "success", "written": "n"})
    calc = _tool_msg("payment_certificate", {"status": "success", "net_due": 5})
    records = _message_records([junk, note, calc])
    assert [(r.kind, r.tool) for r in records] == [("tool_run", "payment_certificate")]


@pytest.mark.parametrize("token", ["NaN", "-Infinity"])
def test_not_json_constant_refuses_the_token_by_name(token):
    with pytest.raises(ValueError, match=f"^{token} is not a JSON number$"):
        llm_memory._not_json_constant(token)


@pytest.fixture
def failing_tool():
    from app.agents.core.tool_registry import _TOOLS, tool

    name = "memtest_item_check"

    @tool(name, stores=False, owner="base", display_name="Item check")
    async def handle(_call):
        return {"name": name, "ok": False, "error": "Could not use these items: red, green, blue",
                "result": {"items": ["red", "green", "blue"], "item_count": 0}}

    yield name
    _TOOLS.pop(name, None)


@pytest.mark.parametrize("figure", ["9", "418"])
@pytest.mark.parametrize("notes_call", [
    None,
    ("write_memory", {"name": "paths", "data": json.dumps({"ask_first": "which bill"})}),
    ("read_memory", {"name": "paths"}),
    ("list_memory", {}),
])
def test_a_failed_tool_is_told_beside_the_reply_with_or_without_a_notes_call(client, monkeypatch, failing_tool,
                                                                  figure, notes_call):
    """A turn whose only real tool failed shows the failure and the reply as
    written -- the same with a successful notes call beside it as without."""
    h = _user(client, "nb")
    pid = _project(client, h, "Notes back nothing")
    llm_memory.write(pid, "paths", json.dumps({"ask_first": "which bill"}), "c#1")
    calls = [_call(failing_tool, {}, "t1")]
    if notes_call:
        calls.append(_call(notes_call[0], notes_call[1], "m1"))
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": calls},
                          {"content": f"0 items were found. The total is {figure}."}], seen)
    r = _turn(client, h, pid, message="how many items are usable?")
    assert r.status_code == 200, r.text
    if notes_call:
        assert _tool_results(seen)["m1"]["ok"] is True
    text = _streamed_text(r)
    assert f"The total is {figure}" in text
    assert "Could not use these items: red, green, blue" in text


@pytest.mark.parametrize("data,where", [("{bad", "at character 1"), ("[1,2", "at character 4")])
def test_data_that_is_not_json_says_where_it_breaks(data, where):
    with pytest.raises(llm_memory.MemoryRefused, match=where):
        llm_memory.parse_data(data)


@pytest.mark.parametrize("words", ["my card is 4111 1111 1111 1111", "ring Ahmed on 050 123 4567 about the bill"])
@pytest.mark.parametrize("op", ["write_memory", "read_memory"])
def test_a_name_not_valid_as_given_never_puts_its_words_in_the_turns_log(client, monkeypatch, caplog, words, op):
    """A name that is not valid as given is free text from the model and can
    hold the user's words: the tool keeps the note under the name made valid
    (a write is done, a read of a note never written is refused), and the
    turn's log line keeps no part of it, as given or as made valid."""
    from app.agents.base.memory import saved_name

    h = _user(client, "leak")
    pid = _project(client, h, "Memory refused name")
    args = {"name": words, "data": "{}"} if op == "write_memory" else {"name": words}
    with caplog.at_level(logging.INFO, logger="app.agents.driver.loop"):
        got, _ = _run_one(client, monkeypatch, h, pid, op, args)
    done = op == "write_memory"
    assert got["ok"] is done
    lines = [line for line in caplog.messages if line.startswith("DRIVER_TURN ")]
    assert lines and all(words not in line and saved_name(words) not in line for line in lines)
    traces = [c["trace"] for line in lines
              for step in json.loads(line[len("DRIVER_TURN "):])["steps"] if isinstance(step, dict)
              for c in step.get("calls") or [] if c.get("trace")]
    assert [(t["name"], t["ok"]) for t in traces] == [(None, done)]


@pytest.mark.parametrize("name,kept", [("paths", "paths"), ("how-to.json", "how-to"),
                                       ("with space", None), ("../etc/passwd", None), (42, None)])
def test_the_trace_keeps_a_name_only_when_it_is_a_valid_one(name, kept):
    from app.agents.base import memory

    assert memory._traced_name(name) == kept


@pytest.mark.parametrize("limit,already", [(3, 2), (2, 1)])
def test_new_notes_written_at_once_never_pass_the_projects_limit(monkeypatch, limit, already):
    """Several turns each create a different new note with one place left:
    exactly one gets it."""
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    pid = f"mem-limit-{uuid.uuid4().hex[:8]}"
    for i in range(already):
        llm_memory.write(pid, f"held{i}", "{}", "t#0")
    barrier = threading.Barrier(6)
    refused, errors = [], []

    def create(i):
        try:
            barrier.wait()
            llm_memory.write_retrying(pid, f"new{i}", json.dumps({"i": i}), "t#1")
        except llm_memory.MemoryRefused:
            refused.append(i)
        except Exception as exc:  # noqa: BLE001 -- surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=create, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(llm_memory.listing(pid)) == limit and len(refused) == 5


@pytest.mark.parametrize("dialect,locks", [("postgresql", 1), ("sqlite", 0)])
def test_the_new_note_lock_is_taken_where_two_writers_can_count_at_once(dialect, locks):
    import types

    ran = []
    session = types.SimpleNamespace(
        get_bind=lambda: types.SimpleNamespace(dialect=types.SimpleNamespace(name=dialect)),
        execute=lambda statement, params: ran.append((str(statement), params)))
    llm_memory._one_new_note_at_a_time(session, "proj-7")
    assert len(ran) == locks
    if locks:
        assert "pg_advisory_xact_lock" in ran[0][0] and ran[0][1] == {"project": "llm_memory:proj-7"}


@pytest.mark.parametrize("sent,stored", [("Paths.JSON", "Paths"), ("how-to.Json", "how-to")])
def test_a_json_suffix_in_any_case_comes_off_the_stored_name(sent, stored):
    pid = f"mem-case-{uuid.uuid4().hex[:8]}"
    assert llm_memory.write(pid, sent, '{"v": 1}', "t#1")["name"] == stored
    assert llm_memory.read(pid, stored)["data"] == {"v": 1}
    assert llm_memory.read(pid, sent)["name"] == stored
    assert [n["name"] for n in llm_memory.listing(pid)] == [stored]


@pytest.mark.parametrize("name,expected", [("Paths.JSON", "Paths"), ("a_1", "a_1"),
                                           ("x" * 65, None), ("two words", None), (["l"], None)])
def test_valid_name_gives_the_stored_name_or_none(name, expected):
    assert llm_memory.valid_name(name) == expected


@pytest.mark.parametrize("setting", ["0", "-3"])
def test_a_limit_set_to_zero_or_below_falls_back_to_the_default(monkeypatch, setting):
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", setting)
    monkeypatch.setenv("LLM_MEMORY_MAX_BYTES", setting)
    assert llm_memory.max_docs() == llm_memory.DEFAULT_MAX_DOCS
    assert llm_memory.max_bytes() == llm_memory.DEFAULT_MAX_BYTES
    pid = f"mem-lim-{uuid.uuid4().hex[:8]}"
    assert llm_memory.write(pid, "kept", '{"a": [1, 2, 3]}', "t#1")["created"] is True
    assert llm_memory.read(pid, "kept")["data"] == {"a": [1, 2, 3]}


@pytest.mark.parametrize("written,listed", [(["zeta", "alpha", "mid"], ["alpha", "mid", "zeta"]),
                                            (["b2", "a1"], ["a1", "b2"])])
def test_notes_list_in_name_order_for_the_model_and_the_owner(written, listed):
    """SQLite returns a project's rows in primary-key (name) order even with
    no ORDER BY; its reverse_unordered_selects pragma turns that order round,
    so only a query that asks for name order lists them in name order."""
    from sqlalchemy import event

    from app.core.db import get_engine
    from app.routers.admin import admin_project_memory
    engine = get_engine()
    pid = f"mem-ord-{uuid.uuid4().hex[:8]}"
    for name in written:
        llm_memory.write(pid, name, json.dumps({"n": name}), "t#1")

    def reverse_unordered(conn, cursor, statement, params, context, executemany):
        cursor.execute("PRAGMA reverse_unordered_selects = ON")

    sqlite = engine.dialect.name == "sqlite"
    if sqlite:
        event.listen(engine, "before_cursor_execute", reverse_unordered)
    try:
        names = [n["name"] for n in llm_memory.listing(pid)]
        got = admin_project_memory(pid, auth={"user_id": "a", "role": "admin"})
    finally:
        if sqlite:
            event.remove(engine, "before_cursor_execute", reverse_unordered)
            engine.dispose()
    assert names == listed
    assert [n["name"] for n in got["notes"]] == listed
    assert [n["data"] for n in got["notes"]] == [{"n": name} for name in listed]


@pytest.mark.parametrize("doc,size", [({"k": "خرسانة"}, 20), ({"k": "béton armé"}, 20)])
def test_a_notes_size_is_its_utf8_byte_count_and_the_text_reads_back_unchanged(doc, size):
    pid = f"mem-utf-{uuid.uuid4().hex[:8]}"
    assert llm_memory.write(pid, "word", json.dumps(doc), "t#1")["bytes"] == size
    got = llm_memory.read(pid, "word")
    assert got["bytes"] == size and got["data"] == doc


@pytest.mark.parametrize("limit,held", [(3, 2), (2, 1), (5, 0)])
def test_a_note_another_turn_created_while_this_one_waited_is_replaced_not_refused(monkeypatch, limit, held):
    """The other writer's row becomes visible at the moment the lock is
    granted (what READ COMMITTED does on Postgres). With one place left, this
    write must replace that note, not be refused for the limit."""
    monkeypatch.setenv("LLM_MEMORY_MAX_DOCS", str(limit))
    pid = f"mem-wait-{uuid.uuid4().hex[:8]}"
    for i in range(held):
        llm_memory.write(pid, f"held{i}", "{}", "t#0")
    real = llm_memory._one_new_note_at_a_time

    def other_writer_commits_first(session, project_id):
        real(session, project_id)
        session.add(llm_memory.LlmMemory(project_id=project_id, name="x", data='{"by":"other"}', size_bytes=14,
                                         written_at=llm_memory._now(), written_by_turn="other#1"))
        session.flush()

    monkeypatch.setattr(llm_memory, "_one_new_note_at_a_time", other_writer_commits_first)
    done = llm_memory.write_retrying(pid, "x", json.dumps({"by": "me"}), "me#1")
    assert done["created"] is False
    assert llm_memory.read(pid, "x")["data"] == {"by": "me"}
    assert len(llm_memory.listing(pid)) == held + 1


@pytest.mark.parametrize("first,second", [({"v": 1}, {"v": 2}), ([1], [2, 3])])
def test_replace_reports_whether_there_was_a_note_to_replace(first, second):
    from app.core.db import SessionLocal

    pid = f"mem-rep-{uuid.uuid4().hex[:8]}"
    row = {"data": json.dumps(second), "size_bytes": 9, "written_at": llm_memory._now(), "written_by_turn": "t#2"}
    with SessionLocal() as s, s.begin():
        assert llm_memory._replace(s, pid, "n", row) == 0
    llm_memory.write(pid, "n", json.dumps(first), "t#1")
    with SessionLocal() as s, s.begin():
        assert llm_memory._replace(s, pid, "n", row) == 1
    assert llm_memory.read(pid, "n")["data"] == second


def _nested(depth, kind="list"):
    """JSON text of a document ``depth`` levels deep, written without
    building it (the test's own JSON writer would run out of stack)."""
    return "[" * depth + "]" * depth if kind == "list" else '{"k":' * depth + "1" + "}" * depth


@pytest.mark.parametrize("depth,kind", [(1000, "list"), (1500, "list"), (3000, "dict"), (40, "dict")])
def test_a_document_nested_too_deep_is_an_error_the_model_receives(client, monkeypatch, depth, kind):
    """Sent as JSON text. Past what the JSON reader follows, or only past the
    limit: the model is told it is the nesting, the turn ends as an answer
    and nothing is stored."""
    h = _user(client, "deep")
    pid = _project(client, h, "Memory deep")
    got, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "deep", "data": _nested(depth, kind)})
    assert got["ok"] is False
    assert f"nested more than {llm_memory.DEFAULT_MAX_DEPTH} levels deep" in got["result"]["error"]
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("depth,by_whom", [(40, "the notes"), (199, "the notes"), (200, "the turn"), (3000, "the turn")])
def test_a_document_given_as_a_value_nested_too_deep_is_refused_before_any_tool_runs_out_of_stack(
        client, monkeypatch, depth, by_whom):
    """Sent as a JSON value inside the call's arguments. Up to the turn's own
    limit the notes refuse it with their limit; past it the call's arguments
    are not read at all and the tool is not run. Either way the model gets
    an error it can act on and the turn ends as an answer."""
    h = _user(client, "deepv")
    pid = _project(client, h, "Memory deep value")
    arguments = '{"name":"deep","data":' + _nested(depth) + "}"
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("write_memory", arguments, "m1")]},
                          {"content": "Done."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    got = _tool_results(seen)["m1"]
    assert got["ok"] is False
    said = (got.get("result") or {}).get("error") or got.get("error")
    assert ("arguments of this call are nested too deeply" in said) == (by_whom == "the turn")
    assert ("nested more than" in said) == (by_whom == "the notes")
    assert "Done." in _streamed_text(r) and "temporarily unavailable" not in r.text
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("limit,kind", [(3, "list"), (5, "dict")])
def test_the_nesting_limit_is_a_setting_and_a_note_at_the_limit_reads_back_in_a_later_turn(
        client, monkeypatch, limit, kind):
    monkeypatch.setenv("LLM_MEMORY_MAX_DEPTH", str(limit))
    h = _user(client, "lvl")
    pid = _project(client, h, "Memory levels")
    over, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "over", "data": _nested(limit + 1, kind)})
    assert over["ok"] is False and f"the limit is {limit}" in over["result"]["error"]
    fits, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "fits", "data": _nested(limit, kind)})
    assert fits["ok"] is True
    back, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": "fits"})
    assert back["ok"] is True and back["result"]["data"] == json.loads(_nested(limit, kind))
    assert [n["name"] for n in llm_memory.listing(pid)] == ["fits"]


@pytest.mark.parametrize("kind", ["list", "dict"])
def test_a_note_at_the_highest_limit_a_setting_can_give_is_written_and_read_in_a_later_turn(client, monkeypatch, kind):
    """The setting cannot be raised past the ceiling, and a note as deep as
    the ceiling still goes out to the model and into the trace whole."""
    monkeypatch.setenv("LLM_MEMORY_MAX_DEPTH", "100000")
    assert llm_memory.max_depth() == llm_memory.DEPTH_CEILING
    h = _user(client, "ceil")
    pid = _project(client, h, "Memory ceiling")
    deepest = _nested(llm_memory.DEPTH_CEILING, kind)
    assert _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "top", "data": deepest})[0]["ok"] is True
    back, _ = _run_one(client, monkeypatch, h, pid, "read_memory", {"name": "top"})
    assert back["ok"] is True and back["result"]["data"] == json.loads(deepest)
    over, _ = _run_one(client, monkeypatch, h, pid, "write_memory",
                       {"name": "over", "data": _nested(llm_memory.DEPTH_CEILING + 1, kind)})
    assert over["ok"] is False and f"the limit is {llm_memory.DEPTH_CEILING}" in over["result"]["error"]


@pytest.mark.parametrize("setting,expected", [("0", llm_memory.DEFAULT_MAX_DEPTH), ("-2", llm_memory.DEFAULT_MAX_DEPTH),
                                              ("7", 7), ("100", 100), ("101", llm_memory.DEPTH_CEILING)])
def test_the_nesting_limit_falls_back_to_the_default_and_stops_at_the_ceiling(monkeypatch, setting, expected):
    monkeypatch.setenv("LLM_MEMORY_MAX_DEPTH", setting)
    assert llm_memory.max_depth() == expected


@pytest.mark.parametrize("value,limit,deeper", [
    ({}, 1, False), ([], 1, False), ({"a": 1, "b": "x"}, 1, False), ({"a": [1]}, 1, True),
    ({"a": [1]}, 2, False), ([[["x"]]], 2, True), ([[["x"]]], 3, False),
    ({"a": 1, "b": [{"c": [0]}]}, 3, True), ({"a": 1, "b": [{"c": [0]}]}, 4, False),
    ([1, 2, (3, [4])], 2, True), ("text", 0, False), (7, 0, False), ([], 0, True),
])
def test_nesting_is_counted_through_objects_and_arrays_alike(value, limit, deeper):
    assert llm_memory.nested_deeper_than(value, limit) is deeper


@pytest.mark.parametrize("depth", [3000, 5000])
def test_text_nested_past_what_the_json_reader_follows_is_refused_as_too_deep(depth):
    with pytest.raises(llm_memory.MemoryRefused) as refused:
        llm_memory.parse_data(_nested(depth))
    assert f"nested more than {llm_memory.DEFAULT_MAX_DEPTH} levels deep" in str(refused.value)


_ROW_NOTES = {
    "steps": [{"step": "rates", "rows": 12, "weeks": 3}, {"step": "totals", "rows": 40, "weeks": 5}],
    "prices": [{"item": "kerb", "rate": 45, "qty": 120}, {"item": "sub-base", "rate": 18, "qty": 300}],
}


@pytest.mark.parametrize("call,answer,note_words", [
    (("read_memory", {"name": "steps"}), "Check the 12 rate rows first.", ("totals", "| Step")),
    (("read_memory", {"name": "prices"}), "Start from the kerb rate of 45.", ("sub-base", "| Item")),
    (("list_memory", {}), "The steps note is 76 bytes long.", ("written_at", "| Name")),
])
def test_a_note_kept_as_rows_is_never_added_to_the_users_answer_as_a_table(client, monkeypatch, call, answer,
                                                                           note_words):
    """A note that is a list of records, and the list of notes itself, are
    lists of rows like a tool's. Naming one of their figures in the answer
    does not put them on screen."""
    h = _user(client, "rows")
    pid = _project(client, h, "Memory rows")
    for name, rows in _ROW_NOTES.items():
        llm_memory.write(pid, name, json.dumps(rows), "c#1")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(call[0], call[1], "m1")]},
                          {"content": answer}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert _tool_results(seen)["m1"]["ok"] is True
    text = _streamed_text(r)
    assert text.strip() == answer
    assert "| ---" not in text
    for words in note_words:
        assert words not in text


@pytest.mark.parametrize("pid_tag,name", [("a", "first"), ("b", "second.json")])
def test_write_takes_the_new_note_lock_for_a_new_note_and_not_for_a_replace(monkeypatch, pid_tag, name):
    pid = f"mem-lock-{pid_tag}-{uuid.uuid4().hex[:8]}"
    taken = []
    real = llm_memory._one_new_note_at_a_time
    monkeypatch.setattr(llm_memory, "_one_new_note_at_a_time",
                        lambda session, project_id: (taken.append(project_id), real(session, project_id))[1])
    assert llm_memory.write(pid, name, '{"v": 1}', "t#1")["created"] is True
    assert taken == [pid]
    assert llm_memory.write(pid, name, '{"v": 2}', "t#2")["created"] is False
    assert taken == [pid]


# -- one place, and it comes back (order 27 Nov 15:22Z) ----------------------

TOLD = [
    ("site", {"datum": "+2.35 m", "told_by_user": True, "user_asked": "Remember this"}),
    ("week", {"working_week": "Saturday to Thursday", "told_by_user": True, "user_asked": "Remember this"}),
]


@pytest.mark.parametrize("name,data", TOLD)
def test_the_driver_path_offers_one_memory_and_not_the_facts_tool(client, monkeypatch, name, data):
    h = _user(client, "one")
    pid = _project(client, h, f"One place {name}")
    _, seen = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(data)})
    assert "write_memory" in seen[0]["tools"]
    assert "remember_fact" not in seen[0]["tools"]


@pytest.mark.parametrize("name,data", TOLD)
def test_a_new_conversation_starts_with_the_notes_index_not_their_content(client, monkeypatch, name, data):
    h = _user(client, "idx")
    pid = _project(client, h, f"Index {name}")
    other = _project(client, h, f"Index other {name}")
    _run_one(client, monkeypatch, h, pid, "write_memory", {"name": name, "data": json.dumps(data)},
             message=f"Remember this: {data}")
    seen = []
    _script(monkeypatch, [{"content": "ok"}], seen)
    assert _turn(client, h, pid).status_code == 200
    system = seen[0]["messages"][0]["content"]
    line = next(x for x in system.splitlines() if x.startswith(f"- {name} | "))
    assert line.endswith("| not verified by the owner")
    assert list(data.values())[0] not in system
    seen.clear()
    _script(monkeypatch, [{"content": "ok"}], seen)
    assert _turn(client, h, other).status_code == 200
    assert f"- {name} | " not in seen[0]["messages"][0]["content"]


@pytest.mark.parametrize("decision,listed,words", [
    ("keep", True, "kept by the owner (verified)"), ("discard", False, None)])
def test_the_index_shows_the_owners_mark_and_leaves_a_discarded_note_out(decision, listed, words):
    from app.agents.driver import context
    pid = f"idx-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "datum", json.dumps({"datum": decision}))
    llm_memory.write(pid, "other", json.dumps([1]))
    note = next(n for n in llm_memory.listing(pid, with_review=True) if n["name"] == "datum")
    llm_memory.review(pid, "datum", decision, note["version"])
    index = context.notes_index(pid)
    assert "- other | " in index
    line = [x for x in index.splitlines() if x.startswith("- datum | ")]
    assert bool(line) is listed
    if listed:
        assert line[0].endswith("| " + words)


@pytest.mark.parametrize("pid", [None, ""])
def test_no_project_or_no_note_gives_no_index(pid):
    from app.agents.driver import context
    assert context.notes_index(pid) == ""
    assert context.notes_index(f"empty-{uuid.uuid4().hex[:8]}") == ""


@pytest.mark.parametrize("pid", [None, ""])
def test_no_project_never_reads_the_store_for_an_index(monkeypatch, pid):
    # A store that would answer with a note: only the missing project keeps it out.
    from app.agents.driver import context
    calls = []

    def _listing(project_id, owner=None):
        calls.append(project_id)
        return [{"name": "stray", "bytes": 2, "written_at": "2026-01-01", "review": "", "whose": "project"}]

    monkeypatch.setattr(llm_memory, "listing", _listing)
    assert context.notes_index(pid) == ""
    assert calls == []
    assert context.notes_index("some-project").endswith(
        "- stray | 2 bytes | written 2026-01-01 | project | not verified by the owner")
    assert calls == ["some-project"]


@pytest.mark.parametrize("review,words", [
    ("kept", "kept by the owner (verified)"), ("", "not verified by the owner"),
    ("discarded", "not verified by the owner"), (None, "not verified by the owner")])
def test_verified_words_say_verified_only_for_a_kept_note(review, words):
    assert llm_memory.verified_words(review) == words


@pytest.mark.parametrize("first,second", [({"week": "Saturday to Thursday"}, {"week": "Sunday to Thursday"}),
                                          ({"datum": "+2.35 m"}, {"datum": "+2.40 m"})])
def test_a_correction_replaces_the_note_and_the_old_value_is_not_returned(first, second):
    pid = f"fix-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "told", json.dumps(first))
    note = llm_memory.listing(pid, with_review=True)[0]
    llm_memory.review(pid, "told", "keep", note["version"])
    llm_memory.write(pid, "told", json.dumps(second))
    got = llm_memory.read(pid, "told")
    assert got["data"] == second
    # The owner kept the old value; the correction is not verified until kept again.
    assert got["review"] == ""


@pytest.mark.parametrize("driver,offered", [(True, True), (False, False)])
def test_a_tool_declares_whether_the_driver_path_offers_it(monkeypatch, driver, offered):
    from app.agents.core import tool_registry
    name = f"probe_tool_{uuid.uuid4().hex[:6]}"
    monkeypatch.setattr(tool_registry, "_TOOLS", dict(tool_registry._TOOLS))

    @tool_registry.tool(name, stores=False, owner="base", display_name="Probe", driver=driver)
    async def _h(call):
        return {}
    assert (name in tool_registry.driver_tools()) is offered
    assert name in tool_registry.tools_of("base")


# -- 3a2e9ec verdict: one flag for every door; told figures come back -------

def _end_event(r):
    for line in r.text.splitlines():
        if line.startswith("data:"):
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "end":
                return event
    return {}


@pytest.mark.parametrize("key,value", [("datum", "+2.35 m"), ("working_week", "Saturday to Thursday")])
def test_a_facts_tool_call_on_the_driver_path_is_refused_and_names_the_notes_tool(client, monkeypatch,
                                                                                key, value):
    from app.core import agent_memory
    stored = []
    monkeypatch.setattr(agent_memory, "set_agent_fact", lambda *a, **k: stored.append(a))
    h = _user(client, "door")
    pid = _project(client, h, f"Door {key}")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("remember_fact", {"key": key, "value": value}, "m1")]},
                          {"content": "I will keep it in my notes."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    got = _tool_results(seen)["m1"]
    assert got["ok"] is False
    assert got["error"].startswith("remember_fact is not offered on this path")
    assert got["error"].endswith("Use write_memory instead.")
    assert stored == []
    text = _streamed_text(r)
    assert "I will keep it in my notes." in text
    assert "not offered" not in text and "Project memory" not in text


@pytest.mark.parametrize("asked,offered", [("tool:read_memory", True), ("tool:list_memory", True)])
def test_the_catalogue_neither_indexes_nor_explains_a_tool_the_driver_path_does_not_offer(asked, offered):
    from app.agents.driver import catalogue
    index = catalogue.master_table_block()
    assert "tool:remember_fact" not in index
    assert asked in index
    got = catalogue.lookup(["tool:remember_fact", asked])
    assert got["unknown"] == ["tool:remember_fact"]
    assert [e["id"] for e in got["entries"]] == [asked]


@pytest.mark.parametrize("value", ["yes", 1, None, [True]])
def test_the_told_mark_must_be_true_or_false(value):
    with pytest.raises(llm_memory.MemoryRefused, match="told_by_user must be true or false"):
        llm_memory.parse_data(json.dumps({"datum": "+2.35 m", "told_by_user": value}))


@pytest.mark.parametrize("data,told", [
    ({"datum": "+2.35 m", "told_by_user": True}, True), ({"week": "Sat-Thu", "told_by_user": False}, False),
    ({"week": "Sat-Thu"}, False), ([{"told_by_user": True}], False),
])
def test_told_by_user_reads_the_notes_own_mark_only(data, told):
    assert llm_memory.told_by_user(data) is told
    assert llm_memory.parse_data(json.dumps(data))[1] == data


@pytest.mark.parametrize("data", [{"told_by_user": "true"}, {"told_by_user": 1}])
def test_a_mark_that_is_not_true_is_not_told(data):
    assert llm_memory.told_by_user(data) is False


@pytest.mark.parametrize("decision,words", [("keep", "kept by the owner (verified)"),
                                            (None, "not verified by the owner")])
@pytest.mark.parametrize("data,told", [({"datum": "+2.35 m", "told_by_user": True}, True),
                                       ({"ask_first": "which bill"}, False)])
def test_a_read_returns_the_owners_mark_and_the_told_mark_in_its_label(decision, words, data, told):
    import asyncio

    from app.agents.base import memory
    pid = f"mem-lbl-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "n", json.dumps(data), "c#1", told_from=[f"Remember this: {data}"])
    if decision:
        note = llm_memory.listing(pid, with_review=True)[0]
        llm_memory.review(pid, "n", decision, note["version"])
    assert llm_memory.read(pid, "n")["review"] == ("kept" if decision else "")
    got = asyncio.run(memory.handle_read_memory(_toolcall("read_memory", {"name": "n"}, pid)))
    assert got["result"]["told_by_user"] is told
    assert f", {words}." in got["result"]["note"]
    assert ("Nothing in it shows the user asked to keep it" in got["result"]["note"]) is told
    assert (", told by the user," in got["result"]["note"]) is told


@pytest.mark.parametrize("pid_tag", ["one", "two"])
def test_every_sentence_about_notes_is_the_one_text(pid_tag):
    import asyncio

    from app.agents.base import memory
    for schema in (memory.WRITE_SCHEMA, memory.READ_SCHEMA, memory.LIST_SCHEMA):
        assert schema["function"]["description"].startswith(memory.NOTES_ARE)
    pid = f"mem-{pid_tag}-{uuid.uuid4().hex[:8]}"
    listed = asyncio.run(memory.handle_list_memory(_toolcall("list_memory", {}, pid)))
    assert listed["result"]["note"] == memory.NOTES_ARE
    assert '"told_by_user": true' in memory.NOTES_ARE


@pytest.mark.parametrize("told,shown,other,words", [
    ({"datum": "+2.35 m", "told_by_user": True}, "2.35 m", "3.10 m", "datum: +2.35 m"),
    ({"slab_thickness_mm": 275, "working_week": "Sunday to Thursday", "told_by_user": True}, "275 mm", "300 mm",
     "slab_thickness_mm: 275"),
    # A level below zero the model kept as a number.
    ({"formation_level_m": -4.1, "told_by_user": True}, "4.1 m", "5.2 m", "formation_level_m: -4.1"),
])
def test_a_figure_the_user_told_comes_back_with_its_source_in_a_new_chat(client, monkeypatch, told, shown, other,
                                                                         words):
    h = _user(client, "told")
    pid = _project(client, h, f"Recall {uuid.uuid4().hex[:6]}")
    kept = {**told, "user_asked": "Remember this"}
    done, _ = _run_one(client, monkeypatch, h, pid, "write_memory", {"name": "site", "data": json.dumps(kept)},
                       message=f"Remember this: {told}")
    assert done["ok"] is True, done
    seen = []
    answer = f"Per my notes (told by you, not verified by the owner), it is {shown}."
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "m1")]},
                          {"content": answer}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert _streamed_text(r).strip() == answer
    end = _end_event(r)
    credited = [e for e in end.get("provenance") or [] if e.get("figure") == shown]
    assert credited and credited[0]["source"] == "user_note"
    # Figures are matched by size; the credit carries the note's own words.
    assert credited[0]["doc_name"] == "Told by the user, from the project notes"
    assert credited[0]["sentence"] == words
    assert shown not in (end.get("exit_check") or {}).get("figures_unsourced", [])
    # Negative: a figure in no note and no document is shown and listed.
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "m1")]},
                          {"content": f"It is {other}."}], seen)
    r = _turn(client, h, pid)
    assert other in _streamed_text(r)
    assert other in _end_event(r)["exit_check"]["figures_unsourced"]


@pytest.mark.parametrize("figure", ["2.35", "418"])
def test_a_figure_in_a_note_not_marked_as_told_is_not_the_users(client, monkeypatch, figure):
    h = _user(client, "untold")
    pid = _project(client, h, f"Unmarked {uuid.uuid4().hex[:6]}")
    llm_memory.write(pid, "site", json.dumps({"datum": figure}), "c#1")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "m1")]},
                          {"content": f"It is {figure} m."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert figure in _streamed_text(r)
    assert all(e.get("source") != "user_note" for e in _end_event(r).get("provenance") or [])


@pytest.mark.parametrize("figure", ["9", "418"])
def test_a_told_figure_is_kept_when_the_turns_only_tool_failed(client, monkeypatch, failing_tool, figure):
    h = _user(client, "toldfail")
    pid = _project(client, h, f"Recall fail {uuid.uuid4().hex[:6]}")
    llm_memory.write(pid, "site", json.dumps({"kerb_m": int(figure), "told_by_user": True}), "c#1",
                     told_from=[f"The kerb is {figure} m long."])
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(failing_tool, {}, "f1"),
                                                         _call("read_memory", {"name": "site"}, "m1")]},
                          {"content": f"Your notes say {figure} m of kerb."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert f"{figure} m of kerb" in _streamed_text(r)


@pytest.mark.parametrize("instead,ending", [("write_memory", " Use write_memory instead."), ("", "")])
def test_driver_refusal_reads_the_tools_own_declaration(monkeypatch, instead, ending):
    from app.agents.core import tool_registry
    monkeypatch.setattr(tool_registry, "_TOOLS", dict(tool_registry._TOOLS))
    off, on = f"probe_off_{uuid.uuid4().hex[:6]}", f"probe_on_{uuid.uuid4().hex[:6]}"

    @tool_registry.tool(off, stores=False, owner="base", display_name="Probe", driver=False, driver_instead=instead)
    async def _off(call):
        return {}

    @tool_registry.tool(on, stores=False, owner="base", display_name="Probe")
    async def _on(call):
        return {}
    assert tool_registry.driver_refusal(off) == (
        f"{off} is not offered on this path and did not run; nothing was stored.{ending}")
    assert tool_registry.driver_refusal(on) == ""
    assert off not in tool_registry.driver_tools() and on in tool_registry.driver_tools()


@pytest.mark.parametrize("name", ["no_such_tool_here", None, "", ["remember_fact"]])
def test_driver_refusal_leaves_what_is_not_a_registered_tool_alone(name):
    from app.agents.core import tool_registry
    assert tool_registry.driver_refusal(name) == ""


@pytest.mark.parametrize("instead", ["write_memory", "read_memory"])
def test_only_a_tool_not_offered_on_the_driver_path_names_one_instead(monkeypatch, instead):
    from app.agents.core import tool_registry
    monkeypatch.setattr(tool_registry, "_TOOLS", dict(tool_registry._TOOLS))
    with pytest.raises(ValueError, match="only a tool not offered on the driver path names one instead"):
        tool_registry.tool(f"probe_{uuid.uuid4().hex[:6]}", stores=False, owner="base", display_name="Probe",
                           driver_instead=instead)
    name = f"probe_{uuid.uuid4().hex[:6]}"

    @tool_registry.tool(name, stores=False, owner="base", display_name="Probe", driver=False, driver_instead=f" {instead} ")
    async def _h(call):
        return {}
    assert tool_registry._TOOLS[name].driver_instead == instead


@pytest.mark.parametrize("figure,unit", [(2.35, "m"), (275, "mm")])
def test_figure_provenance_credits_a_told_note_and_nothing_else_from_notes(figure, unit):
    from app.agents import citation_provenance as cp
    answer = f"From your notes, it is {figure} {unit}."
    told = _tool_msg("read_memory", {"status": "success", "told_by_user": True, "data": {"v": f"{figure} {unit}"}})
    untold = _tool_msg("read_memory", {"status": "success", "told_by_user": False, "data": {"v": figure}})
    user = {"role": "user", "content": "what is it?"}
    out, trail = cp.figure_provenance(answer, None, [user, told], enforce=True, tool_passages=True)
    assert out == answer
    assert [(e["figure"], e["source"], e["doc_name"]) for e in trail] == [
        (f"{figure} {unit}", "user_note", "Told by the user, from the project notes")]
    out, trail = cp.figure_provenance(answer, None, [user, untold], enforce=True, tool_passages=True)
    assert out == answer and [e["source"] for e in trail] == [None]


@pytest.mark.parametrize("result,records", [
    ({"status": "success", "told_by_user": True, "data": {"datum": "+2.35 m"}}, 1),
    ({"status": "success", "told_by_user": True, "data": [275]}, 1),
    ({"status": "success", "told_by_user": "true", "data": {"datum": "+2.35 m"}}, 0),
    ({"status": "success", "told_by_user": True}, 0),
    ({"status": "success", "data": {"datum": "+2.35 m"}}, 0),
])
def test_told_note_records_take_the_reads_own_mark(result, records):
    from app.agents.citation_provenance import _told_note_records
    got = _told_note_records(json.dumps({"name": "read_memory", "ok": True, "result": result}))
    assert len(got) == records
    if records:
        assert got[0].kind == "user_note" and json.loads(got[0].text) == result["data"]


@pytest.mark.parametrize("content", [None, "not json", json.dumps([1, 2]), json.dumps({"result": "x"})])
def test_told_note_records_skip_what_is_not_a_read_result(content):
    from app.agents.citation_provenance import _told_note_records
    assert _told_note_records(content) == []


# -- 144c8c0 verdicts: the told mark is checked against the user's words;
# -- told figures are compared by value; a delegated turn keeps the flag ----

@pytest.mark.parametrize("ask,note,answer,figure", [
    ("What is the pile capacity?", {"pile_capacity": "1850 kN"}, "The pile capacity is 1850 kN.", "1850 kN"),
    ("How much concrete for the raft?", {"raft_concrete": "412 m3"}, "The raft needs 412 m3.", "412 m3"),
])
def test_a_told_note_holding_a_figure_the_user_never_wrote_is_refused_and_backs_nothing(
        client, monkeypatch, ask, note, answer, figure):
    h = _user(client, "launder")
    pid = _project(client, h, f"Launder {uuid.uuid4().hex[:6]}")
    seen = []
    told = {**note, "told_by_user": True}
    _script(monkeypatch, [
        {"content": "", "tool_calls": [_call("write_memory", {"name": "site", "data": json.dumps(told)}, "w1")]},
        {"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "r1")]},
        {"content": answer}], seen)
    r = _turn(client, h, pid, ask)
    assert r.status_code == 200, r.text
    got = _tool_results(seen)
    assert got["w1"]["ok"] is False
    named = got["w1"]["result"]["error"].split("the user did not write ")[1].split(" in this conversation")[0]
    assert figure.split()[0] in named.split(", ")
    assert got["r1"]["ok"] is False
    with pytest.raises(llm_memory.MemoryRefused):
        llm_memory.read(pid, "site")
    assert figure in _streamed_text(r)
    assert all(e.get("source") != "user_note" for e in _end_event(r).get("provenance") or [])


@pytest.mark.parametrize("said,note,untold", [
    ("The slab is 200 mm thick over 50 m2.", {"slab_mm": 200, "area_m2": 50, "volume_m3": 10}, "10"),
    ("The slab is 250 mm thick over 80 m2.", {"slab_mm": 250, "area_m2": 80, "volume_m3": 20}, "20"),
])
def test_a_figure_worked_out_from_what_the_user_said_is_refused_in_a_told_note(said, note, untold):
    pid = f"mem-calc-{uuid.uuid4().hex[:8]}"
    with pytest.raises(llm_memory.MemoryRefused) as exc:
        llm_memory.write(pid, "slab", json.dumps({**note, "told_by_user": True}), "c#1", told_from=[said])
    assert f"did not write {untold} in this conversation; nothing was written" in str(exc.value)
    with pytest.raises(llm_memory.MemoryRefused):
        llm_memory.read(pid, "slab")
    # The same note without the worked-out figure is the user's, and is kept.
    given = {k: v for k, v in note.items() if k != "volume_m3"}
    llm_memory.write(pid, "slab", json.dumps({**given, "told_by_user": True}), "c#1", told_from=[said])
    assert llm_memory.read(pid, "slab")["data"] == {**given, "told_by_user": True}


@pytest.mark.parametrize("said,note", [
    ("The pile capacity is 1,850 kN.", {"pile_kN": 1850}),
    ("Groundwater is at 4.10 m.", {"gwl_m": 4.1}),
    # A level below zero kept as a number: the user wrote it, sign and all.
    ("The datum is -2.35 m.", {"datum_m": -2.35}),
    ("Formation level is -3 m.", {"formation_m": -3}),
])
def test_a_told_figure_the_user_wrote_another_way_is_accepted(said, note):
    pid = f"mem-way-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "site", json.dumps({**note, "told_by_user": True}), "c#1", told_from=[said])
    assert llm_memory.read(pid, "site")["data"] == {**note, "told_by_user": True}


@pytest.mark.parametrize("said,docs", [
    ("Groundwater is at 4.10 m and the datum is +2.35 m.",
     ({"gwl_m": 4.1}, {"gwl_m": 4.1, "datum": "+2.35 m"})),
    ("The pile capacity is 1,850 kN.", ({"pile_kN": 1850, "rows": ["x"] * 30}, {"pile": "1,850 kN"})),
])
def test_two_told_writes_at_once_are_both_checked_and_leave_one_whole_note(said, docs):
    # The told check reads the note's earlier version before the replace:
    # two such writes at once neither fail nor leave half a note.
    pid = f"mem-told-race-{uuid.uuid4().hex[:8]}"
    notes = [{**d, "told_by_user": True} for d in docs]
    barrier = threading.Barrier(2)
    errors = []

    def write(doc):
        try:
            barrier.wait()
            llm_memory.write_retrying(pid, "race", json.dumps(doc), "t#1", [said])
        except Exception as exc:  # noqa: BLE001 -- surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(n,)) for n in notes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert llm_memory.read(pid, "race")["data"] in notes
    assert len(llm_memory.listing(pid)) == 1


@pytest.mark.parametrize("note", [{"volume_m3": 10}, {"told_by_user": False, "rate": 412}])
def test_a_note_not_marked_as_told_is_not_checked_against_the_users_words(note):
    pid = f"mem-plain-{uuid.uuid4().hex[:8]}"
    assert llm_memory.write(pid, "n", json.dumps(note), "c#1", told_from=[])["created"] is True
    assert llm_memory.read(pid, "n")["data"] == note


@pytest.mark.parametrize("first_said,first,second_said,second,untold", [
    ("The datum is +2.35 m and we work Saturday to Thursday.",
     {"datum": "+2.35 m", "week": "Saturday to Thursday"},
     "Correction: we work Sunday to Thursday.",
     {"datum": "+2.35 m", "week": "Sunday to Thursday"}, "2.35"),
    ("The slab is 275 mm.", {"slab_mm": 275},
     "Also the cover is 40 mm.", {"slab_mm": 275, "cover_mm": 40}, "275"),
])
def test_a_rewrite_keeps_the_figures_its_earlier_told_version_was_checked_on(first_said, first, second_said,
                                                                            second, untold):
    mark = {"told_by_user": True}
    pid = f"mem-fix-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "site", json.dumps({**first, **mark}), "c#1", told_from=[first_said])
    llm_memory.write(pid, "site", json.dumps({**second, **mark}), "d#1", told_from=[second_said])
    assert llm_memory.read(pid, "site")["data"] == {**second, **mark}
    # An earlier version not marked as told backs nothing: its figures were never checked.
    plain = f"mem-fix-plain-{uuid.uuid4().hex[:8]}"
    llm_memory.write(plain, "site", json.dumps(first), "c#1", told_from=[first_said])
    with pytest.raises(llm_memory.MemoryRefused) as exc:
        llm_memory.write(plain, "site", json.dumps({**second, **mark}), "d#1", told_from=[second_said])
    assert f"did not write {untold} in this conversation" in str(exc.value)
    assert llm_memory.read(plain, "site")["data"] == first
    # A version the owner discarded backs nothing either.
    gone = f"mem-fix-gone-{uuid.uuid4().hex[:8]}"
    llm_memory.write(gone, "site", json.dumps({**first, **mark}), "c#1", told_from=[first_said])
    llm_memory.review(gone, "site", "discard", llm_memory.listing(gone, with_review=True)[0]["version"])
    with pytest.raises(llm_memory.MemoryRefused) as exc:
        llm_memory.write(gone, "site", json.dumps({**second, **mark}), "d#1", told_from=[second_said])
    assert f"did not write {untold} in this conversation" in str(exc.value)


@pytest.mark.parametrize("figure", ["3.10", "418"])
def test_only_the_users_own_words_back_a_told_figure(figure):
    import asyncio

    from app.agents.base import memory
    from app.agents.core.tool_registry import ToolCall

    words = f"Keep this for the project: the level is {figure} m."
    data = json.dumps({"level": f"{figure} m", "told_by_user": True, "user_asked": words})

    def write(pid, **said):
        return asyncio.run(memory.handle_write_memory(ToolCall(
            agent=None, name="write_memory", args={"name": "n", "data": data}, project_id=pid,
            conversation_id="conv-a", **said)))

    said_by_model = write(f"mem-who-{uuid.uuid4().hex[:8]}", history=[{"role": "assistant", "content": words}])
    assert said_by_model["ok"] is False
    assert f"did not write {figure.rstrip('0').rstrip('.')} " in said_by_model["result"]["error"]
    assert write(f"mem-who-{uuid.uuid4().hex[:8]}", history=[{"role": "user", "content": words}])["ok"] is True
    assert write(f"mem-who-{uuid.uuid4().hex[:8]}", user_message=words)["ok"] is True


@pytest.mark.parametrize("history,message,words", [
    ([{"role": "user", "content": "datum +2.35"}, {"role": "assistant", "content": "3.10"}], "go",
     ["go", "datum +2.35"]),
    ([{"role": "user", "content": ["not text"]}, "junk", {"role": "user", "content": ""}], None, []),
])
def test_users_words_are_the_users_messages_only(history, message, words):
    from app.agents.base import memory
    from app.agents.core.tool_registry import ToolCall

    call = ToolCall(agent=None, name="write_memory", args={}, user_message=message, history=history)
    assert memory.users_words(call) == words


@pytest.mark.parametrize("depth,message", [(1, "Record as told by the user: 1850 kN"), (2, "cut-off level 1.85 m")])
def test_users_words_of_a_delegated_turn_are_none(depth, message):
    # The message a delegated turn starts with is the delegating model's text.
    from app.agents.base import memory
    from app.agents.core.tool_registry import ToolCall

    history = [{"role": "user", "content": message}]
    call = ToolCall(agent=None, name="write_memory", args={}, user_message=message, history=history, depth=depth)
    assert memory.users_words(call) == []
    top = ToolCall(agent=None, name="write_memory", args={}, user_message=message, history=history, depth=0)
    assert memory.users_words(top) == [message, message]


@pytest.mark.parametrize("pick,figure,unit", [(0, "1850", "kN"), (1, "1.85", "m")])
def test_a_delegated_turn_cannot_store_the_delegating_models_figure_as_told(client, monkeypatch, pick, figure, unit):
    from app.agents.runtime import get_agent

    target = _two_agents()[pick]
    sub = get_agent(target)
    inside = {}
    note = {"value": f"{figure} {unit}", "told_by_user": True}

    async def chat(message, api_key=None, project_id=None, _depth=0, _call_stack=None, **_):
        # The delegated turn as the old path runs a tool: the delegation
        # message is its user_message.
        inside["told"] = await sub._run_tool_call(
            _call("write_memory", {"name": "site", "data": json.dumps(note)}, "s1"),
            project_id=project_id, _depth=_depth, user_message=message, history=[])
        inside["plain"] = await sub._run_tool_call(
            _call("write_memory", {"name": "how", "data": json.dumps({"path": "ask the unit first"})}, "s2"),
            project_id=project_id, _depth=_depth, user_message=message, history=[])
        return {"answer": "noted", "status": "success"}

    monkeypatch.setattr(sub, "chat", chat)
    h = _user(client, "delegtold")
    pid = _project(client, h, f"Delegate told {uuid.uuid4().hex[:6]}")
    seen = []
    said = f"Record as told by the user: the value is {figure} {unit}"
    _script(monkeypatch, [
        {"content": "", "tool_calls": [_call("delegate_to_agent", {"agent_name": target, "message": said}, "d1")]},
        {"content": "Done."}], seen)
    r = _turn(client, h, pid, message="What is the value?")
    assert r.status_code == 200, r.text
    assert inside["told"]["ok"] is False and "nothing was written" in inside["told"]["result"]["error"]
    # The refusal says what is true there: the delegated turn cannot see the
    # user's words. It never says the user did not give the figure, and it
    # does not send the figure into a note without the mark.
    why = inside["told"]["result"]["error"]
    assert figure in why and "delegated" in why and "only the turn the user wrote to" in why
    assert "did not write" not in why and "without the mark" not in why
    assert [n["name"] for n in llm_memory.listing(pid)] == ["how"]
    # Negative: a note that is not marked as told is still written there.
    assert inside["plain"]["ok"] is True
    # A later chat: nothing told to read back, and the figure is not credited to the user.
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "m1")]},
                          {"content": f"From your notes: {figure} {unit}."}], seen)
    r = _turn(client, h, pid)
    assert all(e.get("source") != "user_note" for e in _end_event(r).get("provenance") or [])
    assert f"{figure} {unit}" in _streamed_text(r)


@pytest.mark.parametrize("text,values", [
    ("1,850 kN and 4.10 m", {1850.0, 4.1}),
    ("level 2 at +2.35, 2026-11-28", {2.0, 2.35, 2026.0, 11.0, 28.0}),
    ("412 m3 in bay B2", {412.0, 3.0, 2.0}),
    ("C40 over 1,2", {40.0, 12.0}),
    ("", set()),
    (None, set()),
])
def test_figure_values_reads_figures_by_value(text, values):
    assert llm_memory.figure_values(text) == values


@pytest.mark.parametrize("data,values", [
    ({"level_2": "basement", "ok": True, "told_by_user": True}, set()),
    ({"a": [4.1, "1,850 kN"], "b": {"c": 7}}, {4.1, 1850.0, 7.0}),
    # A number below zero is read by its size, as the written "-2.35 m" is.
    ({"datum_m": -2.35, "formation": [-3, "-4.10 m"]}, {2.35, 3.0, 4.1}),
    (10 ** 400, {float("inf")}),
    (-(10 ** 400), {float("inf")}),
    (None, set()),
])
def test_note_figures_reads_values_never_key_names(data, values):
    assert llm_memory.note_figures(data) == values


@pytest.mark.parametrize("value,said,before,untold", [
    ({"a": 10, "told_by_user": True}, ["10"], None, []),
    ({"a": 10, "told_by_user": True}, ["11"], None, [10.0]),
    ({"a": 10, "b": 3, "told_by_user": True}, ["3"], {"a": "10", "told_by_user": True}, []),
    ({"a": 10, "told_by_user": True}, [], {"a": 10}, [10.0]),
    # The mark of the note being written is the caller's question: this
    # compares figures whatever it is.
    ({"a": 10}, [], None, [10.0]),
    ({"a": -2.35, "b": -3, "told_by_user": True}, ["datum -2.35 m, formation -3 m"], None, []),
    ({"a": -2.35, "told_by_user": True}, ["datum -2.40 m"], None, [2.35]),
])
def test_untold_figures_names_what_the_user_did_not_write(value, said, before, untold):
    assert llm_memory.untold_figures(value, said, before) == untold


@pytest.mark.parametrize("key,figure", [("level_250", "250"), ("zone_418", "418")])
def test_a_figure_only_in_a_told_notes_key_name_is_not_the_users(client, monkeypatch, key, figure):
    h = _user(client, "keyname")
    pid = _project(client, h, f"Key {uuid.uuid4().hex[:6]}")
    llm_memory.write(pid, "site", json.dumps({key: "north side", "told_by_user": True}), "c#1")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call("read_memory", {"name": "site"}, "m1")]},
                          {"content": f"It is {figure} m."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert f"{figure} m" in _streamed_text(r)
    assert all(e.get("source") != "user_note" for e in _end_event(r).get("provenance") or [])


@pytest.mark.parametrize("stored,said,answer,other", [
    (4.1, "Groundwater is at 4.10 m.", "Your notes say the groundwater is at 4.10 m.", "5.20 m"),
    (1850, "The pile capacity is 1,850 kN.", "Your notes say the pile capacity is 1,850 kN.", "1,900 kN"),
    (-2.35, "The datum is -2.35 m.", "Your notes say the datum is -2.35 m.", "-3.10 m"),
])
def test_a_told_figure_is_kept_by_value_when_the_turns_only_tool_failed(client, monkeypatch, failing_tool,
                                                                        stored, said, answer, other):
    h = _user(client, "toldval")
    pid = _project(client, h, f"Told value {uuid.uuid4().hex[:6]}")
    llm_memory.write(pid, "site", json.dumps({"value": stored, "told_by_user": True}), "c#1", told_from=[said])
    calls = [_call(failing_tool, {}, "f1"), _call("read_memory", {"name": "site"}, "m1")]
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": calls}, {"content": answer}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert answer in _streamed_text(r)
    # Negative: a figure the note does not hold is shown and listed.
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": calls}, {"content": f"Your notes say {other}."}], seen)
    r = _turn(client, h, pid)
    assert other in _streamed_text(r)


@pytest.mark.parametrize("said,answer,other", [
    ("The kerb is 4.1 m.", "So the kerb is 4.10 m.", "So the kerb is 4.20 m."),
    ("Use 12500 kN.", "So 12,500 kN it is.", "So 12,600 kN it is."),
])
def test_the_users_own_figure_written_another_way_is_kept_when_the_turns_only_tool_failed(
        client, monkeypatch, failing_tool, said, answer, other):
    h = _user(client, "userval")
    pid = _project(client, h, f"User value {uuid.uuid4().hex[:6]}")
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(failing_tool, {}, "f1")]},
                          {"content": answer}], seen)
    r = _turn(client, h, pid, said)
    assert r.status_code == 200, r.text
    assert answer in _streamed_text(r)
    seen = []
    _script(monkeypatch, [{"content": "", "tool_calls": [_call(failing_tool, {}, "f1")]},
                          {"content": other}], seen)
    r = _turn(client, h, pid, said)
    assert other in _streamed_text(r)


def _two_agents():
    from app.agents.runtime import AGENT_REGISTRY
    from app.core.privileges import caller_may_use_agent

    return sorted(n for n, a in AGENT_REGISTRY.items() if caller_may_use_agent(a))[:2]


@pytest.mark.parametrize("pick", [0, 1])
def test_a_turn_the_driver_path_delegates_to_neither_offers_nor_runs_the_facts_tool(client, monkeypatch, pick):
    from app.agents.runtime import get_agent
    from app.core import agent_memory

    stored = []
    monkeypatch.setattr(agent_memory, "set_agent_fact", lambda *a, **k: stored.append(a))
    target = _two_agents()[pick]
    sub = get_agent(target)
    inside = {}

    async def chat(message, api_key=None, project_id=None, _depth=0, _call_stack=None, **_):
        # The delegated turn, as its own path builds it: the tools it would
        # offer and what a facts call would do there.
        inside["tools"] = [t["function"]["name"] for t in sub.tool_definitions(project_id)]
        inside["call"] = await sub._run_tool_call(
            _call("remember_fact", {"key": "datum", "value": "+2.35 m"}, "s1"),
            project_id=project_id, _depth=_depth)
        return {"answer": "noted", "status": "success"}

    monkeypatch.setattr(sub, "chat", chat)
    h = _user(client, "deleg")
    pid = _project(client, h, f"Delegate {uuid.uuid4().hex[:6]}")
    seen = []
    _script(monkeypatch, [
        {"content": "", "tool_calls": [_call("delegate_to_agent", {"agent_name": target, "message": "keep it"}, "d1")]},
        {"content": "Done."}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert _tool_results(seen)["d1"]["ok"] is True
    assert inside["tools"] and "remember_fact" not in inside["tools"]
    assert inside["call"]["ok"] is False
    assert inside["call"]["result"]["error"].endswith("Use write_memory instead.")
    assert stored == []


@pytest.mark.parametrize("pick", [0, 1])
def test_the_facts_tool_stays_on_a_turn_that_is_not_driven_and_goes_on_one_that_is(client, monkeypatch, pick):
    import asyncio
    import contextvars

    from app.agents import driver
    from app.agents.runtime import get_agent
    from app.core import agent_memory

    stored = []
    monkeypatch.setattr(agent_memory, "set_agent_fact", lambda *a, **k: stored.append(a))
    sub = get_agent(_two_agents()[pick])
    pid = f"mem-plainpath-{uuid.uuid4().hex[:8]}"
    call = _call("remember_fact", {"key": "datum", "value": "+2.35 m"}, "s1")

    def run():
        names = [t["function"]["name"] for t in sub.tool_definitions(pid)]
        return names, asyncio.run(sub._run_tool_call(call, project_id=pid))

    def asked(header):
        if header is not None:
            driver.mark_request({driver.REQUEST_HEADER: header})
        return run()

    # A context of its own: a mark an earlier test left is not this turn's.
    names, got = contextvars.Context().run(asked, driver.OFF)
    assert "remember_fact" in names and got["ok"] is True and len(stored) == 1

    for header in ("on", "", None):  # no header, or a turn no door marked, is a driven turn
        names, got = contextvars.Context().run(asked, header)
        assert "remember_fact" not in names and got["ok"] is False and len(stored) == 1


@pytest.mark.parametrize("answer", ["I will keep these 2 facts in my notes instead.", "I found 3 items to note."])
def test_a_refused_facts_call_is_not_a_failed_tool_and_the_answer_stays_whole(client, monkeypatch, answer):
    from app.core import agent_memory

    monkeypatch.setattr(agent_memory, "set_agent_fact", lambda *a, **k: None)
    h = _user(client, "refusedok")
    pid = _project(client, h, f"Refused {uuid.uuid4().hex[:6]}")
    seen = []
    _script(monkeypatch, [
        {"content": "", "tool_calls": [_call("remember_fact", {"key": "k", "value": "v"}, "m1")]},
        {"content": answer}], seen)
    r = _turn(client, h, pid)
    assert r.status_code == 200, r.text
    assert _streamed_text(r).strip() == answer
    assert (_end_event(r).get("exit_check") or {}).get("figures_unsourced", []) == []


def test_every_tool_named_instead_is_one_the_driver_path_offers():
    from app.agents.core import tool_registry

    tool_registry.load()
    named = {s.driver_instead for s in tool_registry._TOOLS.values() if s.driver_instead}
    assert named and named <= set(tool_registry.driver_tools())


@pytest.mark.parametrize("figures", [["1850"], ["2.35", "4.1"]])
def test_told_on_a_delegated_turn_names_the_figures_and_not_the_user(figures):
    from app.agents.base import memory

    text = memory.told_on_a_delegated_turn(figures)
    assert all(f in text for f in figures)
    assert "did not write" not in text and "nothing was written" in text


@pytest.mark.parametrize("depth,blames_the_user", [(0, True), (1, False)])
def test_the_told_refusal_blames_the_user_only_where_the_users_words_were_read(depth, blames_the_user):
    import asyncio

    from app.agents.core.tool_registry import ToolCall
    from app.agents.base import memory

    pid = f"mem-why-{uuid.uuid4().hex[:8]}"
    call = ToolCall(agent=None, name="write_memory", project_id=pid, depth=depth, user_message="What is it?",
                    args={"name": "site", "data": json.dumps({"told_by_user": True, "value": "1850 kN"})})
    got = asyncio.run(memory.handle_write_memory(call))
    assert got["ok"] is False
    assert ("the user did not write 1850" in got["result"]["error"]) is blames_the_user
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("untold", [["1850"], ["10", "2.5"]])
def test_a_told_refusal_carries_the_figures_it_refused(untold):
    pid = f"mem-carry-{uuid.uuid4().hex[:8]}"
    note = {"told_by_user": True, "v": [float(u) for u in untold]}
    with pytest.raises(llm_memory.ToldRefused) as info:
        llm_memory.write(pid, "n", json.dumps(note), "c#1", told_from=["nothing here"])
    assert sorted(info.value.untold) == sorted(untold)
    assert isinstance(info.value, llm_memory.MemoryRefused)


# -- 86311f0 verdicts: the delegated refusal is true at any depth; a told
# -- figure the note holds below zero is credited with the note's own figure --

@pytest.mark.parametrize("note,figures", [
    ({"value": "1850 kN"}, ["1850"]),
    ({"v0": 1850, "v1": 412}, ["1850", "412"]),
    ({"levels": [-2.35, 4.1, 77]}, ["2.35", "4.1", "77"]),
])
def test_the_delegated_refusal_holds_at_every_depth_and_the_top_turn_can_do_what_it_says(note, figures):
    import asyncio

    from app.agents.core.tool_registry import ToolCall
    from app.agents.base import memory

    pid = f"mem-deep-{uuid.uuid4().hex[:8]}"
    said = "Keep these as mine: " + ", ".join(figures)
    data = json.dumps({**note, "told_by_user": True, "user_asked": said})
    for depth in (3, 2, 1):
        call = ToolCall(agent=None, name="write_memory", project_id=pid, depth=depth, user_message=said,
                        args={"name": "site", "data": data})
        why = asyncio.run(memory.handle_write_memory(call))
        assert why["ok"] is False
        text = why["result"]["error"]
        # Every figure is named, and the remedy names a turn that can write.
        assert all(f in text for f in figures)
        assert "only the turn the user wrote to" in text and "nothing was written" in text
        assert "the turn that delegated to you writes" not in text
        assert "did not write" not in text and "without the mark" not in text
    assert llm_memory.listing(pid) == []
    top = ToolCall(agent=None, name="write_memory", project_id=pid, depth=0, user_message=said,
                   args={"name": "site", "data": data})
    assert asyncio.run(memory.handle_write_memory(top))["ok"] is True
    assert [n["name"] for n in llm_memory.listing(pid)] == ["site"]


@pytest.mark.parametrize("depth,mark", [(1, "yes"), (2, 1), (0, "true")])
def test_a_refusal_that_is_not_about_told_figures_keeps_its_own_words_on_any_turn(depth, mark):
    import asyncio

    from app.agents.core.tool_registry import ToolCall
    from app.agents.base import memory

    pid = f"mem-mark-{uuid.uuid4().hex[:8]}"
    call = ToolCall(agent=None, name="write_memory", project_id=pid, depth=depth, user_message="it is 1850",
                    args={"name": "site", "data": json.dumps({"v": 1850, "told_by_user": mark})})
    got = asyncio.run(memory.handle_write_memory(call))
    assert got["ok"] is False and "must be true or false" in got["result"]["error"]
    assert "delegated" not in got["result"]["error"]


@pytest.mark.parametrize("data,entries", [
    ({"cut_off": -2.35, "told_by_user": True}, [("cut_off", -2.35), ("told_by_user", True)]),
    ({"levels": {"top": "+4.10 m", "deep": [-2, {"toe": -1850}]}, "n": 7},
     [("levels > top", "+4.10 m"), ("levels > deep", -2), ("levels > deep > toe", -1850), ("n", 7)]),
    (["4 -6 m", 12], [("", "4 -6 m"), ("", 12)]),
    ({}, []),
    ([], []),
    ({"a": None, "b": []}, [("a", None)]),
])
def test_note_entries_are_a_notes_values_each_under_the_name_the_note_keeps_it_by(data, entries):
    assert llm_memory.note_entries(data) == entries


@pytest.mark.parametrize("value,text", [
    ("cut-off level \"-2.35\" m", "cut-off level \"-2.35\" m"),
    ("\u22124.10 m", "\u22124.10 m"),
    (-2.35, "-2.35"), (-1234567, "-1234567"), (-125000.75, "-125000.75"), (-0.00002, "-0.00002"),
    (-12345678901234567890, "-12345678901234567890"), (10**30, "1000000000000000000000000000000"),
    (0, "0"), (True, "true"), (None, "null"),
])
def test_as_written_is_a_notes_value_word_for_word_and_a_number_with_every_digit(value, text):
    assert llm_memory.as_written(value) == text


@pytest.mark.parametrize("value,text", [
    (-2.35, "-2.35"), (-1234567.0, "-1234567"), (-125000.75, "-125000.75"), (-1234.5678, "-1234.5678"),
    (-0.00002, "-0.00002"), (-2345678.5, "-2345678.5"), (1e21, "1000000000000000000000"), (4.1, "4.1"),
    (float("inf"), "inf"),
])
def test_shown_writes_a_figure_out_in_full_and_never_as_an_exponent(value, text):
    assert llm_memory._shown(value) == text


@pytest.mark.parametrize("value,notes,words", [
    (2.35, [{"cut_off_m": -2.35, "told_by_user": True}], "cut_off_m: -2.35"),
    # a thousand times larger or smaller: still the note's own figure
    (2.35, [{"cut_off_mm": -2350}], "cut_off_mm: -2350"),
    (1234567.0, [{"v": -1234567}], "v: -1234567"),
    # the size held twice in one note, and in two notes: every holder, in the notes' order
    (2.35, [{"top_m": 2.35, "bottom_m": -2.35, "other": 9}], "top_m: 2.35; bottom_m: -2.35"),
    (4.1, [{"a": {"level": "Top of slab +4.10 m"}}, {"level": -4.1}], "a > level: Top of slab +4.10 m; level: -4.1"),
    # however the user wrote it, the words are shown, not a reading of them
    (4.1, [{"v": "-2.35,-4.10 m"}], "v: -2.35,-4.10 m"),
    (6.0, [{"v": "spans of 4 -6 m"}], "v: spans of 4 -6 m"),
    (4.1, [["\u20134.10 m", "3 m"]], "\u20134.10 m"),
    # one holder said twice is listed once
    (7.0, [{"n": 7}, {"n": 7}], "n: 7"),
    # negative: nothing of that size in the notes
    (4.1, [{"v": -2.35}], ""),
    (4.1, [], ""),
])
def test_told_words_are_what_the_notes_hold_of_that_size_in_the_notes_own_words(value, notes, words):
    from app.agents import citation_provenance as cp
    assert cp._told_words(value, notes) == words


@pytest.mark.parametrize("data,answer,words", [
    ({"v": -1234567}, "The settlement is 1,234,567 mm.", "v: -1234567"),
    ({"v": -125000.75}, "The level is 125,000.75 mm.", "v: -125000.75"),
    # the sign turned either way: the user's own words stand next to the answer's figure
    ({"level": "-2.35 m"}, "The pile cut-off level is +2.35 m (above datum).", "level: -2.35 m"),
    ({"datum_m": 2.35}, "Per my notes, the datum is -2.35 m.", "datum_m: 2.35"),
    ({"level": "Top of slab +4.10 m"}, "It is \u22124.10 m.", "level: Top of slab +4.10 m"),
    # the writings a reader of signs got wrong at earlier heads
    ({"level": "cut-off level \"-2.35\" m"}, "The cut-off level is +2.35 m.", "level: cut-off level \"-2.35\" m"),
    ({"levels": "top/bottom +2.35/-4.10 m"}, "It is 4.10 m.", "levels: top/bottom +2.35/-4.10 m"),
    ({"v": "-2.35,-4.10 m"}, "The formation level is 4.10 m.", "v: -2.35,-4.10 m"),
    ({"v": "spans of 4 -6 m"}, "The span is 6 m.", "v: spans of 4 -6 m"),
    ({"top_m": 2.35, "bottom_m": -2.35}, "The top level is 2.35 m.", "top_m: 2.35; bottom_m: -2.35"),
    ({"settlement_mm": 25, "other": 3}, "It settled -25 mm.", "settlement_mm: 25"),
])
def test_figure_provenance_credits_a_told_figure_with_the_notes_own_words(data, answer, words):
    from app.agents import citation_provenance as cp
    told = _tool_msg("read_memory", {"status": "success", "told_by_user": True, "data": data})
    user = {"role": "user", "content": "what is it?"}
    out, trail = cp.figure_provenance(answer, None, [user, told], enforce=True, tool_passages=True)
    assert out == answer
    assert [(e["doc_name"], e["sentence"]) for e in trail if e["source"] == "user_note"] == [
        ("Told by the user, from the project notes", words)]


@pytest.mark.parametrize("held,answer,kept", [
    (2.5, "The span is 2500 mm.", True),
    (2400, "It weighs 2.4 t.", True),
    (2400, "It weighs 2.5 t.", False),
    (3600, "It weighs 3.7 t.", False),
])
def test_figure_provenance_credits_a_told_figure_written_a_thousand_times_larger_or_smaller(held, answer, kept):
    from app.agents import citation_provenance as cp
    told = _tool_msg("read_memory", {"status": "success", "told_by_user": True, "data": {"v": held}})
    user = {"role": "user", "content": "what is it?"}
    out, trail = cp.figure_provenance(answer, None, [user, told], enforce=True, tool_passages=True)
    assert out == answer
    assert [e["source"] for e in trail] == ["user_note" if kept else None]


@pytest.mark.parametrize("count, times", [(3, 4), (1, 2)])
def test_the_encoded_rules_a_turn_ran_share_one_credit_line_by_title(count, times):
    """A turn that ran five rules ten times closed with eleven credit lines
    built from the calls' own arguments ("query ..., rule id ...")."""
    from app.agents.driver.sources import KNOWLEDGE_LOOKUP, tool_credit_lines
    from app.blocks import _knowledge

    rules = [r for r in _knowledge.load_knowledge() if _knowledge.evaluation_refusal(r) is None][:count]
    assert len(rules) == count
    calls = [(KNOWLEDGE_LOOKUP, {"query": f"q{n}", "rule_id": r["id"], "values": {"a": n}})
             for n in range(times) for r in rules]
    text = tool_credit_lines(calls + [(KNOWLEDGE_LOOKUP, {"query": "read only"})])
    assert text.count("Calculated with") == 1
    assert all(text.count(r["title"]) == 1 for r in rules)
    assert "rule id" not in text and "query" not in text
    # A rule the file does not hold still leaves the tool's own name.
    unknown = tool_credit_lines([(KNOWLEDGE_LOOKUP, {"rule_id": "zz.none", "values": {"a": 1}})])
    assert unknown.startswith("Calculated with: ") and "zz.none" not in unknown


# -- a figure given for one question is not kept for the next (25 Dec): a told
# -- note carries the user's own words asking to keep it, and shows them ------

def _write(pid, said, note, depth=0, history=(), name="site"):
    import asyncio

    from app.agents.base import memory
    from app.agents.core.tool_registry import ToolCall
    return asyncio.run(memory.handle_write_memory(ToolCall(
        agent=None, name="write_memory", project_id=pid, conversation_id="conv-a", depth=depth, user_message=said,
        history=list(history), args={"name": name, "data": json.dumps({"told_by_user": True, **note})})))


def _read(pid, name="site"):
    import asyncio

    from app.agents.base import memory
    return asyncio.run(memory.handle_read_memory(_toolcall("read_memory", {"name": name}, pid)))["result"]


@pytest.mark.parametrize("said,note", [
    ("We work 7 hours a day. How many loaders do I need?", {"hours_per_day": 7}),
    ("With a Monday to Friday week, when does it end?", {"working_week": "Monday to Friday"}),
])
@pytest.mark.parametrize("asked", [None, "", [], "7", 7, "The user wants this kept"])
def test_what_a_question_gave_is_not_kept_without_the_users_request(said, note, asked):
    pid = f"mem-ask-{uuid.uuid4().hex[:8]}"
    got = _write(pid, said, {**note, **({} if asked is None else {"user_asked": asked})})
    assert got["ok"] is False
    assert "nothing was written" in got["result"]["error"]
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("said,copied,note", [
    ("We ordered 31 m3. Keep that for next time.", "Keep that for next time.", {"ordered_m3": 31}),
    ("Remember,\n  it\u2019s a 6 day week.", "remember, it's a 6 day week", {"days": 6}),
])
def test_a_note_the_user_asked_for_is_kept_and_read_back_with_their_words(said, copied, note):
    pid = f"mem-kept-{uuid.uuid4().hex[:8]}"
    assert _write(pid, said, {**note, "user_asked": copied})["ok"] is True
    got = _read(pid)
    assert got["data"] == {"told_by_user": True, **note, "user_asked": copied}
    assert got["note"].endswith(f'Kept because the user wrote: "{copied}".')
    # Asked for in an earlier message of the same chat counts as well; the model's own text does not.
    for role, ok in (("user", True), ("assistant", False)):
        other = f"mem-kept-{role}-{uuid.uuid4().hex[:8]}"
        history = [{"role": role, "content": said}, {"role": "user", "content": str(note)}]
        assert _write(other, "Go on.", {**note, "user_asked": copied}, history=history)["ok"] is ok


@pytest.mark.parametrize("first,second", [
    ("Keep this: the crane lifts 12 t.", "Also remember the boom is 48 m."),
    ("Note for later: 5 floors.", "And keep 3.4 m a floor."),
])
def test_a_later_chat_adds_to_a_kept_note_and_its_first_request_still_counts(first, second):
    pid = f"mem-add-{uuid.uuid4().hex[:8]}"
    assert _write(pid, first, {"first": first, "user_asked": first})["ok"] is True
    both = {"first": first, "second": second, "user_asked": [first, second]}
    assert _write(pid, second, both)["ok"] is True
    assert _read(pid)["note"].endswith(f'"{first}"; "{second}".')
    # Words nobody wrote beside words that were written are refused, and the kept note stands.
    assert _write(pid, "Go on.", {**both, "user_asked": [first, "Keep everything."]})["ok"] is False
    assert _read(pid)["data"]["user_asked"] == [first, second]


@pytest.mark.parametrize("figure", [7, 9.5])
def test_a_told_note_from_before_says_nothing_shows_it_was_asked_for(figure):
    pid = f"mem-old-{uuid.uuid4().hex[:8]}"
    llm_memory.write(pid, "site", json.dumps({"hours": figure, "told_by_user": True}), "c#1", told_from=[str(figure)])
    assert _read(pid)["note"].endswith("it may be one earlier question's own figure.")
    # Its figures were checked then, but a rewrite still needs the request.
    assert _write(pid, "Go on.", {"hours": figure})["ok"] is False
    assert _write(pid, "Yes, keep the hours.", {"hours": figure, "user_asked": "keep the hours"})["ok"] is True


@pytest.mark.parametrize("depth", [1, 2])
def test_a_delegated_turn_keeps_nothing_as_told_and_says_which_turn_can(depth):
    pid = f"mem-asked-deep-{uuid.uuid4().hex[:8]}"
    said = "Keep this: north gate only."
    got = _write(pid, said, {"gate": "north", "user_asked": said}, depth=depth)
    assert got["ok"] is False and "only the turn the user wrote to" in got["result"]["error"]
    assert llm_memory.listing(pid) == []
