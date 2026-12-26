"""A Shovel project reaches one Aconex project: the one an admin connected.

The Aconex login is one for the whole server, so every door (the connector
routes, the aconex block, a chain, the construction actions, a workflow, a
chat tool) takes the id from the project's record and never from the request.
"""
from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import io
import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, text

from app.core import audit
from app.core import projects as store
from app.core import users as users_store
from app.core.cde import (
    CdeNotBoundError, CdePayloadError, bound_cde_project_id, cde_id, reset_cde_clients)
from app.core.cde.aconex import AconexCdeClient
from app.core.cde.fake import FakeCdeClient
from app.core.privileges import set_caller_role, set_caller_user
from tests.conftest import is_construction_kit_enabled
from tests.test_project_calendar_chain import _project, _user, client  # noqa: F401 -- fixture

ROOT = Path(__file__).resolve().parents[1]
NOT_CONNECTED = "No Aconex project is connected to this project."
RFI = {"subject": "Slab edge", "body": "Confirm the slab edge."}
needs_construction = pytest.mark.skipif(
    not is_construction_kit_enabled(), reason="requires CEREBRUM_DOMAIN_KITS=construction")


@pytest.fixture
def reached(monkeypatch):
    """The Aconex project of every call made to the stand-in Aconex. The
    server's own poll-loop project is set, and no request may land in it."""
    calls: list[str] = []
    for name in ("list_mail", "list_documents", "list_rfis", "list_transmittals",
                 "get_mail", "get_document", "post_mail"):
        original = getattr(FakeCdeClient, name)

        async def spy(self, cde_project_id, *args, _original=original, **kwargs):
            calls.append(cde_project_id)
            return await _original(self, cde_project_id, *args, **kwargs)

        monkeypatch.setattr(FakeCdeClient, name, spy)
    monkeypatch.setenv("CDE_ADAPTER", "fake")
    monkeypatch.delenv("ACONEX_ENABLED", raising=False)
    monkeypatch.setenv("ACONEX_PROJECT_ID", "the-servers-own")
    reset_cde_clients()
    yield calls
    reset_cde_clients()


def _admin(client, tag: str) -> dict:
    headers, user_id = _user(client, tag)
    users_store.set_role(user_id, "admin")
    return headers


def _connect(client, headers, pid, value):
    return client.put(f"/v1/admin/projects/{pid}/aconex-project", headers=headers,
                      json={"cde_project_id": value})


def _route(name):
    return lambda c, h, pid, body: c.post(
        f"/v1/projects/{pid}/connectors/aconex/{name}", headers=h, json=body)


def _block(operation):
    return lambda c, h, pid, body: c.post("/v1/execute", headers=h, json={
        "block": "aconex", "input": body,
        "params": {"operation": operation, "project_id": pid, "mail_id": "none",
                   "document_id": None, **body}})


def _chain(c, h, pid, body):
    return c.post("/v1/chain", headers=h, json={"steps": [
        {"block": "aconex", "params": {"operation": "list_mail", "project_id": pid, **body}}]})


def _action(action):
    return lambda c, h, pid, body: c.post("/v1/execute", headers=h, json={
        "block": "construction", "input": body,
        "params": {"action": action, "project_id": pid, **body}})


DOORS = [
    pytest.param(_route("rfi"), id="route-rfi"),
    pytest.param(_route("events"), id="route-events"),
    pytest.param(_block("list_mail"), id="block-list-mail"),
    pytest.param(_block("list_documents"), id="block-list-documents"),
    pytest.param(_block("list_transmittals"), id="block-list-transmittals"),
    pytest.param(_block("list_rfis"), id="block-list-rfis"),
    pytest.param(_block("get_mail"), id="block-get-mail"),
    pytest.param(_block("get_document"), id="block-get-document"),
    pytest.param(_block("post_rfi"), id="block-post-rfi"),
    pytest.param(_block("sync"), id="block-sync"),
    pytest.param(_chain, id="chain"),
    pytest.param(_action("cde_post_rfi"), id="construction-post", marks=needs_construction),
    pytest.param(_action("cde_poll_events"), id="construction-poll", marks=needs_construction),
]


@pytest.mark.parametrize("door", DOORS)
def test_a_user_naming_another_aconex_project_gets_only_the_connected_one(
        client, reached, door):
    headers, _ = _user(client, "door")
    admin = _admin(client, "door-admin")
    pid = _project(client, headers, "door")
    named = {"cde_project_id": "someone-elses-9999", **RFI}

    before = door(client, headers, pid, named)
    assert not reached
    assert NOT_CONNECTED.rstrip(".") in before.text

    assert _connect(client, admin, pid, "connected-1").status_code == 200
    door(client, headers, pid, named)
    assert set(reached) == {"connected-1"}


@pytest.mark.parametrize("name", ["rfi", "events"])
def test_a_route_says_409_when_no_aconex_project_is_connected(client, reached, name):
    headers, _ = _user(client, "none")
    pid = _project(client, headers, "none")
    answer = _route(name)(client, headers, pid, {"cde_project_id": "1879", **RFI})
    assert (answer.status_code, answer.json()["detail"]) == (409, NOT_CONNECTED)
    assert not reached


@pytest.mark.parametrize("operation", ["list_mail", "post_rfi"])
def test_the_block_reaches_nothing_without_a_project_the_caller_may_open(
        client, reached, operation):
    owner, _ = _user(client, "owner")
    other, _ = _user(client, "other")
    pid = _project(client, owner, "owner")
    store.set_cde_project(pid, "owners-1")
    body = {"block": "aconex", "input": {}, "params": {"operation": operation, **RFI}}
    assert NOT_CONNECTED in client.post("/v1/execute", headers=owner, json=body).text
    body["params"]["project_id"] = pid
    assert client.post("/v1/execute", headers=other, json=body).status_code == 404
    assert not reached


def _as(user_id, coroutine_fn):
    def go():
        set_caller_user(user_id)
        set_caller_role("user")
        return asyncio.run(coroutine_fn())
    return contextvars.copy_context().run(go)


@pytest.mark.parametrize("bound", ["1879048400", "site.mail_7-a"])
def test_only_a_caller_who_may_open_the_project_gets_its_aconex_project(client, bound):
    headers, owner = _user(client, "res-owner")
    _, stranger = _user(client, "res-stranger")
    pid = _project(client, headers, "res")
    assert store.set_cde_project(pid, bound) is True
    assert _as(owner, lambda: bound_cde_project_id(f" {pid} ")) == bound
    for user_id, project in ((stranger, pid), (None, pid), (owner, None), (owner, "  ")):
        with pytest.raises(CdeNotBoundError, match=NOT_CONNECTED):
            _as(user_id, lambda: bound_cde_project_id(project))
    assert store.set_cde_project(pid, None) is True
    with pytest.raises(CdeNotBoundError):
        _as(owner, lambda: bound_cde_project_id(pid))
    assert store.set_cde_project(f"no-{pid}", bound) is False


@pytest.mark.parametrize("sent, kept", [("1879048400", "1879048400"), (" 77.b ", "77.b")])
def test_an_admin_connects_and_disconnects_and_both_are_audited(
        client, monkeypatch, sent, kept):
    records = []
    monkeypatch.setattr(audit, "record", lambda event, **d: records.append((event, d)))
    headers, _ = _user(client, "adm-owner")
    admin = _admin(client, "adm")
    pid = _project(client, headers, "adm")

    def shown():
        return client.get(f"/v1/projects/{pid}/connectors",
                          headers=headers).json()["connectors"][0]["cde_project_id"]

    assert shown() is None
    assert _connect(client, headers, pid, sent).status_code == 403
    assert shown() is None
    done = _connect(client, admin, pid, sent)
    assert done.json() == {"status": "ok", "project_id": pid, "cde_project_id": kept}
    assert shown() == kept
    # A body that leaves the id out, or an id that is not one, changes nothing.
    path = f"/v1/admin/projects/{pid}/aconex-project"
    assert client.put(path, headers=admin, json={}).status_code == 422
    assert _connect(client, admin, pid, "1/mail/../2").status_code == 422
    assert shown() == kept
    assert _connect(client, admin, pid, None).status_code == 200
    assert shown() is None
    assert _connect(client, admin, f"no-{pid}", sent).status_code == 404
    set_events = [d for e, d in records if e == "connector.aconex.project_set"]
    assert [(d["project_id"], d["cde_project_id"]) for d in set_events] == [
        (pid, kept), (pid, None)]
    assert all(d["user_id"] for d in set_events)


@pytest.mark.parametrize("method, path", [
    ("post", "/v1/projects"), ("patch", "/v1/projects/{pid}"),
    ("post", "/v1/projects/{pid}/connectors/aconex")])
def test_a_users_own_project_routes_never_set_it(client, method, path):
    headers, _ = _user(client, "own")
    pid = _project(client, headers, "own")
    answer = getattr(client, method)(path.format(pid=pid), headers=headers, json={
        "name": "Mine", "location": "Here", "connected": True, "cde_project_id": "9999"})
    assert answer.status_code < 300, answer.text
    changed = answer.json().get("id") or pid
    assert store.get_project(changed)["cde_project_id"] is None


@needs_construction
@pytest.mark.parametrize("action", ["cde_post_rfi", "cde_poll_events"])
@pytest.mark.parametrize("nested", [False, True])
def test_a_chat_tool_call_runs_on_the_turns_project(client, reached, action, nested):
    from app.agents.base.blocks import adapt_construction
    from app.agents.core.tool_registry import ToolCall
    from app.dependencies import get_block_instance

    headers, user_id = _user(client, "turn")
    here, elsewhere = _project(client, headers, "here"), _project(client, headers, "else")
    store.set_cde_project(here, "here-1")
    store.set_cde_project(elsewhere, "elsewhere-2")
    args = {"action": action, "project_id": elsewhere, **RFI}
    if nested:
        args = {"input": args}

    async def go():
        call = ToolCall(agent=None, name="construction", args=args, project_id=here)
        block_input, params = await adapt_construction(
            call, args.get("input"), args.get("params") or {})
        return await get_block_instance("construction").execute(block_input, params)

    _as(user_id, go)
    assert set(reached) == {"here-1"}


@needs_construction
@pytest.mark.parametrize("turn_project", ["here", None])
def test_a_workflow_runs_on_its_own_project(client, reached, turn_project):
    from app.core.predefined_reasoning import run_workflow
    from app.schemas.project_session import ProjectSession

    headers, user_id = _user(client, "flow")
    here, elsewhere = _project(client, headers, "here"), _project(client, headers, "else")
    store.set_cde_project(here, "here-1")
    store.set_cde_project(elsewhere, "elsewhere-2")
    context = {"message": "Post this RFI", "project_id": here if turn_project else None,
               "params": {"project_id": elsewhere, "cde_project_id": "someone-elses-9999", **RFI},
               "read_by_model": True}
    out = _as(user_id, lambda: run_workflow(
        "cde_post_rfi", context, ProjectSession.new("flow", user_id=user_id)))
    assert out["handled"]
    # In no project, a project of the caller's own that is named is used.
    assert set(reached) == ({"here-1"} if turn_project else {"elsewhere-2"})


@pytest.mark.parametrize("bad", [
    "../../9999/mail", "..", ".", "", None, "1/2", "1?x=2", "1#2", "1%2F2", "1\\2", "a b", "a" * 129])
def test_an_id_that_could_lead_elsewhere_is_refused(bad):
    with pytest.raises(CdePayloadError):
        cde_id(bad)


@pytest.mark.parametrize("given, kept", [(1879048400, "1879048400"), (" m-7.a_b ", "m-7.a_b"),
                                         ("a" * 128, "a" * 128)])
def test_an_id_is_kept_as_it_is(given, kept):
    assert cde_id(given) == kept


@pytest.mark.parametrize("method, address", [
    ("get_mail", "/api/projects/77/mail/m-1"),
    ("get_document", "/api/projects/77/register/m-1/metadata"),
    ("download_document", "/api/projects/77/register/m-1")])
def test_no_id_leads_the_live_client_into_another_project(monkeypatch, method, address):
    monkeypatch.setenv("ACONEX_ENABLED", "true")
    asked: list[str] = []

    def answer(request):
        asked.append(request.url.path)
        return httpx.Response(200, text="<Mail/>")

    async def go(project, item):
        async with httpx.AsyncClient(base_url="https://aconex.invalid",
                                     transport=httpx.MockTransport(answer)) as http:
            live = AconexCdeClient(access_token="invented", http=http)
            await getattr(live, method)(project, item)

    for project, item in (("77", "../../9999/mail"), ("77/../9999", "m-1"), ("77", "")):
        with pytest.raises(CdePayloadError):
            asyncio.run(go(project, item))
    assert not asked
    asyncio.run(go("77", "m-1"))
    assert asked == [address]


@pytest.mark.parametrize("has_column", [False, True])
def test_an_older_sqlite_database_gains_the_column_and_keeps_its_rows(
        monkeypatch, tmp_path, has_column):
    engine = create_engine(f"sqlite:///{tmp_path}/old.db")
    extra = ", cde_project_id TEXT" if has_column else ""
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE documents (id TEXT, project_id TEXT)"))
        conn.execute(text(f"CREATE TABLE projects (id TEXT, name TEXT{extra})"))
        conn.execute(text("INSERT INTO projects (id, name) VALUES ('p', 'Old')"))
    monkeypatch.setattr(store, "engine", engine)
    monkeypatch.setattr(store, "get_database_url", lambda: "sqlite://")
    store._patch_legacy_columns()
    with engine.connect() as conn:
        assert conn.execute(text("SELECT id, cde_project_id FROM projects")).all() == [("p", None)]


@pytest.mark.parametrize("step, statement", [
    ("upgrade", "ALTER TABLE projects ADD COLUMN IF NOT EXISTS cde_project_id TEXT"),
    ("downgrade", "ALTER TABLE projects DROP COLUMN IF EXISTS cde_project_id")])
def test_the_migration_changes_postgres_and_leaves_sqlite(step, statement):
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    path = ROOT / "alembic" / "versions" / "20261226_projects_cde_project_id.py"
    spec = importlib.util.spec_from_file_location("cde_project_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    def sql(dialect):
        out = io.StringIO()
        context = MigrationContext.configure(
            dialect_name=dialect, opts={"as_sql": True, "output_buffer": out})
        with Operations.context(context):
            getattr(migration, step)()
        return out.getvalue().strip().rstrip(";")

    assert sql("postgresql") == statement
    assert sql("sqlite") == ""


@needs_construction
@pytest.mark.parametrize("field", ["cde_project_id", "project_id"])
def test_the_post_rfi_card_asks_the_model_for_no_project_id(field):
    from app.agents.driver.routes import card_inputs

    inputs = card_inputs("cde_post_rfi")
    assert {"subject", "body"} <= set(inputs)
    assert field not in json.dumps(inputs)
