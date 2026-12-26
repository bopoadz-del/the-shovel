"""A Shovel project reaches one Aconex project: the one an admin connected.

The Aconex login is one for the whole server, so every door (the connector
routes, the aconex block, a chain, the construction actions, a workflow, a
chat tool) takes the id from the project's record and never from the request.
"""
from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import inspect
import io
import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, text

from app.blocks.aconex import AconexBlock
from app.core import audit
from app.core import projects as store
from app.core import users as users_store
from app.core.cde import binding
from app.core.cde import config as cde_config
from app.core.cde import reset_cde_clients
from app.core.cde.aconex import AconexCdeClient
from app.core.cde.binding import bound_cde_project_id, cde_id
from app.core.cde.errors import CdeError, CdeNotBoundError, CdePayloadError
from app.core.cde.fake import FakeCdeClient
from app.core.cde.poll import run_poll_once
from app.core.cde.types import CdeMailDraft
from app.core.privileges import set_caller_role, set_caller_user
from app.routers import admin as admin_routes
from app.routers import connectors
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


def _at(client, endpoint, pid) -> str:
    return client.app.url_path_for(endpoint.__name__, project_id=pid)


def _connect(client, headers, pid, value):
    return client.put(_at(client, admin_routes.admin_set_aconex_project, pid),
                      headers=headers, json={"cde_project_id": value})


def _route(endpoint):
    return lambda c, h, pid, body: c.post(_at(c, endpoint, pid), headers=h, json=body)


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
    pytest.param(_route(connectors.post_aconex_rfi), id="route-rfi"),
    pytest.param(_route(connectors.poll_aconex_events), id="route-events"),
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


@pytest.mark.parametrize("endpoint", [
    connectors.post_aconex_rfi, connectors.poll_aconex_events, connectors.sync_aconex])
def test_a_route_says_409_when_no_aconex_project_is_connected(client, reached, endpoint):
    headers = _admin(client, "none")  # sync is an admin's
    pid = _project(client, headers, "none")
    answer = _route(endpoint)(client, headers, pid, {"cde_project_id": "1879", **RFI})
    assert (answer.status_code, answer.json()["detail"]) == (409, NOT_CONNECTED)
    assert not reached


@pytest.mark.parametrize("bound", ["one-1", "two-2"])
def test_each_route_answers_from_the_connected_project(client, reached, bound):
    """Sync stores the documents, events answers the overlay, rfi the post."""
    headers = _admin(client, "each")
    pid = _project(client, headers, "each")
    assert _connect(client, headers, pid, bound).status_code == 200
    named = {"cde_project_id": "someone-elses-9999", **RFI}

    synced = _route(connectors.sync_aconex)(client, headers, pid, named).json()
    assert (synced["cde_project_id"], synced["aconex_connected"]) == (bound, True)
    assert synced["stored"] == len(synced["documents"]) > 0
    shown = client.get(_at(client, connectors.list_connectors, pid), headers=headers).json()
    card = connectors.connector_payload(pid, store.get_project(pid))
    assert shown["connectors"] == [card]
    assert (card["cde_project_id"], card["connected"]) == (bound, True)

    events = _route(connectors.poll_aconex_events)(client, headers, pid, named).json()
    assert (events["cde_project_id"], events["project_id"]) == (bound, pid)
    post = _route(connectors.post_aconex_rfi)(client, headers, pid, named).json()
    assert (post["cde_project_id"], post["post"]["raw"]["cde_project_id"]) == (bound, bound)
    assert set(reached) == {bound}


@pytest.mark.parametrize("endpoint, body", [
    (connectors.sync_aconex, {}), (connectors.poll_aconex_events, {"ingest_documents": True})])
def test_only_an_admin_pulls_aconex_documents_in(client, reached, endpoint, body):
    headers, _ = _user(client, "pull")
    pid = _project(client, headers, "pull")
    store.set_cde_project(pid, "connected-1")
    assert _route(endpoint)(client, headers, pid, body).status_code == 403
    assert not reached


@pytest.mark.parametrize("held, says", [(True, True), (False, False)])
def test_a_sync_says_connected_only_when_documents_came(client, reached, monkeypatch, held, says):
    async def none(self, cde_project_id):
        return []

    if not held:
        monkeypatch.setattr(FakeCdeClient, "list_documents", none)
    headers = _admin(client, "came")
    pid = _project(client, headers, "came")
    store.set_cde_project(pid, "connected-1")
    assert not store.get_project(pid)["aconex_connected"]
    assert _route(connectors.sync_aconex)(client, headers, pid, {}).status_code == 200
    assert bool(store.get_project(pid)["aconex_connected"]) == says


@pytest.mark.parametrize("events", [None, [{"id": "one"}]])
def test_the_construction_actions_answer_from_the_connected_project(client, reached, events):
    from app.containers.construction.documents import ConstructionDocumentsMixin as Actions

    headers, user_id = _user(client, "act")
    pid = _project(client, headers, "act")
    store.set_cde_project(pid, "connected-1")

    async def go():
        return (await Actions().cde_post_rfi({**RFI, "project_id": pid}, {}),
                await Actions().cde_poll_events({"events": events}, {"project_id": pid}))

    posted, polled = _as(user_id, go)
    assert (posted["status"], posted["post"]["raw"]["cde_project_id"]) == ("success", "connected-1")
    assert (polled["action"], polled["cde_project_id"]) == ("cde_poll_events", "connected-1")
    assert set(reached) == {"connected-1"}


@pytest.mark.parametrize("operation, status", [("status", "success"), ("list_mail", "error")])
def test_the_block_process_answers_its_own_status_with_no_project(reached, operation, status):
    answer = asyncio.run(AconexBlock().process({}, {"operation": operation}))
    assert answer["status"] == status
    assert not reached


@pytest.mark.parametrize("events", [None, "not a list"])
def test_the_construction_actions_refuse_with_no_project(reached, events):
    from app.containers.construction.documents import ConstructionDocumentsMixin as Actions

    actions = Actions()
    posted = asyncio.run(actions.cde_post_rfi(dict(RFI), {}))
    assert (posted["status"], posted["error"]) == ("error", NOT_CONNECTED)
    polled = asyncio.run(actions.cde_poll_events({}, {"events": events}))
    expected = NOT_CONNECTED if events is None else "events must be a list"
    assert polled["status"] == "error" and polled["error"].startswith(expected)
    assert not reached


@pytest.mark.parametrize("own", ["servers-1", "servers-2"])
def test_only_the_servers_own_poll_loop_reads_the_server_setting(reached, monkeypatch, own):
    monkeypatch.setenv("ACONEX_PROJECT_ID", f" {own} ")
    monkeypatch.setenv("CDE_EVENT_POLL_ENABLED", "true")
    assert cde_config.default_cde_project_id() == own
    assert asyncio.run(run_poll_once())["cde_project_id"] == own
    assert set(reached) == {own}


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
    default = inspect.signature(CdeNotBoundError.__init__).parameters["message"].default
    assert str(CdeNotBoundError()) == default == NOT_CONNECTED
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
    path = _at(client, admin_routes.admin_set_aconex_project, pid)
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
    assert store.get_cde_project(changed) is None


@pytest.mark.parametrize("action", ["cde_post_rfi", "cde_poll_events"])
@pytest.mark.parametrize("nested", [False, True])
def test_a_chat_tool_call_runs_on_the_turns_project(client, reached, action, nested):
    from app.agents.base.blocks import adapt_construction
    from app.agents.core.tool_registry import ToolCall
    from app.containers.construction import ConstructionContainer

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
        return await ConstructionContainer().execute(block_input, params)

    _as(user_id, go)
    assert set(reached) == {"here-1"}


@pytest.mark.parametrize("action", ["cde_post_rfi", "cde_poll_events"])
@pytest.mark.parametrize("theirs, ours", [("input", "params"), ("params", "input")])
def test_a_harmless_action_beside_it_does_not_hide_the_aconex_one(client, reached, action, theirs, ours):
    """The model names two actions. Whichever of them runs, none reaches the
    Aconex project of another of the user's projects."""
    from app.agents.base.blocks import adapt_construction
    from app.agents.core.tool_registry import ToolCall
    from app.containers.construction import ConstructionContainer

    headers, user_id = _user(client, "two")
    here, elsewhere = _project(client, headers, "here"), _project(client, headers, "else")
    store.set_cde_project(here, "here-1")
    store.set_cde_project(elsewhere, "elsewhere-2")
    args = {theirs: {"action": action, "project_id": elsewhere, **RFI}, ours: {"action": "status"}}

    async def go():
        call = ToolCall(agent=None, name="construction", args=args, project_id=here)
        return await ConstructionContainer().execute(
            *await adapt_construction(call, args["input"], args["params"]))

    _as(user_id, go)
    assert set(reached) == ({"here-1"} if theirs == "input" else set())


@pytest.mark.parametrize("turn_project, lands_in", [("here", "here-1"), (None, "elsewhere-2")])
def test_the_aconex_block_in_a_turn_works_in_the_turns_project(client, reached, turn_project, lands_in):
    from app.agents.base.blocks import adapt_aconex
    from app.agents.core.tool_registry import ToolCall, get_block_args

    headers, user_id = _user(client, "blk")
    here, elsewhere = _project(client, headers, "here"), _project(client, headers, "else")
    store.set_cde_project(here, "here-1")
    store.set_cde_project(elsewhere, "elsewhere-2")
    assert get_block_args("aconex").adapt is adapt_aconex

    async def go():
        call = ToolCall(agent=None, name="aconex", args={}, project_id=here if turn_project else None)
        return await AconexBlock().process(*await adapt_aconex(
            call, None, {"operation": "list_mail", "project_id": elsewhere}))

    assert _as(user_id, go)["status"] == "success"
    assert reached == [lands_in]


@pytest.mark.parametrize("operation", ["list_mail", "post_rfi", "sync"])
def test_a_shared_projects_aconex_is_an_admins(client, reached, operation):
    """Everyone may open it; only an admin reads and sends its mail or brings
    its documents in."""
    from app.core.db import SessionLocal
    from app.core.models import Project

    owner, _ = _user(client, "sh-owner")
    other, _ = _user(client, "sh-other")
    admin = _admin(client, "sh-admin")
    pid = _project(client, owner, "shared")
    store.set_cde_project(pid, "shared-3")
    with SessionLocal() as db:
        row = db.get(Project, pid)
        row.origin, row.is_approved = "admin_drive_approved", True
        db.commit()
    assert client.get(f"/v1/projects/{pid}", headers=other).status_code == 200
    body = {"block": "aconex", "input": {}, "params": {"operation": operation, "project_id": pid, **RFI}}
    before = len(store.list_documents(pid))
    for headers in (owner, other):
        assert NOT_CONNECTED in client.post("/v1/execute", headers=headers, json=body).text
    assert (reached, len(store.list_documents(pid))) == ([], before)
    client.post("/v1/execute", headers=admin, json=body)
    assert set(reached) == {"shared-3"}


@pytest.mark.parametrize("mode, words", [
    ("oauth", "OAuth client is enabled"), ("flag", "without a live OAuth client"), ("not_configured", "No CDE feed")])
@pytest.mark.parametrize("project_connected", [True, False])
def test_the_note_says_the_mode_and_what_is_missing(mode, words, project_connected):
    assert words in cde_config._mode_note(mode)
    note = cde_config.connector_note(mode, project_connected=project_connected)
    assert note.startswith(cde_config._mode_note(mode))
    assert (NOT_CONNECTED[:-1] in note) is not project_connected


@pytest.mark.parametrize("role, user, gets", [
    ("admin", "stranger", "bound-5"), ("user", "owner", "bound-5"), ("user", "stranger", None),
    ("admin", None, None)])
def test_who_a_connected_project_answers(client, role, user, gets):
    headers, owner = _user(client, "who-owner")
    _, stranger = _user(client, "who-stranger")
    pid = _project(client, headers, "who")
    store.set_cde_project(pid, "bound-5")
    caller = {"owner": owner, "stranger": stranger, None: None}[user]
    assert binding._bound_for(pid, caller, role) == gets


@pytest.mark.parametrize("flag", [False, True])
def test_the_connector_card_agrees_with_what_the_admin_connected(client, flag):
    headers, _ = _user(client, "card")
    pid = _project(client, headers, "card")
    store.set_aconex(pid, flag)

    def card():
        return client.get(_at(client, connectors.list_connectors, pid), headers=headers).json()["connectors"][0]

    before = card()
    assert (before["connected"], NOT_CONNECTED[:-1] in before["note"]) == (flag, True)
    store.set_cde_project(pid, "card-4")
    after = card()
    assert (after["connected"], after["cde_project_id"], NOT_CONNECTED[:-1] in after["note"]) == (True, "card-4", False)
    assert after["mode"] != "not_configured"


@needs_construction
@pytest.mark.parametrize("turn_project", ["here", None])
def test_a_workflow_runs_on_its_own_project(client, reached, turn_project):
    from app.core.predefined_reasoning import _run_container_action, run_workflow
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
    assert _as(user_id, lambda: _run_container_action("cde_poll_events", context)) is None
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


@pytest.mark.parametrize("answer, posted_id", [
    ("<Mail><MailId>m-5</MailId></Mail>", "m-5"), ("MAIL-9", "MAIL-9"), ("", None)])
def test_a_post_goes_to_the_project_and_carries_the_id_aconex_gave(
        monkeypatch, answer, posted_id):
    monkeypatch.setenv("ACONEX_ENABLED", "true")
    asked: list[str] = []

    def reply(request):
        asked.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, text=answer)

    async def go():
        async with httpx.AsyncClient(base_url="https://aconex.invalid",
                                     transport=httpx.MockTransport(reply)) as http:
            return await AconexCdeClient(access_token="invented", http=http).post_mail(
                "77", CdeMailDraft(subject="s", body="b"))

    if posted_id is None:
        with pytest.raises(CdeError, match="no mail id"):
            asyncio.run(go())
    else:
        assert asyncio.run(go()).cde_id == posted_id
    assert asked == ["POST /api/projects/77/mail/"]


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


@needs_construction
@pytest.mark.parametrize("name", ["construction", "schedule_analysis", "po_generator"])
@pytest.mark.parametrize("action", ["cde_post_rfi", "cde_poll_events"])
@pytest.mark.parametrize("named", ["else", "here"])
def test_no_name_of_a_tool_leaves_the_turns_project(client, reached, name, action, named):
    """The whole tool door, with every name the container answers to."""
    from app.agents.runtime import Agent

    headers, user_id = _user(client, "door")
    ids = {"here": _project(client, headers, "here"), "else": _project(client, headers, "else")}
    store.set_cde_project(ids["here"], "here-1")
    store.set_cde_project(ids["else"], "elsewhere-2")
    agent = Agent(name="x", description="x", system_prompt="x", allowed_blocks=["construction"])
    args = {"input": {"action": action, "project_id": ids[named], **RFI}}
    call = {"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    async def go():
        return await agent._run_tool_call(call, "k", project_id=ids["here"], user_message="review")

    out = _as(user_id, go)
    if name != "construction" and named == "else":
        assert reached == [] and out["ok"] is False
    else:
        assert set(reached) == {"here-1"}


@pytest.mark.parametrize("outer, inner, asked, gets", [
    ("p1", None, "p1", True), ("p1", None, "p2", False), (None, None, "p2", True), (None, "p2", "p1", False)])
def test_a_call_inside_a_turn_stays_in_the_turns_project(monkeypatch, outer, inner, asked, gets):
    """A step within a turn: ``within`` keeps the outer project unless the step names its own."""
    monkeypatch.setattr(binding, "_bound_for", lambda pid, user, role: f"bound-{pid}")

    @binding.on_the_turns_project
    async def step(then, project_id=None):
        return await then()

    async def ask():
        return await binding.bound_cde_project_id(asked)

    async def go():
        try:
            return await step(lambda: step(ask, project_id=inner), project_id=outer)
        except CdeNotBoundError:
            return None

    assert asyncio.run(go()) == (f"bound-{asked}" if gets else None)
    assert binding._TURN_PROJECT.get() is None


@pytest.mark.parametrize("cde", ["shared-3", "shared-4"])
def test_a_projects_details_do_not_name_its_aconex_project(client, cde):
    headers, _ = _user(client, "owner-d")
    pid = _project(client, headers, "details")
    store.set_cde_project(pid, cde)
    assert store.get_cde_project(pid) == cde and store.get_cde_project("none") is None
    assert "cde_project_id" not in store._project_as_dict(store.SessionLocal().get(store.Project, pid))
    answer = client.get(f"/v1/projects/{pid}", headers=headers)
    assert answer.status_code == 200 and cde not in answer.text
