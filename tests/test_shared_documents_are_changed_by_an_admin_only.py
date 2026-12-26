"""An ordinary account changes nothing in a project shared with everyone.

The audit's proof (25 Dec), with invented accounts and files: a plain upload
and a replacement, on the Master Corpus and the general-knowledge library,
answer 404 and the stored file is the one the admin put there."""

import pytest
from fastapi.testclient import TestClient

from app.core import file_crypto
from app.core import projects as store
from app.core import users
from app.dependencies import require_user
from app.main import app

BODY = b"tender price 98,765 (invented)"
SHARED = {
    "corpus alias": (store.MASTER_CORPUS_PROJECT_ID, store.MASTER_CORPUS_SOURCE_PROJECT_ID),
    "corpus source": (store.MASTER_CORPUS_SOURCE_PROJECT_ID, store.MASTER_CORPUS_SOURCE_PROJECT_ID),
    "library": ("training_material", "training_material"),
    "approved": ("approved-invented", "approved-invented"),
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "training_material")
    monkeypatch.delenv("DATA_ENCRYPTION_KEY", raising=False)
    store.init_db()
    for name in ("sh-owner", "sh-plain", "sh-admin"):
        users.ensure_user_exists(name, email=f"{name}@nowhere.example")
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.pop(require_user, None)


def _as(user_id, role="user"):
    app.dependency_overrides[require_user] = lambda: {"user_id": user_id, "role": role}


def _shared(kind):
    """The id a caller names for this shared project; its row belongs to sh-owner."""
    from app.core.db import SessionLocal
    from app.core.models import Project

    path_id, row_id = SHARED[kind]
    with SessionLocal() as db:
        row = db.get(Project, row_id)
        if row is None:
            store.create_project(f"Shared {row_id}", user_id="sh-owner", project_id=row_id,
                                 origin="admin_drive_approved" if kind == "approved" else "user_create")
            row = db.get(Project, row_id)
        row.user_id = "sh-owner"
        db.commit()
    return path_id


def _add(client, pid, name="contract.txt", body=BODY, **form):
    return client.post(f"/v1/projects/{pid}/documents", data=form, files={"file": (name, body, "text/plain")})


def _replace(client, pid, did, body, **params):
    return client.post(f"/v1/projects/{pid}/documents/{did}/bytes", params=params,
                       files={"file": ("contract.txt", body, "text/plain")})


@pytest.mark.parametrize("caller", ["sh-plain", "sh-owner"])
@pytest.mark.parametrize("kind", sorted(SHARED))
def test_a_plain_account_neither_adds_nor_replaces(client, kind, caller):
    pid = _shared(kind)
    _as("sh-admin", "admin")
    added = _add(client, pid)
    assert added.status_code == 201, added.text
    doc = store.get_document(added.json()["document"]["id"])
    held = {d["id"] for d in store.list_documents(pid)}

    _as(caller)
    assert _add(client, pid, "poison.txt", b"poison").status_code == 404
    assert _replace(client, pid, doc["id"], b"tender price 1").status_code == 404
    after = store.get_document(doc["id"])
    assert after["file_path"] == doc["file_path"]
    assert file_crypto.read_document(doc["file_path"]) == BODY
    assert {d["id"] for d in store.list_documents(pid)} == held


@pytest.mark.parametrize("kind", ["corpus alias", "library"])
def test_the_uploader_of_a_shared_document_does_not_replace_it_either(client, kind):
    pid = _shared(kind)
    row = store.add_document(store.storage_project_id(pid), "old.txt", metadata={"uploader_id": "sh-plain"})
    _as("sh-plain")
    assert _replace(client, pid, row["id"], b"changed").status_code == 404


@pytest.mark.parametrize("kind", ["corpus alias", "library"])
def test_an_admin_adds_and_replaces(client, kind):
    pid = _shared(kind)
    _as("sh-admin", "admin")
    did = _add(client, pid).json()["document"]["id"]
    res = _replace(client, pid, did, b"revised by the admin")
    assert res.status_code == 200, res.text
    assert file_crypto.read_document(store.get_document(did)["file_path"]) == b"revised by the admin"


@pytest.mark.parametrize("kind", ["corpus alias", "library"])
def test_a_file_attached_to_ones_own_chat_reaches_no_one_else(client, kind):
    pid = _shared(kind)
    chat = f"ws-{pid}-1767000000001"
    _as("sh-plain")
    res = _add(client, pid, "mine.txt", b"my own note", session_id=chat)
    assert res.status_code == 201, res.text
    did = res.json()["document"]["id"]
    assert _replace(client, pid, did, b"my note, again", session_id=chat).status_code == 200

    _as("sh-owner")
    assert did not in {d["id"] for d in client.get(f"/v1/projects/{pid}/documents").json()["documents"]}
    for params in ({}, {"session_id": chat}):
        assert client.get(f"/v1/projects/{pid}/documents/{did}/download", params=params).status_code == 404
        assert _replace(client, pid, did, b"not mine", **params).status_code == 404


def _priced_bill():
    import io

    import openpyxl

    sheet = openpyxl.Workbook()
    sheet.active.append(["Item", "Description", "Unit", "Quantity", "Rate", "Amount"])
    for n in range(1, 6):
        sheet.active.append([f"1.{n}", f"Invented concrete {n}", "m3", 10 * n, 100, 1000 * n])
    out = io.BytesIO()
    sheet.save(out)
    return out.getvalue()


@pytest.mark.parametrize("route, body", [
    ("export/cost-boq", {"ingest": False}),
    ("price-boq", {"ingest": False, "asset_type": "office"}),
    ("export/schedule-from-boq", {"manhours_per_unit": {"concrete": 1.0}, "crew_size": {"concrete": 5}, "hours_per_day": 8}),
    ("export/schedule-from-document", {}),
])
def test_no_export_reads_a_file_attached_to_another_users_chat(client, monkeypatch, route, body):
    from fastapi import HTTPException

    from app.lib import boq_pricing, schedule_feed

    async def reached(_ids):        # past the check; what follows asks a model
        raise HTTPException(409, "reached")

    monkeypatch.setattr(schedule_feed, "extract_schedule_feed", reached)

    if "asset_type" in body:
        asset, currencies = next(iter(boq_pricing.available_assets().items()))
        body = {**body, "asset_type": asset, "currency": currencies[0]}
    pid = _shared("approved")
    _as("sh-plain")
    did = _add(client, pid, "bill.xlsx", _priced_bill(), session_id=f"ws-{pid}-1767000000002").json()["document"]["id"]
    body = {**body, "document_id": did, "document_ids": [did]}
    mine = client.post(f"/v1/projects/{pid}/{route}", json=body)
    assert mine.status_code != 404, mine.text       # the one who attached it is served as before
    for caller in ("sh-owner", "sh-admin"):
        _as(caller, "admin" if caller == "sh-admin" else "user")
        refused = client.post(f"/v1/projects/{pid}/{route}", json=body)
        assert (refused.status_code, "document not found" in refused.text) == (404, True)


# Marked in its row, whether the file is still there or not; a row written
# before the mark was recorded is told by the document.
@pytest.mark.parametrize("told_by_the_row, deleted", [(True, False), (True, True), (False, False)])
def test_the_project_log_names_a_chat_file_only_to_who_attached_it(client, monkeypatch, told_by_the_row, deleted):
    from app.core import audit
    from app.routers import projects as routes

    if not told_by_the_row:
        def unmarked(event, **details):
            details.pop("chat_file", None)
            return audit_row(event, **details)

        audit_row = audit.arecord
        monkeypatch.setattr(routes.audit, "arecord", unmarked)
    pid = _shared("approved")
    chat = f"ws-{pid}-1767000000003"
    _as("sh-owner")
    project = store.create_project("Invented own project", user_id="sh-owner")
    assert _add(client, project["id"]).status_code == 201
    assert [e["event"] for e in client.get(f"/v1/projects/{project['id']}/audit").json()["entries"]] == ["document.added"]
    _as("sh-plain")
    did = _add(client, pid, "mine-alone.txt", session_id=chat).json()["document"]["id"]
    if deleted:
        assert client.delete(f"/v1/projects/{pid}/documents/{did}", params={"session_id": chat}).status_code == 200
    _as("sh-owner")
    seen = client.get(f"/v1/projects/{pid}/audit")
    assert (seen.status_code, did in seen.text, "mine-alone" in seen.text) == (200, False, False)


@pytest.mark.parametrize("kind", ["approved", "library"])
def test_the_owner_of_a_shared_projects_row_repoints_none_of_its_documents(client, kind):
    pid = _shared(kind)
    _as("sh-admin", "admin")
    did = _add(client, pid).json()["document"]["id"]
    one = f"/v1/projects/{pid}/documents/{did}"
    assert client.patch(one, json={"drive_file_id": "A" * 33}).status_code == 200
    _as("sh-owner")
    assert client.patch(one, json={"drive_file_id": "B" * 33}).status_code == 404
    kept = store.get_document(did)
    assert store.coerce_document_metadata(kept["metadata"])["drive_file_id"] == "A" * 33


@pytest.mark.parametrize("user_id, role, uploader, allowed", [
    ("sh-owner", "user", None, True), ("sh-plain", "user", "sh-plain", True), ("sh-plain", "user", None, False),
    ("sh-plain", "user", "sh-owner", False), ("sh-plain", "admin", None, True), ("sh-plain", "Admin", None, True),
    (None, "user", None, False), (None, None, None, False),
])
def test_a_private_project_takes_its_owner_its_uploader_and_an_admin(client, user_id, role, uploader, allowed):
    pid = store.create_project("Private invented", user_id="sh-owner")["id"]
    assert store.may_change_documents(pid, user_id, role, uploader) is allowed
    assert store.may_change_documents("no-such-project", user_id, role, uploader) is (str(role).lower() == "admin")


@pytest.mark.parametrize("caller, role, may", [("sh-plain", "user", False), ("sh-admin", "admin", True)])
def test_the_project_page_is_told_whether_it_may_add(client, caller, role, may):
    pid = _shared("library")
    _as(caller, role)
    assert client.get(f"/v1/projects/{pid}").json()["may_add_documents"] is may


@pytest.mark.parametrize("kind", ["corpus source", "library"])
def test_the_older_upload_route_keeps_the_same_rule(client, kind):
    from app.dependencies import require_api_key

    pid = _shared(kind)
    before = len(store.list_documents(pid))
    app.dependency_overrides[require_api_key] = lambda: {"user_id": "sh-owner", "role": "user"}
    try:
        res = client.post("/v1/upload", data={"project_id": pid}, files={"file": ("p.txt", b"poison", "text/plain")})
    finally:
        app.dependency_overrides.pop(require_api_key, None)
    assert res.status_code == 200, res.text
    assert res.json().get("indexing_status") == "skipped_project_not_found"
    assert len(store.list_documents(pid)) == before


# --- the rules themselves, asked directly ------------------------------------

@pytest.mark.parametrize("meta, user_id, reads", [
    ({}, "sh-plain", True), (None, "sh-plain", True), ({"uploader_id": "sh-owner"}, "sh-plain", True),
    ({"session_id": "ws-x-1", "uploader_id": "sh-plain"}, "sh-plain", True),
    ({"session_id": "ws-x-1", "uploader_id": "sh-owner"}, "sh-plain", False),
    ({"session_id": "ws-x-1"}, "sh-plain", False),
    ('{"session_id": "ws-x-1", "uploader_id": "sh-owner"}', "sh-plain", False),
])
def test_a_chat_file_is_its_uploaders_and_any_other_file_the_projects(meta, user_id, reads):
    assert store.attached_by_or_shared(meta, user_id) is reads


@pytest.mark.parametrize("which, status", [
    ("the project's own", None), ("another's chat file", 404), ("another project's", 404), ("none", 404),
])
def test_an_export_loads_only_a_document_its_caller_may_read(client, which, status):
    from fastapi import HTTPException

    from app.routers.exports import _require_document_in_project

    pid, other = (store.create_project(n, user_id="sh-owner")["id"] for n in ("Invented one", "Invented two"))
    row = {
        "the project's own": lambda: store.add_document(pid, "own.txt"),
        "another's chat file": lambda: store.add_document(
            pid, "chat.txt", metadata={"session_id": f"ws-{pid}-1", "uploader_id": "sh-plain"}),
        "another project's": lambda: store.add_document(other, "other.txt"),
        "none": lambda: {"id": "no-such-document"},
    }[which]()
    if status is None:
        assert _require_document_in_project(pid, row["id"], "sh-owner")["id"] == row["id"]
        return
    with pytest.raises(HTTPException) as refused:
        _require_document_in_project(pid, row["id"], "sh-owner")
    assert refused.value.status_code == status


@pytest.mark.parametrize("name, body, answer", [
    ("bill.xlsx", None, 5), ("words.txt", b"no priced line at all", 422), (None, None, 404),
])
def test_a_bill_is_read_from_the_document_the_caller_named(client, tmp_path, name, body, answer):
    from fastapi import HTTPException

    from app.routers.exports import _categories_from_document

    pid = store.create_project("Invented bill", user_id="sh-owner")["id"]
    path = None
    if name:
        path = tmp_path / name
        path.write_bytes(body or _priced_bill())
    did = store.add_document(pid, name or "gone.xlsx", file_path=str(path) if path else None)["id"]
    if answer != 5:
        with pytest.raises(HTTPException) as refused:
            _categories_from_document(pid, did, "sh-owner")
        assert refused.value.status_code == answer
        return
    items = [i for c in _categories_from_document(pid, did, "sh-owner") for i in c["items"]]
    assert [(i["qty"], i["rate"]) for i in items] == [(10 * n, 100) for n in range(1, 6)]


@pytest.mark.parametrize("body, status", [
    ({}, 400), ({"categories": [{"name": "Works", "items": [{"description": "Kerb", "qty": 2, "rate": 5}]}]}, 200),
])
def test_a_cost_bill_needs_rows_or_a_document(client, body, status):
    from app.routers.exports import export_cost_boq

    pid = store.create_project("Invented bill", user_id="sh-owner")["id"]
    _as("sh-owner")
    res = client.post(app.url_path_for(export_cost_boq.__name__, project_id=pid), json={**body, "ingest": False})
    assert res.status_code == status, res.text


@pytest.mark.parametrize("name", ["first.txt", "second.txt"])
def test_the_project_log_lists_what_its_owner_added(client, name):
    from app.routers.projects import project_audit

    pid = store.create_project("Invented log", user_id="sh-owner")["id"]
    _as("sh-owner")
    did = _add(client, pid, name).json()["document"]["id"]
    seen = client.get(app.url_path_for(project_audit.__name__, project_id=pid)).json()
    assert (seen["project_id"], [e["document_id"] for e in seen["entries"]]) == (pid, [did])
