"""A photo attached in a chat reaches the two photo workflows (owner, 27 Dec).

A workflow is given a file by its document id, and a chat photo had none: it
was read once and deleted. With the open chat named, the photo is now a file
of that chat. Driven through the two real routes: the photo is attached, then
a scripted model gives the workflow the id it was told. The image block is the
real one; only the detector's weights are stood in for.
"""
from __future__ import annotations

import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core import projects as store
from tests._fixture_values import PW_06
from tests.conftest import requires_construction_kit

_RUN = uuid.uuid4().hex[:8]
SLAB, SCAFFOLD = ("slab edge.jpg", "grey"), ("scaffold bay 3.png", "tan")


def _photo(name, colour):
    out = io.BytesIO()
    Image.new("RGB", (320, 240), colour).save(out, "PNG" if name.endswith("png") else "JPEG")
    return out.getvalue()


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def detector(monkeypatch):
    """The detector, standing in for its weights: the bytes of each file it
    was asked to look at, in order."""
    from app.blocks import safety_world_detector

    looked_at = []

    class _Detector:
        class_names = ["crack"]

        def detect(self, path, conf_threshold=0.25):
            with open(path, "rb") as f:
                looked_at.append(f.read())
            return [{"class": "crack", "confidence": 0.9, "bbox": [1, 1, 9, 9]}]

    monkeypatch.setattr(safety_world_detector, "default_detector", lambda: _Detector())
    return looked_at


def _user(client, tag):
    email = f"photo-{tag}-{uuid.uuid4().hex[:6]}-{_RUN}@x.com"
    assert client.post("/v1/users/register", json={"email": email, "password": PW_06}).status_code in (200, 201)
    token = client.post("/v1/users/login", json={"email": email, "password": PW_06}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    made = client.post("/v1/projects", json={"name": f"Photo {tag} {_RUN}"}, headers=headers)
    assert made.status_code in (200, 201), made.text
    return headers, made.json()["id"]


def _attach(client, headers, photo, **chat):
    name, colour = photo
    return client.post("/v1/chat/analyze-photo", headers=headers, data=chat,
                       files={"file": (name, _photo(name, colour), "application/octet-stream")})


@requires_construction_kit
@pytest.mark.parametrize("workflow, key, photos", [
    ("safety_compliance_audit", "photos", [SLAB, SCAFFOLD]),
    ("safety_compliance_audit", "file_path", [SCAFFOLD]),
    ("qa_qc_inspection", "file_path", [SLAB]),
    ("qa_qc_inspection", "file_path", [SCAFFOLD]),
])
def test_the_workflow_looks_at_the_photo_attached_in_the_chat(client, detector, monkeypatch, workflow, key, photos):
    from app.agents.driver import llm
    from app.containers.construction import ConstructionContainer

    headers, pid = _user(client, "turn")
    sid = f"ws-{pid}-1000"
    ids, markers = [], []
    for photo in photos:
        res = _attach(client, headers, photo, project_id=pid, session_id=sid)
        assert res.status_code == 200, res.text
        ids.append(res.json()["document"]["id"])
        markers.append(res.json()["attachment_marker"])
    detector.clear()   # what follows is the workflow's own look
    received, turns = [], []
    real = getattr(ConstructionContainer, workflow)

    async def spy(self, input_data, params):
        received.append((input_data or {}).get(key) or (params or {}).get(key))
        return await real(self, input_data, params)

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        turns.append([dict(m) for m in messages])
        if len(turns) == 1:
            given = ids if key == "photos" else ids[0]
            yield "done", {"status": "success", "message": {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run_workflow", "arguments": json.dumps(
                    {"workflow": workflow, "params": {key: given}})}}]}}
            return
        yield "content", "Looked at."
        yield "done", {"status": "success", "message": {"content": "Looked at."}}

    monkeypatch.setattr(ConstructionContainer, workflow, spy)
    monkeypatch.setattr(llm, "stream", fake_stream)
    monkeypatch.setenv("DRIVER_MODE", "request")
    client.post("/v1/chat/stream", headers={**headers, "X-Fork-Driver": "on"}, json={
        "message": " ".join(markers) + " Check this.", "project_id": pid,
        "conversation_id": sid, "history": []})

    told = json.dumps(turns[0])
    assert all(f"document_id: {i}" in told for i in ids)       # the model is told each photo's id
    stored = [store.local_document_path(store.get_document(i)) for i in ids]
    assert all(stored) and received == [stored if key == "photos" else stored[0]]
    assert detector == [_photo(*p) for p in photos]            # and the detector saw those photos
    reply = next(m for m in turns[1] if m.get("role") == "tool")
    assert json.loads(reply["content"])["ok"] is True, reply["content"]


@pytest.mark.parametrize("photo", [SLAB, SCAFFOLD])
def test_the_photo_belongs_to_its_chat_only_and_is_never_indexed(client, detector, photo):
    headers, pid = _user(client, "keep")
    sid, other = f"ws-{pid}-1000", f"ws-{pid}-2000"
    doc = _attach(client, headers, photo, project_id=pid, session_id=sid).json()["document"]
    assert doc["original_name"] == photo[0]

    def listed(chat):
        res = client.get(f"/v1/projects/{pid}/conversations/{chat}/documents", headers=headers)
        return [d["id"] for d in res.json()["documents"]]

    assert listed(sid) == [doc["id"]] and listed(other) == []
    row = store.get_document(doc["id"])
    assert row["ingest_status"] == "NOT_INDEXED_POLICY" and not row.get("chunk_count")


@pytest.mark.parametrize("named", [{}, {"project_id": True}, {"session_id": True}])
def test_with_no_open_chat_nothing_is_kept(client, detector, named):
    headers, pid = _user(client, "none")
    chat = {"project_id": pid, "session_id": f"ws-{pid}-1000"}
    res = _attach(client, headers, SLAB, **{k: chat[k] for k in named})
    assert res.status_code == 200 and "document" not in res.json()
    assert store.list_documents(pid) == []


@pytest.mark.parametrize("whose, status", [("another project's chat", 400), ("another user's project", 404)])
def test_a_chat_that_is_not_the_callers_is_refused_and_nothing_is_kept(client, detector, whose, status):
    headers, pid = _user(client, "mine")
    stranger, theirs = _user(client, "theirs")
    target = pid if status == 400 else theirs
    res = _attach(client, headers, SLAB, project_id=target, session_id=f"ws-{theirs}-1000")
    assert res.status_code == status, res.text
    assert detector == [] and store.list_documents(target) == []


def _upload_file(photo):
    from fastapi import UploadFile

    f = UploadFile(io.BytesIO(_photo(*photo)), filename=photo[0])
    f.file.read()          # the route has read it once already
    return f


@pytest.mark.parametrize("photo", [SLAB, SCAFFOLD])
def test_keep_chat_photo_stores_the_whole_photo_for_its_uploader(client, photo):
    import asyncio

    from app.core.file_crypto import open_plaintext
    from app.routers import projects

    _headers, pid = _user(client, "whole")
    doc = asyncio.run(projects.keep_chat_photo(
        pid, f"ws-{pid}-7", photo[0], _upload_file(photo), 10_000_000, f"user-{photo[1]}"))
    row = store.get_document(doc["id"])
    assert (row["metadata"]["session_id"], row["metadata"]["uploader_id"]) == (f"ws-{pid}-7", f"user-{photo[1]}")
    with open_plaintext(store.local_document_path(row)) as path, open(path, "rb") as f:
        assert f.read() == _photo(*photo)


@pytest.mark.parametrize("photo", [SLAB, SCAFFOLD])
def test_keep_chat_photo_says_so_when_the_store_is_down(client, monkeypatch, photo):
    import asyncio

    from fastapi import HTTPException

    from app.routers import projects

    _headers, pid = _user(client, "down")

    def refuse(*_a, **_k):
        raise projects.byte_store.StoreUnavailable("no disk")

    monkeypatch.setattr(projects, "_persist_upload", refuse)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(projects.keep_chat_photo(
            pid, f"ws-{pid}-7", photo[0], _upload_file(photo), 10_000_000, "u"))
    assert refused.value.status_code == 503 and store.list_documents(pid) == []


@pytest.mark.parametrize("name", ["one.jpg", "two.txt"])
def test_mark_session_only_leaves_the_file_out_of_the_search(client, name):
    from app.routers import projects

    _headers, pid = _user(client, "mark")
    doc = projects._mark_session_only(store.add_document(pid, name, metadata={"session_id": "s", "uploader_id": "u"}))
    assert doc["original_name"] == name
    assert doc["metadata"]["indexing"] == {"status": "not_indexed", "detail": projects.SESSION_ONLY_DETAIL}
    assert store.get_document(doc["id"])["ingest_status"] == "NOT_INDEXED_POLICY"


@pytest.mark.parametrize("photo", [SLAB, SCAFFOLD])
def test_analyze_chat_photo_still_answers_what_it_saw(client, detector, photo):
    from app.routers import chat_photos

    assert chat_photos.analyze_chat_photo
    headers, _pid = _user(client, "saw")
    body = _attach(client, headers, photo).json()
    assert body["filename"] == photo[0] and photo[0] in body["attachment_marker"]
    assert detector == [_photo(*photo)] and body["safety_qaqc"]["count"] == 1


@pytest.mark.parametrize("name, body", [("notes.txt", b"plain words"), ("bill.csv", b"item,qty")])
def test_analyze_chat_photo_refuses_what_is_not_a_photo_and_keeps_nothing(client, detector, name, body):
    headers, pid = _user(client, "text")
    res = client.post("/v1/chat/analyze-photo", headers=headers, files={"file": (name, body, "text/plain")},
                      data={"project_id": pid, "session_id": f"ws-{pid}-1000"})
    assert res.status_code == 400 and res.json()["detail"].startswith("Not an image")
    assert detector == [] and store.list_documents(pid) == []


@pytest.mark.parametrize("name, status", [("pour plan.txt", 201), ("diary.md", 201), ("..", 400), (".", 400)])
def test_add_document_files_a_chats_own_upload_and_refuses_a_bad_name(client, name, status):
    from app.routers import projects

    assert projects.add_document
    headers, pid = _user(client, "file")
    res = client.post(f"/v1/projects/{pid}/documents", headers=headers, files={"file": ("a.txt", b"Pour at 6", "text/plain")},
                      data={"session_id": f"ws-{pid}-1000", "display_name": name})
    assert res.status_code == status, res.text
    if status == 201:
        doc = res.json()["document"]
        assert doc["original_name"] == name
        assert doc["metadata"]["indexing"] == {"status": "not_indexed", "detail": projects.SESSION_ONLY_DETAIL}
    else:
        assert store.list_documents(pid) == []


@pytest.mark.parametrize("session", ["ws-another-project-1000", "not a chat"])
def test_add_document_refuses_a_chat_of_another_project(client, session):
    from app.routers import projects

    assert projects.add_document
    headers, pid = _user(client, "foreign")
    res = client.post(f"/v1/projects/{pid}/documents", headers=headers, data={"session_id": session},
                      files={"file": ("a.txt", b"Pour at 6", "text/plain")})
    assert res.status_code == 400, res.text
    assert store.list_documents(pid) == []
