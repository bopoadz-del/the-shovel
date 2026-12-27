"""A workflow's file input is given as a document id of the project, and the
door (``routes.run``) reads it as the path of that document's file on this
disk. The model has document ids, never paths: a path, or another project's
document, is refused by the input's name (owner, 27 Dec)."""
from __future__ import annotations

import uuid

import pytest

from app.agents.driver import routes
from app.core import projects as store


@pytest.fixture
def two_projects(monkeypatch, tmp_path):
    """``(mine, theirs, uploaded, ingested)``: ``uploaded(project, name, body)``
    adds a document with its file stored; ``ingested(project, name, body)``
    adds one that records the body's fingerprint and whose file is gone."""
    import hashlib

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app.core import users

    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    mine, theirs = (f"p-{uuid.uuid4().hex[:8]}" for _ in range(2))
    for pid in (mine, theirs):
        store.create_project(f"project {pid}", user_id="u1", project_id=pid)

    def uploaded(project_id: str, name: str, body: bytes) -> dict:
        path = tmp_path / f"{uuid.uuid4().hex[:8]}_{name}"
        path.write_bytes(body)
        return store.add_document(project_id=project_id, original_name=name, stored_as=path.name,
                                  file_path=str(path))

    def ingested(project_id: str, name: str, body: bytes) -> dict:
        return store.add_document(
            project_id=project_id, original_name=name, stored_as=name,
            file_path=str(tmp_path / "gone" / uuid.uuid4().hex / name),
            content_sha256=hashlib.sha256(body).hexdigest(), size=len(body))

    return mine, theirs, uploaded, ingested


@pytest.mark.parametrize("action, files", [
    ("look_ahead", ["schedule_file"]),
    ("resource_histogram", ["schedule_file"]),
    ("safety_compliance_audit", ["photos", "file_path"]),
    ("spec_analyze", ["file_path"]),
    ("estimate_costs", []),
])
def test_the_file_inputs_are_the_cards_own(action, files):
    assert routes.file_inputs(action) == files
    assert set(files) <= set(routes.card_inputs(action))


@pytest.mark.parametrize("action, key, name", [
    ("spec_analyze", "file_path", "spec.pdf"),
    ("look_ahead", "schedule_file", "works.xer"),
])
def test_a_document_id_becomes_its_files_path(two_projects, action, key, name):
    mine, _theirs, uploaded, _ingested = two_projects
    doc = uploaded(mine, name, f"the {name} itself".encode())
    out, refused = routes._files_by_document(action, {key: doc["id"], "other": 1}, mine)
    assert refused is None
    assert out == {key: doc["file_path"], "other": 1}


@pytest.mark.parametrize("action, key, path", [
    ("spec_analyze", "file_path", "/srv/data/spec.pdf"),
    ("look_ahead", "schedule_file", "C:/Users/someone/works.xer"),
])
def test_a_path_given_for_a_file_is_refused_by_the_inputs_name(two_projects, action, key, path):
    mine, _theirs, _uploaded, _ingested = two_projects
    out, refused = routes._files_by_document(action, {key: path}, mine)
    assert refused == (f"{key}: {path!r} is not a document of this project held on this platform. "
                       "Give the document's id from list_project_documents.")
    assert out[key] == path


@pytest.mark.parametrize("name", ["contract.pdf", "photo.jpg"])
def test_another_projects_document_is_refused(two_projects, name):
    mine, theirs, uploaded, _ingested = two_projects
    doc = uploaded(theirs, name, b"theirs")
    _out, refused = routes._files_by_document("spec_analyze", {"file_path": doc["id"]}, mine)
    assert refused and refused.startswith(f"file_path: {doc['id']!r} is not a document of this project")
    _out, refused = routes._files_by_document("spec_analyze", {"file_path": doc["id"]}, None)
    assert refused and refused.startswith("file_path: ")


@pytest.mark.parametrize("count", [2, 3])
def test_a_list_of_document_ids_becomes_a_list_of_paths(two_projects, count):
    mine, _theirs, uploaded, _ingested = two_projects
    docs = [uploaded(mine, f"site {i}.jpg", f"photo {i}".encode()) for i in range(count)]
    out, refused = routes._files_by_document(
        "safety_compliance_audit", {"photos": [d["id"] for d in docs]}, mine)
    assert refused is None
    assert out["photos"] == [d["file_path"] for d in docs]


@pytest.mark.parametrize("name, body", [("spec.pdf", b"%PDF a specification"), ("works.xer", b"ERMHDR a programme")])
def test_a_document_whose_file_is_gone_is_read_from_the_same_file_uploaded_again(two_projects, name, body):
    mine, _theirs, uploaded, ingested = two_projects
    gone = ingested(mine, name, body)
    again = uploaded(mine, f"sent again {name}", body)
    out, refused = routes._files_by_document("spec_analyze", {"file_path": gone["id"]}, mine)
    assert refused is None
    assert out["file_path"] == again["file_path"]


@pytest.mark.parametrize("given", [None, ""])
def test_a_file_input_not_given_is_left_for_the_workflow(two_projects, given):
    mine, _theirs, _uploaded, _ingested = two_projects
    out, refused = routes._files_by_document("spec_analyze", {"file_path": given, "text": "x"}, mine)
    assert (out, refused) == ({"file_path": given, "text": "x"}, None)
