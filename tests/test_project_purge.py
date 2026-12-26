"""A permanent delete removes the files, the log rows and the table rows, keeps
what another project uses, and names every file it could not remove."""
import asyncio
import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import column, func, insert, inspect, select, table, update

from app.agents.driver import trace_store
from app.blocks.learning_engine import LearningEngineBlock
from app.core import agent_memory, audit, byte_store, conversation_wbs, doc_index, jsonl_events
from app.core import jwt_auth, llm_memory, project_purge, projects, shovel_memory, users
from app.core.construction_learning import ConstructionLearningEngine
from app.core.models import Document, DocIndexEntry
from app.core.rag import audit as rag_audit
from app.core.rag import dataset_log
from app.lib import new_domain_candidates
from app.main import app
from app.routers import admin as admin_routes
from app.routers import exports as export_routes
from app.routers import projects as project_routes
from scripts.bill_plan_once import default_work_dir


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _own_storage(tmp_path, monkeypatch):
    """The database stays; every file goes under this test's own folder."""
    from app.core.db import get_database_url

    monkeypatch.setenv("DATABASE_URL", get_database_url())
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEARNING_ENGINE_STORAGE", str(tmp_path / "data" / "le.json"))
    monkeypatch.setenv("LEARNING_ENGINE_ENABLED", "1")
    monkeypatch.delenv("DOCUMENT_STORE_ROOT", raising=False)
    monkeypatch.delenv("CONSTRUCTION_LEARNING_STORAGE", raising=False)
    monkeypatch.delenv("DATA_ENCRYPTION_KEY", raising=False)
    (tmp_path / "data").mkdir()
    ConstructionLearningEngine.reset_shared_instance_cache()
    LearningEngineBlock.reset_shared_instance_cache()
    trace_store._LAST_SHEET.clear()
    yield
    ConstructionLearningEngine.reset_shared_instance_cache()
    LearningEngineBlock.reset_shared_instance_cache()


def _headers(who):
    uid = f"purge-{who}"
    users.ensure_user_exists(uid, role="admin" if who == "admin" else "user", email=f"{uid}@local")
    return {"Authorization": f"Bearer {jwt_auth.create_token(uid)}"}


def _project(name="Purge"):
    users.ensure_user_exists("purge-user", role="user", email="purge-user@local")
    return projects.create_project(f"{name} {uuid.uuid4().hex[:6]}", user_id="purge-user")["id"]


def _document(pid, name, words, **extra):
    stored_as = f"{uuid.uuid4().hex[:8]}_{name}"
    path = byte_store.allocate_path(stored_as)
    byte_store.write_bytes(path, words.encode())
    return projects.add_document(pid, name, stored_as, path, len(words), **extra)


def _write(path, words):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(words)
    return path


def _holding(folder, words):
    """The files under ``folder`` that hold ``words``."""
    rag_audit.flush()
    found = []
    for root, _dirs, names in os.walk(folder):
        for name in names:
            with open(os.path.join(root, name), "rb") as f:
                if words.encode() in f.read():
                    found.append(os.path.relpath(os.path.join(root, name), folder))
    return sorted(found)


def _rows_naming(pid):
    """Tables with a row of the project, the audit events aside."""
    with projects.SessionLocal() as s:
        named = {
            name for (_schema, name), cols in inspect(s.connection()).get_multi_columns().items()
            if any(c["name"] == "project_id" for c in cols) and name != "audit_events"
        }
        out = set()
        for name in named:
            t = table(name, column("project_id"))
            if s.execute(select(func.count()).select_from(t).where(t.c.project_id == pid)).scalar():
                out.add(name)
        return out


def _fill(pid, words):
    """Everything the app keeps for a project, written by the app's own code
    where it has a function for it. Returns the chat's id."""
    doc = _document(pid, "contract.txt", words)
    _document(pid, "photo.jpg", words, metadata={"session_id": "chat", "uploader_id": "u"})
    excluded = _document(pid, "left_out.txt", words)
    projects.exclude_document(excluded["id"], by="owner", reason="test", at="2026-01-01T00:00:00Z")
    raw = _write(byte_store.allocate_path(f"{uuid.uuid4().hex}.bill.raw.json"), words)
    projects.update_document_metadata(doc["id"], {"raw_reads": {"file_path": raw}})
    _write(projects._preview_cache_path(doc), words)
    _write(os.path.join(default_work_dir(doc["id"], os.environ["DATA_DIR"]), "page_00000.json"), words)
    doc_index._upsert_index_entry(pid, doc["id"], "document", {"document_id": doc["id"], "filename": words})
    _write(doc_index.legacy_index_file(pid), words)
    chat = f"ws-{pid}-1700000000000"
    agent_memory.get_or_create_conversation(chat, "project-assistant", project_id=pid, owner_id="purge-user")
    agent_memory.append_message(chat, "user", words)
    llm_memory.init_db()
    _write(str(conversation_wbs.staged_wbs_path(chat)), words)
    shovel_memory._save_registry(pid, {"version": 1, "records": [{"content": words}]})
    dataset_log.append_dataset_record(pid, dataset_log.DatasetRecord(
        question=words, answer="", verdict="refused", evidence_plan=[], retrieved_ids=[], citations=[]))
    _write(os.path.join(os.environ["DATA_DIR"], "learning", f"training_scenarios_{pid}_1700000000.jsonl"), words)
    digest = trace_store_digest(words)
    trace_store.put_system(digest, f"system {words}")
    trace_store.save({"question": words, "sheet": {"q": words}, "full": {"system": digest}},
                     chat, user_id="u", project_id=pid)
    rag_audit.write({"project_id": pid, "user_message_preview": words})
    jsonl_events.record_unsupported_formula(question="q", project_id=pid, user_id=None, missing_id=words)
    new_domain_candidates.log_new_domain_candidate(pid, words)
    learned = ConstructionLearningEngine.shared_instance()
    learned.record_duration(pid, "pour", 5, 6, words)
    learned.procurement.record_delivery("steel", words, 10, 12, project_id=pid)
    learned.defects.record_defect("pour", "concrete", "major", words, project_id=pid)
    learned._save_state()
    patterns = LearningEngineBlock.shared_instance()
    patterns._state.setdefault("patterns", {}).setdefault(pid, {})["routing_decisions"] = [{"text": words}]
    patterns._save_state()
    return chat


def trace_store_digest(words):
    from app.agents.driver.trace_record import system_digest

    return system_digest(f"system {words}")


@pytest.mark.parametrize("mine, theirs", [
    ("ALPHASECRETVALUE", "NEIGHBOURWORDS"), ("BETACONFIDENTIAL", "OTHERCLIENT")])
def test_the_admin_purge_leaves_no_file_and_no_row_and_touches_no_neighbour(client, tmp_path, mine, theirs):
    pid, neighbour = _project(), _project("Neighbour")
    _fill(pid, mine)
    chat = _fill(neighbour, theirs)
    before = _holding(tmp_path, theirs)
    rows_before = _rows_naming(neighbour)
    assert len(_holding(tmp_path, mine)) >= 16 and {"documents", "conversations"} <= _rows_naming(pid)

    assert client.delete(f"/v1/projects/{pid}", headers=_headers("admin")).json()["status"] == "archived"
    assert len(_holding(tmp_path, mine)) >= 16  # archiving removes nothing
    r = client.post(f"/v1/admin/projects/{pid}/purge", headers=_headers("admin"))

    assert r.status_code == 200, r.text
    body = r.json()
    assert _holding(tmp_path, mine) == []
    assert _rows_naming(pid) == set()
    assert body["files_not_removed"] == [] and body["documents_removed"] == 3
    assert body["conversations_removed"] == 1 and body["rows_removed"] >= 5
    assert body["files_removed"] >= 11 and body["log_rows_removed"] == 7
    assert _holding(tmp_path, theirs) == before and _rows_naming(neighbour) == rows_before
    assert trace_store.last_sheet(chat, "u", neighbour) == {"q": theirs}
    logged = [e for e in audit.read_audit(project_id=pid) if e["event"] == "project.purged"]
    assert [e["files_removed"] for e in logged] == [body["files_removed"]]


@pytest.mark.parametrize("pointer", ["file_path", "stored_as", "respelled"])
def test_a_file_another_project_points_to_is_kept(client, pointer):
    pid, neighbour = _project(), _project("Neighbour")
    doc = _document(pid, "shared.txt", "shared words")
    path = doc["file_path"]
    recorded = {
        "file_path": {"file_path": path},
        "stored_as": {"stored_as": doc["stored_as"]},
        "respelled": {"file_path": os.path.join(os.path.dirname(path), ".", os.path.basename(path))},
    }[pointer]
    other = projects.add_document(neighbour, "shared.txt", **recorded)
    projects.archive_project(pid)
    report = {}
    assert projects.purge_archived_project(pid, report) == "purged"
    assert os.path.exists(path)
    assert (report["files_removed"], report["files_kept_in_use"]) == (0, 1)
    assert projects.purge_document(other["id"])["file_removed"] is True
    assert not os.path.exists(path)


@pytest.mark.parametrize("name", ["elsewhere.txt", "ledger.xlsx"])
def test_a_path_outside_the_storage_folder_is_named_not_removed(client, tmp_path, name):
    outside = _write(str(tmp_path / "other-app" / name), "not ours")
    link = os.path.join(os.environ["DATA_DIR"], f"link-{name}")
    os.symlink(outside, link)
    pid = _project()
    projects.add_document(pid, name, file_path=outside)
    projects.add_document(pid, f"link {name}", file_path=link)
    projects.archive_project(pid)
    body = client.post(f"/v1/admin/projects/{pid}/purge", headers=_headers("admin")).json()
    assert os.path.exists(outside)
    assert body["files_not_removed"] == [
        {"file": outside, "reason": project_purge.OUTSIDE_STORAGE},
        {"file": link, "reason": project_purge.OUTSIDE_STORAGE}]
    entry = [e for e in audit.read_audit(project_id=pid) if e["event"] == "project.purged"][-1]
    assert entry["files_not_removed"] == body["files_not_removed"]


def _refuse(monkeypatch, name):
    """The disk refuses to remove files called ``name``."""
    real = os.remove

    def remove(path, *a, **k):
        if os.path.basename(str(path)) == name:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(project_purge.os, "remove", remove)


@pytest.mark.parametrize("door", ["project", "document", "corpus", "retention"])
def test_a_file_the_disk_refuses_to_remove_is_reported_by_every_permanent_delete(client, monkeypatch, door):
    pid = _project()
    doc = _document(pid, "stuck.txt", "words")
    _refuse(monkeypatch, doc["stored_as"])
    left = [{"file": doc["stored_as"], "reason": "Permission denied"}]
    admin, owner = _headers("admin"), _headers("user")
    if door == "project":
        projects.archive_project(pid)
        body = client.post(f"/v1/admin/projects/{pid}/purge", headers=admin).json()
        event = "project.purged"
    elif door == "document":
        body = client.delete(f"/v1/projects/{pid}/documents/{doc['id']}", headers=owner).json()
        event = "document.deleted"
        assert body["file_removed"] is False
    elif door == "corpus":
        body = client.post("/v1/admin/corpus/delete-docs", headers=admin, json={
            "project_id": pid, "doc_ids": [doc["id"]], "mode": "delete"}).json()
        assert body["deleted"] == 1
        event = None
    else:
        _age(doc["id"], 9)
        monkeypatch.setenv("DATA_RETENTION_DAYS", "5")
        body = client.post("/v1/governance/purge", headers=admin).json()
        event = "document.deleted"
    assert body["files_not_removed"] == left
    if event:
        entry = [e for e in audit.read_audit(project_id=pid) if e["event"] == event][-1]
        assert entry["files_not_removed"] == left


def _age(doc_id, days):
    when = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with projects.SessionLocal() as s:
        s.execute(update(Document).where(Document.id == doc_id).values(uploaded_at=when))
        s.commit()


@pytest.mark.parametrize("old, new", [(9, 1), (400, 4)])
def test_the_retention_purge_removes_every_copy_and_the_index_entry(client, monkeypatch, old, new):
    pid = _project()
    stale, fresh = _document(pid, "stale.txt", "stale"), _document(pid, "fresh.txt", "fresh")
    for doc, age in ((stale, old), (fresh, new)):
        _age(doc["id"], age)
        _write(projects._preview_cache_path(doc), "copy")
        doc_index._upsert_index_entry(pid, doc["id"], "document", {"document_id": doc["id"], "filename": "x"})
    monkeypatch.setenv("DATA_RETENTION_DAYS", "5")
    body = client.post("/v1/governance/purge", headers=_headers("admin")).json()
    assert body["status"] == "purged" and body["documents_purged"] >= 1 and body["files_removed"] >= 1
    assert not os.path.exists(stale["file_path"]) and not os.path.exists(projects._preview_cache_path(stale))
    assert os.path.exists(fresh["file_path"]) and os.path.exists(projects._preview_cache_path(fresh))
    with projects.SessionLocal() as s:
        entries = s.scalars(select(DocIndexEntry.document_id).where(DocIndexEntry.project_id == pid)).all()
    assert entries == [fresh["id"]]


@pytest.mark.parametrize("backend", ["efs", "local"])
def test_nothing_is_deleted_while_the_store_cannot_be_read(client, monkeypatch, tmp_path, backend):
    pid = _project()
    doc = _document(pid, "kept.txt", "words")
    _age(doc["id"], 9)
    monkeypatch.setenv("DATA_RETENTION_DAYS", "5")
    if backend == "efs":  # the mount is gone: the folder is on the container's own disk
        monkeypatch.setenv("DOCUMENT_BYTE_STORE", "efs")
        monkeypatch.setattr(byte_store, "is_durable_mount", lambda _root: False)
    else:  # something else sits where the store should be
        monkeypatch.setenv("DOCUMENT_STORE_ROOT", _write(str(tmp_path / "blocked"), ""))
    admin = _headers("admin")
    codes = [client.delete(f"/v1/projects/{pid}/documents/{doc['id']}", headers=_headers("user")).status_code,
             client.post("/v1/governance/purge", headers=admin).status_code]
    projects.archive_project(pid)
    codes.append(client.post(f"/v1/admin/projects/{pid}/purge", headers=admin).status_code)
    assert codes == [503, 503, 503]
    assert projects.get_document(doc["id"]) is not None and os.path.exists(doc["file_path"])


@pytest.mark.parametrize("pid, code", [("master_corpus", 403), ("nope-1", 404), ("active", 409)])
def test_what_may_not_be_purged_is_refused(client, pid, code):
    pid = _project() if pid == "active" else pid
    assert client.post(f"/v1/admin/projects/{pid}/purge", headers=_headers("admin")).status_code == code


@pytest.mark.parametrize("name", ["", ".", "..", "../data-of-another", "a/b"])
def test_a_folder_name_never_leads_out_of_its_parent(name):
    root = os.environ["DATA_DIR"]
    kept = _write(os.path.join(root, "dataset", "a", "b", "qa.jsonl"), "x")
    beside = _write(os.path.join(root, "data-of-another", "x.txt"), "x")
    report = project_purge.remove_folder(os.path.join(root, "dataset"), name, project_purge.new_report())
    assert os.path.exists(kept) and os.path.exists(beside)
    assert report == project_purge.new_report()


@pytest.mark.parametrize("kind", ["link", "stuck"])
def test_a_folder_that_cannot_be_removed_is_reported(monkeypatch, tmp_path, kind):
    parent = os.path.join(os.environ["DATA_DIR"], "dataset")
    if kind == "link":
        kept = _write(str(tmp_path / "elsewhere" / "qa.jsonl"), "x")
        os.makedirs(parent)
        os.symlink(os.path.dirname(kept), os.path.join(parent, "p1"))
        reason = project_purge.OUTSIDE_STORAGE
    else:
        kept = _write(os.path.join(parent, "p1", "qa.jsonl"), "x")

        def refuse(path, *a, **k):
            raise PermissionError(13, "Permission denied", path)
        monkeypatch.setattr(os, "unlink", refuse)
        reason = "Permission denied"
    report = project_purge.remove_folder(parent, "p1", project_purge.new_report())
    monkeypatch.undo()
    assert os.path.exists(kept) and report["files_removed"] == 0
    assert report["files_not_removed"][0]["reason"] == reason


@pytest.mark.parametrize("error, said", [
    (PermissionError(13, "Permission denied"), "Permission denied"), (OSError(5, "Input/output error"), "Input/output error")])
def test_a_path_the_disk_will_not_answer_for_is_reported_not_taken_as_absent(monkeypatch, error, said):
    path = _write(os.path.join(os.environ["DATA_DIR"], "x.txt"), "x")

    def refuse(_path):
        raise error
    monkeypatch.setattr(project_purge.os, "lstat", refuse)
    report = project_purge.remove_files([path, None, ""], project_purge.new_report())
    assert [f["reason"] for f in report["files_not_removed"]] == [said]


@pytest.mark.parametrize("where", ["", "learning"])
def test_a_folder_recorded_as_a_documents_file_is_not_removed(where):
    folder = os.path.join(os.environ["DATA_DIR"], where)
    os.makedirs(folder, exist_ok=True)
    report = project_purge.remove_files([folder], project_purge.new_report())
    assert os.path.isdir(folder)
    assert [f["reason"] for f in report["files_not_removed"]] == [project_purge.NOT_A_FILE]


@pytest.mark.parametrize("pid", ["p1", "p_2"])
def test_only_the_projects_own_training_files_are_found(pid):
    folder = os.path.join(os.environ["DATA_DIR"], "learning")
    assert project_purge.training_files(pid) == []
    mine = _write(os.path.join(folder, f"training_scenarios_{pid}_17.jsonl"), "x")
    for other in (f"training_scenarios_{pid}_b_17.jsonl", f"training_scenarios_{pid}_17.txt",
                  "training_scenarios.jsonl", f"x_training_scenarios_{pid}_17.jsonl"):
        _write(os.path.join(folder, other), "x")
    assert project_purge.training_files(pid) == [mine]


@pytest.mark.parametrize("mine", [1, 2])
def test_rows_are_dropped_and_rows_written_meanwhile_are_carried_over(monkeypatch, tmp_path, mine):
    path = str(tmp_path / "log.jsonl")
    line = lambda p, n: json.dumps({"project_id": p, "n": n}) + "\n"
    _write(path, "".join(line("p", i) for i in range(mine)) + line("q", 1) + "not json\n[1]\n")
    swap = os.replace

    def late(src, dst):  # another worker appends just before the swap
        with open(path, "a", encoding="utf-8") as f:
            f.write(line("q", 2) + line("p", 9))
        swap(src, dst)
    monkeypatch.setattr(jsonl_events.os, "replace", late)
    assert jsonl_events.drop_rows(path, lambda row: row["project_id"] == "p") == mine + 1
    with open(path, encoding="utf-8") as f:
        assert f.read() == line("q", 1) + "not json\n[1]\n" + line("q", 2)
    assert os.listdir(tmp_path / "data") == [] and os.path.exists(path)
    assert [n for n in os.listdir(tmp_path) if n.endswith(".tmp")] == []


@pytest.mark.parametrize("content", ["", '{"project_id": "q"}\n'])
def test_a_log_without_the_project_is_left_as_it_is(tmp_path, content):
    path = str(tmp_path / "log.jsonl")
    assert jsonl_events.drop_rows(path, lambda row: True) == 0
    _write(path, content)
    before = os.stat(path).st_ino
    assert jsonl_events.drop_rows(path, lambda row: row["project_id"] == "p") == 0
    assert os.stat(path).st_ino == before
    assert [n for n in os.listdir(tmp_path) if n.endswith(".tmp")] == []


@pytest.mark.parametrize("shared", [True, False])
def test_a_system_message_another_projects_record_uses_is_kept(shared):
    digest = trace_store_digest("one")
    trace_store.put_system(digest, "system one")
    for pid in ("p", "q") if shared else ("p",):
        trace_store.save({"full": {"system": digest}}, "c", project_id=pid)
    assert trace_store.forget_project("p") == 1
    assert trace_store.get_system(digest) == ("system one" if shared else None)


@pytest.mark.parametrize("name", ["a", "a_b"])
def test_a_projects_older_chats_are_its_own_and_not_a_longer_named_neighbours(client, name):
    users.ensure_user_exists("purge-user", role="user", email="purge-user@local")
    pid = f"{name}{uuid.uuid4().hex[:6]}"
    for project in (pid, f"{pid}-2"):
        projects.create_project(f"P {project}", user_id="purge-user", project_id=project)
    for chat, named in ((f"ws-{pid}-17", None), (f"ws-{pid}-2-17", None), (f"ws-{pid}9-17", None), (f"c-{pid}", pid)):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project_id=named)
    assert sorted(agent_memory.project_conversation_ids(pid)) == sorted([f"c-{pid}", f"ws-{pid}-17"])


@pytest.mark.parametrize("weight, severity", [(1, "minor"), (5, "critical")])
def test_learned_observations_of_the_project_go_and_the_rest_stay(weight, severity):
    engine = ConstructionLearningEngine.shared_instance()
    for pid in ("p", "p2"):
        engine.record_duration(pid, "pour", 5, 6)
        engine.procurement.record_delivery("steel", pid, 10, 12, project_id=pid)
        engine.defects.record_defect("pour", "concrete", severity, project_id=pid)
    engine._save_state()
    assert ConstructionLearningEngine.forget_project("p") == 3
    assert list(engine.duration.to_dict()) == ["p2:pour"]
    stored = ConstructionLearningEngine()
    assert list(stored.duration.to_dict()) == ["p2:pour"]
    assert [r["project_id"] for r in stored.procurement.to_dict()["steel"]] == ["p2"]
    entry = stored.defects.to_dict()["pour:concrete"]
    assert [d["project_id"] for d in entry["defects"]] == ["p2"] and entry["total_weighted"] == weight
    assert ConstructionLearningEngine.forget_project("p") == 0


@pytest.mark.parametrize("texts", [["one"], ["one", "two"]])
def test_learned_patterns_of_the_project_go(texts):
    engine = LearningEngineBlock.shared_instance()
    engine._state["patterns"] = {"p": {"routing_decisions": texts}, "q": {"routing_decisions": ["kept"]}}
    engine._save_state()
    assert engine.forget_project("p") == len(texts)
    assert engine._state["patterns"] == {"q": {"routing_decisions": ["kept"]}}
    assert LearningEngineBlock()._state["patterns"] == {"q": {"routing_decisions": ["kept"]}}
    assert engine.forget_project("p") == 0


@pytest.mark.parametrize("texts", [["one"], ["one", "two"]])
def test_patterns_stored_before_learning_was_switched_off_go_too(monkeypatch, texts):
    engine = LearningEngineBlock.shared_instance()
    engine._state["patterns"] = {"p": {"routing_decisions": texts}, "q": {"routing_decisions": ["kept"]}}
    engine._save_state()
    monkeypatch.setenv("LEARNING_ENGINE_ENABLED", "false")
    engine._state["patterns"] = {"r": {"routing_decisions": ["held only"]}}
    assert engine.forget_project("p") == len(texts)
    assert LearningEngineBlock()._state["patterns"] == {"q": {"routing_decisions": ["kept"]}}
    assert engine._state["patterns"] == {"r": {"routing_decisions": ["held only"]}}


@pytest.mark.parametrize("other", ["p2", "p3"])
def test_a_purge_works_in_the_engine_every_recorder_uses(other):
    """A second engine would write back what it read before ``other`` recorded."""
    engine = ConstructionLearningEngine.shared_instance()
    engine.record_duration("p", "pour", 5, 6)
    assert ConstructionLearningEngine.forget_project("p") == 1
    assert ConstructionLearningEngine.shared_instance() is engine
    engine.record_duration(other, "pour", 7, 8)
    assert list(ConstructionLearningEngine().duration.to_dict()) == [f"{other}:pour"]


@pytest.mark.parametrize("engine_class", [ConstructionLearningEngine, LearningEngineBlock])
def test_a_learned_state_that_cannot_be_rewritten_is_told(monkeypatch, engine_class):
    engine = engine_class.shared_instance()
    if engine_class is LearningEngineBlock:
        engine._state["patterns"] = {"p": {"routing_decisions": ["one"]}}
        engine._save_state()
    else:
        engine.record_duration("p", "pour", 5, 6)
    real = open

    def refuse(path, mode="r", *args, **kwargs):
        if "w" in mode:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", refuse)
    with pytest.raises(PermissionError):
        engine_class.shared_instance().forget_project("p")


@pytest.mark.parametrize("name", ["future_kind_a", "future_kind_b"])
def test_a_table_added_later_is_purged_by_its_project_column(client, name):
    pid = _project()
    rows = table(name, column("project_id"), column("words"))
    with projects.engine.begin() as con:
        con.exec_driver_sql(f"CREATE TABLE {name} (project_id VARCHAR, words VARCHAR)")
        con.execute(insert(rows), [{"project_id": pid, "words": "x"}, {"project_id": "other", "words": "y"}])
    try:
        projects.archive_project(pid)
        assert projects.purge_archived_project(pid) == "purged"
        with projects.engine.connect() as con:
            assert con.execute(select(rows.c.project_id)).scalars().all() == ["other"]
    finally:
        with projects.engine.begin() as con:
            con.exec_driver_sql(f"DROP TABLE {name}")


@pytest.mark.parametrize("shared", [True, False])
def test_replacing_a_documents_bytes_keeps_a_file_another_document_uses(client, shared):
    pid = _project()
    doc = _document(pid, "note.txt", "first")
    if shared:
        projects.add_document(_project("Neighbour"), "note.txt", file_path=doc["file_path"])
    r = client.post(f"/v1/projects/{pid}/documents/{doc['id']}/bytes", headers=_headers("user"),
                    files={"file": ("note.txt", b"second", "text/plain")})
    assert r.status_code == 200, r.text
    assert os.path.exists(doc["file_path"]) is shared
    assert os.path.exists(projects.get_document(doc["id"])["file_path"])


@pytest.mark.parametrize("error", [OSError(5, "I/O error", "trace.jsonl"), OSError(28, "No space left")])
def test_a_shared_file_that_cannot_be_rewritten_is_reported(monkeypatch, error):
    def refuse(_pid):
        raise error
    monkeypatch.setattr(trace_store, "forget_project", refuse)
    report = project_purge.forget_in_shared_files("p", project_purge.new_report())
    assert report["log_rows_removed"] == 0
    assert [f["reason"] for f in report["files_not_removed"]] == [error.strerror]


@pytest.mark.parametrize("missing", ["nope-1", ""])
def test_a_delete_of_what_is_not_there_says_so(missing):
    assert projects.delete_project(missing) is False
    assert projects.purge_document(missing) == {"deleted": False, "file_removed": False, "index_pruned": False}
    assert new_domain_candidates.read_new_domain_candidates(missing) == []


@pytest.mark.parametrize("method, path, body, role, code", [
    ("POST", "/v1/governance/purge", None, "user", 403),
    ("POST", "/v1/admin/projects/p/purge", None, "user", 403),
    ("DELETE", "/v1/projects/master_corpus", None, "admin", 403),
    ("POST", "/v1/admin/corpus/delete-docs", {"project_id": "p", "doc_ids": ["d"], "mode": "wipe"}, "admin", 400)])
def test_a_delete_door_refuses_who_or_what_it_is_not_for(client, method, path, body, role, code):
    assert client.request(method, path, json=body, headers=_headers(role)).status_code == code


@pytest.mark.parametrize("scanned", ["report.pdf", "minutes.pdf"])
def test_replacing_the_bytes_of_a_drive_document_is_refused_and_removes_nothing(client, scanned):
    pid = _project()
    doc = _document(pid, scanned, "words", metadata={"drive_file_id": "drive-1"})
    r = client.post(f"/v1/projects/{pid}/documents/{doc['id']}/bytes", headers=_headers("user"),
                    files={"file": (scanned, b"%PDF-1.4", "application/pdf")})
    assert (r.status_code, os.path.exists(doc["file_path"])) == (409, True)


@pytest.mark.parametrize("who, uploader, code", [
    ("user", "purge-user", 200), ("user", "someone-else", 404), ("stranger", "purge-stranger", 200)])
def test_a_chat_file_is_deleted_only_from_its_own_chat(client, who, uploader, code):
    """The one who attached it deletes it, the project's owner or not."""
    pid = _project()
    projects.approve_project(pid)  # shared: both users can open it
    caller = _headers(who)
    chat = f"ws-{pid}-1700000000000"
    agent_memory.get_or_create_conversation(chat, "project-assistant", project_id=pid, owner_id=f"purge-{who}")
    doc = _document(pid, "photo.txt", "words", metadata={"session_id": chat, "uploader_id": uploader})
    url = f"/v1/projects/{pid}/documents/{doc['id']}"
    assert client.delete(url, headers=caller).status_code == 404
    assert client.delete(url, params={"session_id": chat}, headers=caller).status_code == code
    assert os.path.exists(doc["file_path"]) is (code == 404)


@pytest.mark.parametrize("library, stored", [("purge_seed_library", 1), ("", 0)])
def test_a_re_edited_knowledge_note_leaves_no_old_copy(client, monkeypatch, tmp_path, library, stored):
    from app.core import knowledge_seed

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", library)
    monkeypatch.setattr(knowledge_seed, "KNOWLEDGE_DIR", str(tmp_path / "notes"))
    monkeypatch.setattr(doc_index, "index_document", lambda *a, **k: {"indexed": 1})
    libraries = lambda: [p for p in projects.list_projects() if p["name"] == "General Knowledge"]
    before = len(libraries())
    for words in ("first wording of the note", "second wording of the note"):
        _write(str(tmp_path / "notes" / "units.md"), words)
        knowledge_seed.seed_knowledge()
    assert len(libraries()) - before in (0, stored)
    kept = os.listdir(os.environ["DATA_DIR"])
    assert len([n for n in kept if n.endswith("units.md")]) == stored
    assert _holding(os.environ["DATA_DIR"], "first wording") == []


@pytest.mark.parametrize("who, there, code", [("user", False, 404), ("stranger", True, 404)])
def test_a_document_that_is_not_the_callers_is_neither_deleted_nor_replaced(client, who, there, code):
    pid = _project()
    doc = _document(pid, "note.txt", "words")
    url = f"/v1/projects/{pid}/documents/{doc['id'] if there else 'nope-1'}"
    assert client.delete(url, headers=_headers(who)).status_code == code
    assert client.post(f"{url}/bytes", headers=_headers(who),
                       files={"file": ("note.txt", b"x", "text/plain")}).status_code == code
    with open(doc["file_path"], encoding="utf-8") as f:
        assert f.read() == "words"


# --- the document's own file, and what was made out of it ----------------------

@pytest.mark.parametrize("stays", ["shared", "refused"])
def test_the_answer_says_the_file_is_gone_only_when_it_is(client, monkeypatch, stays):
    """A preview copy that went is not the document's own file."""
    pid = _project()
    doc = _document(pid, "own.txt", "own words")
    _write(projects._preview_cache_path(doc), "copy")
    if stays == "shared":
        projects.add_document(_project("Neighbour"), "own.txt", file_path=doc["file_path"])
    else:
        _refuse(monkeypatch, doc["stored_as"])
    body = client.delete(f"/v1/projects/{pid}/documents/{doc['id']}", headers=_headers("user")).json()
    assert os.path.exists(doc["file_path"]) and not os.path.exists(projects._preview_cache_path(doc))
    entry = [e for e in audit.read_audit(project_id=pid) if e["event"] == "document.deleted"][-1]
    assert (body["file_removed"], entry["file_removed"]) == (False, False)
    told = {"shared": "files_kept_in_use", "refused": "files_not_removed"}[stays]
    assert body[told] and entry[told] == body[told]


def _bill(pid):
    """A source document and the workbook the platform made out of it, linked
    as bill_derived links them."""
    source = _document(pid, "bill.pdf", "scanned bill")
    made = _document(pid, "bill.bill.xlsx", "bill words", metadata={"derived_from": source["id"]})
    projects.update_document_metadata(source["id"], {"derived_document": made["id"]})
    return source, made


@pytest.mark.parametrize("door", ["document", "corpus", "retention"])
def test_a_document_made_out_of_another_goes_with_it(client, monkeypatch, door):
    pid = _project()
    source, made = _bill(pid)
    named = _document(pid, "note.txt", "stays", metadata={"about": source["id"]})
    admin = _headers("admin")
    if door == "document":
        body = client.delete(f"/v1/projects/{pid}/documents/{source['id']}", headers=_headers("user")).json()
    elif door == "corpus":
        body = client.post("/v1/admin/corpus/delete-docs", headers=admin, json={
            "project_id": pid, "doc_ids": [source["id"], made["id"]], "mode": "delete"}).json()
        assert (body["deleted"], body["failed"]) == (2, [])
    else:
        _age(source["id"], 9)
        monkeypatch.setenv("DATA_RETENTION_DAYS", "5")
        assert client.post("/v1/governance/purge", headers=admin).json()["documents_purged"] >= 2
        body = [e for e in audit.read_audit(project_id=pid) if e["event"] == "document.deleted"][-1]
    assert body["derived_deleted"] == [made["id"]]
    assert projects.get_document(made["id"]) is None and not os.path.exists(made["file_path"])
    assert projects.get_document(named["id"]) and os.path.exists(named["file_path"])


@pytest.mark.parametrize("deleted", ["made", "neighbour's"])
def test_the_source_stays_when_what_was_made_out_of_it_goes(client, deleted):
    pid = _project()
    source, made = _bill(pid)
    other_source, other_made = _bill(pid)
    projects.purge_document(made["id"] if deleted == "made" else other_source["id"])
    assert projects.get_document(source["id"]) and os.path.exists(source["file_path"])
    assert (projects.get_document(made["id"]) is None) is (deleted == "made")
    assert (projects.get_document(other_made["id"]) is None) is (deleted != "made")
    assert projects.documents_derived_from(source["id"]) == (
        [] if deleted == "made" else [projects.get_document(made["id"])])


@pytest.mark.parametrize("error", [RuntimeError("row locked"), ValueError("bad row")])
def test_one_document_that_cannot_be_deleted_does_not_stop_the_retention_purge(client, monkeypatch, error):
    pid = _project()
    docs = [_document(pid, f"old{i}.txt", "old") for i in range(3)]
    for doc in docs:
        _age(doc["id"], 9)
    stuck, real = docs[1]["id"], projects.delete_document

    def delete(doc_id):
        if doc_id == stuck:
            raise error
        return real(doc_id)

    monkeypatch.setattr(projects, "delete_document", delete)
    monkeypatch.setenv("DATA_RETENTION_DAYS", "5")
    body = client.post("/v1/governance/purge", headers=_headers("admin")).json()
    assert body["failed"] == [{"document_id": stuck, "error": str(error)}]
    assert [bool(projects.get_document(d["id"])) for d in docs] == [False, True, False]
    events = [(e["event"], e.get("document_id")) for e in audit.read_audit(project_id=pid)]
    assert ("document.delete_failed", stuck) in events and ("document.deleted", stuck) not in events


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_cleanup_script_deletes_as_the_app_does(client, dry_run):
    from scripts.rag_cleanup_unsupported import cleanup

    pid = _project()
    doc = _document(pid, "unread.bin", "words")
    foreign = _document(_project("Neighbour"), "theirs.bin", "theirs")
    out = cleanup(pid, [{"doc_id": doc["id"]}, {"doc_id": foreign["id"]}, {"doc_id": "none"}], dry_run)
    assert out == {"documents_deleted": 1, "files_removed": int(not dry_run), "files_not_removed": [],
                   "files_kept_in_use": 0, "derived_deleted": [], "not_in_project": [foreign["id"], "none"]}
    assert os.path.exists(doc["file_path"]) is dry_run
    assert os.path.exists(foreign["file_path"])


@pytest.mark.parametrize("kind", ["xlsx", "docx"])
def test_a_rendered_export_is_sent_whole_and_leaves_no_file(client, monkeypatch, tmp_path, kind):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = set(os.listdir(tmp_path))
    pid = _project()
    res = client.post(f"/v1/projects/{pid}/export/schedule", headers=_headers("user"), json={
        "format": kind, "activities": [{"id": "A", "name": "Marker words", "duration_days": 2}]})
    assert res.status_code == 200, res.text
    assert res.content[:2] == b"PK" and len(res.content) > 2000
    assert set(os.listdir(tmp_path)) == before


@pytest.mark.parametrize("broken_off", [False, True])
def test_a_download_that_is_broken_off_leaves_no_file_either(tmp_path, broken_off):
    path = _write(str(tmp_path / "r" / "x.txt"), "words")
    sent = []

    async def send(message):
        sent.append(message["type"])
        if broken_off and message["type"] == "http.response.body":
            raise ConnectionResetError

    async def go():
        await export_routes._RenderedFile(path).__call__({"type": "http", "method": "GET", "headers": []}, None, send)

    if broken_off:
        with pytest.raises(ConnectionResetError):
            asyncio.run(go())
    else:
        asyncio.run(go())
    assert "http.response.body" in sent and not os.path.exists(path)
    asyncio.run(_no_file_is_no_error(path))


async def _no_file_is_no_error(path):
    with pytest.raises(RuntimeError, match="does not exist"):
        await export_routes._RenderedFile(path).__call__({"type": "http", "method": "GET", "headers": []}, None, None)


# --- each step by itself -------------------------------------------------------

@pytest.mark.parametrize("reason", ["", "disk away"])
def test_a_store_that_cannot_be_read_refuses_the_delete(client, monkeypatch, reason):
    blocked = SimpleNamespace(reason="unavailable", detail=reason) if reason else None
    monkeypatch.setattr(byte_store, "_store_blocks_absence_checks", lambda: blocked)
    if reason:
        with pytest.raises(byte_store.StoreUnavailable, match=reason):
            byte_store.require_available()
    else:
        assert byte_store.require_available() is None
    assert os.path.isdir(byte_store.store_root())


@pytest.mark.parametrize("doc, own", [
    ({"id": "d1", "file_path": "/a/x.txt", "stored_as": "in/s_x.txt"}, ["/a/x.txt", "s_x.txt"]),
    ({"id": "d2", "file_path": None, "stored_as": "s_y.txt"}, ["s_y.txt"]),
    ({"id": "d3", "file_path": "/a/z.txt"}, ["/a/z.txt"]),
])
def test_where_a_documents_files_may_be(client, doc, own):
    own = [p if p.startswith("/") else os.path.join(byte_store.store_root(), p) for p in own]
    assert project_purge.original_files(doc) == own
    every = [p for p in project_purge.document_files(doc) if p]
    assert every[:len(own)] == own and projects._preview_cache_path(doc) in every


@pytest.mark.parametrize("words", ["one", "two words"])
def test_the_steps_of_a_purge_remove_files_then_rows(client, words):
    pid, other = _project(), _project("Neighbour")
    doc, kept = _document(pid, "a.txt", words), _document(other, "b.txt", words)
    chat = f"ws-{pid}-1"
    ledger = _write(os.path.join(os.environ["DATA_DIR"], "projects", pid, "m.jsonl"), words)
    report = project_purge.new_report()
    assert project_purge.remove_document_files([doc], report) is report
    assert (report["files_removed"], os.path.exists(doc["file_path"])) == (1, False)
    assert project_purge.remove_project_files(pid, [doc], [chat], report) is report
    assert (report["files_removed"], os.path.exists(ledger)) == (2, False)
    with projects.SessionLocal() as session:
        assert project_purge.delete_project_rows(session, pid, [chat]) >= 1
        session.commit()
    assert projects.get_document(doc["id"]) is None
    assert projects.get_document(kept["id"]) and os.path.exists(kept["file_path"])


@pytest.mark.parametrize("role, days, answer", [("user", "5", 403), ("admin", "0", "skipped"), ("admin", "9000", "purged")])
def test_the_retention_purge_is_the_admins_and_needs_a_retention(client, monkeypatch, role, days, answer):
    monkeypatch.setenv("DATA_RETENTION_DAYS", days)
    run = project_routes.governance_purge({"user_id": "purge-admin", "role": role})
    if answer == 403:
        with pytest.raises(admin_routes.HTTPException) as refused:
            asyncio.run(run)
        assert refused.value.status_code == answer
    else:
        assert asyncio.run(run)["status"] == answer


@pytest.mark.parametrize("ages, days", [([9, 1], 5), ([9, 7], 5)])
def test_only_what_is_older_goes(client, ages, days):
    pid = _project()
    docs = [_document(pid, f"n{age}.txt", "words") for age in ages]
    for doc, age in zip(docs, ages):
        _age(doc["id"], age)
    gone = [d["id"] for d in projects.purge_documents_older_than(days) if d["project_id"] == pid]
    assert gone == [d["id"] for d, age in zip(docs, ages) if age > days]
    assert [projects.get_document(d["id"]) is None for d in docs] == [age > days for age in ages]


@pytest.mark.parametrize("old", [0, 2])
def test_the_retention_run_is_counted_and_written_down(client, old):
    pid = _project()
    project_routes._purge_expired(3500, "purge-admin")  # what other tests left in the shared database
    for i in range(old):
        _age(_document(pid, f"s{i}.txt", "words")["id"], 4000)
    counts = project_routes._purge_expired(3500, "purge-admin")
    assert counts == {"documents_purged": old, "files_removed": old, "files_not_removed": [], "failed": []}
    assert [e["event"] for e in audit.read_audit(project_id=pid)].count("document.deleted") == old
    assert audit.read_audit()[-1]["event"] == "governance.purge"


@pytest.mark.parametrize("state, code", [("archived", None), ("active", 409), ("missing", 404), ("reader", 403)])
def test_who_may_purge_and_what(client, state, code):
    pid = _project() if state != "missing" else "no-such-project"
    if state in ("archived", "reader"):
        projects.archive_project(pid)
    auth = {"user_id": "purge-admin", "role": "user" if state == "reader" else "admin"}
    if code:
        with pytest.raises(admin_routes.HTTPException) as refused:
            admin_routes.admin_purge_archived_project(pid, auth)
        assert refused.value.status_code == code
    else:
        assert admin_routes.admin_purge_archived_project(pid, auth)["status"] == "purged"
        assert projects.get_project(pid) is None


@pytest.mark.parametrize("documents", [0, 2])
def test_the_archived_list_says_how_much_a_purge_would_take(client, documents):
    pid, active = _project(), _project()
    for i in range(documents):
        _document(pid, f"s{i}.txt", "words")
        _document(pid, f"c{i}.txt", "words", metadata={"session_id": "chat", "uploader_id": "u"})
    projects.archive_project(pid)
    listed = admin_routes.admin_list_archived_projects({"user_id": "purge-admin", "role": "admin"})
    rows = {row["id"]: row for row in listed["archived"]}
    assert listed["count"] == len(rows) and active not in rows
    assert (rows[pid]["documents"], rows[pid]["protected"], rows[pid]["status"]) == (2 * documents, False, "archived")
    report = {}
    projects.purge_archived_project(pid, report)
    assert report["documents_removed"] == rows[pid]["documents"]


@pytest.mark.parametrize("position", [0, 1])
def test_no_configured_knowledge_layer_can_be_purged(client, monkeypatch, position):
    pid, other = _project(), _project()
    projects.archive_project(pid)
    projects.archive_project(other)
    layers = ["some-layer"]
    layers.insert(position, pid)
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", " , ".join(layers))
    listed = admin_routes.admin_list_archived_projects({"user_id": "purge-admin", "role": "admin"})
    shown = {row["id"]: row["protected"] for row in listed["archived"]}
    assert (shown[pid], shown[other]) == (True, False)
    assert (projects.is_purge_protected(pid), projects.is_purge_protected(other)) == (True, False)
    assert projects.purge_archived_project(pid) == "protected"
    assert projects.purge_archived_project(other) == "purged"


@pytest.mark.parametrize("mode, ids, code", [
    ("delete", "own", None), ("export", "own", None), ("remove", "own", 400), ("delete", "none", 400),
    ("delete", "many", 400), ("delete", "own", 403)])
def test_a_named_list_of_documents_is_read_or_deleted(client, monkeypatch, mode, ids, code):
    pid = _project()
    doc, stuck = _document(pid, "l.txt", "listed"), _document(pid, "m.txt", "stuck")
    foreign = _document(_project("Neighbour"), "f.txt", "foreign")
    real = projects.purge_document

    def purge(doc_id):
        if doc_id == stuck["id"]:
            raise RuntimeError("row locked")
        return real(doc_id)

    monkeypatch.setattr(projects, "purge_document", purge)
    listed = {"own": [doc["id"], stuck["id"], foreign["id"], "gone"], "none": [], "many": ["x"] * 5001}[ids]
    req = admin_routes._DeleteDocsRequest(project_id=pid, doc_ids=listed, mode=mode)
    auth = {"user_id": "purge-admin", "role": "user" if code == 403 else "admin"}
    if code:
        with pytest.raises(admin_routes.HTTPException) as refused:
            admin_routes.admin_corpus_delete_docs(req, auth)
        assert refused.value.status_code == code
        return
    body = admin_routes.admin_corpus_delete_docs(req, auth)
    assert (body["not_found"], body["wrong_project"]) == (["gone"], [foreign["id"]])
    if mode == "export":
        assert [d["id"] for d in body["docs"]] == [doc["id"], stuck["id"]]
    else:
        assert (body["deleted"], body["files_removed"]) == (1, 1)
        assert body["failed"] == [{"id": stuck["id"], "error": "row locked"}]
    assert os.path.exists(doc["file_path"]) is (mode == "export")


@pytest.mark.parametrize("periods, code", [([{"period": "M1", "pv": 10, "ev": 8, "ac": 9}], None), ([], 400)])
async def test_the_earned_value_workbook_is_rendered_for_one_download(client, periods, code):
    pid = _project()
    req = export_routes.EvmExportRequest(periods=periods, bac=100)
    auth = {"user_id": "purge-user", "role": "user"}
    if code:
        with pytest.raises(export_routes.HTTPException) as refused:
            await export_routes.export_evm(pid, req, auth)
        assert refused.value.status_code == code
        return
    sent = await export_routes.export_evm(pid, req, auth)
    assert isinstance(sent, export_routes._RenderedFile) and os.path.getsize(sent.path) > 1000
    os.remove(sent.path)


# --- a purge that is disturbed half way ----------------------------------------

@pytest.mark.parametrize("gone", [0, 1])
def test_a_document_somebody_else_deleted_meanwhile_is_passed_over(client, monkeypatch, gone):
    pid = _project()
    docs = [_document(pid, f"g{i}.txt", "words") for i in range(3)]
    for doc in docs:
        _age(doc["id"], 4000)
    real = projects.purge_document

    def purge(doc_id):
        if doc_id == docs[gone]["id"]:
            projects.delete_document(doc_id)
        return real(doc_id)

    monkeypatch.setattr(projects, "purge_document", purge)
    counts = project_routes._purge_expired(3000, "purge-admin")
    went = [e["document_id"] for e in audit.read_audit(project_id=pid) if e["event"] == "document.deleted"]
    assert (went, counts["failed"]) == ([d["id"] for i, d in enumerate(docs) if i != gone], [])
    assert [projects.get_document(d["id"]) for d in docs] == [None] * 3


@pytest.mark.parametrize("done", [0, 2])
def test_storage_that_goes_away_half_way_still_leaves_the_summary(client, monkeypatch, done):
    pid = _project()
    docs = [_document(pid, f"h{i}.txt", "words") for i in range(3)]
    for doc in docs:
        _age(doc["id"], 4000)
    real = projects.purge_document

    def purge(doc_id):
        if doc_id == docs[done]["id"]:
            raise byte_store.StoreUnavailable("disk away")
        return real(doc_id)

    monkeypatch.setattr(projects, "purge_document", purge)
    monkeypatch.setenv("DATA_RETENTION_DAYS", "3000")
    answer = client.post("/v1/governance/purge", headers=_headers("admin"))
    last = audit.read_audit()[-1]
    went = [e["document_id"] for e in audit.read_audit(project_id=pid) if e["event"] == "document.deleted"]
    assert (last["event"], went) == ("governance.purge", [d["id"] for d in docs[:done]])
    assert last["documents_purged"] >= done  # the database is shared: another test's old document may go too
    assert (answer.status_code, f"{last['documents_purged']} documents" in answer.text) == (503, True)


@pytest.mark.parametrize("door", ["document", "corpus", "retention"])
def test_a_delete_that_stops_half_way_tells_what_went(client, monkeypatch, door):
    pid = _project()
    source, made = _bill(pid)
    real = projects.delete_document

    def delete(doc_id):
        if doc_id == source["id"]:
            raise RuntimeError("row locked")
        return real(doc_id)

    monkeypatch.setattr(projects, "delete_document", delete)
    if door == "document":
        answer = client.delete(f"/v1/projects/{pid}/documents/{source['id']}", headers=_headers("user"))
        assert (answer.status_code, "again" in answer.text) == (500, True)
    elif door == "corpus":
        body = client.post("/v1/admin/corpus/delete-docs", headers=_headers("admin"), json={
            "project_id": pid, "doc_ids": [source["id"]], "mode": "delete"}).json()
        assert (body["deleted"], body["files_removed"], body["derived_deleted"]) == (0, 1, [made["id"]])
    else:
        _age(source["id"], 4000)
        counts = project_routes._purge_expired(3000, "purge-admin")
        assert {"document_id": source["id"], "error": "row locked"} in counts["failed"]
    if door != "corpus":
        entry = [e for e in audit.read_audit(project_id=pid) if e["event"] == "document.delete_failed"][-1]
        assert (entry["error"], entry["derived_deleted"], entry["file_removed"]) == ("row locked", [made["id"]], True)
    monkeypatch.setattr(projects, "delete_document", real)
    assert projects.purge_document(source["id"])["deleted"] is True


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("listed", ["source", "both"])
def test_the_cleanup_script_names_what_goes_along(client, dry_run, listed):
    from scripts.rag_cleanup_unsupported import cleanup

    pid = _project()
    source, made = _bill(pid)
    ids = [source["id"]] + ([made["id"]] if listed == "both" else [])
    out = cleanup(pid, [{"doc_id": i} for i in ids], dry_run)
    assert (out["documents_deleted"], out["derived_deleted"], out["not_in_project"]) == (1, [made["id"]], [])
    assert (projects.get_document(made["id"]) is None) is not dry_run
