"""Tests for the corpus reconciliation endpoint.

Detects chunks whose ``project_id`` disagrees with their parent document's
``project_id`` — the root cause of the training_material scoping anomaly after
the drive_archive migration.
"""
from __future__ import annotations

from datetime import datetime, timezone
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from app.main import app
from app.core.db import SessionLocal, engine
from app.core.models import (
    EMBEDDING_DIM,
    Document,
    Project,
    User,
    make_rag_chunk_class,
    rag_chunk_class_for,
    rag_chunk_table_name,
)
from app.core.rag.vector_store import ensure_table
from app.dependencies import require_api_key


def _active_namespace() -> str:
    import os
    return (os.getenv("RAG_VECTOR_NAMESPACE", "v2") or "").strip()


def _chunk_cls():
    """Model for the chunk table the RETRIEVER actually reads.

    These tests used to seed the static ``RagChunk`` model, which maps the
    RETIRED legacy ``chunks`` table. Reconcile queried that same table, so the
    pair agreed with each other while disagreeing with production: post-v2
    ``chunks`` holds 0 rows, and the endpoint reported a clean corpus no matter
    how badly the live store was mismatched. Seeding the ACTIVE namespaced
    table is what makes these tests fail against that bug.
    """
    ns = _active_namespace()
    # Reuse whatever width this namespace was already opened at. A namespace
    # owns one table and therefore one vector width, so guessing EMBEDDING_DIM
    # here would trip the dim-conflict guard whenever the live embedder (384)
    # registered the namespace first.
    cls = rag_chunk_class_for(ns) or make_rag_chunk_class(ns, EMBEDDING_DIM, "test")
    # Race-safe: this helper and the app's own _ensure_schema both create the
    # namespaced table, on different engines, and checkfirst=True is
    # check-then-create rather than atomic. The loser used to fail the test
    # with "table ... already exists" (or "database is locked", same race).
    ensure_table(cls.__table__, bind=engine)
    return cls


def _chunk_table() -> str:
    return rag_chunk_table_name(_active_namespace())


def _chunk_dim() -> int:
    """Vector width of the ACTIVE chunk table.

    Must not be hardcoded. _chunk_cls() returns whatever width the namespace
    was opened at -- 384 when the live embedder registered it first -- and
    SQLite does not enforce vector width while PostgreSQL does. Seeding
    np.zeros(256) into a vector(384) column passes locally and fails only in
    the test-postgres CI job.
    """
    ident = getattr(_chunk_cls(), "embedding_identity", None)
    return int(ident["dim"]) if ident else EMBEDDING_DIM


@pytest.fixture
def client(monkeypatch):
    # These tests assert exact corpus counts (dangling_total == 0) after
    # _wipe_all(). The app's background warm-up runs _seed_knowledge()
    # (docs/knowledge/*.md) on its own task, and if it lands between
    # _wipe_all() and the reconcile query it leaves chunks whose parent
    # document was just deleted -- the order-dependent "19 dangling" CI
    # failure that reverted #135. Block warm-up so the seed completes inside
    # lifespan, before the test body can race it. Idempotent and cheap on an
    # already-seeded store, so this costs nothing after the first test.
    monkeypatch.setenv("WARM_MODELS_BLOCKING", "1")
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _own_chunk_table():
    """Isolate the chunk table: own table, dropped after.

    TestClient's startup warms models on a worker thread, and that warm-up
    builds this namespace's chunk class and table. Built concurrently with
    _chunk_cls() here, the test walked Base.registry.mappers while the other
    thread was half-way through mapping the class -- CI's
    ``UnmappedClassError: RagChunk_t..._256 is not mapped``. The app now
    serialises that build on ``models.RAG_CHUNK_SCHEMA_LOCK``, so no blocking
    warm-up is forced here (the WARM_MODELS_BLOCKING setenv was removed
    after a differential showed it dead with the lock in place).

    The namespace is already per-test (conftest), so the table is this
    test's own; teardown drops it and disposes the pool. The mapper stays
    registered: SQLAlchemy has no per-mapper unregister, and
    ``Base.registry.dispose()`` would unmap every model in the process.
    """
    yield from _own_chunk_table_lifecycle()


def _own_chunk_table_lifecycle():
    """The body of ``_own_chunk_table``, kept plain so a test can drive it."""
    yield
    cls = rag_chunk_class_for(_active_namespace())
    if cls is not None:
        cls.__table__.drop(bind=engine, checkfirst=True)
    engine.dispose()


@pytest.mark.parametrize("ns", ["tdrop0a1b2c3d4e", "tdrop9f8e7d6c5b"])
def test_teardown_leaves_no_table_and_a_fresh_pool(ns):
    """After a test, the table it built is gone and the pool holds nothing.

    Without the teardown, every test would leave its namespaced table in the
    shared suite DB and its pooled connections open on the shared engine.
    """
    from sqlalchemy import inspect
    from sqlalchemy import text as sql_text

    def _tables():
        with engine.connect() as conn:
            return inspect(conn).get_table_names()

    mp = pytest.MonkeyPatch()
    mp.setenv("RAG_VECTOR_NAMESPACE", ns)
    try:
        cls = rag_chunk_class_for(ns) or make_rag_chunk_class(ns, EMBEDDING_DIM, "test")
        ensure_table(cls.__table__, bind=engine)
        with engine.connect() as conn:
            conn.execute(sql_text("SELECT 1"))
        assert engine.pool.checkedin() >= 1
        assert cls.__tablename__ in _tables()

        life = _own_chunk_table_lifecycle()
        next(life)
        # Set-up done, test body not yet run: nothing may be torn down yet.
        assert cls.__tablename__ in _tables()
        assert rag_chunk_class_for(ns) is cls
        with pytest.raises(StopIteration):
            next(life)

        assert engine.pool.checkedin() == 0
        assert cls.__tablename__ not in _tables()
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def _admin_override():
    app.dependency_overrides[require_api_key] = lambda: {
        "user_id": "test-admin", "role": "admin",
    }
    yield
    app.dependency_overrides.clear()


def _ensure_schema():
    from app.core.projects import init_db as init_projects_db
    init_projects_db()
    _chunk_cls()
    with SessionLocal() as session:
        if session.get(User, "test-admin") is None:
            session.add(User(
                id="test-admin",
                email="test-admin@example.com",
                password_hash="",
                salt="",
                display_name="Test Admin",
                role="admin",
                created_at=datetime.now(timezone.utc).isoformat(),
            ))
            session.commit()


def _is_sqlite_locked(exc: BaseException) -> bool:
    return "database is locked" in str(exc).lower()


def _commit_retry(session):
    """SQLite in CI occasionally raises 'database is locked' on the reconcile
    wipe/seed commits while TestClient still holds a connection. Wait and retry
    rather than flake the production-like job."""
    delay = 0.1
    for attempt in range(10):
        try:
            session.commit()
            return
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked(exc) or attempt == 9:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 1.5)


def _wipe_retry(work) -> None:
    """Retry the whole DML unit — DELETE can lock before commit() runs.

    production-like CI failed at ``_wipe('reconcile_clean')`` with
    ``DELETE FROM chunks ... database is locked``. ``_commit_retry`` never
    ran because the flush happened on ``.delete()``.
    """
    delay = 0.1
    for attempt in range(10):
        try:
            with SessionLocal() as session:
                work(session)
                session.commit()
            return
        except OperationalError as exc:
            if not _is_sqlite_locked(exc) or attempt == 9:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 1.5)


def _wipe(*pids: str):
    def _do(session):
        for pid in pids:
            cls = _chunk_cls()
            session.query(cls).filter(cls.project_id == pid).delete()
            session.query(Document).filter(Document.project_id == pid).delete()
            session.query(Project).filter(Project.id == pid).delete()

    _wipe_retry(_do)


def _protected_origins(protected):
    """Read each protected row's origin BEFORE a wipe ({pid: origin|None})."""
    with SessionLocal() as session:
        return {
            pid: (getattr(session.get(Project, pid), "origin", None))
            for pid in protected
        }


def _default_origin(pid):
    """Origin for a protected row that did not exist before the wipe.

    The master-corpus SOURCE is a Drive-imported corpus in production
    (``user_drive_import``), never a boot seed: seeding it as
    ``system_seed`` grants it platform-wide open access and silently changes
    the meaning of every later ACL test in the same process.
    """
    from app.core.projects import MASTER_CORPUS_SOURCE_PROJECT_ID

    if pid == MASTER_CORPUS_SOURCE_PROJECT_ID:
        return "user_drive_import"
    return "system_seed"


def _restore_protected(prior):
    """Re-create / re-stamp each protected row with the origin it HAD.

    Isolation TRUNCATE + a live TestClient knowledge-seed can both see a
    missing GK/master row and INSERT the same PK, so creation goes through
    the race-safe helper; a row that came back with another origin (a
    concurrent seed won the insert) is put back to its prior origin.
    """
    from app.core import projects as store
    from app.core.users import SYSTEM_USER_ID

    for pid, was in prior.items():
        origin = was or _default_origin(pid)
        # By primary key: get_or_create_project resolves an alias id through
        # its source row, so with the source absent it cannot see a surviving
        # alias row and inserts the same key again.
        with SessionLocal() as session:
            missing = session.get(Project, pid) is None
        if missing:
            store.get_or_create_project(
                pid, user_id=SYSTEM_USER_ID, project_id=pid, origin=origin,
            )
        with SessionLocal() as session:
            row = session.get(Project, pid)
            if row is not None and row.origin != origin:
                row.origin = origin
                session.commit()


def _wipe_all():
    """Delete every RagChunk/Document/Project row for test isolation.

    The reconcile endpoint reports mismatches across the whole corpus, so
    leftovers from earlier tests make exact-count assertions flaky. Wipe
    everything before seeding the reconcile fixture.

    Keep protected project rows (``training_material``, master-corpus
    alias/source). Later boot seed / tests insert documents into
    ``training_material``; dropping that parent trips
    ``documents_project_id_fkey`` on Postgres. Each protected row comes
    back with the origin it had before the wipe, so the wipe never changes
    who may open it (the open-access gate tests run after this file).
    """
    from app.core.projects import _PURGE_PROTECTED_IDS
    from app.core.users import SYSTEM_USER_ID, ensure_user_exists

    _ensure_schema()
    protected = {pid for pid in _PURGE_PROTECTED_IDS if pid}
    prior = _protected_origins(protected)

    def _do(session):
        session.query(_chunk_cls()).delete()
        session.query(Document).delete()
        q = session.query(Project)
        if protected:
            q = q.filter(~Project.id.in_(protected))
        q.delete(synchronize_session=False)

    _wipe_retry(_do)
    ensure_user_exists(SYSTEM_USER_ID, role="admin")
    _restore_protected(prior)


def _seed_misplaced_chunks():
    """Create two projects where one chunk is under the wrong project_id."""
    _wipe_all()
    now = datetime.now(timezone.utc).isoformat()
    vec = np.zeros(_chunk_dim(), dtype=np.float32)
    with SessionLocal() as session:
        for pid in ("reconcile_a", "reconcile_b"):
            session.add(Project(
                id=pid, name=pid, user_id="test-admin",
                status="active", created_at=now,
            ))
        session.flush()
        session.add(Document(
            id="doc_a", project_id="reconcile_a",
            original_name="a.pdf", doc_type="document",
            doc_role="other", size=0, uploaded_at=now,
        ))
        session.add(Document(
            id="doc_b", project_id="reconcile_b",
            original_name="b.pdf", doc_type="document",
            doc_role="other", size=0, uploaded_at=now,
        ))
        # doc_a's chunk is wrongly stored under reconcile_b.
        session.add(_chunk_cls()(
            chunk_id="misplaced_1", project_id="reconcile_b",
            doc_id="doc_a", chunk_index=0, text="content",
            embedding=vec, created_at=now,
        ))
        # doc_b's chunk is correctly stored under reconcile_b.
        session.add(_chunk_cls()(
            chunk_id="correct_1", project_id="reconcile_b",
            doc_id="doc_b", chunk_index=0, text="content",
            embedding=vec, created_at=now,
        ))
        # A dangling chunk with no parent document. On PostgreSQL the
        # chunks.doc_id FK is enforced, so we bypass it the same way the
        # drive-archive bulk import did: session_replication_role=replica
        # disables FK checks for this insert only.
        if session.bind.dialect.name == "postgresql":
            session.execute(text("SET session_replication_role = 'replica'"))
            # embedding_model / embedding_dim / embedding_normalized are
            # nullable=False on the namespaced class with PYTHON-side defaults.
            # Raw SQL bypasses those defaults, so omitting them inserts NULL and
            # PostgreSQL rejects the row (NotNullViolation). The legacy `chunks`
            # table this used to target did not carry the identity columns, so
            # the omission only became a defect when the insert was repointed
            # at the active namespaced table.
            ident = getattr(_chunk_cls(), "embedding_identity", {}) or {}
            session.execute(
                text(f"""
                INSERT INTO {_chunk_table()} (chunk_id, project_id, doc_id,
                                    chunk_index, text, embedding, created_at,
                                    embedding_model, embedding_dim,
                                    embedding_normalized)
                VALUES (:chunk_id, :project_id, :doc_id, :chunk_index,
                        :text, :embedding, :created_at,
                        :embedding_model, :embedding_dim,
                        :embedding_normalized)
                """),
                {
                    "chunk_id": "dangling_1",
                    "project_id": "reconcile_a",
                    "doc_id": "doc_missing",
                    "chunk_index": 0,
                    "text": "content",
                    "embedding": vec.tolist(),
                    "created_at": now,
                    "embedding_model": ident.get("model", "test"),
                    "embedding_dim": ident.get("dim", _chunk_dim()),
                    "embedding_normalized": bool(ident.get("normalized", True)),
                },
            )
            session.execute(text("SET session_replication_role = 'origin'"))
        else:
            session.add(_chunk_cls()(
                chunk_id="dangling_1", project_id="reconcile_a",
                doc_id="doc_missing", chunk_index=0, text="content",
                embedding=vec, created_at=now,
            ))
        _commit_retry(session)


def test_reconcile_detects_misplaced_chunks(client):
    _seed_misplaced_chunks()
    resp = client.post("/v1/admin/corpus/reconcile")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["dry_run"] is True
    assert body["execute"] is False
    assert body["mismatches_total"] == 1
    assert body["dangling_total"] == 1
    sample = body["mismatches_sample"]
    assert any(m["chunk_id"] == "misplaced_1" and
               m["current_project_id"] == "reconcile_b" and
               m["correct_project_id"] == "reconcile_a"
               for m in sample)
    _wipe("reconcile_a", "reconcile_b")


def test_reconcile_repairs_misplaced_chunks(client):
    _seed_misplaced_chunks()
    resp = client.post("/v1/admin/corpus/reconcile?execute=true")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["dry_run"] is False
    assert body["execute"] is True
    assert body["repaired"] == 1
    assert body["mismatches_total"] == 1

    # After repair, the chunk is under the correct project.
    with SessionLocal() as session:
        chunk = session.get(_chunk_cls(), "misplaced_1")
        assert chunk is not None
        assert chunk.project_id == "reconcile_a"
        assert chunk.doc_id == "doc_a"
    _wipe("reconcile_a", "reconcile_b")


def test_reconcile_non_admin_blocked(client):
    from app.dependencies import require_api_key as real_key
    app.dependency_overrides[real_key] = lambda: {
        "user_id": "test-user", "role": "user",
    }
    try:
        resp = client.post("/v1/admin/corpus/reconcile")
    finally:
        app.dependency_overrides[real_key] = lambda: {
            "user_id": "test-admin", "role": "admin",
        }
    assert resp.status_code == 403


def test_wipe_all_keeps_training_material_project(client):
    """Shared-Postgres: wiping the corpus must not drop the GK parent row."""
    from app.core import projects as store
    from app.core.users import SYSTEM_USER_ID, ensure_user_exists

    ensure_user_exists(SYSTEM_USER_ID, role="admin")
    store.get_or_create_project(
        "General Knowledge",
        user_id=SYSTEM_USER_ID,
        project_id="training_material",
        origin="system_seed",
    )
    _wipe_all()
    assert store.get_project("training_material") is not None


def _drop_project_row(pid):
    with SessionLocal() as session:
        session.query(Document).filter(Document.project_id == pid).delete()
        session.query(Project).filter(Project.id == pid).delete()
        session.commit()


@pytest.mark.parametrize("origin", ["system_seed", "user_drive_import"])
def test_wipe_restores_each_protected_row_with_its_own_origin(client, origin):
    """A row that vanishes mid-wipe comes back with the origin it HAD."""
    from app.core import projects as store
    from app.core.users import SYSTEM_USER_ID, ensure_user_exists

    pid = store.MASTER_CORPUS_SOURCE_PROJECT_ID
    _ensure_schema()
    ensure_user_exists(SYSTEM_USER_ID, role="admin")
    try:
        store.get_or_create_project(
            pid, user_id=SYSTEM_USER_ID, project_id=pid, origin=origin,
        )
        with SessionLocal() as session:
            session.get(Project, pid).origin = origin
            session.commit()
        prior = _protected_origins({pid})
        assert prior == {pid: origin}
        _drop_project_row(pid)  # the concurrent isolation TRUNCATE
        assert store.get_project(pid) is None
        _restore_protected(prior)
        assert store.get_project(pid)["origin"] == origin
    finally:
        _drop_project_row(pid)


@pytest.mark.parametrize(
    "which, expected",
    [("source", "user_drive_import"), ("general_knowledge", "system_seed")],
)
def test_wipe_seeds_a_missing_protected_row_with_its_real_origin(
    client, which, expected,
):
    """No prior row: the master source is never seeded as an open GK seed."""
    from app.core import projects as store

    pid = {
        "source": store.MASTER_CORPUS_SOURCE_PROJECT_ID,
        "general_knowledge": store.primary_general_knowledge_project(),
    }[which]
    _ensure_schema()
    existed = store.get_project(pid)
    try:
        _drop_project_row(pid)
        _wipe_all()
        assert store.get_project(pid)["origin"] == expected
    finally:
        if existed is None:
            _drop_project_row(pid)
        else:
            _restore_protected({pid: existed["origin"]})


def test_coverage_endpoint_is_queryable(client):
    _wipe_all()
    resp = client.get("/v1/admin/corpus/coverage")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "by_status" in body
    assert body["orphans_action"] == "report_only"
    assert "tombstoned" in body
    assert "ocr_degraded" in body
    assert "office" in body
    assert ".pdf" in body["office"]["by_kind"]
    assert ".xlsx" in body["office"]["by_kind"]
    assert ".pptx" in body["office"]["by_kind"]


def test_reconcile_reports_no_mismatches_when_clean(client):
    _wipe_all()
    now = datetime.now(timezone.utc).isoformat()
    vec = np.zeros(_chunk_dim(), dtype=np.float32)
    with SessionLocal() as session:
        session.add(Project(
            id="reconcile_clean", name="reconcile_clean",
            user_id="test-admin", status="active", created_at=now,
        ))
        session.flush()
        session.add(Document(
            id="doc_clean", project_id="reconcile_clean",
            original_name="clean.pdf", doc_type="document",
            doc_role="other", size=0, uploaded_at=now,
        ))
        session.add(_chunk_cls()(
            chunk_id="clean_chunk", project_id="reconcile_clean",
            doc_id="doc_clean", chunk_index=0, text="content",
            embedding=vec, created_at=now,
        ))
        _commit_retry(session)

    resp = client.post("/v1/admin/corpus/reconcile")
    assert resp.status_code == 200
    body = resp.json()
    assert body["mismatches_total"] == 0
    assert body["dangling_total"] == 0
    assert body["repaired"] == 0
    _wipe("reconcile_clean")


@pytest.mark.parametrize("origin", ["user_create", "system_seed"])
def test_restore_keeps_a_surviving_alias_row_whose_source_is_absent(
        client, monkeypatch, origin):
    """A protected alias id can hold a row of its own while its source row does
    not exist yet; restoring it must not insert the key a second time."""
    from uuid import uuid4

    from app.core import projects as store

    tag = uuid4().hex[:8]
    alias, source = f"alias-{tag}", f"source-{tag}"
    monkeypatch.setattr(store, "MASTER_CORPUS_PROJECT_ID", alias)
    monkeypatch.setattr(store, "MASTER_CORPUS_SOURCE_PROJECT_ID", source)
    store.create_project(f"own name {tag}", project_id=alias, origin=origin)

    _restore_protected({alias: origin})

    with SessionLocal() as session:
        row = session.get(Project, alias)
        assert (row.name, row.origin) == (f"own name {tag}", origin)
        session.delete(row)
        session.commit()
