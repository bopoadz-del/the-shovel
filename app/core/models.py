"""SQLAlchemy ORM models for the unified The Fork schema."""

from __future__ import annotations

import datetime
import os
import re
import threading
import uuid
from typing import Optional, Type

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    desc,
    text as sa_text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Legacy constant kept for old imports/tests that reference it. The actual
# dimension used for new tables is supplied to make_embedding_vector().
EMBEDDING_DIM = 256


def make_embedding_vector(dim: int):
    """Return a TypeDecorator that stores ``dim``-dim float32 vectors.

    PostgreSQL uses pgvector ``vector(dim)``; SQLite stores raw float32 bytes.
    The dimension is bound at factory time so each namespace/table can have the
    correct width for its embedder.
    """

    class DynamicEmbeddingVector(TypeDecorator):
        impl = LargeBinary
        cache_ok = True

        def load_dialect_impl(self, dialect):
            if dialect.name == "postgresql":
                return dialect.type_descriptor(Vector(dim))
            return dialect.type_descriptor(LargeBinary())

        def process_bind_param(self, value, dialect):
            if value is None:
                return None
            arr = np.asarray(value, dtype=np.float32)
            if dialect.name == "postgresql":
                return arr.tolist()
            return arr.tobytes()

        def process_result_value(self, value, dialect):
            if value is None:
                return None
            if dialect.name == "postgresql":
                return np.asarray(value, dtype=np.float32)
            return np.frombuffer(value, dtype=np.float32)

    return DynamicEmbeddingVector


class EmbeddingVector(make_embedding_vector(EMBEDDING_DIM)):
    """Legacy 256-dim vector type used by the original ``chunks`` table."""

    pass


# Registry so the vector store can request the same dynamic class for the
# same namespace without re-declaring it on SQLAlchemy's Base.
#
# Keyed by NAMESPACE ALONE, because that is the real identity: a namespace maps
# to exactly one table (``chunks_<ns>``) and the table name does not encode the
# dim. Keying by ``(namespace, dim)`` let one namespace hold two classes, and
# the second ``type(...)`` call then tried to define the SAME table name twice
# on one MetaData -- SQLAlchemy raises "Table 'chunks_v2' is already defined".
# Seen 2026-08-20 as a full-suite-only failure: something registers ("v2", 384)
# from the live embedder, then a later caller asks for ("v2", 256), misses the
# cache, and blows up. Passing in isolation and failing in a full run is the
# signature of exactly this.
_RAG_CHUNK_CLASS_CACHE: dict[str, type] = {}

#: Serialises building and mapping a namespaced chunk class.
#: The background ``_warm_models`` thread and the first request both reach
#: ``make_rag_chunk_class`` for the same namespace at boot; unserialised, one
#: walked ``Base.registry.mappers`` while the other was half-way through
#: mapping (UnmappedClassError), or both missed the cache and the second
#: ``type(...)`` hit "Table ... is already defined". Its only caller of
#: ``_mapped_rag_chunk_class_for_table`` holds it, and nothing under it
#: re-enters, so a plain Lock. The CREATE TABLE race is handled by
#: ``vector_store.ensure_table`` (tolerates a concurrent creator, any process).
RAG_CHUNK_SCHEMA_LOCK = threading.Lock()


#: RAG namespaces are interpolated into raw SQL table identifiers, which cannot
#: be parameterised. Restrict them to a safe identifier charset. Matched with
#: ``fullmatch`` — NOT ``match`` + ``$`` — because ``$`` also matches just before
#: a trailing newline, so ``"foo\n"`` would slip a newline into the identifier.
_SAFE_NAMESPACE_RE = re.compile(r"[A-Za-z0-9_]+")


def rag_chunk_table_name(namespace: str) -> str:
    """Table name for a RAG vector namespace.

    The legacy ``chunks`` table uses namespace ``""``. Every other namespace
    gets ``chunks_<namespace>``. The old contaminated table is retired in
    place — new writes go to namespaced tables only.

    This is the single chokepoint for the RAG chunk table identifier, which is
    interpolated into raw SQL (``FROM {table}``) at ~15 call sites. Namespaces
    are internal today, but validate the identifier here so a malformed or
    hostile namespace can never produce an injectable table name — defence in
    depth for the dynamic-``FROM`` sites flagged in the repo audit.
    """
    if not namespace:
        return "chunks"
    if not _SAFE_NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(
            f"unsafe RAG namespace {namespace!r}: only [A-Za-z0-9_] allowed"
        )
    return f"chunks_{namespace}"


def rag_chunk_class_for(namespace: str):
    """The mapped class already registered for ``namespace``, or None.

    Lets a caller reuse whatever width a namespace was opened at instead of
    guessing one and tripping the dim-conflict guard in
    ``make_rag_chunk_class``. The legacy namespace is always ``RagChunk``.
    """
    if namespace == "":
        return RagChunk
    return _RAG_CHUNK_CLASS_CACHE.get(namespace)


def _mapped_rag_chunk_class_for_table(table_name: str):
    """The mapped class already bound to ``table_name`` on the shared
    ``Base.metadata``, or ``None``.

    Lets ``make_rag_chunk_class`` register a table exactly ONCE on the one
    MetaData, whatever the import/shard order: if the table is already there
    (e.g. the per-namespace cache was cleared while the metadata persisted),
    its existing mapper is reused instead of a colliding second ``type()``.
    """
    if table_name not in Base.metadata.tables:
        return None
    for mapper in Base.registry.mappers:
        if getattr(mapper.class_, "__tablename__", None) == table_name:
            return mapper.class_
    return None


def make_rag_chunk_class(
    namespace: str,
    dim: int,
    model_name: str,
    normalized: bool = True,
) -> type:
    """Return a SQLAlchemy model class for ``chunks_<namespace>``.

    The class is cached per NAMESPACE so repeated calls return the same mapped
    class. ``model_name`` only affects the default value of the
    ``embedding_model`` column and the attached identity metadata; it does
    NOT change the table schema, so a namespace opened with a different
    model reuses the same class and relies on ``VectorStore`` to fail loud
    on identity mismatch.

    ``dim`` is different: it sets the ``vector(N)`` width of the embedding
    column, so it is part of the table's shape, not just its metadata. A
    namespace owns exactly one table and therefore one width -- asking for a
    second width raises ``ValueError`` rather than returning a class whose
    column does not match what the caller asked for.

    The legacy namespace (empty string) reuses the static ``RagChunk`` class
    so the original ``chunks`` table has exactly one mapped class.
    """
    if namespace == "":
        return RagChunk

    with RAG_CHUNK_SCHEMA_LOCK:
        cached = rag_chunk_class_for(namespace)
        if cached is not None:
            cached_dim = cached.embedding_identity["dim"]
            if cached_dim != dim:
                # One namespace = one table = one embedding width. Returning the
                # cached class would hand back a vector(N) column for a caller that
                # asked for vector(M) -- a silent width mismatch, the false-agreement
                # class of bug this file keeps stamping out. Refuse instead.
                raise ValueError(
                    f"namespace {namespace!r} is already mapped at dim "
                    f"{cached_dim}; cannot remap it to dim {dim}. A namespace has "
                    f"one table ({rag_chunk_table_name(namespace)}) and therefore "
                    f"one embedding width. Use a different namespace, or change "
                    f"RAG_VECTOR_NAMESPACE together with the embedder."
                )
            return cached

        table_name = rag_chunk_table_name(namespace)
        # Idempotent SINGLE registration (rework-2 #1): if this table is already on
        # Base.metadata — because the module-level cache was cleared/reset while the
        # shared MetaData persisted, or two shards/imports reached here in either
        # order — reuse the mapped class already bound to it. A second
        # ``type(class_name, (Base,), {"__tablename__": table_name})`` would raise
        # "Table '<table>' is already defined for this MetaData instance". One
        # table has one mapper, registered once, order-independent, no skip/retry.
        existing = _mapped_rag_chunk_class_for_table(table_name)
        if existing is not None:
            _RAG_CHUNK_CLASS_CACHE[namespace] = existing
            return existing
        vector_type = make_embedding_vector(dim)
        class_name = f"RagChunk_{namespace or 'legacy'}_{dim}"

        def _repr(self):
            return f"<{class_name}(chunk_id={self.chunk_id!r})>"

        attrs = {
            "__tablename__": table_name,
            "__table_args__": (
                UniqueConstraint(
                    "project_id", "doc_id", "chunk_index",
                    name=f"uq_{table_name}_project_doc_index",
                ),
                Index(f"idx_{table_name}_project", "project_id"),
                Index(f"idx_{table_name}_doc", "project_id", "doc_id"),
                Index(f"idx_{table_name}_klayer", "knowledge_layer"),
            ),
            "__repr__": _repr,
            "chunk_id": mapped_column(String, primary_key=True),
            "project_id": mapped_column(String, nullable=False),
            "doc_id": mapped_column(String, nullable=False),
            "chunk_index": mapped_column(Integer, nullable=False),
            "text": mapped_column(Text, nullable=False),
            "embedding": mapped_column(vector_type, nullable=False),
            "created_at": mapped_column(String, nullable=False),
            # Layered RAG (docs/rag-deployment-plan.md) — persisted L1/L2A/L2B/L3
            # layer; distinct from the Chunk dataclass STEP 0 isolation tag.
            # Nullable so pre-migration rows and RAG_LAYERED=off read as unlayered.
            "knowledge_layer": mapped_column(String, nullable=True),
            "authority": mapped_column(String, nullable=True),
            # 1-based page of the source PDF where the chunk's text starts
            # (Alembic 0021). NULL for non-PDF sources and older rows.
            "page": mapped_column(Integer, nullable=True),
            # OCR provenance (Alembic 0033): True when the chunk's text was
            # captured by OCR rather than the PDF text layer.
            "ocr": mapped_column(
                Boolean, nullable=False, default=False, server_default=sa_text("FALSE"),
            ),
            # Embedding identity — stamped on every row and verified at startup.
            "embedding_model": mapped_column(String, nullable=False, default=model_name),
            "embedding_dim": mapped_column(Integer, nullable=False, default=dim),
            "embedding_normalized": mapped_column(Boolean, nullable=False, default=normalized),
            "embedding_identity": {
                "model": model_name,
                "dim": dim,
                "normalized": normalized,
            },
        }

        DynamicRagChunk = type(class_name, (Base,), attrs)
        _RAG_CHUNK_CLASS_CACHE[namespace] = DynamicRagChunk
        return DynamicRagChunk


class Base(DeclarativeBase):
    pass


class User(Base):
    """users table — see the_fork_schema.sql."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'admin')", name="ck_users_role"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    email: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    password_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    salt: Mapped[str | None] = mapped_column(Text, nullable=True)
    display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    role: Mapped[str] = mapped_column(String, nullable=False, default="user")
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    # Has the address been proved to belong to whoever registered it?
    # Defaults FALSE so a new signup is unverified until they follow the
    # emailed link. Migration 0015 backfills TRUE for pre-existing rows —
    # they predate the feature and must not be locked out — and
    # ``_bootstrap_first_user`` sets it explicitly, because a fresh install
    # creates that admin AFTER the backfill has already run.
    email_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    # Admin-set: this user's turns take driver mode (F-DRIVER Phase B) when
    # the platform runs DRIVER_MODE=request. Off for everyone by default.
    driver_mode: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("FALSE"),
    )
    # Raised by a password change, a reset and a sign-out. A session token
    # carries the value it was issued under and is refused once it differs.
    pw_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sa_text("0"),
    )


class Project(Base):
    """projects table — see the_fork_schema.sql."""

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    client: Mapped[str | None] = mapped_column(String, nullable=True)
    # Confirmed site location (city/site) — daily_site_report reads its weather
    # from here, never from the chat message (F4). Nullable: unset → no weather.
    location: Mapped[str | None] = mapped_column(String, nullable=True)
    # The project's profile (JSON object: discipline, contract form, phase,
    # governing codes ...), filled in once by an admin. Driver mode gives it
    # to the model every turn. Nullable: no profile on record.
    profile: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The project's identity set (app.core.project_identity), JSON text:
    # written when the record, profile or documents change; read per turn.
    identity: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="active")
    aconex_connected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    user_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        default="system",
    )
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    # PR A — admin-approved-projects: true for user-created + admin-
    # approved-from-Drive rows (the projects users should see); false
    # for detected-but-not-yet-approved rows the admin still needs to
    # rule on. Defaults to true so the column is safe to add to legacy
    # rows + safe to omit on inserts from older code paths.
    is_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=sa_text("TRUE"),
    )
    # PR B — discriminates how the project came into being. Admin page
    # filters on origin='admin_drive_approved' so user-created rows
    # (personal accounts) don't show in the admin's approved list.
    # Values: 'user_create' | 'admin_drive_approved' | 'user_drive_import'.
    origin: Mapped[str] = mapped_column(
        String(32), nullable=False, default="user_create",
        server_default=sa_text("'user_create'"),
    )
    # Layered RAG (Stage 5): hide a row from the sidebar WITHOUT archiving it, so
    # a RAG corpus / general-knowledge / eval project stays fully RETRIEVABLE
    # while disappearing from the user's project list. Distinct from status=
    # 'archived' (which also removes the project from retrieval). Defaults false.
    hidden_from_sidebar: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("FALSE"),
    )


class Document(Base):
    """documents table — see the_fork_schema.sql."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "doc_role IN ("
            "'baseline_schedule', 'daily_report', 'weekly_report', 'other', "
            "'contract', 'draft', 'tender', 'award', 'reporting', 'design', "
            "'contractor_submittal'"
            ")",
            name="ck_documents_doc_role",
        ),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    original_name: Mapped[str] = mapped_column(String, nullable=False)
    stored_as: Mapped[str | None] = mapped_column(String, nullable=True)
    file_path: Mapped[str | None] = mapped_column(String, nullable=True)
    doc_type: Mapped[str] = mapped_column(String, nullable=False, default="document")
    doc_role: Mapped[str] = mapped_column(String, nullable=False, default="other")
    size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    uploaded_at: Mapped[str] = mapped_column(String, nullable=False)
    content_sha256: Mapped[str | None] = mapped_column(String, nullable=True)
    # ``metadata`` is a reserved word in SQLAlchemy Declarative; the DB column
    # is still named ``metadata`` (JSONB on Postgres), but the ORM attribute is
    # ``metadata_`` to avoid clashing with ``Base.metadata``.
    metadata_: Mapped[dict | None] = mapped_column(
        "metadata", JSON, nullable=True
    )
    # ── ingest ledger (migration 0016) ────────────────────────────────────
    # A row here proves a file was REGISTERED. These prove what came out of
    # it. Without them "ingested" and "usable" are the same word, which is how
    # 1,873 one-chunk drawing sheets passed as INDEXED.
    ingest_status: Mapped[str] = mapped_column(
        String, nullable=False, default="UNVERIFIED"
    )
    ingest_status_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Drive's own content token. Distinct from ``content_sha256`` on purpose:
    # Drive publishes MD5, this codebase stores SHA-256, and comparing the two
    # can only ever report "changed". Resume compares md5-to-md5; the sha stays
    # the archive identity and is never a skip key.
    drive_md5: Mapped[str | None] = mapped_column(String, nullable=True)
    last_verified_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # ── retrieval visibility (migration 0017) ─────────────────────────────
    # Supersede, don't delete. A stale extract stays on the row; retrieval
    # hides it when retrieval_visible is false. Reversible by flipping the
    # flag. Hard delete of a documents row remains forbidden.
    superseded_by: Mapped[str | None] = mapped_column(
        String, ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    retrieval_visible: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=sa_text("TRUE"),
    )
    # Extractor family that produced the current chunks. Tied to the
    # content-control fix (#550 / 8535199-sdt).
    extractor_version: Mapped[str | None] = mapped_column(String, nullable=True)
    # ── OCR page ledger (migration 0032) ────────────────────────────────
    # A scan truncated by the OCR page cap must never look complete. These
    # columns are what PARTIAL_OCR reads: pages_in_file vs pages_ocrd, the
    # truncation flag, why OCR never ran, and pages whose OCR output failed
    # the quality floor. NULL for non-PDF sources and rows indexed before
    # the pages ledger existed.
    pages_in_file: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pages_ocrd: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ocr_truncated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("FALSE"),
    )
    ocr_skip_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    ocr_unusable_pages: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=sa_text("0"),
    )


class ProjectFact(Base):
    """project_facts table — see the_fork_schema.sql."""

    __tablename__ = "project_facts"
    __table_args__ = (
        UniqueConstraint("project_id", "key", name="uq_project_facts_project_key"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    key: Mapped[str] = mapped_column(String, nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    source_document: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)
    # Who confirmed the fact and when. NULL means the app saved it by itself
    # and nobody has confirmed it; such a row is never read into a prompt.
    verified_by: Mapped[str | None] = mapped_column(String, nullable=True)
    verified_at: Mapped[str | None] = mapped_column(String, nullable=True)


class Workflow(Base):
    """workflows table — see the_fork_schema.sql."""

    __tablename__ = "workflows"
    __table_args__ = (
        Index("idx_workflows_owner_created", "owner_id", "created_at"),
        Index("idx_workflows_project_created", "project_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    steps: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class Conversation(Base):
    """conversations table — see the_fork_schema.sql."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("idx_conversations_agent_updated", "agent_name", "updated_at"),
        Index("idx_conversations_project_updated", "project_id", "updated_at"),
        # A user's own chats, newest first (app/core/earlier_chats.py). 0044.
        Index("idx_conversations_owner_updated", "owner_id", "updated_at"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    agent_name: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # Who wrote the session. NULL means the row predates owner tracking
    # and stays visible only to the project row owner.
    owner_id: Mapped[str | None] = mapped_column(String, nullable=True)
    title: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


class Message(Base):
    """messages table — see the_fork_schema.sql."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')",
            name="ck_messages_role",
        ),
        Index("idx_messages_conv", "conversation_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    # Provenance record of an assistant answer (JSON): where each figure and
    # cited fact came from. Migration 0023.
    provenance: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Structured citations of an assistant answer (JSON): one entry per cited
    # document, as the answer contract numbered them, then the turn's other
    # Sources rows. A produced document lists its sources from these, not by
    # re-reading the answer text (W2-a). Migration 0038.
    citations: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The documents an assistant answer was made from (JSON text
    # {"ids": [...], "complete": bool}); NULL = not known. Recorded for every
    # answer, never shown and never returned by the messages API: an earlier
    # chat is handed over with the state of the documents behind it
    # (app/core/earlier_chats.py). Migration 0044.
    read_documents: Mapped[str | None] = mapped_column(Text, nullable=True)
    # How the turn that made an assistant answer ended (JSON text
    # {"complete": bool, "ended": text or null}); NULL = not known. Recorded
    # for every page turn, never returned by the messages API. A question has
    # {"channel": name} when nothing may be learned from it. Migration 0047.
    turn_end: Mapped[str | None] = mapped_column(Text, nullable=True)


class DocIndex(Base):
    """doc_index table — per-project text index blob (see the_fork_schema.sql)."""

    __tablename__ = "doc_index"

    project_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    )
    index_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


class DocIndexEntry(Base):
    """doc_index_entries table — one row per document (or skipped file) of a
    project's text index. ``index_json`` on ``doc_index`` is the header only;
    see ``app/core/doc_index.py`` (storage section) for why the entries left
    the blob."""

    __tablename__ = "doc_index_entries"

    project_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    entry_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)

    __table_args__ = (
        Index("idx_doc_index_entries_project", "project_id", "seq"),
    )


class UsageRun(Base):
    """runs table — see the_fork_schema.sql (usage tracker)."""

    __tablename__ = "runs"
    __table_args__ = (Index("idx_runs_user_created", "user_id", "created_at"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    agent_name: Mapped[str | None] = mapped_column(String, nullable=True)
    provider: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class HydrationRun(Base):
    """hydration_runs table — see the_fork_schema.sql."""

    __tablename__ = "hydration_runs"
    __table_args__ = (
        CheckConstraint(
            "scope IN ('project', 'global')",
            name="ck_hydration_runs_scope",
        ),
        Index("idx_hydration_lookup", "scope", "project_id", desc("run_date")),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    run_date: Mapped[str] = mapped_column(String, nullable=False)
    scope: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str | None] = mapped_column(
        String,
        ForeignKey("projects.id", ondelete="SET NULL"),
        nullable=True,
    )
    summary_md: Mapped[str] = mapped_column(Text, nullable=False)
    facts_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    provider: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class RagBudget(Base):
    """rag_budget table — see the_fork_schema.sql."""

    __tablename__ = "rag_budget"

    day: Mapped[str] = mapped_column(String, primary_key=True)
    consumed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class RagChunk(Base):
    """chunks table — RAG vector store (see the_fork_schema.sql).

    ORM omits FK constraints so SQLite test DBs accept arbitrary
    project/doc ids; Alembic applies FK on PostgreSQL deployments.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "doc_id", "chunk_index", name="uq_chunks_project_doc_index"
        ),
        Index("idx_chunks_project", "project_id"),
        Index("idx_chunks_doc", "project_id", "doc_id"),
        Index("idx_chunks_knowledge_layer", "knowledge_layer"),
    )

    chunk_id: Mapped[str] = mapped_column(String, primary_key=True)
    # Nullable: the legacy chunks FK is ON DELETE SET NULL (Alembic 0012), so a
    # chunk survives its workspace's deletion as an orphan rather than being
    # cascade-deleted. Knowledge is decoupled from the project row.
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    doc_id: Mapped[str] = mapped_column(String, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[np.ndarray] = mapped_column(EmbeddingVector(), nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    # Layered RAG (docs/rag-deployment-plan.md). ``knowledge_layer`` is the
    # persisted L1/L2A/L2B/L3 layer of the chunk; distinct from the per-query
    # STEP 0 isolation tag on the Chunk dataclass (own/master_corpus/gk), which
    # the retriever recomputes every search. Nullable so pre-migration rows and
    # the RAG_LAYERED=off path read as unlayered. Values: app/core/rag/layers.py.
    knowledge_layer: Mapped[str | None] = mapped_column(String, nullable=True)
    authority: Mapped[str | None] = mapped_column(String, nullable=True)
    # 1-based page of the source PDF where the chunk's text starts (Alembic
    # 0021). NULL for non-PDF sources and rows indexed before pages existed.
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # OCR provenance (Alembic 0033): True when the chunk's text was captured
    # by OCR rather than the PDF's text layer. Citations carry this so a reader
    # can tell OCR-derived text apart. Defaults false.
    ocr: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=sa_text("FALSE"),
    )
    # NOTE: the hybrid BM25 leg uses a ``text_search`` tsvector column on
    # PostgreSQL — added by Alembic migration 0003 as GENERATED ALWAYS
    # AS STORED, with a GIN index. It is intentionally NOT declared on
    # the ORM model. Reason: a postgresql.TSVECTOR column with a
    # Computed expression breaks SQLite's
    # ``RagChunk.__table__.create(checkfirst=True)`` path (used by the
    # SQLite test/dev fallback to bootstrap a fresh DB), and SQLite's
    # BM25 leg goes through FTS5 anyway (see vector_store._ensure_fts5_sqlite).
    # vector_store._bm25_postgres references the column via raw SQL
    # (``c.text_search @@ plainto_tsquery(...)``), bypassing the ORM.


class AgentFact(Base):
    """agent_facts table — see the_fork_schema.sql.

    Project-less scope is stored as '' (NOT NULL per schema); the public API
    also uses ''.
    """

    __tablename__ = "agent_facts"
    __table_args__ = (
        UniqueConstraint(
            "agent_name", "project_id", "key", name="uq_agent_facts_scope_key"
        ),
        Index("idx_agent_facts_agent_project", "agent_name", "project_id"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    agent_name: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str] = mapped_column(String, nullable=False, default="")
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    key: Mapped[str] = mapped_column(String, nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)
    # Same mark as project_facts: NULL = not verified, never prompt material.
    verified_by: Mapped[str | None] = mapped_column(String, nullable=True)
    verified_at: Mapped[str | None] = mapped_column(String, nullable=True)


class LlmMemory(Base):
    """llm_memory table: the model's own working notes, one JSON document per
    (project, name, owner). Written and read only by the model's memory tools
    (``app.core.llm_memory``); never injected into a prompt by code."""

    __tablename__ = "llm_memory"

    project_id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, primary_key=True)
    #: Whose note: "" is the project's (read on every user's turn);
    #: a user id is that user's own (read on that user's turns only).
    owner: Mapped[str] = mapped_column(
        String, primary_key=True, default="", server_default="")
    #: The whole document as JSON text; a write replaces it.
    data: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    written_at: Mapped[str] = mapped_column(String, nullable=False)
    written_by_turn: Mapped[str] = mapped_column(String, nullable=False, default="")
    #: The owner's mark on this version of the note: "" (not reviewed),
    #: "kept" or "discarded". A discarded note stays in the table and is no
    #: longer handed back by the model's read / list. A write clears it.
    review: Mapped[str] = mapped_column(String, nullable=False, default="")
    reviewed_at: Mapped[str] = mapped_column(String, nullable=False, default="")
    reviewed_by: Mapped[str] = mapped_column(String, nullable=False, default="")


class LlmMemoryReview(Base):
    """llm_memory_review table: every keep / discard the owner made on one of
    the model's notes, with the note's content as it was when decided, so the
    record holds what was kept or thrown away even after a later write."""

    __tablename__ = "llm_memory_review"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    decision: Mapped[str] = mapped_column(String, nullable=False)
    data: Mapped[str] = mapped_column(Text, nullable=False)
    note_written_at: Mapped[str] = mapped_column(String, nullable=False)
    note_written_by_turn: Mapped[str] = mapped_column(String, nullable=False, default="")
    decided_at: Mapped[str] = mapped_column(String, nullable=False)
    decided_by: Mapped[str] = mapped_column(String, nullable=False, default="")
    #: Whose note it was when decided (``LlmMemory.owner``): a Keep makes a
    #: user's note the project's, and this says whose it had been.
    note_owner: Mapped[str] = mapped_column(
        String, nullable=False, default="", server_default="")


class Confirmation(Base):
    """confirmations table: something prepared for a user and not done until
    they press the button on its card (app/core/confirm.py). What the card
    holds (``payload``, ``card``, ``file``) is cleared as soon as it is over.
    Migration 0047."""

    __tablename__ = "confirmations"
    __table_args__ = (Index("idx_confirmations_chat", "conversation_id"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[str | None] = mapped_column(Text, nullable=True)
    card: Mapped[str | None] = mapped_column(Text, nullable=True)
    version: Mapped[str] = mapped_column(String, nullable=False)
    #: waiting | working | done | failed | cancelled | expired
    state: Mapped[str] = mapped_column(String, nullable=False)
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    counts: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Path in the document byte store, while the card waits or works.
    file: Mapped[str | None] = mapped_column(String, nullable=True)
    worker: Mapped[str | None] = mapped_column(String, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    beat_at: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    expires_at: Mapped[str] = mapped_column(String, nullable=False)


class TimedAction(Base):
    """timed_actions table: a question a user asked to be put again at set
    times (app/core/timed_actions.py). Times are UTC text; ``first_local`` is
    the user's own clock in ``time_zone``. Migration 0047."""

    __tablename__ = "timed_actions"
    __table_args__ = (Index("idx_timed_actions_due", "state", "next_run_at"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    #: The id the page uses (projects.ui_project_id), so no foreign key.
    project_id: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    first_local: Mapped[str] = mapped_column(String, nullable=False)
    #: An RFC 5545 recurrence rule; "" runs once.
    repeat_rule: Mapped[str] = mapped_column(String, nullable=False, default="")
    time_zone: Mapped[str] = mapped_column(String, nullable=False)
    #: on | paused | stopped | done
    state: Mapped[str] = mapped_column(String, nullable=False)
    reason: Mapped[str | None] = mapped_column(String, nullable=True)
    next_run_at: Mapped[str | None] = mapped_column(String, nullable=True)
    #: Where each result also goes, as the user agreed to it: a JSON list of
    #: {kind, target, shown}. Migration 0050.
    deliver_to: Mapped[str] = mapped_column(Text, nullable=False, default="[]", server_default="[]")
    #: Failed runs in a row.
    failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


class TimedActionRun(Base):
    """timed_action_runs table: one row for each time an item was due, or was
    run by hand. The unique (item, due time) makes a double run impossible.
    Migration 0047."""

    __tablename__ = "timed_action_runs"
    __table_args__ = (
        UniqueConstraint("action_id", "due_at", name="uq_timed_action_runs_due"),
        Index("idx_timed_action_runs_state", "state", "due_at"),
        Index("idx_timed_action_runs_chat", "conversation_id"),
    )

    id: Mapped[str] = mapped_column(String, primary_key=True)
    action_id: Mapped[str] = mapped_column(
        String, ForeignKey("timed_actions.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    due_at: Mapped[str] = mapped_column(String, nullable=False)
    #: Not started before this; NULL = at once.
    not_before: Mapped[str | None] = mapped_column(String, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    ended_at: Mapped[str | None] = mapped_column(String, nullable=True)
    #: waiting | running | done | needs_you | failed | skipped | missed | stopped
    state: Mapped[str] = mapped_column(String, nullable=False)
    reason: Mapped[str | None] = mapped_column(String, nullable=True)
    #: Goes up at every start; ``failed_tries`` only when a try failed.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_tries: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    worker: Mapped[str | None] = mapped_column(String, nullable=True)
    beat_at: Mapped[str | None] = mapped_column(String, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    message_id: Mapped[str | None] = mapped_column(String, nullable=True)
    seen_at: Mapped[str | None] = mapped_column(String, nullable=True)


class Delivery(Base):
    """deliveries table: what was sent off the platform for a user, or is
    agreed and waits (app/core/deliveries.py). Ids, counts and a state, never
    contents. Migration 0048."""

    __tablename__ = "deliveries"
    __table_args__ = (Index("idx_deliveries_state", "state", "kind"), Index("idx_deliveries_chat", "conversation_id"))

    id: Mapped[str] = mapped_column(String, primary_key=True)
    #: Unique, so one thing agreed is one row whoever writes it.
    key: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    user_id: Mapped[str] = mapped_column(
        String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    message_id: Mapped[str | None] = mapped_column(String, nullable=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    target: Mapped[str] = mapped_column(String, nullable=False)
    #: "" is the whole; its parts are "1", "2", ...
    part: Mapped[str] = mapped_column(String, nullable=False, default="")
    #: waiting | writing | sent | delivered | read | failed | unknown
    state: Mapped[str] = mapped_column(String, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    worker: Mapped[str | None] = mapped_column(String, nullable=True)
    beat_at: Mapped[str | None] = mapped_column(String, nullable=True)
    outside_id: Mapped[str | None] = mapped_column(String, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String, nullable=True)
    counts: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: When its chat was cleared or deleted while it had this row: nothing is started for it from then on.
    gone_at: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


class WhatsAppLink(Base):
    """whatsapp_links table: the one phone a user has connected, or is
    connecting (app/core/whatsapp). A new connection is a new row. Migration 0049."""

    __tablename__ = "whatsapp_links"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True)
    #: pending | claimed | active | suspended
    state: Mapped[str] = mapped_column(String, nullable=False)
    code_hash: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    code_expires_at: Mapped[str | None] = mapped_column(String, nullable=True)
    #: Meta's id of the person, never the phone number.
    wa_user_id: Mapped[str | None] = mapped_column(String, nullable=True, unique=True)
    phone_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    shown_tail: Mapped[str | None] = mapped_column(String, nullable=True)
    #: ``users.password_fingerprint`` when the phone was connected.
    password_mark: Mapped[str] = mapped_column(String, nullable=False)
    #: The zone of the browser it was connected in; "" when not known.
    time_zone: Mapped[str] = mapped_column(String, nullable=False, default="", server_default="")
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    last_inbound_at: Mapped[str | None] = mapped_column(String, nullable=True)
    #: The process that answers this user now, and until when it holds that.
    turn_owner: Mapped[str | None] = mapped_column(String, nullable=True)
    turn_lease_until: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class WhatsAppProject(Base):
    """whatsapp_projects table: the projects whose content may go over
    WhatsApp. No row: it may not. Migration 0049."""

    __tablename__ = "whatsapp_projects"

    project_id: Mapped[str] = mapped_column(String, ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    allowed_by: Mapped[str] = mapped_column(String, nullable=False)
    allowed_at: Mapped[str] = mapped_column(String, nullable=False)


class WhatsAppInbound(Base):
    """whatsapp_inbound table: one row for each message that came in, by
    Meta's id of it, hashed with a key. The words are cleared once they are stored in the chat;
    those of an unknown sender are never kept. Migration 0049."""

    __tablename__ = "whatsapp_inbound"
    __table_args__ = (Index("idx_whatsapp_inbound_open", "state", "received_at"),)

    message_id: Mapped[str] = mapped_column(String, primary_key=True)
    link_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("whatsapp_links.id", ondelete="CASCADE"), nullable=True, index=True)
    #: Where it is asked: the project and the chat the phone was in when it came.
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(String, nullable=True)
    #: text | button | connect | stranger | other
    kind: Mapped[str] = mapped_column(String, nullable=False)
    body_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Where the one fixed reply goes; cleared once it went or was refused.
    reply_to_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    received_at: Mapped[str] = mapped_column(String, nullable=False)
    #: By Meta's clock: a message can come days after it was sent.
    sent_at: Mapped[str] = mapped_column(String, nullable=False)
    #: new | held | running | interrupted | done
    state: Mapped[str] = mapped_column(String, nullable=False)
    #: The stored question.
    said_id: Mapped[str | None] = mapped_column(String, nullable=True)


class WhatsAppStranger(Base):
    """whatsapp_strangers table: that an unknown sender got the fixed reply on
    a day. Meta's id, hashed with a key, and nothing else. Migration 0049."""

    __tablename__ = "whatsapp_strangers"

    sender_hash: Mapped[str] = mapped_column(String, primary_key=True)
    replied_on: Mapped[str] = mapped_column(String, nullable=False, index=True)


class SiteLog(Base):
    """site_logs table: a project whose site log takes messages over WhatsApp
    (app/core/whatsapp/site_log.py). No row: it takes none. Migration 0051."""

    __tablename__ = "site_logs"

    project_id: Mapped[str] = mapped_column(String, ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True)
    #: The code in the project's link: its keyed hash to find it by, and
    #: itself, encrypted, to show the link again.
    code_hash: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    code_enc: Mapped[str] = mapped_column(Text, nullable=False)
    opened_by: Mapped[str] = mapped_column(String, nullable=False)
    opened_at: Mapped[str] = mapped_column(String, nullable=False)


class SiteSender(Base):
    """site_senders table: a phone that writes, or wrote, to a project's site
    log. It needs no account. Migration 0051."""

    __tablename__ = "site_senders"
    __table_args__ = (UniqueConstraint("project_id", "wa_user_id", name="uq_site_senders_project_person"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(
        String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    #: Meta's id of the person.
    wa_user_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    name_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    phone_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    shown_tail: Mapped[str | None] = mapped_column(String, nullable=True)
    #: active | left | blocked. A person is active in one project at a time.
    state: Mapped[str] = mapped_column(String, nullable=False)
    #: When the phone sent the message that brought it in, and the one after
    #: which it wrote here no more. A message that comes late is placed by
    #: when it was sent: it belongs to the log its phone wrote to then.
    joined_at: Mapped[str] = mapped_column(String, nullable=False)
    left_at: Mapped[str | None] = mapped_column(String, nullable=True)
    #: The day this phone was told that no more of it is logged that day.
    told_full_on: Mapped[str | None] = mapped_column(String, nullable=True)


class SiteEntry(Base):
    """site_entries table: one message a person on site sent to a project's
    site log, encrypted, as they wrote it. Migration 0051."""

    __tablename__ = "site_entries"
    __table_args__ = (Index("idx_site_entries_project", "project_id", "received_at"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(String, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    sender_id: Mapped[str] = mapped_column(String, ForeignKey("site_senders.id", ondelete="CASCADE"), nullable=False)
    #: Meta's id of the message: the same one never makes two entries.
    message_id: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    body_enc: Mapped[str] = mapped_column(Text, nullable=False)
    sent_at: Mapped[str] = mapped_column(String, nullable=False)
    received_at: Mapped[str] = mapped_column(String, nullable=False)


class IngestionJob(Base):
    """ingestion_jobs table — tracks async document ingestion status.

    Written by the upload endpoint and updated by the arq worker.
    """

    __tablename__ = "ingestion_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    project_id: Mapped[str] = mapped_column(String, nullable=False)
    document_id: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(
        String, nullable=False, default="pending"
    )
    chunks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class AuditEvent(Base):
    """audit_events — where an audit entry goes when the audit file cannot
    take it (app.core.audit): the entry is kept, never dropped."""

    __tablename__ = "audit_events"
    __table_args__ = (Index("idx_audit_events_project_ts", "project_id", "ts"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    event: Mapped[str] = mapped_column(String, nullable=False)
    project_id: Mapped[str | None] = mapped_column(String, nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
