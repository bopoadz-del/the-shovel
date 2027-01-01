-- The Fork unified PostgreSQL schema (reverse-engineered from SQLite stores).
-- Source modules: users, projects, workflows, agent_memory, doc_index,
-- usage_tracker, hydration_store, rag/budget, rag/vector_store.
-- Embedding dimension: the live prod table is the NAMESPACED chunks_v2, whose
-- width follows the resolved embedder — the default BAAI/bge-small-en-v1.5 is
-- 384-dim (embeddings.py EMBEDDING_DIM). The legacy `chunks` table below is the
-- retired 256-dim model2vec store (models.py EMBEDDING_DIM), kept for history.

CREATE EXTENSION IF NOT EXISTS vector;

-- ── users (app/core/users.py) ───────────────────────────────────────────────

CREATE TABLE users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT,
    salt          TEXT,
    display_name  TEXT,
    role          TEXT NOT NULL DEFAULT 'user'
                  CHECK (role IN ('user', 'admin')),
    created_at    TEXT NOT NULL,
    pw_version    INTEGER NOT NULL DEFAULT 0
);

INSERT INTO users (id, email, password_hash, salt, display_name, role, created_at)
VALUES (
    'system',
    'system@local',
    NULL,
    NULL,
    'System',
    'admin',
    to_char(timezone('utc', now()), 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')
)
ON CONFLICT (id) DO NOTHING;

-- ── projects (app/core/projects.py) ─────────────────────────────────────────

CREATE TABLE projects (
    id               TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    client           TEXT,
    status           TEXT NOT NULL DEFAULT 'active',
    aconex_connected BOOLEAN NOT NULL DEFAULT FALSE,
    user_id          TEXT NOT NULL DEFAULT 'system'
                     REFERENCES users (id) ON DELETE RESTRICT,
    created_at       TEXT NOT NULL
);

CREATE INDEX idx_projects_user_created ON projects (user_id, created_at DESC);

-- ── documents (app/core/projects.py) ──────────────────────────────────────

CREATE TABLE documents (
    id             TEXT PRIMARY KEY,
    project_id     TEXT NOT NULL
                   REFERENCES projects (id) ON DELETE CASCADE,
    original_name  TEXT NOT NULL,
    stored_as      TEXT,
    file_path      TEXT,
    doc_type       TEXT NOT NULL DEFAULT 'document',
    doc_role       TEXT NOT NULL DEFAULT 'other'
                   CHECK (doc_role IN (
                       'baseline_schedule', 'daily_report', 'weekly_report', 'other',
                       'contract', 'draft', 'tender', 'award', 'reporting', 'design',
                       'contractor_submittal'
                   )),
    size           INTEGER NOT NULL DEFAULT 0,
    uploaded_at    TEXT NOT NULL,
    content_sha256 TEXT,
    metadata       JSONB
);

CREATE INDEX idx_documents_project_uploaded ON documents (project_id, uploaded_at);
CREATE INDEX idx_documents_project_sha ON documents (project_id, content_sha256);

-- ── project_facts (app/core/projects.py) ────────────────────────────────────

CREATE TABLE project_facts (
    id              TEXT PRIMARY KEY,
    project_id      TEXT NOT NULL
                    REFERENCES projects (id) ON DELETE CASCADE,
    key             TEXT NOT NULL,
    value           TEXT NOT NULL,
    source_document TEXT,
    confidence      DOUBLE PRECISION,
    updated_at      TEXT NOT NULL,
    verified_by     TEXT,
    verified_at     TEXT,
    UNIQUE (project_id, key)
);

CREATE INDEX idx_project_facts_project_key ON project_facts (project_id, key);

-- ── workflows (app/core/workflows.py) ───────────────────────────────────────

CREATE TABLE workflows (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    project_id TEXT REFERENCES projects (id) ON DELETE SET NULL,
    owner_id   TEXT REFERENCES users (id) ON DELETE SET NULL,
    steps      JSONB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX idx_workflows_owner_created ON workflows (owner_id, created_at DESC);
CREATE INDEX idx_workflows_project_created ON workflows (project_id, created_at DESC);

-- ── agent memory (app/core/agent_memory.py) ─────────────────────────────────

CREATE TABLE conversations (
    id         TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    project_id TEXT,
    owner_id   TEXT,
    title      TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_conversations_agent_updated ON conversations (agent_name, updated_at DESC);
CREATE INDEX idx_conversations_project_updated ON conversations (project_id, updated_at DESC);
CREATE INDEX idx_conversations_owner_updated ON conversations (owner_id, updated_at DESC);

CREATE TABLE messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL
                    REFERENCES conversations (id) ON DELETE CASCADE,
    role            TEXT NOT NULL
                    CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    provenance      TEXT,
    citations       TEXT,
    read_documents  TEXT,
    turn_end        TEXT
);

CREATE INDEX idx_messages_conv ON messages (conversation_id, created_at);

CREATE TABLE agent_facts (
    id              TEXT PRIMARY KEY,
    agent_name      TEXT NOT NULL,
    project_id      TEXT NOT NULL DEFAULT '',
    conversation_id TEXT,
    key             TEXT NOT NULL,
    value           TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    verified_by     TEXT,
    verified_at     TEXT,
    UNIQUE (agent_name, project_id, key)
);

CREATE INDEX idx_agent_facts_agent_project ON agent_facts (agent_name, project_id);

-- ── doc_index (app/core/doc_index.py) ───────────────────────────────────────

CREATE TABLE doc_index (
    project_id TEXT PRIMARY KEY
               REFERENCES projects (id) ON DELETE CASCADE,
    index_json JSONB NOT NULL,   -- header only: project_id, built_at (0018)
    updated_at TEXT NOT NULL
);

-- One row per document / skipped entry of a project's index (alembic 0018).
-- The entries left the doc_index blob so a single-document update moves one
-- row instead of rewriting the whole project (48 MB, live 2026-10-03).
CREATE TABLE doc_index_entries (
    project_id  TEXT NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    kind        TEXT NOT NULL,          -- 'document' | 'skipped'
    seq         INTEGER NOT NULL DEFAULT 0,
    entry_json  JSONB NOT NULL,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (project_id, document_id)
);
CREATE INDEX idx_doc_index_entries_project ON doc_index_entries (project_id, seq);

-- ── usage tracker (app/core/usage_tracker.py) ───────────────────────────────

CREATE TABLE runs (
    id                 TEXT PRIMARY KEY,
    user_id            TEXT,
    agent_name         TEXT,
    provider           TEXT,
    model              TEXT,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    total_tokens       INTEGER,
    estimated_cost_usd DOUBLE PRECISION,
    created_at         TEXT NOT NULL
);

CREATE INDEX idx_runs_user_created ON runs (user_id, created_at);

-- ── hydration store (app/core/hydration_store.py) ───────────────────────────

CREATE TABLE hydration_runs (
    id          TEXT PRIMARY KEY,
    run_date    TEXT NOT NULL,
    scope       TEXT NOT NULL CHECK (scope IN ('project', 'global')),
    project_id  TEXT REFERENCES projects (id) ON DELETE SET NULL,
    summary_md  TEXT NOT NULL,
    facts_json  JSONB NOT NULL,
    provider    TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE INDEX idx_hydration_lookup ON hydration_runs (scope, project_id, run_date DESC);

-- ── RAG daily budget (app/core/rag/budget.py) ────────────────────────────────

CREATE TABLE rag_budget (
    day      TEXT PRIMARY KEY,
    consumed INTEGER NOT NULL DEFAULT 0
);

-- ── RAG vector store (app/core/rag/vector_store.py) ─────────────────────────
-- LEGACY, retired in place: the original 256-dim model2vec `chunks` table.
-- Production reads/writes the namespaced chunks_v2 table instead, whose
-- embedding width follows the resolved embedder (384 for the default
-- BAAI/bge-small-en-v1.5), not this fixed vector(256).

CREATE TABLE chunks (
    chunk_id    TEXT PRIMARY KEY,
    -- Decoupled from the workspace row: ON DELETE SET NULL (not CASCADE) so
    -- deleting a project orphans its chunks rather than destroying the RAG.
    -- (Prod writes to the namespaced chunks_v2 table, which has no FK at all.)
    project_id  TEXT
                REFERENCES projects (id) ON DELETE SET NULL,
    doc_id      TEXT NOT NULL
                REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    text_search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    embedding   vector(256) NOT NULL,
    created_at  TEXT NOT NULL,
    knowledge_layer TEXT,
    authority       TEXT,
    page            INTEGER,
    ocr             BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (project_id, doc_id, chunk_index)
);

CREATE INDEX idx_chunks_project ON chunks (project_id);
CREATE INDEX idx_chunks_doc ON chunks (project_id, doc_id);
CREATE INDEX idx_chunks_knowledge_layer ON chunks (knowledge_layer);
-- Keep the embedding in the heap row: an exact distance over a project's rows
-- must not walk the TOAST index per row (alembic 0023).
ALTER TABLE chunks ALTER COLUMN embedding SET STORAGE MAIN;
-- Keep the tsvector in the heap row too, so BM25 ranking reads no TOAST: an
-- ordinary chunk row stays whole below 4080 bytes (alembic 0026).
ALTER TABLE chunks SET (toast_tuple_target = 4080);
ALTER TABLE chunks ALTER COLUMN text_search SET STORAGE MAIN;
CREATE INDEX idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_fts_gin ON chunks USING GIN (text_search);

-- ── the confirm step and timed actions (alembic 0046) ───────────────────────

CREATE TABLE confirmations (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    project_id      TEXT,
    conversation_id TEXT,
    kind            TEXT NOT NULL,
    payload         TEXT,
    card            TEXT,
    version         TEXT NOT NULL,
    state           TEXT NOT NULL,
    result          TEXT,
    counts          TEXT,
    file            TEXT,
    worker          TEXT,
    started_at      TEXT,
    beat_at         TEXT,
    created_at      TEXT NOT NULL,
    expires_at      TEXT NOT NULL
);

CREATE INDEX ix_confirmations_user_id ON confirmations (user_id);
CREATE INDEX idx_confirmations_chat ON confirmations (conversation_id);

CREATE TABLE timed_actions (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    project_id  TEXT NOT NULL,
    title       TEXT NOT NULL,
    question    TEXT NOT NULL,
    first_local TEXT NOT NULL,
    repeat_rule TEXT NOT NULL DEFAULT '',
    time_zone   TEXT NOT NULL,
    state       TEXT NOT NULL,
    reason      TEXT,
    next_run_at TEXT,
    failures    INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    deliver_to  TEXT NOT NULL DEFAULT '[]'  -- alembic 0050
);

CREATE INDEX ix_timed_actions_user_id ON timed_actions (user_id);
CREATE INDEX idx_timed_actions_due ON timed_actions (state, next_run_at);

CREATE TABLE timed_action_runs (
    id              TEXT PRIMARY KEY,
    action_id       TEXT NOT NULL REFERENCES timed_actions (id) ON DELETE CASCADE,
    user_id         TEXT NOT NULL,
    due_at          TEXT NOT NULL,
    not_before      TEXT,
    started_at      TEXT,
    ended_at        TEXT,
    state           TEXT NOT NULL,
    reason          TEXT,
    attempt         INTEGER NOT NULL DEFAULT 0,
    failed_tries    INTEGER NOT NULL DEFAULT 0,
    worker          TEXT,
    beat_at         TEXT,
    conversation_id TEXT,
    message_id      TEXT,
    seen_at         TEXT,
    CONSTRAINT uq_timed_action_runs_due UNIQUE (action_id, due_at)
);

CREATE INDEX ix_timed_action_runs_user_id ON timed_action_runs (user_id);
CREATE INDEX idx_timed_action_runs_state ON timed_action_runs (state, due_at);
CREATE INDEX idx_timed_action_runs_chat ON timed_action_runs (conversation_id);

-- ── what was sent off the platform (alembic 0048) ───────────────────────────

CREATE TABLE deliveries (
    id              TEXT PRIMARY KEY,
    key             TEXT NOT NULL UNIQUE,
    user_id         TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    project_id      TEXT,
    conversation_id TEXT,
    message_id      TEXT,
    kind            TEXT NOT NULL,
    target          TEXT NOT NULL,
    part            TEXT NOT NULL,
    state           TEXT NOT NULL,
    attempt         INTEGER NOT NULL DEFAULT 1,
    worker          TEXT,
    beat_at         TEXT,
    outside_id      TEXT,
    error_code      TEXT,
    counts          TEXT,
    gone_at         TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX ix_deliveries_user_id ON deliveries (user_id);
CREATE INDEX idx_deliveries_state ON deliveries (state, kind);
CREATE INDEX idx_deliveries_chat ON deliveries (conversation_id);

-- ── WhatsApp (alembic 0049) ─────────────────────────────────────────────────

CREATE TABLE whatsapp_links (
    id                   TEXT PRIMARY KEY,
    user_id              TEXT NOT NULL UNIQUE REFERENCES users (id) ON DELETE CASCADE,
    state                TEXT NOT NULL,
    code_hash            TEXT,
    code_expires_at      TEXT,
    wa_user_id           TEXT UNIQUE,
    phone_enc            TEXT,
    shown_tail           TEXT,
    password_mark        TEXT NOT NULL,
    time_zone            TEXT NOT NULL DEFAULT '',
    project_id           TEXT,
    conversation_id      TEXT,
    last_inbound_at      TEXT,
    turn_owner           TEXT,
    turn_lease_until     TEXT,
    created_at           TEXT NOT NULL
);

CREATE INDEX ix_whatsapp_links_code_hash ON whatsapp_links (code_hash);

CREATE TABLE whatsapp_projects (
    project_id TEXT PRIMARY KEY REFERENCES projects (id) ON DELETE CASCADE,
    allowed_by TEXT NOT NULL,
    allowed_at TEXT NOT NULL
);

CREATE TABLE whatsapp_inbound (
    message_id      TEXT PRIMARY KEY,
    link_id         TEXT REFERENCES whatsapp_links (id) ON DELETE CASCADE,
    project_id      TEXT,
    conversation_id TEXT,
    kind            TEXT NOT NULL,
    body_enc        TEXT,
    reply_to_enc    TEXT,
    received_at     TEXT NOT NULL,
    sent_at         TEXT NOT NULL,
    state           TEXT NOT NULL,
    said_id         TEXT
);

CREATE INDEX ix_whatsapp_inbound_link_id ON whatsapp_inbound (link_id);
CREATE INDEX idx_whatsapp_inbound_open ON whatsapp_inbound (state, received_at);

CREATE TABLE whatsapp_strangers (
    sender_hash TEXT PRIMARY KEY,
    replied_on  TEXT NOT NULL
);

CREATE INDEX ix_whatsapp_strangers_replied_on ON whatsapp_strangers (replied_on);

-- A project's site log (app/core/whatsapp/site_log.py). Migration 0051.
CREATE TABLE site_logs (
    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    code_hash  TEXT NOT NULL UNIQUE,
    code_enc   TEXT NOT NULL,
    opened_by  TEXT NOT NULL,
    opened_at  TEXT NOT NULL
);

CREATE TABLE site_senders (
    id           TEXT PRIMARY KEY,
    project_id   TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    wa_user_id   TEXT NOT NULL,
    name_enc     TEXT,
    phone_enc    TEXT,
    shown_tail   TEXT,
    state        TEXT NOT NULL,
    joined_at    TEXT NOT NULL,
    left_at      TEXT,
    told_full_on TEXT,
    CONSTRAINT uq_site_senders_project_person UNIQUE (project_id, wa_user_id)
);

CREATE INDEX ix_site_senders_project_id ON site_senders (project_id);
CREATE INDEX ix_site_senders_wa_user_id ON site_senders (wa_user_id);

CREATE TABLE site_entries (
    id          TEXT PRIMARY KEY,
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    sender_id   TEXT NOT NULL REFERENCES site_senders(id) ON DELETE CASCADE,
    message_id  TEXT NOT NULL UNIQUE,
    body_enc    TEXT NOT NULL,
    sent_at     TEXT NOT NULL,
    received_at TEXT NOT NULL
);

CREATE INDEX idx_site_entries_project ON site_entries (project_id, received_at);
