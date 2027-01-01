"""Agent memory — persistent conversations, messages, and durable agent facts.

Phase C4 — Stream C: persistent agent memory.

SQLAlchemy-backed via app.core.db — unified The Fork schema.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import delete, or_, select, update

from app.core import turn_facts
from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import AgentFact, Conversation, Message

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_initialized = False
# Tracks WHICH database the schema was created in. `_initialized` alone is a
# global boolean, but the database is per-DATA_DIR / per-DATABASE_URL: after
# init runs against one database, `_ensure_db` short-circuits for every other
# one, so a later switch silently gets NO schema ("no such table: projects").
# Sibling stores (doc_index, hydration_store, rag.budget) already track the
# URL; these did not. Found via an order-dependent test failure, but the bug
# is real wherever the database can change after first use.
_initialized_for_url: str | None = None

# Monotonic insertion counter so rows created within the same system-clock
# tick still have a deterministic lexicographic order.
_NOW_LOCK = threading.Lock()
_NOW_COUNTER = 0


def _now() -> str:
    """ISO-8601 timestamp with a monotonic counter so consecutive inserts
    sort deterministically (fixes message-order flakiness in tests)."""
    global _NOW_COUNTER
    with _NOW_LOCK:
        _NOW_COUNTER += 1
        counter = _NOW_COUNTER
    ns = time.time_ns()
    dt = datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns % 1_000_000_000:09d}-{counter:010d}+00:00"


def _ensure_sqlite_parent_dir() -> None:
    url = get_database_url()
    if url.startswith("sqlite:///"):
        parent = os.path.dirname(url[len("sqlite:///") :])
        if parent:
            os.makedirs(parent, exist_ok=True)


def _project_id_to_db(project_id: Optional[str]) -> Optional[str]:
    """Map API project_id ('' or None) to NULL in the DB."""
    if project_id is None or project_id == "":
        return None
    return project_id


def _fact_project_id_to_db(project_id: Optional[str]) -> str:
    """Agent facts use '' for project-less scope (schema NOT NULL DEFAULT '')."""
    if project_id is None or project_id == "":
        return ""
    return project_id


def _fact_project_id_from_db(project_id: Optional[str]) -> str:
    """Map DB NULL/'' back to '' for agent-fact API compatibility."""
    return project_id if project_id else ""


# Same cap the first user message uses when it stamps a title.
SESSION_TITLE_MAX = 80
_MARKUP = re.compile(r"<[^>]*>")


class SessionTitleError(ValueError):
    """A rename the server will not store. ``code`` is empty, long, or HTML."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _conversation_as_dict(conversation: Conversation) -> Dict[str, Any]:
    return {
        "id": conversation.id,
        "agent_name": conversation.agent_name,
        "project_id": conversation.project_id,
        "owner_id": conversation.owner_id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
    }


def _message_as_dict(message: Message) -> Dict[str, Any]:
    return {
        "id": message.id,
        "conversation_id": message.conversation_id,
        "role": message.role,
        "content": message.content,
        "created_at": message.created_at,
        "provenance": (json.loads(message.provenance) if getattr(message, "provenance", None) else None),
        "citations": (json.loads(message.citations) if getattr(message, "citations", None) else None),
    }


def _agent_fact_as_dict(fact: AgentFact) -> Dict[str, Any]:
    return {
        "id": fact.id,
        "agent_name": fact.agent_name,
        "project_id": _fact_project_id_from_db(fact.project_id),
        "conversation_id": fact.conversation_id,
        "key": fact.key,
        "value": fact.value,
        "updated_at": fact.updated_at,
        "verified": bool(fact.verified_by),
        "verified_by": fact.verified_by,
        "verified_at": fact.verified_at,
    }


def init_db() -> None:
    """Create the schema if absent. Idempotent — safe to call on every startup.

    Cheap-idempotent: once created for the current database URL, repeated
    calls are a true no-op and never re-issue DDL. App startup calls this
    unconditionally on every boot (once per TestClient in the test suite);
    without this early-exit guard, DDL could re-run concurrently with a
    background task reading these tables and deadlock Postgres.
    """
    global _initialized, _initialized_for_url
    if _initialized and _initialized_for_url == get_database_url():
        return
    with _lock:
        # The URL this run initialises: read once, so a DATA_DIR change mid-way
        # cannot mark another database initialised.
        url = get_database_url()
        if _initialized and _initialized_for_url == url:
            return
        _ensure_sqlite_parent_dir()
        Conversation.__table__.create(bind=engine, checkfirst=True)
        Message.__table__.create(bind=engine, checkfirst=True)
        AgentFact.__table__.create(bind=engine, checkfirst=True)
        _patch_conversation_columns(url)
        _initialized = True
        _initialized_for_url = url


def _patch_conversation_columns(url: str) -> None:
    """SQLite databases created before owner tracking. Postgres uses Alembic."""
    if not url.startswith("sqlite"):
        return
    from sqlalchemy import text as sqla_text

    with engine.connect() as conn:
        cols = {row[1] for row in conn.execute(sqla_text("PRAGMA table_info(conversations)"))}
        if cols and "owner_id" not in cols:
            conn.execute(sqla_text("ALTER TABLE conversations ADD COLUMN owner_id TEXT"))
            conn.commit()
        cols = {row[1] for row in conn.execute(sqla_text("PRAGMA table_info(messages)"))}
        if cols and "citations" not in cols:
            conn.execute(sqla_text("ALTER TABLE messages ADD COLUMN citations TEXT"))
            conn.commit()
        if cols and "read_documents" not in cols:  # Alembic 0044
            conn.execute(sqla_text("ALTER TABLE messages ADD COLUMN read_documents TEXT"))
            conn.commit()
        if cols and "turn_end" not in cols:  # Alembic 0047
            conn.execute(sqla_text("ALTER TABLE messages ADD COLUMN turn_end TEXT"))
            conn.commit()
        cols = {row[1] for row in conn.execute(sqla_text("PRAGMA table_info(conversations)"))}
        if {"owner_id", "updated_at"} <= cols:
            conn.execute(sqla_text(
                "CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated "
                "ON conversations (owner_id, updated_at)"))
            conn.commit()
        cols = {row[1] for row in conn.execute(sqla_text("PRAGMA table_info(agent_facts)"))}
        for column in ("verified_by", "verified_at"):  # Alembic 0040
            if cols and column not in cols:
                conn.execute(sqla_text(f"ALTER TABLE agent_facts ADD COLUMN {column} TEXT"))
                conn.commit()


def _ensure_db() -> None:
    if not _initialized or _initialized_for_url != get_database_url():
        init_db()


# ── conversations ────────────────────────────────────────────────────────────

def get_or_create_conversation(
    conversation_id: str,
    agent_name: str,
    project_id: Optional[str] = None,
    owner_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the existing conversation row or create it with the given id. Idempotent.

    A NULL ``project_id`` or ``owner_id`` is filled when the caller now knows
    one. A value already stored is never overwritten.
    """
    _ensure_db()
    db_project_id = _project_id_to_db(project_id)
    db_owner_id = owner_id or None
    with SessionLocal() as session:
        conversation = session.get(Conversation, conversation_id)
        if conversation is not None:
            needs_project = conversation.project_id is None and db_project_id is not None
            needs_owner = conversation.owner_id is None and db_owner_id is not None
            if not needs_project and not needs_owner:
                return _conversation_as_dict(conversation)

    now = _now()
    with _lock:
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                session.add(
                    Conversation(
                        id=conversation_id,
                        agent_name=agent_name,
                        project_id=db_project_id,
                        owner_id=db_owner_id,
                        title=None,
                        created_at=now,
                        updated_at=now,
                    )
                )
                session.commit()
                return _conversation_as_dict(
                    session.get(Conversation, conversation_id)  # type: ignore[arg-type]
                )
            if conversation.project_id is None and db_project_id is not None:
                session.execute(
                    update(Conversation)
                    .where(
                        Conversation.id == conversation_id,
                        Conversation.project_id.is_(None),
                    )
                    .values(project_id=db_project_id, updated_at=now)
                )
            if conversation.owner_id is None and db_owner_id is not None:
                session.execute(
                    update(Conversation)
                    .where(
                        Conversation.id == conversation_id,
                        Conversation.owner_id.is_(None),
                    )
                    .values(owner_id=db_owner_id, updated_at=now)
                )
            session.commit()
            session.refresh(conversation)
            return _conversation_as_dict(conversation)


def get_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    """Return the conversation row for the given id, or None if it does not exist."""
    _ensure_db()
    with SessionLocal() as session:
        conversation = session.get(Conversation, conversation_id)
    return _conversation_as_dict(conversation) if conversation else None


def list_conversations(
    agent_name: Optional[str] = None,
    project_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    _ensure_db()
    with SessionLocal() as session:
        stmt = select(Conversation).order_by(Conversation.updated_at.desc())
        if agent_name is not None:
            stmt = stmt.where(Conversation.agent_name == agent_name)
        if project_id is not None:
            stmt = stmt.where(
                Conversation.project_id == _project_id_to_db(project_id)
            )
        rows = session.scalars(stmt).all()
    return [_conversation_as_dict(c) for c in rows]


def session_visible_to(
    conversation: Dict[str, Any],
    user_id: Optional[str],
    project_owner_id: Optional[str],
) -> bool:
    """A session belongs to the user who wrote it.

    Rows that predate owner tracking have a NULL ``owner_id``. Those stay
    with the project row owner, because there is no record of the writer.
    """
    if not user_id:
        return False
    owner = conversation.get("owner_id")
    if owner:
        return owner == user_id
    return bool(project_owner_id) and project_owner_id == user_id


def workspace_id_binds(conversation_id: str, project_id: str) -> bool:
    """True when a ``ws-`` id names this project and not a longer neighbour id."""
    if not conversation_id or not project_id:
        return False
    legacy = f"ws-{project_id}"
    return conversation_id == legacy or conversation_id.startswith(f"{legacy}-")


def new_workspace_chat_id(ui_project_id: str) -> str:
    """The id of a new chat of this project, for code that opens one: the
    page's own shape, ``ws-{project}-{digits}``. The digits are the time in
    milliseconds and six random ones, so two chats opened in the same
    millisecond are two. No hyphen in them: whoever reads the project out of
    the id takes one ``-{suffix}`` off its end."""
    return f"ws-{ui_project_id}-{time.time_ns() // 1_000_000}{secrets.randbelow(1_000_000):06d}"


def project_conversation_ids(project_id: str) -> List[str]:
    """Every user's chats on the project: the rows that name it, and the older
    rows that name no project but whose ``ws-`` id is this project's and not a
    longer-named neighbour's."""
    from app.core.models import Project

    _ensure_db()
    with SessionLocal() as session:
        named = session.scalars(
            select(Conversation.id).where(Conversation.project_id == project_id)).all()
        unnamed = session.scalars(select(Conversation.id).where(
            Conversation.project_id.is_(None),
            Conversation.id.like(f"ws-{_like_literal(project_id)}%", escape="\\"))).all()
        neighbours = session.scalars(select(Project.id).where(
            Project.id.like(f"{_like_literal(project_id)}-%", escape="\\"))).all()
    return list(named) + [
        c for c in unnamed
        if workspace_id_binds(c, project_id)
        and not any(workspace_id_binds(c, n) for n in neighbours)
    ]


def _like_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_visible_sessions(
    project_ids: Iterable[str],
    user_id: str,
    project_owner_id: Optional[str],
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Sessions on these project ids that ``user_id`` may see, newest first.

    A row counts when its stored ``project_id`` is one of ``project_ids``,
    or its id is the legacy ``ws-{id}`` thread or ``ws-{id}-{suffix}``.
    Another user's sessions are omitted. A NULL owner is visible only when
    ``user_id`` is the project row owner. The chats of timed runs are listed
    with their item, not here, while the scheduler is on.
    """
    _ensure_db()
    ids = [pid for pid in dict.fromkeys(project_ids) if pid]
    if not ids or not user_id:
        return []
    bound = _bound_to_projects(ids)
    if project_owner_id and project_owner_id == user_id:
        visible = or_(
            Conversation.owner_id == user_id,
            Conversation.owner_id.is_(None),
        )
    else:
        visible = Conversation.owner_id == user_id
    with SessionLocal() as session:
        rows = session.scalars(
            select(Conversation)
            .where(or_(*bound))
            .where(visible, *_not_a_timed_run())
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        ).all()
    return [_conversation_as_dict(c) for c in rows]


def _not_a_timed_run() -> list:
    """While the scheduler is on, the clause that leaves the chats of timed
    runs out of a list of chats; none while it is off."""
    from app.core import features, timed_actions

    if not features.on(timed_actions.FEATURE.name):
        return []
    from app.core.models import TimedActionRun

    timed_actions.init_db()
    return [~select(TimedActionRun.id).where(TimedActionRun.conversation_id == Conversation.id).exists()]


def _bound_to_projects(ids: List[str]) -> list:
    """SQL clauses, any of which binds a conversation to one of ``ids``: its
    stored ``project_id``, the legacy ``ws-{id}`` thread, or ``ws-{id}-{suffix}``."""
    bound = [Conversation.project_id.in_(ids)]
    for pid in ids:
        legacy = f"ws-{pid}"
        bound.append(Conversation.id == legacy)
        bound.append(
            Conversation.id.like(f"ws-{_like_literal(pid)}-%", escape="\\")
        )
    return bound


def _own_chats(project_ids: Iterable[str], user_id: Optional[str], leave_out: Optional[str]):
    """The WHERE clauses for the chats ``user_id`` wrote on these projects,
    less ``leave_out``; None when there can be none. A chat with no recorded
    writer is nobody's here: it is never matched, whoever owns the project."""
    ids = [pid for pid in dict.fromkeys(project_ids) if pid]
    if not ids or not user_id:
        return None
    clauses = [or_(*_bound_to_projects(ids)), Conversation.owner_id == user_id]
    if leave_out:
        clauses.append(Conversation.id != leave_out)
    return clauses


def own_sessions(
    project_ids: Iterable[str], user_id: Optional[str], leave_out: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """The chats ``user_id`` wrote on these projects, newest first, less
    ``leave_out`` (the chat being written now) and the chats of timed runs."""
    _ensure_db()
    clauses = _own_chats(project_ids, user_id, leave_out)
    if clauses is None:
        return []
    with SessionLocal() as session:
        rows = session.scalars(
            select(Conversation).where(*clauses, *_not_a_timed_run())
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(limit)
        ).all()
    return [_conversation_as_dict(c) for c in rows]


def own_messages(
    project_ids: Iterable[str], user_id: Optional[str], leave_out: Optional[str] = None,
    since: Optional[str] = None, until: Optional[str] = None, limit: Optional[int] = 2000,
    only: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """The messages of the chats ``user_id`` wrote on these projects, newest
    first, less the chat ``leave_out``; at most ``limit``. ``since`` and
    ``until`` bound ``created_at`` (ISO text, as stored), both included.
    ``only`` keeps the messages of that one chat; ``limit`` None reads all.

    Each row is the message (with its stored provenance and
    ``read_documents``) plus ``chat_title``. Read live: a chat deleted a
    moment ago is not here.
    """
    _ensure_db()
    clauses = _own_chats(project_ids, user_id, leave_out)
    if clauses is None:
        return []
    query = (select(Message, Conversation.title)
             .join(Conversation, Conversation.id == Message.conversation_id)
             .where(*clauses))
    if only:
        query = query.where(Conversation.id == only)
    if since:
        query = query.where(Message.created_at >= since)
    if until:
        query = query.where(Message.created_at <= until)
    with SessionLocal() as session:
        rows = session.execute(
            query.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit)
        ).all()
    return [{**_message_as_dict(message), "chat_title": title,
             "read_documents": _read_documents_of(message)} for message, title in rows]


def _read_documents_of(message: Message) -> Optional[Dict[str, Any]]:
    raw = getattr(message, "read_documents", None)
    if not raw:
        return None
    try:
        held = json.loads(raw)
    except ValueError:
        logger.warning("message %s: its record of documents read is not JSON; it counts as not known", message.id)
        return None
    return held if isinstance(held, dict) else None


def attach_read_documents(message_id: str, ids: Iterable[str], complete: bool) -> bool:
    """Record which documents an assistant answer was made from, and whether
    that list is known to be the whole of it. Stored once, on the assistant
    message the turn stored. Returns True when it was stored."""
    _ensure_db()
    held = json.dumps({"ids": [str(i) for i in dict.fromkeys(ids) if i], "complete": bool(complete)})
    with _lock:
        with SessionLocal() as session:
            message = session.get(Message, message_id)
            if message is None or message.role != "assistant" or message.read_documents:
                return False
            message.read_documents = held
            session.commit()
    return True


def collapse_session_title(raw: str) -> str:
    """Whitespace-collapsed title, or ``SessionTitleError``.

    ``<`` and ``>`` are rejected so a stored name cannot carry markup.
    """
    text = "" if raw is None else str(raw)
    if "<" in text or ">" in text:
        raise SessionTitleError("HTML")
    collapsed = " ".join(text.split())
    if not collapsed:
        raise SessionTitleError("empty")
    if len(collapsed) > SESSION_TITLE_MAX:
        raise SessionTitleError("long")
    return collapsed


def title_from_message(content: str) -> str:
    """Default title from a user message: markup removed, then truncated."""
    text = _MARKUP.sub(" ", content or "")
    text = text.replace("<", " ").replace(">", " ")
    return " ".join(text.split())[:SESSION_TITLE_MAX]


def rename_conversation(conversation_id: str, title: str) -> Optional[Dict[str, Any]]:
    """Store a collapsed title. Returns None when the row does not exist."""
    stored = collapse_session_title(title)
    _ensure_db()
    now = _now()
    with _lock:
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            conversation.title = stored
            conversation.updated_at = now
            session.commit()
            session.refresh(conversation)
            return _conversation_as_dict(conversation)


def _clear_chat_scratch(conversation_id: str) -> None:
    """The chat ends: drop its staged WBS, so no later export finds it, and
    its scratch notes from the project memory ledger."""
    try:
        from app.core.conversation_wbs import clear_conversation_wbs
        clear_conversation_wbs(conversation_id)
    except Exception:
        logger.warning(
            "could not clear staged WBS for conversation %s",
            conversation_id, exc_info=True,
        )
    try:
        conversation = get_conversation(conversation_id)
        project_id = (conversation or {}).get("project_id")
        from app.core.shovel_memory import clear_chat_scratch
        clear_chat_scratch(project_id, conversation_id)
    except Exception:
        logger.warning(
            "could not clear chat scratch for conversation %s",
            conversation_id, exc_info=True,
        )
    from app.core import confirm, deliveries
    from app.core.whatsapp import store as whatsapp
    for waits in (confirm, deliveries, whatsapp):  # each by itself: a fault in one keeps nothing waiting in the next
        try:
            waits.forget_chat(conversation_id)
        except Exception:
            logger.warning(
                "could not cancel what waited in conversation %s (%s); the hourly clean-up closes it",
                conversation_id, waits.__name__, exc_info=True,
            )


def delete_conversation(conversation_id: str) -> bool:
    _clear_chat_scratch(conversation_id)
    _ensure_db()
    with _lock:
        with SessionLocal() as session:
            conversation = session.get(Conversation, conversation_id)
            if not conversation:
                return False
            session.delete(conversation)
            session.commit()
            return True


def clear_conversation(conversation_id: str) -> Dict[str, int]:
    """Wipe the conversation's messages and agent_facts without dropping
    the conversation row itself. Used by the UI's "Clear history" button
    to escape a thread poisoned by prior hallucinated turns while keeping
    the conversation_id stable (so the React composer doesn't need to
    remount).

    Returns ``{"messages": N, "facts": M}`` so the caller can surface
    how much was removed. Idempotent — clearing an empty / nonexistent
    conversation returns zeros without raising. Also drops the staged
    conversation WBS snapshot so a later export cannot resurrect it.
    """
    _clear_chat_scratch(conversation_id)
    _ensure_db()
    with _lock:
        with SessionLocal() as session:
            msgs = session.execute(
                delete(Message).where(Message.conversation_id == conversation_id)
            ).rowcount
            facts = session.execute(
                delete(AgentFact).where(
                    AgentFact.conversation_id == conversation_id
                )
            ).rowcount
            session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=_now())
            )
            session.commit()
    return {"messages": int(msgs or 0), "facts": int(facts or 0)}


# ── messages ─────────────────────────────────────────────────────────────────

#: The question of the request now running, once it is stored
#: (``one_question``): ``{(conversation, words): message id}``.
_QUESTION: "contextvars.ContextVar[Optional[Dict[Any, str]]]" = contextvars.ContextVar(
    "agent_memory_question", default=None)


def one_question() -> None:
    """From here on this request stores its user's question once. The answer is
    started before the router has decided and started again when it redirects;
    both store the question they answer. Set before the request's tasks exist,
    so they share the record."""
    _QUESTION.set({})


def question_stored(conversation_id: Optional[str]) -> Optional[str]:
    """The id of this request's own question when it is stored already: it is
    no earlier message of the chat."""
    return next((mid for (chat, _), mid in list((_QUESTION.get() or {}).items()) if chat == conversation_id), None)


def append_message(
    conversation_id: str, role: str, content: str, provenance: Optional[list] = None,
    turn_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Insert a message and bump the conversation's updated_at.

    The FIRST user message also stamps the conversation's title (when still
    NULL) so session lists read like the design's chat history ("pipe
    specs...") instead of raw conversation ids. Never overwritten after.

    An assistant message stores its provenance record (where each figure and
    fact came from): passed in, else the record of the answer just finished
    in this task. ``turn_end`` says how its turn ended (``last_answer``); the
    question it answers is written beside that (``answer_under``).
    """
    _ensure_db()
    mid = str(uuid.uuid4())
    now = _now()
    if role == "assistant" and provenance is None:
        from app.agents.provenance_trail import LAST_PROVENANCE

        provenance = LAST_PROVENANCE.get()
    if role == "assistant" and isinstance(content, str):
        # A reopened conversation shows what was stored; it passes the same
        # exit check as the live answer. check_text never raises.
        from app.agents import answer_exit

        content = answer_exit.check_text_or_fallback(content)
    asked = _QUESTION.get() if role == "user" else None
    question_id = question_stored(conversation_id) if role == "assistant" else None
    if question_id:
        turn_end = {**(turn_end or {}), "answers": question_id}
    if role == "user" and (channel := turn_facts.unteachable()):
        turn_end = {"channel": channel}  # ``taught_nothing``
    with _lock:
        with SessionLocal() as session:
            if asked and (conversation_id, content) in asked:
                stored = session.get(Message, asked[conversation_id, content])
                if stored is not None:
                    return _message_as_dict(stored)
            session.add(
                Message(
                    id=mid,
                    conversation_id=conversation_id,
                    role=role,
                    content=content,
                    created_at=now,
                    provenance=(json.dumps(provenance, default=str) if provenance else None),
                    turn_end=(json.dumps(turn_end) if turn_end else None),
                )
            )
            session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=now)
            )
            if role == "user" and content:
                title = title_from_message(content)
                if title:
                    session.execute(
                        update(Conversation)
                        .where(
                            Conversation.id == conversation_id,
                            Conversation.title.is_(None),
                        )
                        .values(title=title)
                    )
            session.commit()
        if asked is not None:
            asked[conversation_id, content] = mid
    if role == "assistant":
        holder = _STORED_ANSWER.get()
        if holder is not None:
            from app.agents import answer_exit

            # With the turn that made it: the agent of a page turn runs in a
            # task of its own, so the frame that later reads what the turn
            # read cannot see it from outside.
            holder.update(message_id=mid, turn=answer_exit.current_turn())
    with SessionLocal() as session:
        message = session.get(Message, mid)
    return _message_as_dict(message)  # type: ignore[arg-type]


#: The answer this turn stored (W2-a). ``watch_stored_answer`` puts a fresh
#: holder here before a turn runs; ``append_message`` writes the id of the
#: assistant message it stores into it. The holder is one shared object, so
#: the id comes back from a worker thread or a task the turn started -- and
#: an answer's citations go on the message of THAT answer, never on another.
_STORED_ANSWER: "contextvars.ContextVar[Optional[Dict[str, Any]]]" = contextvars.ContextVar(
    "stored_answer", default=None
)


def watch_stored_answer() -> tuple[Dict[str, Any], contextvars.Token]:
    """A fresh holder for the id of the assistant message this turn stores."""
    holder: Dict[str, Any] = {}
    return holder, _STORED_ANSWER.set(holder)


def attach_citations(message_id: Optional[str], citations: Optional[list]) -> bool:
    """Store an answer's structured citations on its own assistant message
    (W2-a).

    The answer is stored before its exit check numbers the citations, so the
    entries arrive afterwards, addressed by the id of the message the turn
    stored. Only an assistant message that has none yet takes them. Returns
    True when the entries were stored.
    """
    if not message_id or not citations:
        return False
    _ensure_db()
    with _lock:
        with SessionLocal() as session:
            message = session.get(Message, message_id)
            if message is None or message.role != "assistant" or message.citations:
                return False
            message.citations = json.dumps(citations, default=str)
            session.commit()
    return True


def get_messages(conversation_id: str, limit: Optional[int] = 40) -> List[Dict[str, Any]]:
    """Return messages oldest-first. If limit is set, return the most recent `limit` rows, still oldest-first; None returns them all."""
    _ensure_db()
    with SessionLocal() as session:
        rows = session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        ).all()
    return [_message_as_dict(m) for m in reversed(rows)]


def answer_under(conversation_id: str, question_id: str) -> Optional[str]:
    """The id of the stored answer to this question, the newest when it has
    several. An answer names its question, so another question asked in the
    chat meanwhile is not taken for the end of this one. One that names none
    (a stopped answer) counts when it stands right under the question."""
    _ensure_db()
    with SessionLocal() as session:
        said = session.execute(
            select(Message.id, Message.role, Message.turn_end).where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at, Message.id)).all()
    at = next((n for n, m in enumerate(said) if m.id == question_id), None)
    after = [(m.id, m.role, json.loads(m.turn_end or "{}").get("answers")) for m in said[at + 1:]] if at is not None else []
    own = [mid for mid, _role, answers in after if answers == question_id]
    if own:
        return own[-1]
    return after[0][0] if after and after[0][1] == "assistant" and after[0][2] is None else None


def taught_nothing(conversation_id: Optional[str]) -> str:
    """The channel of a question in this chat that nothing may be learned from,
    else "". What the chat holds is given to the model with every later turn,
    so it counts for those too, wherever they were asked."""
    if not conversation_id:
        return ""
    _ensure_db()
    with SessionLocal() as session:
        marks = session.execute(select(Message.turn_end).where(
            Message.conversation_id == conversation_id, Message.role == "user",
            Message.turn_end.is_not(None))).scalars().all()
    return next((c for m in marks if (c := json.loads(m).get("channel"))), "")


def last_answer(conversation_id: str) -> Optional[Dict[str, Any]]:
    """The newest answer stored in the chat: its ``id``, and ``turn_end``, how
    its turn ended (``{"complete": bool, "ended": text or None}``; None when
    that is not known). None when the chat holds no answer."""
    _ensure_db()
    with SessionLocal() as session:
        row = session.execute(
            select(Message.id, Message.turn_end)
            .where(Message.conversation_id == conversation_id, Message.role == "assistant")
            .order_by(Message.created_at.desc(), Message.id.desc()).limit(1)).first()
    return {"id": row.id, "turn_end": json.loads(row.turn_end) if row.turn_end else None} if row else None


def answers_from(conversation_id: str, since: str) -> List[Tuple[str, str]]:
    """(id, time) of the answers this chat stored from ``since`` on, oldest first."""
    init_db()
    with SessionLocal() as session:
        return [(r.id, r.created_at) for r in session.execute(select(Message.id, Message.created_at).where(
            Message.conversation_id == conversation_id, Message.role == "assistant",
            Message.created_at >= since).order_by(Message.created_at))]


def get_message(conversation_id: str, message_id: str) -> Optional[Dict[str, Any]]:
    """One stored message of this conversation by its id, or None.

    An answer is addressed by the id it was stored under, not by its
    position: a position counted on the screen and one counted in the store
    disagree as soon as a turn errors, stalls or is still running, and the
    store's read window drops the oldest rows of a long conversation. A
    message of another conversation is None, never that message.
    """
    _ensure_db()
    with SessionLocal() as session:
        message = session.get(Message, message_id) if message_id else None
        if message is None or message.conversation_id != conversation_id:
            return None
        return _message_as_dict(message)


# ── agent facts ───────────────────────────────────────────────────────────────

def set_agent_fact(
    agent_name: str,
    key: str,
    value: str,
    conversation_id: Optional[str] = None,
    project_id: Optional[str] = None,
    verified_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Upsert a durable fact for an agent, scoped to a project.

    Facts are keyed by (agent_name, project_id, key) so a fact remembered in
    one project is not visible to the same agent in another project. A
    project-less conversation uses the '' scope.

    ``verified_by`` names who confirmed the value. Every write sets the mark
    afresh: a value written without it is not verified, even when the row it
    replaces was, because nobody has confirmed the new value.
    """
    _ensure_db()
    db_project_id = _fact_project_id_to_db(project_id)
    now = _now()
    verified_by = (verified_by or "").strip() or None
    verified_at = now if verified_by else None
    with _lock:
        with SessionLocal() as session:
            stmt = select(AgentFact).where(
                AgentFact.agent_name == agent_name,
                AgentFact.key == key,
                AgentFact.project_id == db_project_id,
            )
            existing = session.scalars(stmt).one_or_none()
            if existing:
                existing.value = value
                existing.conversation_id = conversation_id
                existing.updated_at = now
                existing.verified_by = verified_by
                existing.verified_at = verified_at
            else:
                session.add(
                    AgentFact(
                        id=str(uuid.uuid4()),
                        agent_name=agent_name,
                        project_id=db_project_id,
                        conversation_id=conversation_id,
                        key=key,
                        value=value,
                        updated_at=now,
                        verified_by=verified_by,
                        verified_at=verified_at,
                    )
                )
            session.commit()
    with SessionLocal() as session:
        fact = session.scalars(
            select(AgentFact).where(
                AgentFact.agent_name == agent_name,
                AgentFact.key == key,
                AgentFact.project_id == db_project_id,
            )
        ).one()
    return _agent_fact_as_dict(fact)


def list_agent_facts(
    agent_name: str, project_id: Optional[str] = None, verified_only: bool = False,
) -> List[Dict[str, Any]]:
    """List an agent's facts for one project scope ('' = project-less).

    ``verified_only`` keeps the rows someone confirmed; a prompt reader passes
    it so nothing the app saved by itself is handed to the model as a fact.
    """
    _ensure_db()
    db_project_id = _fact_project_id_to_db(project_id)
    with SessionLocal() as session:
        stmt = (
            select(AgentFact)
            .where(
                AgentFact.agent_name == agent_name,
                AgentFact.project_id == db_project_id,
            )
            .order_by(AgentFact.key)
        )
        if verified_only:
            stmt = stmt.where(AgentFact.verified_by.is_not(None), AgentFact.verified_by != "")
        rows = session.scalars(stmt).all()
    return [_agent_fact_as_dict(f) for f in rows]
