"""The model's own JSON memory: working notes it writes and reads by tool.

One table (``llm_memory``): project, name, owner, data (JSON text),
written_at, written_by_turn. A note belongs to ONE project and has an owner:
the project itself (``PROJECT``, read on every user's turn) or one user (read
on that user's turns only). Project and owner always come from the turn,
never from the model's arguments. A project note wins a name over a user's
own note, which stays stored and is out of its owner's sight meanwhile. A
write replaces the whole document in one transaction. Nothing here is
injected into a prompt: a note reaches the model only as the result of its own ``read_memory`` /
``list_memory`` call, labelled as its note with the date it was written.

This store is separate from ``agent_memory``'s facts on purpose: a fact is a
key/value the app may hand to a prompt once verified; a note is the model's
own JSON on how to work, handed back only when it asks for it.

The owner calibrates the notes: ``review`` keeps or discards the current
version of a note. A discarded note stays in the table, marked, and is no
longer returned by the model's ``read`` / ``listing``; keeping a user's own
note also makes it the project's; every decision is recorded in
``llm_memory_review`` with the content it was made on. Code never edits a
note's content and holds no rule about what a good note is.

Limits are settings (environment): ``LLM_MEMORY_MAX_BYTES`` per document,
``LLM_MEMORY_MAX_DOCS`` in one turn's sight and ``LLM_MEMORY_MAX_DEPTH``
levels of nesting in a document.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import MetaData, delete, func, inspect, select, update
from sqlalchemy import text as sql_text
from sqlalchemy.exc import IntegrityError

from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import Conversation, LlmMemory, LlmMemoryReview

DEFAULT_MAX_BYTES = 16384
DEFAULT_MAX_DOCS = 50
DISCARDED = "discarded"
#: The owner of a note every user's turn reads.
PROJECT = ""
#: The owner's two decisions and the mark each leaves on the note.
DECISIONS = {"keep": "kept", "discard": DISCARDED}
_MARK_COLUMNS = ("review", "reviewed_at", "reviewed_by")
DEFAULT_MAX_DEPTH = 32
#: No setting raises the nesting limit above this. A document nested much
#: deeper can be parsed and stored and then not written out again from inside
#: a turn (the JSON writer runs out of stack), so every later read of it
#: would end the turn.
DEPTH_CEILING = 100
#: Letters, digits, hyphen and underscore, 1-64 characters; ``.json`` optional.
_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

_lock = threading.Lock()
_initialized_for_url: Optional[str] = None


class MemoryConflict(ValueError):
    """The note changed after the owner opened it; the decision was not made."""


class MemoryRefused(ValueError):
    """A request the model can correct: its message is returned to it."""


class ToldRefused(MemoryRefused):
    """A note marked as told by the user that holds figures the user's words
    do not back: ``untold`` names them, as they are shown. Whoever answers
    the call says why in the words that are true where it was made."""

    #: The refused figures, as shown; set where the refusal is raised.
    untold: List[str] = []


class NotAskedRefused(MemoryRefused):
    """A note marked as told by the user that does not carry the user's own
    words asking for it to be kept."""


def _setting(env: str, default: int) -> int:
    try:
        value = int(os.getenv(env) or default)
    except ValueError:
        return default
    return value if value > 0 else default


def max_bytes() -> int:
    return _setting("LLM_MEMORY_MAX_BYTES", DEFAULT_MAX_BYTES)


def max_docs() -> int:
    return _setting("LLM_MEMORY_MAX_DOCS", DEFAULT_MAX_DOCS)


def max_depth() -> int:
    return min(_setting("LLM_MEMORY_MAX_DEPTH", DEFAULT_MAX_DEPTH), DEPTH_CEILING)


def nested_deeper_than(value: Any, limit: int) -> bool:
    """True when ``value`` holds objects or arrays more than ``limit`` deep.
    Counted from a list of what is left to visit, so the count cannot itself
    run out of stack on the document it measures."""
    left = [(value, 1)]
    while left:
        node, level = left.pop()
        if not isinstance(node, (dict, list, tuple)):
            continue
        if level > limit:
            return True
        left.extend((child, level + 1) for child in (node.values() if isinstance(node, dict) else node))
    return False


def _too_deep(limit: int) -> MemoryRefused:
    return MemoryRefused(f"data is nested more than {limit} levels deep (the limit is {limit}); "
                         "write the document with less nesting")


def init_db() -> None:
    """Create the table if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    with _lock:
        if _initialized_for_url == url:
            return
        if url.startswith("sqlite:///"):
            parent = os.path.dirname(url[len("sqlite:///"):])
            if parent:
                os.makedirs(parent, exist_ok=True)
        LlmMemory.__table__.create(bind=engine, checkfirst=True)
        LlmMemoryReview.__table__.create(bind=engine, checkfirst=True)
        # A table made before the owner's mark existed gets its columns.
        with engine.begin() as conn:
            have = {c["name"] for c in inspect(conn).get_columns("llm_memory")}
            for col in _MARK_COLUMNS:
                if col not in have:
                    conn.execute(sql_text(f"ALTER TABLE llm_memory ADD COLUMN {col} "
                                          "VARCHAR NOT NULL DEFAULT ''"))
            decided = {c["name"] for c in inspect(conn).get_columns("llm_memory_review")}
            if "note_owner" not in decided:
                conn.execute(sql_text("ALTER TABLE llm_memory_review ADD COLUMN note_owner "
                                      "VARCHAR NOT NULL DEFAULT ''"))
        if url.startswith("sqlite"):
            _rebuild_with_owner_key()
        _initialized_for_url = url


def _keyed_by_owner(conn: Any) -> bool:
    return "owner" in (inspect(conn).get_pk_constraint("llm_memory").get("constrained_columns") or [])


def _rebuild_with_owner_key() -> None:
    """Give a SQLite table made before notes had an owner its new key: SQLite
    cannot change a key in place, so the table is made again, filled, and put
    in the old one's place, whole or not at all. Every note it held is the
    project's (Postgres: Alembic 0046)."""
    with engine.connect() as conn:
        if _keyed_by_owner(conn):
            return
    with engine.connect() as conn:
        # Said in full: the SQLite driver opens no transaction of its own for
        # a CREATE or a DROP. IMMEDIATE: another process doing the same waits
        # here, then finds the key already made.
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        try:
            if not _keyed_by_owner(conn):
                held = {c["name"] for c in inspect(conn).get_columns("llm_memory")}
                kept = ", ".join(c.name for c in LlmMemory.__table__.columns if c.name in held)
                LlmMemory.__table__.to_metadata(MetaData(), name="llm_memory_new").create(bind=conn)
                conn.exec_driver_sql(f"INSERT INTO llm_memory_new ({kept}) SELECT {kept} FROM llm_memory")
                conn.exec_driver_sql("DROP TABLE llm_memory")
                conn.exec_driver_sql("ALTER TABLE llm_memory_new RENAME TO llm_memory")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _in_sight(owner: str) -> Any:
    """Rows a turn of ``owner`` may read."""
    return (LlmMemory.review != DISCARDED) & LlmMemory.owner.in_({PROJECT, owner or PROJECT})


def _the_projects(session: Any, project_id: str, stem: str) -> bool:
    """True when the project has a note named ``stem`` in every turn's sight."""
    return session.scalar(select(func.count()).select_from(LlmMemory)
                          .where(LlmMemory.project_id == project_id, LlmMemory.name == stem,
                                 _in_sight(PROJECT))) > 0


def _refuse_the_projects_name(session: Any, project_id: str, stem: str, owner: str) -> None:
    """Refuse a user's own note under a name the project's note holds."""
    if owner != PROJECT and _the_projects(session, project_id, stem):
        raise MemoryRefused(
            f"a note named {stem!r} is the project's and only an admin "
            "changes it; write what you learned under another name")


def valid_name(name: Any) -> Optional[str]:
    """The stored name for ``name`` (``.json`` taken off), or None when the
    name is not text or has anything outside letters, digits, hyphen and
    underscore, or is longer than 64."""
    if not isinstance(name, str):
        return None
    stem = name[:-5] if name.lower().endswith(".json") else name
    return stem if _NAME_RE.fullmatch(stem) else None


def clean_name(name: Any) -> str:
    """The stored name for ``name``; a name ``valid_name`` rejects is refused
    with a message the model can act on."""
    if not isinstance(name, str):
        raise MemoryRefused("name must be a text: letters, digits, '-' or '_', at most 64 characters")
    stem = valid_name(name)
    if stem is None:
        raise MemoryRefused(
            f"name {name!r} is not allowed: use letters, digits, '-' or '_', at most 64 "
            "characters, optionally ending in .json")
    return stem


def _not_json_constant(token: str) -> Any:
    raise ValueError(f"{token} is not a JSON number")


#: The field of a note's object that marks what it holds as told by the
#: user (true or false). A field of the note itself, no column: the note's
#: own record says it, and a read hands it back with the note.
TOLD_BY_USER = "told_by_user"


#: The field of a told note that holds the user's own words asking for it to
#: be kept, copied word for word: one text, or a list of them. Whoever reads
#: the note later sees what was asked and what it was said for.
USER_ASKED = "user_asked"


def _plain(text: str) -> str:
    """``text`` for comparing a copy with what was written: one space between
    words, any case, one kind of quotation mark."""
    marks = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
    return " ".join(text.translate(marks).split()).casefold()


def asked_words(data: Any) -> List[str]:
    """The user's words a note carries as the request to keep it."""
    held = data.get(USER_ASKED) if isinstance(data, dict) else None
    return [t for t in (held if isinstance(held, list) else [held])
            if isinstance(t, str) and any(c.isalpha() for c in t)]


def _not_asked(value: Any, told_from: Iterable[str], before: Any) -> bool:
    """True when a told note carries no words of the user asking to keep it,
    or words that are neither in what the user wrote here (``told_from``)
    nor in the note's earlier told version, where they were checked."""
    asked = [_plain(t) for t in asked_words(value)]
    written = [_plain(t) for t in told_from]
    earlier = {_plain(t) for t in asked_words(before)} if told_by_user(before) else set()
    return not asked or any(a not in earlier and not any(a in w for w in written) for a in asked)


def told_by_user(data: Any) -> bool:
    """True when the note ``data`` is marked as told by the user."""
    return isinstance(data, dict) and data.get(TOLD_BY_USER) is True


#: A figure as every figure check reads one (the exit check's own reader,
#: citation_provenance._nums, uses this pattern): any run of digits, so the
#: 3 of "m3" and the 40 of "C40" count; a check may refuse more, never less.
FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def figure_values(text: Any) -> Set[float]:
    """The figures written in ``text``, by value: "1,850" and "1850" are one
    figure, and so are "4.10" and "4.1". Every check that compares a told
    figure with what was written reads figures through this one function."""
    out: Set[float] = set()
    for token in FIGURE.findall(text if isinstance(text, str) else ""):
        try:
            out.add(float(token.replace(",", "")))
        except ValueError:
            continue  # "1,,": digits with no figure in them
    return out


def note_figures(data: Any) -> Set[float]:
    """The figures a note's values hold, by value: a JSON number by its size,
    figures written inside text as ``figure_values`` reads them. Key names
    and true/false are not figures."""
    if isinstance(data, bool):
        return set()
    if isinstance(data, (int, float)):
        # By its size, as a written figure is read (``FIGURE`` reads no
        # sign): the number -2.35 is the 2.35 of "-2.35 m". Through its
        # text, so a number past what a float holds reads as a written one
        # does (inf), never as an error.
        return {abs(float(str(data)))}
    if isinstance(data, str):
        return figure_values(data)
    if isinstance(data, dict):
        return set().union(*(note_figures(v) for v in data.values()))
    if isinstance(data, list):
        return set().union(*(note_figures(v) for v in data))
    return set()


def note_entries(data: Any, name: str = "") -> List[Tuple[str, Any]]:
    """Each value a note holds, with the name the note keeps it under: the
    keys down to it joined by " > "; an item of a list goes by the list's
    name. In the note's own order."""
    if isinstance(data, dict):
        return [entry for key, value in data.items()
                for entry in note_entries(value, f"{name} > {key}" if name else str(key))]
    if isinstance(data, list):
        return [entry for value in data for entry in note_entries(value, name)]
    return [(name, data)]


def as_written(value: Any) -> str:
    """One value of a note as the note holds it: text word for word, a number
    with every digit and its sign (never an exponent), anything else as JSON
    writes it."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _shown(value)
    return json.dumps(value, ensure_ascii=False)


def untold_figures(value: Any, told_from: Iterable[str], before: Any = None) -> List[float]:
    """The figures of the note ``value`` that the user did not write: not in
    ``told_from`` (the user's own words in the writing conversation) and
    not in ``before``, the note's earlier version when that version was
    itself told (each of its figures was checked when it was written).
    Whether ``value`` is marked as told is the caller's question
    (``_check_told``); this only compares figures, by value."""
    backed = set().union(*(figure_values(t) for t in told_from))
    if told_by_user(before):
        backed |= note_figures(before)
    return sorted(note_figures(value) - backed)


def _shown(value: float) -> str:
    """The figure written out in full, as a person writes one: every digit it
    holds, never an exponent ("-1234567", "0.00002"). A value no float holds
    (inf, nan) is shown by its name."""
    from app.lib.formula_registry import written_in_full

    return written_in_full(value)


def parse_data(data: Any) -> Tuple[str, Any]:
    """``(json_text, value)`` for a document: a JSON object or array, given
    as such or as JSON text. Anything else is refused."""
    value = data
    if isinstance(data, str):
        try:
            value = json.loads(data, parse_constant=_not_json_constant)
        except RecursionError:
            # Nested past what the JSON reader itself can follow.
            raise _too_deep(max_depth()) from None
        except ValueError as exc:
            msg = getattr(exc, "msg", str(exc))
            where = f" at character {exc.pos}" if getattr(exc, "pos", None) is not None else ""
            raise MemoryRefused(f"data is not JSON ({msg}{where}); "
                               "send the whole document as a JSON object") from None
    if not isinstance(value, (dict, list)):
        raise MemoryRefused("data must be a JSON object or array (the whole document)")
    if isinstance(value, dict) and TOLD_BY_USER in value and not isinstance(value[TOLD_BY_USER], bool):
        raise MemoryRefused(f"{TOLD_BY_USER} must be true or false (true: the user told you "
                           "what this note holds)")
    if nested_deeper_than(value, max_depth()):
        # Before it is written out: a document this deep is refused, never
        # stored as a note no later turn could read back.
        raise _too_deep(max_depth())
    try:
        # Strict JSON only: NaN and Infinity are not JSON and would be stored
        # as text no JSON reader accepts.
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:
        raise MemoryRefused("data is not JSON (NaN and Infinity are not JSON numbers); "
                           "write the figure as a number or as text") from None
    return text, value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(project_id: str, name: Any, data: Any, turn: str = "",
          told_from: Iterable[str] = (), asked: bool = False,
          owner: str = PROJECT) -> Dict[str, Any]:
    """Replace the whole document ``name`` that ``owner`` has in
    ``project_id`` in one transaction; no other owner's note of that name is
    read or changed. A user's write under a name the project's note holds is
    refused. Refused (nothing written) for a bad name, data that is not a
    JSON object/array, a document over the size limit, a new document past
    the count of notes in the writer's sight, or a note marked as told by the user holding a
    figure the user did not write (``told_from``: the user's own words in
    the conversation that writes it; see ``untold_figures``). ``asked``: a
    told note must also carry the user's words asking to keep it
    (``USER_ASKED``); the model's tool always asks for them."""
    if not project_id:
        raise MemoryRefused("memory needs a project; this conversation has none")
    stem = clean_name(name)
    text, value = parse_data(data)
    told_from = [t for t in told_from if isinstance(t, str)]
    size = len(text.encode("utf-8"))
    if size > max_bytes():
        raise MemoryRefused(f"document is {size} bytes; the limit is {max_bytes()} bytes. "
                           "Keep only what helps you work and write it again")
    init_db()
    # A write is a new version of the note: the owner's mark on the old one
    # does not carry over (the decision record keeps what it was made on).
    row = {"data": text, "size_bytes": size, "written_at": _now(), "written_by_turn": turn or "",
           "review": "", "reviewed_at": "", "reviewed_by": ""}
    with SessionLocal() as s:
        with s.begin():
            # A note in the model's sight is replaced in place. This write
            # comes first: on SQLite it takes the one writer's lock, so the
            # count below is the count the insert is made against.
            revived = 0
            _refuse_the_projects_name(s, project_id, stem, owner)
            _check_told(s, project_id, stem, value, told_from, asked, owner)
            done = _replace(s, project_id, stem, row, owner)
            if not done:
                _one_new_note_at_a_time(s, project_id)
                # Asked again now the lock is held: another turn may have
                # created this same note while this one waited, and then
                # this write is a replace, not a new note against the limit;
                # or an admin's turn may have taken the name for the project.
                _refuse_the_projects_name(s, project_id, stem, owner)
                done = _replace(s, project_id, stem, row, owner)
            if not done:
                # Discarded notes are out of the model's sight, so they do not
                # take a place it could only free by replacing them; writing
                # one again brings it back into sight, so it needs a place.
                count = _notes_in_sight(s, project_id, owner)
                if count >= max_docs():
                    raise MemoryRefused(_no_place_left(count, owner))
                revived = s.execute(update(LlmMemory)
                                    .where(LlmMemory.project_id == project_id, LlmMemory.name == stem,
                                           LlmMemory.owner == owner)
                                    .values(**row)).rowcount
                if not revived:
                    s.add(LlmMemory(project_id=project_id, name=stem, owner=owner, **row))
        created = not (done or revived)
    return {"name": stem, "bytes": size, "written_at": row["written_at"], "created": created}


def _check_told(session: Any, project_id: str, stem: str, value: Any, told_from: List[str],
                asked: bool = False, owner: str = PROJECT) -> None:
    """Refuse a note marked as told by the user that holds a figure the user
    did not write. The mark is the model's word; this is the check on it,
    against the same owner's earlier version of the note in the model's sight
    (read in the write's own session, before the replace) and the user's words. A note
    not marked as told is not checked: it backs no figure when read."""
    if not told_by_user(value):
        return
    row = session.get(LlmMemory, (project_id, stem, owner))
    before = json.loads(row.data) if row is not None and row.review != DISCARDED else None
    untold = untold_figures(value, told_from, before)
    if untold:
        shown = [_shown(v) for v in untold]
        refusal = ToldRefused(
            f"this note is marked {TOLD_BY_USER} but the user did not write "
            f"{', '.join(shown)} in this conversation; nothing was written. "
            f"Keep in a told note only figures the user gave and asked you to keep")
        refusal.untold = shown
        raise refusal
    if asked and _not_asked(value, told_from, before):
        raise NotAskedRefused(
            f"this note is marked {TOLD_BY_USER} but its {USER_ASKED} does not hold the user's own words "
            "asking you to keep it, copied word for word from this conversation; nothing was written. "
            "What the user gave for one question is used in that question and not kept")


def _replace(session: Any, project_id: str, stem: str, row: Dict[str, Any], owner: str = PROJECT) -> int:
    """Replace the note ``stem`` that ``owner`` has in ``project_id`` with ``row`` when it is in
    the model's sight; the number of notes replaced (0 when there is no such
    note yet, or it is discarded)."""
    return session.execute(update(LlmMemory)
                           .where(LlmMemory.project_id == project_id, LlmMemory.name == stem,
                                  LlmMemory.owner == owner, LlmMemory.review != DISCARDED)
                           .values(**row)).rowcount


def _notes_in_sight(session: Any, project_id: str, owner: str = PROJECT) -> int:
    """How many notes the model's view lists on ``owner``'s turns: the places
    taken under ``LLM_MEMORY_MAX_DOCS``. A discarded note takes no place, nor
    does another user's; a user's own note under a standing project note's
    name is not listed, so the two count as the one name they share."""
    return session.scalar(select(func.count(LlmMemory.name.distinct()))
                          .where(LlmMemory.project_id == project_id, _in_sight(owner))) or 0


def _no_place_left(count: int, owner: str) -> str:
    """The refusal at the limit, naming the notes this writer can replace."""
    if owner == PROJECT:
        return (f"this project already holds {count} notes (the limit); "
                "replace or reuse one of them (list_memory shows them)")
    return (f"this user's turns already read {count} notes (the limit), the project's and the user's own; "
            "replace or reuse one of the user's own (list_memory says whose each is). "
            "Only an admin changes the project's")


def _one_new_note_at_a_time(session: Any, project_id: str) -> None:
    """Hold this project's new-note lock until the transaction ends, so the
    count that follows is the count the insert is made against. Without it,
    two turns creating two different notes on Postgres (READ COMMITTED) both
    read the same count and both insert, one past the limit. SQLite has one
    writer at a time, so its count is already the insert's count."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(sql_text("SELECT pg_advisory_xact_lock(hashtextextended(:project, 0))"),
                        {"project": f"llm_memory:{project_id}"})


def write_retrying(project_id: str, name: Any, data: Any, turn: str = "",
                   told_from: Iterable[str] = (), asked: bool = False,
                   owner: str = PROJECT) -> Dict[str, Any]:
    """``write``; when a concurrent write inserted the same new document
    first, this one replaces it (the last whole document wins)."""
    told_from = list(told_from)
    try:
        return write(project_id, name, data, turn, told_from, asked, owner)
    except IntegrityError:
        return write(project_id, name, data, turn, told_from, asked, owner)


def verified_words(review: str) -> str:
    """Whether the owner verified a note, in words: only a note the owner
    kept is verified."""
    return "kept by the owner (verified)" if review == DECISIONS["keep"] else "not verified by the owner"


def _whose(row: Any) -> str:
    """Whose note it is, to the turn that reads it."""
    return "project" if row.owner == PROJECT else "yours"


def read(project_id: str, name: Any, owner: str = PROJECT) -> Dict[str, Any]:
    """The project's note named ``name`` when there is one in sight, else the
    one ``owner`` has."""
    if not project_id:
        raise MemoryRefused("memory needs a project; this conversation has none")
    stem = clean_name(name)
    init_db()
    with SessionLocal() as s:
        # PROJECT is the empty text, so the project's note comes first.
        row = s.scalars(select(LlmMemory)
                        .where(LlmMemory.project_id == project_id, LlmMemory.name == stem, _in_sight(owner))
                        .order_by(LlmMemory.owner).limit(1)).first()
        if row is None:
            raise MemoryRefused(f"no note named {stem!r} in this project (list_memory shows them)")
        return {"name": row.name, "data": json.loads(row.data), "bytes": row.size_bytes,
                "written_at": row.written_at, "written_by_turn": row.written_by_turn,
                "review": row.review, "whose": _whose(row)}


def listing(project_id: str, with_data: bool = False,
            with_review: bool = False, owner: str = PROJECT) -> List[Dict[str, Any]]:
    """The project's notes by name. The model's view (default) is what a turn
    of ``owner`` reads, each note with its mark and whose it is ("project" or
    "yours"): no discarded note, no other user's, and no note of ``owner``'s
    under a standing project note's name. ``with_review`` (the admin's view)
    lists every note of every owner with its mark."""
    if not project_id:
        raise MemoryRefused("memory needs a project; this conversation has none")
    init_db()
    with SessionLocal() as s:
        query = select(LlmMemory).where(LlmMemory.project_id == project_id)
        if not with_review:
            query = query.where(_in_sight(owner))
        rows = s.scalars(query.order_by(LlmMemory.name, LlmMemory.owner)).all()
        projects = {row.name for row in rows if row.owner == PROJECT}
        out = []
        for row in rows:
            if not with_review and row.owner != PROJECT and row.name in projects:
                continue
            entry = {"name": row.name, "bytes": row.size_bytes, "written_at": row.written_at,
                     "written_by_turn": row.written_by_turn, "review": row.review}
            if with_data:
                entry["data"] = json.loads(row.data)
            if with_review:
                entry.update(owner=row.owner, reviewed_at=row.reviewed_at,
                             reviewed_by=row.reviewed_by, version=version_of(row),
                             turn=turn_label(s, project_id, row.written_by_turn))
            else:
                entry["whose"] = _whose(row)
            out.append(entry)
        return out


def turn_label(session: Any, project_id: str, ref: str) -> Dict[str, Any]:
    """The turn a note was written in, as a person reads it: the
    conversation's title (only when that conversation is in the same project)
    and the number of the user's message in it. The stored reference is an
    internal id and is not part of the label."""
    conv_id, sep, number = (ref or "").rpartition("#")
    message = int(number) if sep and number.isdigit() and int(number) > 0 else None
    title = None
    if conv_id:
        conv = session.get(Conversation, conv_id)
        if conv is not None and conv.project_id == project_id:
            title = (conv.title or "").strip() or None
    return {"conversation": title, "message": message}


def version_of(row: Any) -> str:
    """A token for one version of a note: it changes with every write (its
    content, time and turn), so a decision names the version it was made on."""
    raw = f"{row.written_at}\n{row.written_by_turn}\n{row.data}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def review(project_id: str, name: Any, decision: Any, version: Any,
           by: str = "", owner: str = PROJECT) -> Dict[str, Any]:
    """An admin keeps or discards the note ``name`` of ``owner`` at the ``version`` they
    read (``version_of``, listed with the note): the note is marked and the
    decision recorded, with the content it was made on, in one transaction.
    When the note was written again since, nothing is marked or recorded and
    ``MemoryConflict`` says so. Keeping a discarded note needs a place under
    the count limit, as writing it again would; at the limit nothing is
    marked or recorded and ``MemoryRefused`` says so. Keeping a user's note
    also makes it the project's, so it needs a place there too, and is
    refused while the project has a note of that name in sight; a discarded
    project note of that name gives way to it, as it does to a write (the
    decision record keeps what was discarded). The note's content is never
    changed."""
    if not project_id:
        raise MemoryRefused("a review needs a project")
    if not isinstance(decision, str) or decision not in DECISIONS:
        raise MemoryRefused(f"decision must be one of {sorted(DECISIONS)}")
    if not isinstance(version, str) or not version:
        raise MemoryRefused("a review needs the version of the note that was read")
    stem = clean_name(name)
    init_db()
    at = _now()
    with SessionLocal() as s:
        with s.begin():
            row = s.get(LlmMemory, (project_id, stem, owner))
            if row is None:
                raise LookupError(f"no note named {stem!r} in project {project_id!r}")
            if version_of(row) != version:
                raise MemoryConflict(f"note {stem!r} was written again after it was opened; "
                                     "reload and decide on the version shown")
            for_everyone = decision == "keep" and owner != PROJECT
            new_in_sight = for_everyone or (decision == "keep" and row.review == DISCARDED)
            if new_in_sight:
                # Keeping a discarded note puts it back in the model's sight,
                # and keeping a user's note puts it in every user's, so it
                # takes a place under the limit like a new note: the same
                # per-project lock as ``write``, and taken HERE, before the
                # mark touches the row. A write that revives this same note
                # takes the project lock and then the row; taking them in the
                # other order here would let the two wait on each other for
                # ever on Postgres.
                _one_new_note_at_a_time(s, project_id)
            if for_everyone:
                # The delete comes first: on SQLite it takes the one writer's
                # lock, so no project note of this name can appear after the
                # look below.
                s.execute(delete(LlmMemory).where(
                    LlmMemory.project_id == project_id, LlmMemory.name == stem,
                    LlmMemory.owner == PROJECT, LlmMemory.review == DISCARDED))
                if _the_projects(s, project_id, stem):
                    raise MemoryRefused(f"the project already has a note named {stem!r}; "
                                        "discard that one first, then keep this one for everyone")
            record = LlmMemoryReview(project_id=project_id, name=stem, decision=decision,
                                     data=row.data, note_written_at=row.written_at,
                                     note_written_by_turn=row.written_by_turn,
                                     decided_at=at, decided_by=by or "", note_owner=owner)
            # The mark lands only if the row is still the version just read:
            # a write that commits after the read leaves it untouched.
            marked = s.execute(update(LlmMemory)
                               .where(LlmMemory.project_id == project_id,
                                      LlmMemory.name == stem,
                                      LlmMemory.owner == owner,
                                      LlmMemory.data == record.data,
                                      LlmMemory.written_at == record.note_written_at,
                                      LlmMemory.written_by_turn == record.note_written_by_turn)
                               .values(review=DECISIONS[decision], reviewed_at=at,
                                       reviewed_by=by or "", owner=PROJECT if for_everyone else owner)
                               .execution_options(synchronize_session=False)).rowcount
            if not marked:
                raise MemoryConflict(f"note {stem!r} was written again while the decision was "
                                     "being made; reload and decide on the version shown")
            if new_in_sight:
                # Counted under the project lock taken above, with this note
                # counted: the count the Keep is made against.
                count = _notes_in_sight(s, project_id)
                if count > max_docs():
                    raise MemoryRefused(f"keeping {stem!r} would put {count} notes in the model's "
                                       f"sight; the limit is {max_docs()}. Discard another note "
                                       "first, then keep this one")
            s.add(record)
    return {"name": stem, "decision": decision, "review": DECISIONS[decision],
            "decided_at": at, "decided_by": by or ""}


def reviews(project_id: str) -> List[Dict[str, Any]]:
    """Every keep / discard made in the project, oldest first, each with the
    note's content as it was when decided."""
    init_db()
    with SessionLocal() as s:
        rows = s.scalars(select(LlmMemoryReview)
                         .where(LlmMemoryReview.project_id == project_id)
                         .order_by(LlmMemoryReview.id)).all()
        return [{"name": r.name, "decision": r.decision, "data": json.loads(r.data),
                 "note_written_at": r.note_written_at,
                 "note_written_by_turn": r.note_written_by_turn,
                 "decided_at": r.decided_at, "decided_by": r.decided_by,
                 "note_owner": r.note_owner} for r in rows]
