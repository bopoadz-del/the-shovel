"""What the signed-in user said and was told in their own earlier chats of the
open project.

Read live from the messages table: there is no copy, summary or index of
chats, so a chat deleted a moment ago is gone at the next question. Three
reads, all for one user and one project:

* ``find``         -- the chats that hold the asked words, with the passages;
* ``read``         -- one chat, message by message;
* ``recent_block`` -- the titles and dates of the latest chats, for the model.

Who may read: the user who wrote the chat, inside a project they can open.
A chat with no recorded writer is nobody's. The system user (API keys) and a
turn with no user have no earlier chats. The chat being written now is left
out; when that chat already exists and belongs to someone else or to nobody,
there is nothing at all.

What a chat says is never a source. Every result carries ``NOTE``, the state
today of the documents an answer was made from, and where each of its figures
came from as recorded at the time.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core import features, turn_facts

FEATURE = features.register(features.Feature("earlier_chats", "EARLIER_CHATS_ENABLED"))
turn_facts.dated_by(FEATURE.name)

#: The one text every description and every result of the two tools carries.
NOTE = ("This is what was said in that chat on that date. It is never a source: open the "
        "document it names, or run the calculation again, and cite that. If that is not "
        "possible, give the date and say it was not checked again. If it differs now, "
        "state both.")

MAX_MESSAGES = 2000        # the newest messages a search looks through
MAX_CHATS = 8              # chats a search returns
MAX_PASSAGES = 2           # passages a chat is shown by
PASSAGE_WORDS = 60
READ_CHARS = 15000         # characters of one read
RECENT_TITLES = 8
MAX_MESSAGE_NUMBER = 100000  # the highest message number a read may start from

NOT_RECORDED = "not recorded"

#: In a result of ``find`` or ``read``: whether the documents behind every
#: answer it handed over are on record as the whole of them.
DOCUMENTS_KNOWN = "documents_known"

#: How the recent-chats message opens. The platform writes it, so the record
#: of a turn knows it by these words and leaves it out (``is_recent_block``).
RECENT_HEAD = "This user's latest earlier chats in this project, titles and dates only."

# ── the same folding for the asked words and the stored ones ────────────────

_ARABIC_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
#: Letters written two ways, each to one form.
_ARABIC_FORMS = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # alef forms
    "\u0649": "\u064a",  # alef maqsura -> ya
    "\u0629": "\u0647",  # ta marbuta -> ha
    "\u0624": "\u0648",  # waw with hamza
    "\u0626": "\u064a",  # ya with hamza
})
_ARABIC_LETTER = re.compile("[\u0621-\u064a]")


def fold(text: str) -> str:
    """``text`` as it is compared: case folded, Arabic diacritics and the
    lengthening stroke dropped, letters written two ways made one, and every
    digit (Arabic-Indic, Persian, full-width) the Latin one."""
    out = _ARABIC_MARKS.sub("", unicodedata.normalize("NFKC", text or ""))
    out = "".join(str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch for ch in out)
    return out.translate(_ARABIC_FORMS).casefold()


def _term_pattern(term: str) -> "re.Pattern[str]":
    """Where a folded term counts as found in folded text: a Latin term at the
    start of a word, an Arabic term anywhere, because the article and other
    particles attach to the front of the word."""
    folded = re.escape(fold(term))
    if _ARABIC_LETTER.search(fold(term)):
        return re.compile(folded)
    return re.compile(r"(?<![^\W_])" + folded)


def _terms(query: str) -> List[Tuple[str, "re.Pattern[str]"]]:
    from app.core.rag.vector_store import lexical_query_terms

    seen: Dict[str, "re.Pattern[str]"] = {}
    for term in lexical_query_terms(query or ""):
        key = fold(term)
        if key and key not in seen:
            seen[key] = _term_pattern(term)
    return list(seen.items())


# ── who may read what ───────────────────────────────────────────────────────

def _project_ids(project_id: Optional[str], user_id: Optional[str]) -> List[str]:
    """The ids a chat of this project is stored under, when ``user_id`` is a
    real user who can open the project; else none."""
    from app.core import projects as store
    from app.core.users import SYSTEM_USER_ID

    if not project_id or not user_id or user_id == SYSTEM_USER_ID:
        return []
    if not store.can_access_project(project_id, user_id=user_id, include_admin_approved=True):
        return []
    return list(dict.fromkeys([project_id, store.storage_project_id(project_id)]))


def _current_chat_allows(leave_out: Optional[str], user_id: str) -> bool:
    """The chat being written now. No row yet is the normal first question of
    a new chat. A row that belongs to someone else, or to nobody: nothing."""
    from app.core import agent_memory

    row = agent_memory.get_conversation(leave_out) if leave_out else None
    return row is None or row.get("owner_id") == user_id


def _scope(project_id: Optional[str], user_id: Optional[str], leave_out: Optional[str]) -> List[str]:
    ids = _project_ids(project_id, user_id)
    if not ids or not _current_chat_allows(leave_out, str(user_id)):
        return []
    return ids


def _day(stamp: Any) -> str:
    return str(stamp or "")[:10]


def _until(day_or_stamp: Optional[str]) -> str:
    """``until`` as a bound on stored timestamps: a bare date includes its
    whole day; "" is no bound."""
    text = (day_or_stamp or "").strip()
    return text + "T99" if len(text) == 10 else text


# ── find ────────────────────────────────────────────────────────────────────

def _weights(terms: List[Tuple[str, "re.Pattern[str]"]], folded: List[str]) -> Dict[str, float]:
    from app.core.rag.vector_store import lexeme_weights

    total = len(folded) or 1
    frequency = {key: sum(1 for text in folded if pattern.search(text)) / total for key, pattern in terms}
    return lexeme_weights([key for key, _ in terms], frequency)


def find(project_id: Optional[str], user_id: Optional[str], query: str = "", *,
         leave_out: Optional[str], since: Optional[str] = None,
         until: Optional[str] = None) -> Dict[str, Any]:
    """The user's own earlier chats of this project that hold the words of
    ``query``, best first; with no query, the newest. Each chat comes with its
    title, the date it was last written, and its matching passages."""
    from app.core import agent_memory
    from app.core.doc_index import _matching_passage

    out: Dict[str, Any] = {"chats": [], "note": NOTE}
    ids = _scope(project_id, user_id, leave_out)  # none: own_messages gives none
    rows = agent_memory.own_messages(ids, user_id, leave_out, (since or "").strip() or None,
                                     _until(until), limit=MAX_MESSAGES + 1)
    if len(rows) > MAX_MESSAGES:
        rows = rows[:MAX_MESSAGES]
        out["not_searched"] = (f"Only the newest {MAX_MESSAGES} messages were searched; "
                               "older ones were not. Narrow the dates to reach them.")
    terms = _terms(query)
    folded = [fold(str(r.get("content") or "")) for r in rows]
    weights = _weights(terms, folded) if terms else {}
    chats: Dict[str, Dict[str, Any]] = {}
    for row, text in zip(rows, folded):  # newest first
        score = sum(weights[key] for key, pattern in terms if pattern.search(text))
        if terms and not score:
            continue
        chat = chats.setdefault(row["conversation_id"], {
            "id": row["conversation_id"], "title": row.get("chat_title") or "",
            "date": _day(row.get("created_at")), "score": 0.0, "hits": []})
        chat["score"] = max(chat["score"], score)
        chat["hits"].append((score, row))
    ranked = sorted(chats.values(), key=lambda c: -c["score"])[:MAX_CHATS]  # stable: newest first among equals
    known = True
    for chat in ranked:
        best = sorted(chat.pop("hits"), key=lambda hit: -hit[0])[:MAX_PASSAGES]
        chat["passages"] = []
        for _score, row in best:
            passage = {"who": USER if row["role"] == "user" else SHOVEL,
                       "date": _day(row.get("created_at")),
                       "text": str(_matching_passage(str(row.get("content") or ""), query or "", PASSAGE_WORDS))}
            if row["role"] == "assistant":
                doc_ids, complete = _document_ids(row)
                passage["documents"] = [{"id": doc_id} for doc_id in doc_ids]
                known = known and complete is True
            chat["passages"].append(passage)
        del chat["score"]
    out["chats"] = ranked
    out[DOCUMENTS_KNOWN] = known
    return out


# ── read ────────────────────────────────────────────────────────────────────

def _figures_from(provenance: Any) -> Any:
    """Where each figure of a stored answer came from, as recorded then."""
    from app.agents import provenance_trail as pt

    if not isinstance(provenance, list) or not provenance:
        return NOT_RECORDED
    out = []
    for entry in provenance:
        if not isinstance(entry, dict) or not entry.get("figure"):
            continue
        kind = entry.get("source")
        if kind in (pt.SOURCE_PROJECT, pt.SOURCE_GENERAL):
            page = entry.get("page")
            where = str(entry.get("doc_name") or entry.get("doc_id") or "a document")
            came = f"document {where}" + (f", page {page}" if page not in (None, "") else "")
        elif kind == pt.SOURCE_CALCULATOR:
            inputs = entry.get("inputs")
            rows = inputs if isinstance(inputs, list) else []
            given = ", ".join(f"{r.get('name')}={r.get('value')}{(' ' + str(r.get('unit'))) if r.get('unit') else ''}"
                              for r in rows if isinstance(r, dict))
            came = f"calculator {entry.get('formula') or entry.get('step') or ''}".strip()
            came += f" with {given}" if given else ""
        elif kind == pt.SOURCE_USER:
            came = "the user"
        elif kind == pt.SOURCE_USER_NOTE:
            came = pt.USER_NOTE_LABEL
        else:
            came = NOT_RECORDED
        out.append({"figure": str(entry["figure"]), "from": came})
    return out or NOT_RECORDED


def _document_ids(row: Dict[str, Any]) -> Tuple[List[str], Optional[bool]]:
    """The documents a stored answer was made from, and whether the record
    says that list is whole (None: no record)."""
    held = row.get("read_documents")
    ids = [str(i) for i in (held or {}).get("ids") or []]
    for entry in row.get("provenance") or []:
        if isinstance(entry, dict) and entry.get("doc_id"):
            ids.append(str(entry["doc_id"]).split("#", 1)[0])
    return list(dict.fromkeys(ids)), (bool(held.get("complete")) if isinstance(held, dict) else None)


def document_states(doc_ids: Iterable[str], project_ids: Iterable[str]) -> List[Dict[str, str]]:
    """Each document as it stands today, as fact: in the project, superseded,
    attached only to the chat it was sent in, or no longer there."""
    from app.core import projects as store

    inside = set(project_ids)
    out = []
    for doc_id in dict.fromkeys(doc_ids):
        doc = store.get_document(doc_id)
        if doc is None or doc.get("project_id") not in inside:
            out.append({"id": doc_id, "state": "no longer there"})
            continue
        name = str(doc.get("original_name") or doc.get("filename") or "")
        meta = store.coerce_document_metadata(doc.get("metadata"))
        if doc.get("superseded_by"):
            state = "superseded by a newer version"
        elif meta.get("session_id"):
            state = "attached only to the chat it was sent in, not a project document"
        else:
            state = "in the project"
        out.append({"id": doc_id, "name": name, "state": state})
    return out


def read(project_id: Optional[str], user_id: Optional[str], chat_id: str,
         from_message: Optional[int] = None, *, current: Optional[str] = None) -> Dict[str, Any]:
    """One of the user's own chats of this project, oldest message first, from
    message number ``from_message`` (1 is the first). ``next`` is the number to
    read on from when the chat is longer than one read. ``current`` is the
    chat being written now, which decides as in ``find`` whether there is
    anything to read at all."""
    from app.core import agent_memory

    out: Dict[str, Any] = {"chat": str(chat_id or ""), "messages": [], "note": NOTE}
    ids = _scope(project_id, user_id, current)
    row = agent_memory.get_conversation(str(chat_id or "")) if ids else None
    bound = row is not None and (row.get("project_id") in ids or any(
        agent_memory.workspace_id_binds(row["id"], pid) for pid in ids))
    if not bound or row.get("owner_id") != user_id:
        out["error"] = "No such chat among this user's earlier chats of this project."
        return out
    out["title"] = row.get("title") or ""
    rows = agent_memory.own_messages(ids, user_id, None, limit=None, only=row["id"])
    rows.reverse()  # oldest first
    start = max(int(from_message or 1), 1)
    used = 0
    out[DOCUMENTS_KNOWN] = True
    for number, message in enumerate(rows, start=1):
        if number < start:
            continue
        text = str(message.get("content") or "")
        if out["messages"] and used + len(text) > READ_CHARS:
            out["next"] = number
            break
        if len(text) > READ_CHARS:
            text = text[:READ_CHARS] + " ... (cut: this one message is longer than a read)"
        used += len(text)
        entry: Dict[str, Any] = {"number": number, "who": USER if message["role"] == "user" else SHOVEL,
                                 "date": _day(message.get("created_at")), "text": text}
        if message["role"] == "assistant":
            entry["figures_from"] = _figures_from(message.get("provenance"))
            doc_ids, complete = _document_ids(message)
            entry["documents"] = document_states(doc_ids, ids)
            if complete is not True:
                out[DOCUMENTS_KNOWN] = False
                entry["documents_note"] = ("The record of which documents this answer was made from "
                                           "is not known to be whole.")
        out["messages"].append(entry)
    if not out["messages"]:
        out["error"] = f"This chat has {len(rows)} messages; there is none from number {start} on."
    return out


# ── what a result of these tools says was said ──────────────────────────────

USER = "user"
SHOVEL = "the Shovel"


def said(result: Any) -> List[Dict[str, Any]]:
    """Each thing a result of ``find`` or ``read`` hands over as said before:
    ``{chat, on, by_user, text}``. Read by the figure check, which dates a
    figure of the answer that is found only here."""
    if isinstance(result, dict) and isinstance(result.get("result"), dict):
        result = result["result"]
    if not isinstance(result, dict):
        return []
    groups = [(str(c.get("id") or ""), c.get("passages")) for c in result.get("chats") or [] if isinstance(c, dict)]
    groups.append((str(result.get("chat") or ""), result.get("messages")))
    return [{"chat": chat, "on": str(item.get("date") or ""), "by_user": item.get("who") == USER,
             "text": str(item.get("text") or "")}
            for chat, items in groups for item in (items if isinstance(items, list) else [])
            if isinstance(item, dict) and item.get("text")]


# ── which documents an answer was made from ─────────────────────────────────

def _documents_in(value: Any, found: List[str]) -> None:
    """Every document a tool result names, wherever it sits in the result:
    a ``document_id`` or ``doc_id`` field, or an entry of a ``documents`` list."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in ("document_id", "doc_id") and isinstance(inner, (str, int)) and str(inner):
                found.append(str(inner).split("#", 1)[0])
            elif key == "documents" and isinstance(inner, list):
                found.extend(str(d["id"]) for d in inner if isinstance(d, dict) and d.get("id"))
            else:
                _documents_in(inner, found)
    elif isinstance(value, list):
        for inner in value:
            _documents_in(inner, found)


def documents_read(tool_messages: Iterable[Dict[str, Any]], evidence: Iterable[Dict[str, Any]],
                   own_tools: Iterable[str] = ()) -> Tuple[List[str], bool]:
    """The documents a turn put in front of the model, and whether that list
    is known to be the whole of it. ``tool_messages`` and ``evidence`` are the
    turn's own record (``answer_exit.Turn``); ``own_tools`` are the tools the
    loop runs itself, which read no document.

    The list is whole only when every tool that ran declares what it returns
    as computed figures or as a search (whose result names its documents), is
    the loop's own, or is a private tool whose result says the record behind
    it is whole (an earlier chat, ``DOCUMENTS_KNOWN``). Any
    other tool may have read something its result does not name."""
    from app.agents.core import tool_registry

    own = set(own_tools)
    ids = [str(row["doc_id"]).split("#", 1)[0] for row in evidence or []
           if isinstance(row, dict) and row.get("doc_id")]
    complete = True
    names: Dict[str, str] = {}
    for message in tool_messages or []:
        for call in message.get("tool_calls") or []:
            names[str(call.get("id") or "")] = str((call.get("function") or {}).get("name") or "")
        if message.get("role") != "tool":
            continue
        name = str(message.get("name") or names.get(str(message.get("tool_call_id") or "")) or "")
        try:
            payload = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            payload = None
        _documents_in(payload, ids)
        spec = tool_registry.result_spec(name) if name else None
        if name in own or (spec is not None and spec.kind in ("computed", "search")):
            continue
        if tool_registry.is_private(name):
            result = payload.get("result") if isinstance(payload, dict) and isinstance(payload.get("result"), dict) else payload
            complete = complete and isinstance(result, dict) and result.get(DOCUMENTS_KNOWN) is True
        else:
            complete = False
    return list(dict.fromkeys(ids)), complete


# ── the list the model sees at the start of a turn ──────────────────────────

def recent_block(project_id: Optional[str], user_id: Optional[str], leave_out: Optional[str]) -> str:
    """The titles and dates of the user's latest chats of this project, as the
    model reads them; "" when the block is off or there are none."""
    if not features.on(FEATURE.name):
        return ""
    from app.core import agent_memory

    ids = _scope(project_id, user_id, leave_out)
    if not ids:
        return ""
    lines = [f"- {_day(c.get('updated_at'))}: {c.get('title') or '(no title)'} (chat {c['id']})"
             for c in agent_memory.own_sessions(ids, user_id, leave_out, limit=RECENT_TITLES)]
    if not lines:
        return ""
    return (RECENT_HEAD + " When the user refers to one, or to something said before, search or "
            "read it with the earlier chats tools. A chat is never a source.\n" + "\n".join(lines))


def is_recent_block(text: Any) -> bool:
    """Whether ``text`` is the recent-chats message ``recent_block`` wrote."""
    return isinstance(text, str) and text.startswith(RECENT_HEAD)
