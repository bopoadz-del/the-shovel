"""Citation provenance — an attribution the turn cannot back is not shipped.

THE INCIDENT (gate battery ``13b2bf7``, 2026-08-31, question F2). The WBS
answer closed with::

    BOQ context: Bill 03 - Example Works (AB-2001-101)

on a project whose contract is AB-2002-202. Three literal checks, not inference:

* ``generate_wbs`` (``app/containers/construction/schedule.py:2235``)
  documents itself "Deterministic template-based: no LLM"; its body contains
  no ``boq``/``bill``/``quantit``/``contract`` token at all. It has no BOQ
  input to read.
* The string ``BOQ context`` does not exist anywhere in this repository.
  Nothing composed that line; the model wrote it.
* The contract id it named belongs to a different contract year than the
  project under discussion.

So the sentence was not a mis-scoped retrieval that a fence could re-scope.
It was prose shaped like a citation, with no retrieval or tool run behind it.

THE RULE (owner's ruling, 2026-09-01): *the model never writes a Source
line.* Citations are rendered from EVIDENCE OBJECTS — retrieval records and
tool-run records with their actual inputs. Any Source / BOQ / contract
attribution in model prose that matches no evidence record is stripped and
the answer flagged "unverified attribution removed".

This module is the sibling of the cost-grounding gate in ``runtime.py``.
That one grounds the FIGURES; this one grounds the claim about WHERE the
figures came from. Same contract: flag-controlled, never raises, and it
edits the attribution only — an answer's content is never rewritten by it.

SCOPE, stated so the edges are known rather than discovered:

* Attributions are policed; content claims are not. "Clause 8.8.1 says X" is
  the numeric/­retrieval guards' business. "Source: AB-2001-101" is this one's.
* When the turn read the corpus at all, only the attribution surface is
  policed (Source lines, ``BOQ context:`` fragments, parenthesised ids), so a
  working answer that discusses a contract in prose is never mangled.
* When the turn read NO corpus — the F2 shape — every attribution in the
  answer is unbacked by construction, and ids the user did not themselves
  name are stripped wherever they appear.
* ``source_class`` is carried on every record and enforced here, and the
  retrieval marker now emits ``class=`` (the owner's numbered item 2), so
  the classes are live rather than a forward fence. ``project_corpus`` and
  ``master_corpus`` may back an identifier attribution; ``knowledge_base``
  and ``template`` may not. A reference note or a blank form is a real
  document and may still be NAMED as a source — what it may not do is lend
  its identifiers to a claim about this project's contract, which is the
  template-quoted-as-the-contract shape.
* A figure a calculator actually returned is credited to that calculation
  and the tool's own notes (the inputs it was given, and the note lines it
  emitted). A retrieved chunk that did not produce the figure — a ``Source:``
  line or an inline "chunk N" — is not that credit. A chunk that supplied a
  governing input may still be named for that input. An answer with no
  calculator result is left untouched.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Iterable, NamedTuple

_LOG = logging.getLogger(__name__)

FLAG_ENV = "CITATION_PROVENANCE_GATE"

UNVERIFIED_NOTE = (
    "\n\n_Unverified attribution removed: this answer named a source that "
    "nothing in this turn actually read. The answer's content is unchanged; "
    "only the unbacked attribution was taken out._"
)

# PREFIX-YEAR-SEQ, identical in shape to
# ``app.core.rag.retriever._CONTRACT_DOC_ID_RE`` so an id this module strips
# is exactly an id that module would have scoped on. Not a \b pattern:
# underscore-glued filenames ("AB-2002-202_Vol 1.pdf") must still match.
_CONTRACT_ID_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,}-\d{4}-\d+)(?![A-Za-z0-9])")

# The F2 form, and the general "BOQ context: ..." attribution it belongs to.
# Leading separator is swallowed so removing the fragment does not leave a
# dangling pipe or bullet behind.
_BOQ_ATTRIB_RE = re.compile(
    r"(?:BOQ|Bill\s+of\s+Quantities)\s+context\s*:[^|\n]*",
    re.IGNORECASE,
)

# A markdown table row. Inside one, every pipe is structure: a stripped cell
# must be left EMPTY, never closed up, or the row loses a column and the table
# stops rendering. Found by the table-row fence test, which the first cut of
# this module failed.
_TABLE_ROW_RE = re.compile(r"^[ \t]*\|.*\|[ \t]*$")

# A "Source:" / "Sources:" attribution line. Only whole lines — an inline
# "source: ..." mid-sentence is prose, and prose is out of scope.
_SOURCE_LINE_RE = re.compile(
    r"^[ \t]*(?:[-*•][ \t]+)?\**[ \t]*Sources?[ \t]*:?\**[ \t]*:?[ \t]*"
    r"\**[ \t]*(?P<body>.+?)[ \t]*\**[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

# An id in running prose is only an attribution when the grammar makes it one.
# Blanket id-stripping would eat standards references -- "ISO-9001-2015"
# matches the contract-id shape exactly -- so the cue is required.
_ATTRIB_CUE_ID_RE = re.compile(
    r"\b(?P<cue>per|from|source|sources|ref\.?|refer\s+to|see|under|cited\s+in|"
    r"according\s+to|as\s+stated\s+in|as\s+set\s+out\s+in|taken\s+from)"
    r"[ \t]+(?P<id>[A-Za-z]{2,}-\d{4}-\d+)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# A parenthesised id directly after a name is an attribution:
# "Bill 03 - Example Works (AB-2001-101)".
_PAREN_ID_RE = re.compile(
    r"[ \t]*\((?:(?:from|per|source|ref\.?|see)[ \t]+)?"
    r"([A-Za-z]{2,}-\d{4}-\d+)\)",
    re.IGNORECASE,
)

# Per-chunk retrieval marker emitted by
# ``app.core.rag.inject.format_chunks_as_system_message``. ``class=`` does not
# exist yet (numbered item 2); it is read here so that when it lands, this
# gate enforces it without another change.
_MARKER_RE = re.compile(
    r"\[doc_id=(?P<doc>[^\s\]]+)\s+chunk=(?P<chunk>\d+)"
    r"(?P<attrs>[^\]]*)\]",
)
_MARKER_SRC_RE = re.compile(r"\bsrc=([^\]]+?)(?=\s+\w+=|$)")
_MARKER_CLASS_RE = re.compile(r"\bclass=([A-Za-z_]+)")
_MARKER_PAGE_RE = re.compile(r"\bpage=(\d+)")
_MARKER_LAYER_RE = re.compile(r"\blayer=([A-Za-z_]+)")

# Chunks that actually carry priced-bill material. A "BOQ context" claim is
# backed only by one of these, never by a chunk that merely says "bill".
_BOQ_SEMANTIC_RE = re.compile(
    r"\b(?:bill\s+of\s+quantit|\bboq\b|priced\s+bill|rate\s+schedule|"
    r"schedule\s+of\s+rates|unit\s+rate)\b",
    re.IGNORECASE,
)

# Tools PROVEN not to retrieve from the project corpus. Each was verified by
# reading its body on 13b2bf7 -- zero corpus/retriev/search_project/rag_/chunk
# references in any of them:
#   generate_wbs            schedule.py:2235   (template scheduler)
#   construction_calc       __init__.py:2164   (deterministic formula registry)
#   resource_histogram      schedule.py:724
#   commissioning_checklist schedule.py:652
#   cash_flow_forecast      boq.py:1709        (reads a BOQ only from its OWN
#                                               payload -- see boq_backed())
#   wir_form                documents.py:2112
# The default for an unlisted tool is "assume it read the corpus", so a new
# tool can never have a legitimate attribution stripped by omission. Adding a
# tool here is a claim about its body and must be verified the same way.
NON_CORPUS_TOOLS: frozenset[str] = frozenset({
    "generate_wbs",
    "construction_calc",
    "resource_histogram",
    "commissioning_checklist",
    "cash_flow_forecast",
    "wir_form",
})

# Source classes whose material may be cited as the project's own words.
#
# ``master_corpus`` is here and ``knowledge_base``/``template`` are not, and
# the asymmetry is deliberate. The master corpus is the company's Master
# Corpus layer: the company's own documents, labelled as that layer on every
# excerpt and cited by their own file names, so refusing its identifiers
# would strip the attribution off every answer that uses it. A curated
# reference note or a blank form is the opposite case -- lending a standard
# form's identifiers to a claim about this contract is exactly the
# template-quoted-as-the-contract defect.
CITABLE_CLASSES: frozenset[str] = frozenset(
    {"project_corpus", "master_corpus", "user"}
)


def _construction_calc_declares_source(text: str) -> bool:
    """True when a ``construction_calc`` result declares a source it is based on.

    The envelope carries ``standard`` (the first of the result's standard /
    code / reference / source keys, else ``"none declared"``). A result may
    also carry its own ``provenance`` (a reference table's
    "owner-supplied ... unverified"). Either is a source the answer may cite,
    so the gate must not treat the turn as having read nothing and strip it.
    """
    try:
        data = json.loads(text or "")
    except (json.JSONDecodeError, TypeError, ValueError):
        _LOG.debug(
            "construction_calc result is not parseable JSON; no declared source",
            exc_info=True,
        )
        return False
    envelope = data if isinstance(data, dict) else {}
    standard = envelope.get("standard")
    result = envelope.get("result")
    provenance = result.get("provenance") if isinstance(result, dict) else None
    declares_standard = (
        isinstance(standard, str) and standard.strip() not in ("", "none declared")
    )
    declares_provenance = isinstance(provenance, str) and provenance.strip()
    return declares_standard or declares_provenance


@dataclass
class EvidenceRecord:
    """One thing that actually happened this turn.

    ``kind`` is "retrieval" (a chunk came back), "tool_run" (a tool executed,
    with the inputs it was actually given) or "user" (the operator's own
    words -- an id the user named is theirs, not a fabrication).
    """

    kind: str
    text: str = ""
    tool: str | None = None
    inputs: str = ""
    source_name: str = ""
    source_class: str = "project_corpus"
    chunk_index: int | None = None
    doc_id: str | None = None
    page: int | None = None
    layer: str | None = None

    @property
    def reads_corpus(self) -> bool:
        if self.kind == "retrieval":
            return bool(self.text.strip())
        if self.kind == "tool_run":
            if (self.tool or "") == "construction_calc":
                # A calculator that declares the source it computed from (a
                # standard / template / reference table) IS citing that
                # source; only a bare computation ("none declared") reads
                # nothing and stays non-corpus.
                return _construction_calc_declares_source(self.text)
            return (self.tool or "") not in NON_CORPUS_TOOLS
        return False

    @property
    def citable(self) -> bool:
        """May an identifier in this record back an attribution?

        A corpus-reading tool run can: ``search_project_documents`` returns
        real document ids. A template scheduler cannot -- that is the whole
        of F2. The operator's own words always can: an id the user typed is
        theirs, not an invention.
        """
        if self.kind == "user":
            return True
        if self.kind == "tool_run":
            return self.reads_corpus
        return self.source_class in CITABLE_CLASSES

    def identifiers(self) -> set[str]:
        blob = " ".join((self.text, self.inputs, self.source_name))
        return {m.group(1).lower() for m in _CONTRACT_ID_RE.finditer(blob)}

    def carries_boq(self) -> bool:
        """True when this record actually holds priced-bill material.

        Retrieval: the chunk is BOQ-semantic. Tool run: the tool was HANDED a
        non-empty ``boq`` payload -- ``cash_flow_forecast`` legitimately works
        that way, and its citation is honest. ``generate_wbs`` has no such
        field at all, which is why F2's line had nothing behind it.
        """
        if self.kind == "retrieval":
            return bool(_BOQ_SEMANTIC_RE.search(self.text))
        if self.kind == "tool_run":
            try:
                args = json.loads(self.inputs) if self.inputs else {}
            except (ValueError, TypeError):
                return bool(_BOQ_SEMANTIC_RE.search(self.inputs))
            if isinstance(args, dict):
                for key in ("boq", "bill_of_quantities", "priced_boq", "rates"):
                    if args.get(key):
                        return True
            return False
        return False


@dataclass
class Evidence:
    """Every record for one turn, and the questions the gate asks of them."""

    records: list[EvidenceRecord] = field(default_factory=list)

    def any_corpus_read(self) -> bool:
        return any(r.reads_corpus for r in self.records)

    def citable_ids(self) -> set[str]:
        ids: set[str] = set()
        for r in self.records:
            if r.citable:
                ids |= r.identifiers()
        return ids

    def user_ids(self) -> set[str]:
        ids: set[str] = set()
        for r in self.records:
            if r.kind == "user":
                ids |= r.identifiers()
        return ids

    def boq_backed(self) -> bool:
        return any(r.carries_boq() for r in self.records)

    def source_names(self, citable_only: bool = False) -> set[str]:
        """Filenames the turn actually read.

        ``citable_only`` narrows to records whose class may back a claim
        about this project. It matters because a filename can CONTAIN a
        contract id: ``AB-2002-202 Contract Template Vol 4.pdf`` is a
        template, and letting its name back a bare ``Source: AB-2002-202``
        is the template-as-contract defect arriving by the back door -- the id
        would be rescued by the
        very document that must not lend it.
        """
        return {
            r.source_name.lower()
            for r in self.records
            if r.source_name and (r.citable or not citable_only)
        }

    def tool_names(self) -> set[str]:
        return {r.tool for r in self.records if r.kind == "tool_run" and r.tool}


def _enabled() -> bool:
    return os.getenv(FLAG_ENV, "1") not in ("0", "false", "False", "")


def _retrieval_records(rag_sys_msg: dict[str, Any] | None) -> list[EvidenceRecord]:
    """One record per retrieved chunk.

    Per-chunk, never one flat blob: the cost gate learned on 2026-07-14 that a
    single block mixing a rate table with a drawing dimension-table reads as
    rate-semantic as a whole and grounds numbers it should not. The same
    applies to a BOQ claim -- a bundle containing one bill chunk must not make
    every other chunk in it look like a bill.
    """
    content = ((rag_sys_msg or {}).get("content") or "") if rag_sys_msg else ""
    if not content.strip():
        return []
    records: list[EvidenceRecord] = []
    matches = list(_MARKER_RE.finditer(content))
    if not matches:
        # Retrieval happened but not in marker form (a non-agent path passing
        # a flat context). One record, corpus-reading, whole blob.
        return [EvidenceRecord(kind="retrieval", text=content)]
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        attrs = m.group("attrs") or ""
        src_m = _MARKER_SRC_RE.search(attrs)
        cls_m = _MARKER_CLASS_RE.search(attrs)
        page_m = _MARKER_PAGE_RE.search(attrs)
        layer_m = _MARKER_LAYER_RE.search(attrs)
        records.append(EvidenceRecord(
            kind="retrieval",
            text=content[start:end].strip(),
            source_name=(src_m.group(1).strip() if src_m else m.group("doc")),
            source_class=(cls_m.group(1).lower() if cls_m else "project_corpus"),
            chunk_index=int(m.group("chunk")),
            doc_id=m.group("doc"),
            page=(int(page_m.group(1)) if page_m else None),
            layer=(layer_m.group(1).lower() if layer_m else None),
        ))
    return records


def excerpt_records(content: str) -> list[EvidenceRecord]:
    """The marked excerpts in ``content``, one record each; empty when
    ``content`` holds no marker. The public reader of the excerpt marker
    (``inject.chunk_marker``): the sources panel folds the evidence loop's
    fetches in with it, so the panel and this gate parse one format once."""
    if not _MARKER_RE.search(content or ""):
        return []
    return _retrieval_records({"content": content})


_TOOL_NAME_RE = re.compile(r"\s*(?:the\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)")


def _platform_bubble(content: str) -> tuple[str, str] | None:
    """``(tool, body)`` for a user-role bubble the platform wrote, else None.

    The platform replays tool output and pre-dispatched runs as user-role
    messages. They are tool runs, not the operator's words: a value in one
    is the tool's, never a figure the user stated.
    """
    from app.agents.runtime import _PREDISPATCH_PREFIX, _TOOL_RESULT_PREFIX

    head = (content or "").lstrip()
    if head.startswith(_TOOL_RESULT_PREFIX):
        rest = head[len(_TOOL_RESULT_PREFIX):]
        name, sep, body = rest.partition("):")
        if sep:
            return name.strip(), body.strip()
        return "", rest
    if head.startswith(_PREDISPATCH_PREFIX):
        match = _TOOL_NAME_RE.match(head[len(_PREDISPATCH_PREFIX):])
        return (match.group("name") if match else ""), head
    return None


def _working_document_records(text: str) -> list[EvidenceRecord]:
    """One retrieval record per file whose whole text a tool returned.

    A fetched document is read evidence the same as a retrieved chunk: a
    Source line naming it, or a figure quoted from it, is backed.
    """
    obj = _parse_dict(text)
    if obj is None:
        return []
    from app.agents.runtime import _working_document_reads

    records: list[EvidenceRecord] = []
    seen: set[str] = set()
    for name, body, doc_id in _working_document_reads([obj, {"result": obj}]):
        key = (doc_id or name).lower()
        if key in seen:
            continue
        seen.add(key)
        records.append(EvidenceRecord(
            kind="retrieval",
            text=body,
            source_name=name,
            doc_id=doc_id or None,
        ))
    return records


def _told_note_records(content: Any) -> list[EvidenceRecord]:
    """One record for a notes tool result whose own result says it is told
    by the user (``told_by_user``), holding the note's data; none otherwise."""
    try:
        payload = json.loads(content or "")
    except (TypeError, ValueError):
        # Not a tool result this module can read: it backs nothing.
        _LOG.debug("a notes tool message that is not JSON backs no figure", exc_info=True)
        return []
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict) or result.get("told_by_user") is not True or "data" not in result:
        return []
    return [EvidenceRecord(kind="user_note", text=json.dumps(result["data"], ensure_ascii=False),
                           source_class="user_note")]


def _is_notes(name: Any) -> bool:
    from app.agents.core.tool_registry import is_notes

    return is_notes(name)


def _message_records(messages: Iterable[dict[str, Any]] | None) -> list[EvidenceRecord]:
    """Tool-run records (name + the arguments actually passed + the result)
    and the operator's own words."""
    records: list[EvidenceRecord] = []
    pending_args: dict[str, str] = {}
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            for tc in (m.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tid = tc.get("id") or fn.get("name") or ""
                args = fn.get("arguments")
                if tid:
                    pending_args[str(tid)] = args if isinstance(args, str) else json.dumps(args or {})
        elif role == "tool":
            name = m.get("name") or None
            if _is_notes(name):
                # The model's own notes are never evidence for a figure, save
                # what the user told: a note the read's own result marks as
                # told by the user backs the figures it holds as the user's,
                # from the notes (never as a document or a calculation).
                records.extend(_told_note_records(m.get("content")))
                continue
            tid = str(m.get("tool_call_id") or "")
            text = str(m.get("content") or "")
            records.append(EvidenceRecord(
                kind="tool_run",
                text=text,
                tool=name,
                inputs=pending_args.get(tid, "") or pending_args.get(str(name), ""),
                source_class="tool",
            ))
            records.extend(_working_document_records(text))
        elif role == "user":
            text = str(m.get("content") or "")
            bubble = _platform_bubble(text)
            if bubble is None:
                records.append(EvidenceRecord(kind="user", text=text, source_class="user"))
                continue
            tool, body = bubble
            records.append(EvidenceRecord(
                kind="tool_run", text=body, tool=tool or None, source_class="tool",
            ))
            records.extend(_working_document_records(body))
            if _MARKER_RE.search(body):
                records.extend(_retrieval_records({"content": body}))
    return records


def _tool_passage_records(messages: Iterable[dict[str, Any]] | None) -> list[EvidenceRecord]:
    """Retrieved passages that came back as a tool's result -- any tool result
    shaped ``{"result": {"results": [{"text": ...}, ...]}}`` -- one record per
    passage. Driver mode retrieves with tools, so this is where its passages
    are; the old path's arrive in the injected retrieval message instead."""
    records: list[EvidenceRecord] = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        try:
            payload = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        result = payload.get("result") if isinstance(payload, dict) else None
        hits = result.get("results") if isinstance(result, dict) else None
        for hit in hits if isinstance(hits, list) else []:
            if not isinstance(hit, dict):
                continue
            # The document search returns {document_id, filename, snippet,
            # score, origin} (live; ``chunk`` on the direct path); other tools
            # may say text / content / doc_name / doc_id.
            body = str(hit.get("snippet") or hit.get("chunk") or hit.get("text")
                       or hit.get("content") or "")
            if not body.strip():
                continue
            page = hit.get("page")
            layer = str(hit.get("layer") or hit.get("origin") or "") or None
            doc_id = hit.get("document_id") or hit.get("doc_id")
            records.append(EvidenceRecord(
                kind="retrieval",
                text=body,
                source_name=str(hit.get("filename") or hit.get("doc_name") or hit.get("original_name")
                                or doc_id or ""),
                source_class=layer if layer in ("general_knowledge", "master_corpus") else "project_corpus",
                chunk_index=hit.get("chunk_index") if isinstance(hit.get("chunk_index"), int) else None,
                doc_id=str(doc_id) if doc_id else None,
                page=page if isinstance(page, int) else None,
                layer=layer,
            ))
    return records


def build_evidence(
    rag_sys_msg: dict[str, Any] | None,
    messages: Iterable[dict[str, Any]] | None,
    *,
    tool_passages: bool = False,
) -> Evidence:
    """The turn's evidence objects. This is what a citation is rendered from.
    ``tool_passages``: also count passages returned by retrieval tools."""
    messages = list(messages or [])
    extra = _tool_passage_records(messages) if tool_passages else []
    return Evidence(records=_retrieval_records(rag_sys_msg) + extra + _message_records(messages))


# A removal leaves a hole. Marking it lets the tidy pass clean up exactly the
# lines that changed -- an answer's markdown tables are full of pipes and
# bullets, and a blanket separator sweep would eat them.
SENTINEL = "\x00"


def _tidy(text: str) -> str:
    """Clean up only the lines a strip actually touched.

    Whole-line context is what tells debris from structure: the same pipe is
    an orphan at the end of a sentence and a column boundary inside a table.
    """
    out: list[str] = []
    for ln in text.split("\n"):
        if SENTINEL not in ln:
            out.append(ln)
            continue
        table_row = bool(_TABLE_ROW_RE.match(ln))
        if table_row:
            # Leave the emptied cell in place; the row keeps its columns.
            ln = re.sub(r"[ \t]{2,}", " ", ln.replace(SENTINEL, ""))
            out.append(ln.rstrip())
            continue
        from app.lib.source_labels import tidy_removal_debris

        ln = tidy_removal_debris(ln, SENTINEL)
        ln = re.sub(r"[ \t]*\|[ \t]*$", "", ln)
        ln = re.sub(r"^([ \t]*)\|[ \t]*", r"\1", ln)
        ln = re.sub(r"[ \t]+([.,;:])", r"\1", ln)
        ln = ln.rstrip()
        if not ln.strip(" \t|-*\u2022"):
            ln = ""
        out.append(ln)
    t = "\n".join(out)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.rstrip()


def _strip_boq_attributions(text: str, ev: Evidence) -> tuple[str, list[str]]:
    """Remove a "BOQ context: ..." claim when no record carries a bill.

    This is the F2 line. ``generate_wbs`` has no BOQ field to read, and no
    chunk was retrieved, so the claim had nothing behind it at all.
    """
    if ev.boq_backed():
        return text, []
    removed = [m.group(0).strip() for m in _BOQ_ATTRIB_RE.finditer(text)]
    if not removed:
        return text, []
    return _BOQ_ATTRIB_RE.sub(SENTINEL, text), removed


def _strip_paren_ids(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove "(AB-2001-101)" when no record names that contract."""
    removed: list[str] = []

    def repl(m: re.Match[str]) -> str:
        if m.group(1).lower() in allowed:
            return m.group(0)
        removed.append(m.group(1))
        return SENTINEL

    return _PAREN_ID_RE.sub(repl, text), removed


def _strip_cued_ids(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Strip "per AB-2001-101" / "as set out in AB-2001-101" in running prose.

    Only reached when NOTHING read the corpus this turn: with no retrieval and
    no corpus-reading tool, an id the operator did not name has no possible
    origin but invention. The cue is required so a standards reference --
    "ISO-9001-2015" matches the contract-id shape exactly -- is never touched.
    The cue word goes with the id; a dangling "per" would read worse than the
    fabrication did.
    """
    removed: list[str] = []

    def repl(m: re.Match[str]) -> str:
        if m.group("id").lower() in allowed:
            return m.group(0)
        removed.append(m.group("id"))
        return SENTINEL

    return _ATTRIB_CUE_ID_RE.sub(repl, text), removed


# A chunk citation ("chunk 40", "file.pdf, chunk 40"). The whole Source
# line is one shape; an inline mention is the other. Both are the credit
# for a figure only when a calculator produced that figure.
_CHUNK_REF_RE = re.compile(r"\bchunks?\s*(\d+)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![\w])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")
_INLINE_CHUNK_RE = re.compile(
    r"[\[【]\s*sources?\s*:\s*[^\]】,]{1,200}?\s*,\s*chunks?\s*\d+\s*[\]】]"
    r"|\(\s*(?:sources?\s*:\s*)?[^()]{0,200}?\s*chunks?\s*\d+\s*\)"
    r"|(?<![\w.])[\w][\w.+-]{0,160}\.(?:pdf|docx?|xlsx?|txt|md|csv)"
    r"\s*,?\s*chunks?\s*\d+"
    r"|(?:\b(?:see|per|from|source|sources)\s+)?\bchunks?\s*\d+\b",
    re.IGNORECASE,
)
_CALC_INPUT_SKIP = frozenset({
    "calculation", "name", "calculator", "params", "input", "text", "formula",
    "message", "query", "project_id", "conversation_id", "user_id", "action",
})


@dataclass
class _CalculatorCredit:
    """One successful calculator envelope and the figure it actually returned."""

    tool: str
    calculation: str
    notes: list[str]
    inputs: dict[str, Any]
    result_numbers: list[float]
    default_lines: list[str] = field(default_factory=list)
    #: (currency code, default line) for a currency the formula stamped
    #: because the user gave none. Stated only when the answer shows it.
    currency_defaults: list[tuple[str, str]] = field(default_factory=list)
    #: envelope_provenance badge for this run: provenance (kernel /
    #: reference_table / improvised), the standard it states, and whether the
    #: figure is certified. Threaded onto the figure entry so the "Why this
    #: answer" panel can show WHERE the number came from, not just that a
    #: calculator produced it.
    envelope: dict[str, Any] = field(default_factory=dict)
    #: S-12a: per-input origin stamped at compose time
    #: ({name: "project_data" | "user_text" | "document:<chunk_id>"}). An
    #: operand not stamped here and not matchable to the user's words or a
    #: retrieved chunk is "unresolved" -- never a guessed "derived" (ruling A).
    input_sources: dict[str, str] = field(default_factory=dict)


def _parse_dict(raw: str) -> dict | None:
    if not raw or not str(raw).lstrip().startswith("{"):
        return None
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        _LOG.debug(
            "citation_provenance: tool payload is not JSON (%s)",
            type(exc).__name__,
        )
        return None
    return obj if isinstance(obj, dict) else None


def _calculation_payload(raw: str) -> dict | None:
    """The ``run_calculation`` envelope, or one wrapped a single level down."""
    obj = _parse_dict(raw)
    if not obj:
        return None
    if obj.get("status") not in (None, "success", "ok"):
        return None
    if obj.get("calculation") and isinstance(obj.get("result"), dict):
        return obj
    inner = obj.get("result")
    if isinstance(inner, dict) and inner.get("status") in (None, "success", "ok"):
        if inner.get("calculation") and isinstance(inner.get("result"), dict):
            return inner
    return None


def _result_numbers(result: dict) -> list[float]:
    """Numeric fields the calculator returned. Notes are prose, not targets."""
    found: list[float] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            if obj != float("inf") and obj == obj:  # not NaN
                found.append(float(obj))
            return
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key == "notes":
                    continue
                walk(val)
            return
        if isinstance(obj, list):
            for val in obj:
                if not isinstance(val, str):
                    walk(val)

    walk(result)
    return found


def _governing_inputs(raw: str) -> dict[str, Any]:
    obj = _parse_dict(raw) or {}
    params = obj.get("params") if isinstance(obj.get("params"), dict) else None
    if params is None and isinstance(obj.get("input"), dict):
        params = obj["input"]
    if params is None:
        params = obj
    clean: dict[str, Any] = {}
    for key, val in params.items():
        if key in _CALC_INPUT_SKIP or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            clean[str(key)] = val
        elif isinstance(val, str) and val.strip():
            clean[str(key)] = val.strip()
        elif isinstance(val, list) and val and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in val
        ):
            # A list-valued operand (e.g. a rate schedule of bands) is not a
            # scalar figure, but dropping it leaves the turn's figure with no
            # visible account of it. Keep it so it surfaces as ONE provenance
            # input row ("<n> bands"); _input_rows collapses it and the
            # individual bands are never matched as credited figures.
            clean[str(key)] = list(val)
    return clean


def _defaulted_run(calculation: str, inputs: str, ask: str) -> bool:
    """A run on signature defaults alone that the operator's ask did not request.

    Its figures are neither the user's nor a document's, so they are not
    credited as an answer to that ask.
    """
    from app.agents.runtime import _defaulted_run_refusal, _unwrap_rag_folded_operator_text

    args = _parse_dict(inputs) or {}
    operator = _unwrap_rag_folded_operator_text(ask or "")
    return _defaulted_run_refusal(calculation, args, operator) is not None


def _statement_credits(tool: str | None, payload: dict,
                       source: str) -> list[tuple[set[float], dict[str, Any]]]:
    """The figures a tool's registered statement (``tool_registry``,
    ``statement=``) says its result states, pooled like a calculator's
    result numbers. A statement credits only a figure it states with the
    source rows behind it (``rows``): a figure worked on numbers nobody gave
    names no rows. One that did not return (``failure``), or states no
    figure, credits nothing; nor does a tool that declares no statement.
    The exit check runs on every answer, so a figure that is not a finite
    number (text, a bool, NaN, inf, an int too large for a float) is read
    as no figure: a stated figure of that kind credits nothing, a row
    figure of that kind is left out."""
    from app.agents.core import tool_registry

    spec = tool_registry.result_spec(str(tool or ""))
    if getattr(spec, "own_working", False):
        return []  # the model's own working: marked as that (``_own_runs``), never as a calculator's
    stater = getattr(spec, "statement", None) or (lambda _result: ())
    try:
        statements = list(stater(payload) or [])
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        _LOG.debug("citation_provenance: %s result states no figure", tool, exc_info=True)
        return []
    out: list[tuple[set[float], dict[str, Any]]] = []
    for st in statements:
        if st.failure or not st.rows:
            continue
        row_figures = st.row_figures if isinstance(st.row_figures, (tuple, list)) else ()
        figures: list[float] = []
        for f in (st.figure, *row_figures):
            try:
                figures.append(float(f) if isinstance(f, (int, float, Decimal))
                               and not isinstance(f, bool) else math.nan)
            except (OverflowError, ValueError):
                figures.append(math.nan)
        if not math.isfinite(figures[0]):
            continue
        out.append(({n for n in figures if math.isfinite(n)},
                    {"source": source, "formula": spec.display_name or spec.name, "inputs": {}}))
    return out


def _call_given_figures(inputs: str) -> list[float]:
    """Every figure a call was GIVEN: each leaf of its arguments (the JSON
    text the call carried), a number as it is (unsigned, as an answer's
    figures are read) and a text leaf read with ``_nums``. Arguments that
    are not JSON, or nest too deep to parse, are read as text."""
    try:
        stack: list[Any] = [json.loads(inputs or "null")]
    except (TypeError, ValueError, RecursionError):
        stack = [str(inputs or "")]
    out: list[float] = []
    while stack:
        leaf = stack.pop()
        if isinstance(leaf, (dict, list)):
            stack.extend(leaf.values() if isinstance(leaf, dict) else leaf)
        elif isinstance(leaf, str):
            out.extend(_nums(leaf))
        elif isinstance(leaf, (int, float)) and not isinstance(leaf, bool):
            out.append(abs(float(leaf)))
    return [n for n in out if math.isfinite(n)]


def _refusal_credits(payload: dict, source: str,
                     inputs: str = "") -> list[tuple[set[float], dict[str, Any]]]:
    """The figures a registered calculator's refusal writes in its reason (the
    envelope's ``error`` sentence, the envelope itself or one level down),
    read as an answer's figures are read. They are what the calculator said,
    never a result: matched directly only, never worked on pairwise.
    A refusal repeats what the call was given; a figure is credited to a
    tool for what it worked out or states of its own, never for a value it
    was merely GIVEN, so every figure that matches one of the call's own
    ``inputs`` (``_call_given_figures``) is left out, and stays with whoever gave
    it. A worked-out figure that happens to equal a given one is therefore
    not credited by this path (the safe side)."""
    from app.lib import formula_registry

    for env in (payload, payload.get("result")):
        if not isinstance(env, dict) or env.get("status") != "error":
            continue
        reason, name = env.get("error"), str(env.get("calculation") or "")
        if isinstance(reason, str) and formula_registry.get(name) is not None:
            given = _call_given_figures(inputs)
            nums = {n for n in _nums(reason)  # 309+ digits read as inf
                    if math.isfinite(n) and not _match(n, given)}
            return [(nums, {"source": source, "formula": name, "inputs": {}})] if nums else []
    return []


def _calculator_credits(ev: Evidence) -> list[_CalculatorCredit]:
    credits: list[_CalculatorCredit] = []
    users = [r.text for r in ev.records if r.kind == "user"]
    user_text = "\n".join(users)
    ask = users[-1] if users else ""
    for rec in ev.records:
        if rec.kind != "tool_run":
            continue
        payload = _calculation_payload(rec.text)
        if payload is None:
            continue
        result = payload["result"]
        calculation = str(payload.get("calculation") or "").strip()
        numbers = _result_numbers(result)
        if not calculation or not numbers:
            continue
        if _defaulted_run(calculation, rec.inputs, ask):
            continue
        notes_raw = result.get("notes") or []
        notes = (
            [str(note) for note in notes_raw if str(note).strip()]
            if isinstance(notes_raw, list) else []
        )
        from app.lib.source_labels import (
            calculator_currency_defaults,
            calculator_default_lines,
            stated_calculator_inputs,
        )

        try:
            from app.lib.construction_formulas import envelope_provenance
            envelope = envelope_provenance(calculation, result)
        except Exception:  # noqa: BLE001 -- a missing badge must not drop the credit
            envelope = {}

        raw_inputs = _governing_inputs(rec.inputs)
        src_map = payload.get("_input_sources")
        src_map = src_map if isinstance(src_map, dict) else {}
        credits.append(_CalculatorCredit(
            tool=rec.tool or "construction_calc",
            calculation=calculation,
            notes=notes,
            inputs=stated_calculator_inputs(calculation, raw_inputs, user_text),
            input_sources={str(k): str(v) for k, v in src_map.items()},
            result_numbers=numbers,
            default_lines=calculator_default_lines(
                calculation, result, user_text, passed=raw_inputs,
            ),
            currency_defaults=calculator_currency_defaults(
                calculation, result, user_text, passed=raw_inputs,
            ),
            envelope=envelope,
        ))
    return credits


def _numbers_in(text: str) -> list[float]:
    found: list[float] = []
    for match in _NUMBER_RE.finditer(text or ""):
        try:
            found.append(float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return found


def _close(left: float, right: float) -> bool:
    tol = 1e-3 * max(1.0, abs(left), abs(right))
    if abs(left - right) <= tol:
        return True
    return abs(round(left, 3) - round(right, 3)) <= 1e-9


def _has_number(text: str, targets: list[float]) -> bool:
    if not targets:
        return False
    return any(
        _close(found, target)
        for found in _numbers_in(text)
        for target in targets
    )


def _answer_commits(answer: str, credit: _CalculatorCredit) -> bool:
    """True when the answer states a figure the calculator returned.

    A figure is read from prose without its sign, and prose states a negative
    amount in more ways than this check could list ("-3", "(3)", "a loss of
    3", "each unit loses 3", "short by 3"). Which of those a sentence means
    is language, and no rule here is keyed on wording: a negative result is
    matched on its size, exactly as a positive one is. The check answers
    where a figure came from, not how the sentence around it reads.
    """
    return _has_number(answer, [abs(target) for target in credit.result_numbers])


def _record_supplies_input(text: str, inputs: dict[str, Any]) -> bool:
    """True when this chunk's words carry a value the calculator was given."""
    low = (text or "").lower()
    for key, val in inputs.items():
        if isinstance(val, str):
            if val.lower() in low:
                return True
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        label = str(key).replace("_", " ").lower()
        if label not in low and str(key).lower() not in low:
            continue
        if _has_number(text, [float(val)]):
            return True
    return False


def _record_backs_figure(rec: EvidenceRecord, credit: _CalculatorCredit) -> bool:
    text = rec.text or ""
    if _has_number(text, credit.result_numbers):
        return True
    return _record_supplies_input(text, credit.inputs)


def _records_for_citation(citation: str, ev: Evidence) -> list[EvidenceRecord]:
    low = (citation or "").lower()
    indexes = {int(n) for n in _CHUNK_REF_RE.findall(citation or "")}
    named = [
        rec for rec in ev.records
        if rec.kind == "retrieval" and rec.source_name and rec.source_name.lower() in low
    ]
    if named and indexes:
        indexed = [rec for rec in named if rec.chunk_index in indexes]
        if indexed:
            return indexed
    if named:
        return named
    if not indexes:
        return []
    return [
        rec for rec in ev.records
        if rec.kind == "retrieval" and rec.chunk_index in indexes
    ]


def _citation_is_false_chunk_credit(
    citation: str,
    ev: Evidence,
    credits: list[_CalculatorCredit],
    answer: str,
) -> bool:
    """A chunk mention crediting a figure the chunk did not produce.

    Kept when the chunk text contains the figure, or a governing input the
    calculator was actually given. No calculator, or no chunk mention, and
    this class does not apply.
    """
    if not credits or not _CHUNK_REF_RE.search(citation or ""):
        return False
    committed = [c for c in credits if _answer_commits(answer, c)]
    if not committed:
        return False
    pool = _records_for_citation(citation, ev)
    if not pool:
        return True
    for rec in pool:
        for credit in committed:
            if _record_backs_figure(rec, credit):
                return False
    return True


def _fmt_credit(credit: _CalculatorCredit) -> str:
    """The credit a user reads: the formula's declared display name and the
    inputs the user stated, the same entry the Sources panel shows. The
    calculator's result notes are the result, not its source."""
    from app.lib.source_labels import calculator_label

    return "Source: " + calculator_label(credit.calculation, credit.inputs)


_MIN_STEM = 5


def _source_name_forms(name: str) -> list[str]:
    """A read document's name as an answer may write it: whole, its base
    name, or the base name without the extension."""
    low = (name or "").strip().lower()
    if not low:
        return []
    base = re.split(r"[\\/]", low)[-1].strip()
    stem = re.sub(r"\.[a-z0-9]{1,5}$", "", base).strip()
    forms = [low, base]
    if len(stem) >= _MIN_STEM:
        forms.append(stem)
    return [f for f in dict.fromkeys(forms) if f]


def _line_names_source(line_low: str, name: str) -> bool:
    """The line names this document, or is a shortened form of its name."""
    if not line_low.strip():
        return False
    for form in _source_name_forms(name):
        if form in line_low or line_low.strip() in form:
            return True
    return False


def _answer_cites_record(text: str, rec: EvidenceRecord) -> bool:
    """True when the answer names this record's chunk or document.

    A retrieved chunk is only the credit for a figure when the answer
    actually cites it -- by chunk index ("chunk 40") or by the document's
    name (whole, base name, or stem). A figure that merely appears in some
    OTHER retrieved chunk must not be credited to that chunk; the answer's
    own citation wins (M13 / UI R8).
    """
    low = (text or "").lower()
    if rec.chunk_index is not None and re.search(
        rf"\bchunks?\s*{rec.chunk_index}\b", low
    ):
        return True
    if rec.source_name:
        return any(form in low for form in _source_name_forms(rec.source_name))
    return False


def _credit_already_present(answer: str, credit: _CalculatorCredit) -> bool:
    return _fmt_credit(credit) in (answer or "")


def _missing_calculator_credit(
    out: str,
    credits: list[_CalculatorCredit],
    answer: str,
) -> str:
    lines: list[str] = []
    for credit in credits:
        if not _answer_commits(answer, credit):
            continue
        if _credit_already_present(out, credit):
            continue
        line = _fmt_credit(credit)
        if line not in lines:
            lines.append(line)
    return "\n".join(lines)


def _strip_inline_chunk_credits(
    text: str,
    ev: Evidence,
    credits: list[_CalculatorCredit],
    answer: str,
) -> tuple[str, list[str]]:
    """Drop an inline chunk credit that is not a whole Source line.

    ``_SOURCE_LINE_RE`` only sees a line that begins with Source. "see chunk
    40" and "(file.pdf chunk 40)" sit in the sentence and used to survive.
    """
    if not credits:
        return text, []
    removed: list[str] = []

    def repl(m: re.Match[str]) -> str:
        if not _citation_is_false_chunk_credit(m.group(0), ev, credits, answer):
            return m.group(0)
        removed.append(m.group(0).strip())
        return SENTINEL

    return _INLINE_CHUNK_RE.sub(repl, text), removed


def _strip_source_lines(
    text: str,
    ev: Evidence,
    credits: list[_CalculatorCredit] | None = None,
    answer: str | None = None,
) -> tuple[str, list[str]]:
    """Drop a Source line whose named sources are all unbacked.

    A line naming something the evidence does have is left alone: the job is
    to remove invention, not to delete correct attributions.

    A filename match is not enough when the line is a chunk credit for a
    figure a calculator returned and that chunk did not produce. The
    calculation's own line (it names the tool) is still kept.
    """
    allowed_ids = ev.citable_ids()
    tools = ev.tool_names()
    credits = credits or []
    judged = text if answer is None else answer
    removed: list[str] = []

    def repl(m: re.Match[str]) -> str:
        body = m.group("body")
        low = body.lower()
        ids = {i.group(1).lower() for i in _CONTRACT_ID_RE.finditer(body)}
        if ids & allowed_ids:
            return m.group(0)
        # Named a document rather than an id: backed when an evidence source
        # name meets it either way round (the answer may shorten the filename,
        # or quote it in full).
        #
        # When the line DOES name an identifier and none of them are allowed,
        # only a citable record's filename may rescue it. Otherwise a template
        # or reference note whose own name carries the contract id would back
        # the attribution the class exists to refuse.
        #
        # That rescue does not cover a chunk credit for a calculator figure
        # the chunk did not produce (Dewatering-p2: the proposal chunk was
        # retrieved, and the factor of safety came from the tool).
        names = ev.source_names(citable_only=bool(ids))
        name_hit = any(_line_names_source(low, n) for n in names)
        if name_hit and not _citation_is_false_chunk_credit(body, ev, credits, judged):
            return m.group(0)
        # A line naming the TOOL that ran is a RENDERED citation, not an
        # invention -- and R3 requires exactly that self-declaration from the
        # template scheduler. Never strip it. The name a user reads (the
        # tool's or the formula's declared display name) is the same citation.
        # The rendered line is the registry label. A Source line the model
        # wrote in its own words, which merely contains that display name,
        # is not the credit.
        from app.lib.source_labels import (
            calculator_label,
            formula_display_name,
            tool_display_name,
        )

        if credits:
            for c in credits:
                label = calculator_label(c.calculation, c.inputs)
                if label and label.lower() in low:
                    lead = re.match(r"[ \t]*(?:[-*•][ \t]+)?", m.group(0))
                    return (lead.group(0) if lead else "") + _fmt_credit(c)
            displays = [formula_display_name(c.calculation) for c in credits]
            shown_now = [t for t in displays if t]
            shown_now.extend(tool_display_name(t) for t in tools)
            if any(name and name.lower() in low for name in shown_now):
                # The calculator did run: the model's own wording of its
                # credit gives way to the rendered one. Nothing unbacked
                # was named, so this is not a removal.
                return SENTINEL
            if "platform calculator" in low:
                removed.append(m.group(0).strip())
                return SENTINEL

        shown = [*tools, *(tool_display_name(t) for t in tools),
                 *(formula_display_name(c.calculation) for c in credits)]
        for t in shown:
            if t and t.lower() in low:
                return m.group(0)
        if ev.any_corpus_read() and not ev.source_names() and not ids:
            # Retrieval happened in a form carrying no source names; the gate
            # cannot judge this line, so it does not touch it.
            return m.group(0)
        removed.append(m.group(0).strip())
        return SENTINEL

    return _SOURCE_LINE_RE.sub(repl, text), removed


# A sentence that points at retrieved material as the authority for a claim.
# The noun is the kind of source; the verb is the claim that it said so.
_RETRIEVAL_AUTHORITY_RE = re.compile(
    r"\b(?:retrieved|excerpts?|commentary|knowledge[-\s]?base|project documents)\b",
    re.IGNORECASE,
)
_CITE_VERB_RE = re.compile(
    r"\b(?:indicates?|shows?|states?|says|said|provides?|specifies|requires?|"
    r"suggests?|according\s+to|as\s+stated|as\s+set\s+out)\b",
    re.IGNORECASE,
)
_DENIAL_RE = re.compile(
    r"\b(?:not|no|never|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|doesn['’]t|"
    r"don['’]t|cannot|can['’]t|without)\b",
    re.IGNORECASE,
)


def _sentence_names_evidence(sentence: str, ev: Evidence) -> bool:
    low = (sentence or "").lower()
    return any(_line_names_source(low, name) for name in ev.source_names())


def _unbacked_retrieval_sentence(sentence: str, ev: Evidence) -> bool:
    """A retrieval citation that names no document this turn actually read."""
    if _RETRIEVAL_AUTHORITY_RE.search(sentence or "") is None:
        return False
    if _CITE_VERB_RE.search(sentence or "") is None:
        return False
    if _DENIAL_RE.search(sentence or ""):
        return False
    return not _sentence_names_evidence(sentence, ev)


def _strip_unbacked_retrieval_prose(
    text: str,
    ev: Evidence,
    credits: list[_CalculatorCredit],
    answer: str,
) -> tuple[str, list[str]]:
    """Drop a retrieval attribution the Sources panel cannot show.

    When a calculator is the credited source of the figure, a sentence that
    cites retrieved material without naming an evidence document is an
    attribution with nothing behind it. A sentence that names a document
    the turn read stays; that document is a source beside the calculator.
    """
    if not any(_answer_commits(answer, credit) for credit in credits):
        return text, []
    removed: list[str] = []
    lines: list[str] = []
    for line in (text or "").split("\n"):
        parts = re.split(r"((?<=[.!?])\s+)", line)
        kept: list[str] = []
        for part in parts:
            if re.fullmatch(r"\s+", part or ""):
                kept.append(part)
                continue
            if _unbacked_retrieval_sentence(part, ev):
                removed.append(part.strip())
                if kept and re.fullmatch(r"\s+", kept[-1] or ""):
                    kept.pop()
                continue
            kept.append(part)
        lines.append("".join(kept).strip())
    if not removed:
        return text, []
    return "\n".join(line for line in lines if line.strip()), removed


def _missing_default_lines(
    out: str,
    credits: list[_CalculatorCredit],
    answer: str,
) -> str:
    lines: list[str] = []
    for line in _credited_default_lines(credits, answer):
        if line not in (out or "") and line not in lines:
            lines.append(line)
    return "\n".join(lines)


def _credited_default_lines(credits: list[_CalculatorCredit], answer: str) -> list[str]:
    """Every default the answer's committed figures rest on.

    A currency default counts once the answer writes that currency: the
    figure is then shown in a unit the user did not give.
    """
    lines: list[str] = []
    for credit in credits:
        if not _answer_commits(answer, credit):
            continue
        lines.extend(line for line in credit.default_lines if line)
        for code, line in credit.currency_defaults:
            if line and re.search(
                rf"(?<![A-Za-z]){re.escape(code)}(?![A-Za-z])", answer or "",
            ):
                lines.append(line)
    return lines


def gate(
    text: str,
    rag_sys_msg: dict[str, Any] | None,
    messages: list[dict[str, Any]] | None,
    *,
    tool_passages: bool = False,
    annotate: bool = True,
) -> str:
    """Strip attributions no evidence record backs; flag the answer when any
    were removed. ``annotate=False`` strips only (one piece of a streamed
    answer; see ``closing_notes``). Content is never rewritten. Never raises -- a gate that can
    break an answer is a gate that gets switched off."""
    try:
        if not _enabled() or not text or not text.strip():
            return text
        ev = build_evidence(rag_sys_msg, messages, tool_passages=tool_passages)
        credits = _calculator_credits(ev)
        removed: list[str] = []

        out, r = _strip_boq_attributions(text, ev)
        removed += r
        out, r = _strip_source_lines(out, ev, credits, text)
        removed += r
        out, r = _strip_unbacked_retrieval_prose(out, ev, credits, text)
        removed += r
        out, r = _strip_inline_chunk_credits(out, ev, credits, text)
        removed += r

        if ev.any_corpus_read():
            out, r = _strip_paren_ids(out, ev.citable_ids())
            removed += r
        else:
            # Nothing read the corpus: every attribution in the answer is
            # unbacked by construction. The operator's own ids still stand.
            allowed = ev.user_ids()
            out, r = _strip_paren_ids(out, allowed)
            removed += r
            out, r = _strip_cued_ids(out, allowed)
            removed += r

        if SENTINEL in out:
            out = _tidy(out)
        if not annotate:
            # A piece of a streamed answer: strip only; the stream adds the
            # calculator credit and the note once, at its end (closing_notes).
            if removed:
                _LOG.warning(
                    "citation_provenance: removed %d unbacked attribution(s): %s",
                    len(removed), removed[:5],
                )
                if any(names_a_reference(r) for r in removed):
                    _REMOVED_IN_PIECE.set(True)
            return text if out == text else out
        credit = _missing_calculator_credit(out, credits, text)
        defaults = _missing_default_lines(out, credits, text)
        extra = "\n".join(part for part in (defaults, credit) if part)
        if not removed and not extra:
            return text if out == text else out
        if removed:
            _LOG.warning(
                "citation_provenance: removed %d unbacked attribution(s): %s",
                len(removed), removed[:5],
            )
        if extra:
            out = out.rstrip() + "\n\n" + extra
        if any(names_a_reference(r) for r in removed):
            out += UNVERIFIED_NOTE
        return out
    except Exception:  # noqa: BLE001 -- a gate must never break an answer
        _LOG.exception("citation_provenance failed; passing answer through")
        return text


import contextvars as _contextvars

# A reference a reader could go and check: a stored file name, or a code,
# volume, table, clause or similar designation carrying its number ("ACI
# 318", "Vol 6", "Table 7.3.1.1", "BS8110").
_FILE_REFERENCE_RE = re.compile(r"\b[\w-]+\.(?:pdf|docx?|xlsx?|md|txt|csv|dwg|xer)\b", re.IGNORECASE)
_DESIGNATION_RE = re.compile(r"\b[A-Z][A-Za-z]{0,11}[ .-]?\d[\d.\-]*")
# The platform's own passage keys (a chunk number, a document id) point at a
# passage too.
_PASSAGE_KEY_RE = re.compile(r"\b(?:chunk|doc[_ ]?id|src)\s*[:#=]?\s*\w*\d", re.IGNORECASE)


def names_a_reference(attribution: str) -> bool:
    """Does a removed attribution name a source a reader could look up? The
    note "named a source that nothing read" is true only for those. A line
    naming no source -- a bare "Sources:" heading, "Source: the platform's
    calculator, on your inputs", "this is general knowledge" -- is removed
    without the note."""
    text = str(attribution or "")
    return bool(_FILE_REFERENCE_RE.search(text) or _DESIGNATION_RE.search(text)
                or _PASSAGE_KEY_RE.search(text))


#: Set when a piece checked with annotate=False had an attribution removed.
_REMOVED_IN_PIECE: "_contextvars.ContextVar[bool]" = _contextvars.ContextVar(
    "citation_removed_in_piece", default=False)


def closing_notes(answer: str, messages: list[dict[str, Any]] | None, *,
                  tool_passages: bool = False, removed: bool = False) -> str:
    """What a streamed answer gets once, at its end: the calculator credit it
    does not already carry, and the note when any piece lost an attribution."""
    try:
        ev = build_evidence(None, messages, tool_passages=tool_passages)
        credits = _calculator_credits(ev)
        credit = _missing_calculator_credit(answer, credits, answer)
        defaults = _missing_default_lines(answer, credits, answer)
    except Exception:  # noqa: BLE001 -- a gate must never break an answer
        _LOG.exception("closing_notes failed; no credit appended")
        credit = ""
        defaults = ""
    extra = "\n".join(part for part in (defaults, credit) if part)
    out = ("\n\n" + extra) if extra else ""
    if removed:
        out += UNVERIFIED_NOTE
    return out


# ── Figure provenance ────────────────────────────────────────────────────────
#
# The same evidence objects, asked one more question: where did each FIGURE in
# the answer come from? Every figure (a number carrying a unit, a currency or a
# percent) gets an entry -- user input, calculator (formula and inputs),
# project document or general knowledge (document and page). A figure with no
# entry is not stated (when enforced): its clause is removed. One mechanism:
# the calculator credit, retrieval records and user words above are what back
# a figure here.

from app.core.currencies import MONEY_CODE_BEFORE_NUMBER
# The optional currency before the number is read through the one table: a word
# code (ALL, TOP, CAD, TMT, ...) counts only with a money-shaped number, so
# "TOP 300 MM" reads as the measurement 300 MM, not a currency-tagged figure.
_PROV_FIGURE_RE = re.compile(
    r"(?<![\w.])(?P<pre>" + MONEY_CODE_BEFORE_NUMBER + r"\s?)?"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?P<post>\s?(?:%|(?:mm|cm|km|m|m2|m²|m3|m³|kg|t|kN|kN/m|kN/m2|kN/m²|MPa|kPa|Pa|"
    r"N/mm2|N/mm²|psi|ksi|(?:working\s|calendar\s)?(?:days?|weeks?|hours?)|months?|years?|hrs?|mins?|kW|kWh|lux|lx|"
    r"°C|L|litres?|liters?|tonnes?|tons?|nos?|sqm|cum)\b))?",
    re.IGNORECASE,
)


def _figure_mentions(text: str) -> list[tuple[re.Match, float]]:
    out: list[tuple[re.Match, float]] = []
    for m in _PROV_FIGURE_RE.finditer(text or ""):
        if not (m.group("pre") or m.group("post") or _scale_written(text, m)):
            continue  # a bare number (clause 4.2, page 12, a year) is not a figure
        try:
            out.append((m, float(m.group("num").replace(",", ""))))
        except ValueError:
            continue
    return out


def _scale_written(text: str, m: re.Match) -> tuple[float, str, int] | None:
    """The multiplier written straight after a figure's number ("22.08 M",
    "4.5 million", "120k"): its factor, the word as written and where it
    ends in ``text``; None when the number carries none. Read through the
    one magnitude table the cost check already reads."""
    from app.agents.runtime import _CG_MAGNITUDE, _CG_SUFFIX_RE

    scale = _CG_SUFFIX_RE.match(text or "", m.end("num"))
    if scale is None:
        return None
    return _CG_MAGNITUDE[scale.group(1).lower()], scale.group(1), scale.end()


def _sizes_written(text: str, m: re.Match, value: float) -> tuple[float, ...]:
    """The sizes a figure mention can be: the number as written and, when a
    multiplier follows it, the number at that scale."""
    scale = _scale_written(text, m)
    return (value,) if scale is None else (value, value * scale[0])


def _held_as_written(text: str, m: re.Match, written: float, decimals: int,
                     held: Iterable[tuple[float, str | None]]) -> bool:
    """True when ``held`` holds the figure mention ``m`` (its number
    ``written`` with its sign, to ``decimals`` places), read as written.

    A multiplier after the number ("22.08 M", "22,080 thousand") makes it
    the same quantity at that scale, to the digits written: it is held by a
    result that is that number times the multiplier, in a unit of the kind
    written after the multiplier (or the currency before the number). A
    short form that is also a unit ("m" is a metre) is that unit against a
    result of the unit's kind, and the multiplier against any other: the
    result on the sheet decides which it is."""
    if held_by_a_tool(written, _mention_unit(text, m), decimals, held):
        return True
    scale = _scale_written(text, m)
    if scale is None:
        return False
    factor, word, end = scale
    as_unit = _unit_kind(word)
    unit = (m.group("pre") or "").strip() or _unit_written_after(text[end:end + 48])
    at_scale = [(n, u) for n, u in held
                if not (as_unit and u and (_unit_kind(u) or ("",))[0] == as_unit[0])]
    return held_by_a_tool(written * factor, unit, decimals - round(math.log10(factor)), at_scale)


def _nums(text: str) -> list[float]:
    from app.core.llm_memory import FIGURE

    out = []
    for tok in FIGURE.findall(text or ""):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


def _match(value: float, pool: Iterable[float]) -> bool:
    return any(_close(value, p) for p in pool)


def _told_words(value: float, notes: Iterable[Any]) -> str:
    """What the told notes hold of the figure matched, in the notes' own
    words: every value of ``notes`` that holds a figure of that size, under
    the name the note keeps it by, exactly as the note holds it. Figures are
    matched by size and no code reads a sign out of a note's text; the reader
    is shown the user's own words next to the answer's figure."""
    from app.core import llm_memory

    lines: list[str] = []
    for note in notes:
        for name, held in llm_memory.note_entries(note):
            if not _match(value, _rescaled(llm_memory.note_figures(held))):
                continue
            words = llm_memory.as_written(held)
            line = f"{name}: {words}" if name else words
            if line not in lines:
                lines.append(line)
    return "; ".join(lines)


def _rescaled(values: Iterable[float]) -> set[float]:
    vals = set(values)
    return vals | {v * 1000 for v in vals} | {v / 1000 for v in vals}


def _working(values: set[float]) -> set[float]:
    """Pairwise working on grounded numbers: a substitution line explains the
    calculator's arithmetic; it does not invent a figure."""
    out: set[float] = set()
    vals = sorted(values)[:40]
    for a in vals:
        for b in vals:
            out.add(a * b)
            out.add(a + b)
            out.add(abs(a - b))
            if b:
                out.add(a / b)
    return out


# Generic quantity and unit words of a figure ask. Stripping them (with the
# question's function words) leaves the subject a cited sentence must name.
_ASK_QUANTITY_UNIT_WORDS = frozenset({
    "day", "week", "month", "year", "hour", "minute",
    "quantity", "amount", "number", "value", "period", "time", "rate", "price",
    "length", "width", "depth", "height", "volume", "area", "weight", "count",
    "mm", "cm", "km", "meter", "metre", "sqm", "cum", "kg", "tonne", "ton",
    "percent", "percentage", "unit", "cost", "m2", "m3",
})


def _asked_subject_tokens(question: str) -> set[str]:
    """The content words of a figure ask: the operator's words left after
    stripping the question's function words and generic quantity/unit words.
    These are the tokens a cited sentence must name when a chunk carries
    competing figures for the asked quantity (B11). No per-case nouns."""
    from app.agents.runtime import _ASK_FUNCTION_WORDS, _singular

    out: set[str] = set()
    for w in re.findall(r"[a-z]{3,}", (question or "").lower()):
        s = _singular(w)
        if w in _ASK_FUNCTION_WORDS or s in _ASK_FUNCTION_WORDS:
            continue
        if s in _ASK_QUANTITY_UNIT_WORDS or w in _ASK_QUANTITY_UNIT_WORDS:
            continue
        out.add(s)
    return out


def _sentence_containing(text: str, value: float) -> str | None:
    """The sentence of a chunk whose numbers hold ``value``, else None."""
    for sent in re.split(r"(?<=[.!?])\s+|\n+", (text or "")):
        if sent.strip() and _match(value, _nums(sent)):
            return sent.strip()
    return None


def _figure_unit(m: re.Match[str]) -> str:
    """A figure mention's unit (or currency), singularised and lowercased."""
    from app.agents.runtime import _singular

    raw = (m.group("post") or m.group("pre") or "").strip().lower()
    return _singular(raw) if raw else ""


def _competing_figure_sentences(
    text: str, value: float, unit: str, subject: set[str],
) -> list[tuple[str, str, float]]:
    """Each competing figure in ``text`` (same unit, not the stated ``value``)
    as ``(shown figure, its sentence, that sentence's subject score)``, in
    first-appearance order and deduped by shown text."""
    out: list[tuple[str, str, float]] = []
    seen: set[str] = set()
    for m2, v2 in _figure_mentions(text):
        if _close(value, v2):
            continue
        if unit and _figure_unit(m2) != unit:
            continue
        shown = m2.group(0).strip()
        if shown in seen:
            continue
        seen.add(shown)
        sentence = _sentence_containing(text, v2) or ""
        out.append((shown, sentence, _subject_score(sentence, subject)))
    return out


def _subject_score(sentence: str | None, subject: set[str]) -> float:
    """The share of the ask's content tokens the cited sentence names, in
    [0, 1], compared after ``_singular`` -- the same form
    ``_asked_subject_tokens`` stores them in. A sentence word names a token
    when it is the token, its plural, or a derived form whose base is the
    token (prefix, min length 4): "builder" names "build", "worker"
    names "work". Only tokens of length >= 4 are
    verifiable; an ask with none scores 0.0 so the ambiguity stays surfaced,
    not hidden (B11)."""
    from app.agents.runtime import _singular, _token_is_noun

    words = {_singular(w) for w in re.findall(r"[a-z]{3,}", (sentence or "").lower())}
    meaningful = [t for t in subject if len(t) >= 4]
    if not meaningful:
        return 0.0
    hits = sum(1 for t in meaningful if any(_token_is_noun(t, w) for w in words))
    return hits / len(meaningful)


def _entry_for_record(
    rec: EvidenceRecord, figure: str, sentence: str | None = None,
) -> dict[str, Any]:
    from app.agents.provenance_trail import SOURCE_GENERAL, SOURCE_PROJECT

    gk = (rec.layer or "") == "general_knowledge"
    entry: dict[str, Any] = {
        "figure": figure, "source": SOURCE_GENERAL if gk else SOURCE_PROJECT,
        "doc_id": rec.doc_id, "doc_name": rec.source_name or None, "page": rec.page,
        "chunk_index": rec.chunk_index,
    }
    if sentence:
        entry["sentence"] = sentence
    return entry


def _input_unit(calculation: str, name: str) -> str:
    """The declared registry unit for one formula input ('' when none/'-')."""
    try:
        from app.lib import formula_registry
        spec = formula_registry.get(calculation or "")
        param = spec.inputs.get(name) if spec is not None else None
    except Exception:  # noqa: BLE001 -- a lookup miss must not drop provenance
        _LOG.debug("input-unit lookup failed for %s.%s", calculation, name, exc_info=True)
        return ""
    unit = "" if param is None else str(getattr(param, "unit", param) or "")
    return "" if unit == "-" else unit


def _input_rows(
    calculation: str,
    inputs: dict[str, Any] | None,
    user_vals: set[float],
    retrievals: list[EvidenceRecord],
    stamped: dict[str, str] | None = None,
    own: list[tuple[str, list[tuple[float, str | None]]]] | None = None,
) -> list[dict[str, Any]]:
    """S-12a: each calculator input as {name, value, unit, source}. The unit is
    the declared registry Param. The source is, in order: the origin STAMPED at
    compose time (project_data / user_text / document:<chunk_id>); else
    user_text when the operator stated the value; else document:<chunk_id> when
    it appears in a retrieved chunk; else the model's own working or its
    assumption (``own``); else "unresolved". An unstamped operand is
    never guessed as "derived" -- that would invent a fact (ruling A)."""
    stamped = stamped or {}
    rows: list[dict[str, Any]] = []
    scaled_user = _rescaled(user_vals)
    for name, value in (inputs or {}).items():
        if isinstance(value, list):
            # A list-valued operand collapses to ONE row: how many entries it
            # holds, no unit. Its source is the origin stamped at compose time,
            # else "unresolved"; the entries are never matched against the
            # user's words or a chunk, so no band is credited as a figure.
            rows.append({"name": name, "value": f"{len(value)} bands",
                         "unit": "", "source": stamped.get(name) or "unresolved"})
            continue
        source = stamped.get(name) or ""
        if not source:
            try:
                fval: float | None = float(value)
            except (TypeError, ValueError):
                fval = None
            if fval is not None and _match(fval, scaled_user):
                source = "user_text"
            elif fval is not None:
                for rec in retrievals:
                    if _match(fval, _nums(rec.text)):
                        cid = rec.doc_id or rec.source_name or "chunk"
                        source = (f"document:{cid}#{rec.chunk_index}"
                                  if rec.chunk_index is not None else f"document:{cid}")
                        break
        rows.append({"name": name, "value": value,
                     "unit": _input_unit(calculation, name),
                     "source": source or _worked_by_itself(value, own or []) or "unresolved"})
    return rows


class _OwnRun(NamedTuple):
    """One run of a tool registered ``own_working``: what the call was given
    and the quantities it returned."""
    given: list[float]
    figures: list[tuple[float, str | None]]


def _own_runs(ev: Evidence) -> list[_OwnRun]:
    """Every run of the model's own working in the turn, by the tool's own
    declaration. A number the call was GIVEN is not the run's figure where the
    run only repeats it; a run that failed returned nothing."""
    from app.agents.core import tool_registry

    runs: list[_OwnRun] = []
    for rec in ev.records:
        spec = tool_registry.result_spec(str(rec.tool or "")) if rec.kind == "tool_run" else None
        payload = _parse_dict(rec.text) if getattr(spec, "own_working", False) else None
        if payload is None or payload.get("ok") is False:
            continue
        held: list[tuple[float, str | None]] = []
        _json_quantities(payload, held)
        given = _call_given_figures(rec.inputs)
        runs.append(_OwnRun(given, [(n, u) for n, u in held if u is not None
                                    and not any(_same_figure(abs(n), a, 12) for a in given)]))
    return runs


def _own_marks(runs: list[_OwnRun], sheet: dict[str, Any] | None
               ) -> tuple[list[tuple[float, str | None]], list[tuple[float, str | None]], dict[str, str]]:
    """The weakest source of each chain: (the runs' figures that rest on no
    assumption, those that rest on one, and per sheet step its mark --
    ``SOURCE_OWN``, ``ASSUMPTION``, or absent for a step that rests on
    neither). An assumption is followed through a run that was given it and a
    step that reads that run's figure, however many times."""
    from app.agents import provenance_trail as pt
    from app.agents.driver import sheet as working_sheet

    results = working_sheet.code_results(sheet)
    under = {row["step"]: working_sheet.givens_under(sheet, row["step"]) for row in results}
    givens = (sheet or {}).get("givens") or []
    guessed = [(float(g["value"]), str(g.get("unit") or "")) for g in givens
               if working_sheet.is_assumption(g) and _finite_number(g.get("value"))]
    assumed = {abs(n) for n, _u in guessed}
    resting: set[int] = set()
    marks: dict[str, str] = {}
    grew = True
    while grew:
        grew = False
        for i, run in enumerate(runs):
            if i not in resting and any(_match(n, _rescaled(assumed)) for n in run.given):
                resting.add(i)
                assumed |= {abs(n) for n, _u in run.figures}
                grew = True
        for row in results:
            own = [g for g in under[row["step"]] if g.get("checked") == pt.SOURCE_OWN]
            if marks.get(row["step"]) != working_sheet.ASSUMPTION and (
                    any(working_sheet.is_assumption(g) for g in under[row["step"]])
                    or any(_finite_number(g.get("value")) and _match(abs(float(g["value"])), assumed)
                           for g in own)):
                marks[row["step"]] = working_sheet.ASSUMPTION
                assumed |= {abs(r["value"]) for r in results if r["step"] == row["step"]}
                grew = True
            elif own:
                marks.setdefault(row["step"], pt.SOURCE_OWN)
    own_figures = [q for i, run in enumerate(runs) if i not in resting for q in run.figures]
    return own_figures, guessed + [q for i in sorted(resting) for q in runs[i].figures], marks


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _worked_by_itself(value: Any, own: list[tuple[str, list[tuple[float, str | None]]]]) -> str:
    """The mark of a calculator input nobody gave but the model's own working
    or an assumption did, "" when neither holds it."""
    from app.lib.formula_registry import value_and_unit

    read = (float(value), "") if _finite_number(value) else value_and_unit(str(value))
    if read is None:
        return ""
    return next((source for source, figures in own
                 if _quantity_given(float(read[0]), read[1] or "", [], figures, [])), "")


class _TurnFigures(NamedTuple):
    """What a turn's evidence holds for its answer's figures. None of it
    depends on the answer's words, so it is read once for all of them."""
    subject_tokens: set[str]
    retrievals: list[Any]
    calc_entries: list[tuple[set[float], dict[str, Any]]]
    stated_entries: list[tuple[set[float], dict[str, Any]]]
    user_vals: set[float]
    told_vals: set[float]
    told_notes: list[Any]
    working: set[float]
    tools_hold: list[Any]
    steps: list[tuple[str, float, list[str]]]
    own: list[tuple[str, list[tuple[float, str | None]]]]


def _turn_figures(rag_sys_msg: dict[str, Any] | None, messages: list[dict[str, Any]] | None,
                  *, enforce: bool, tool_passages: bool) -> _TurnFigures:
    """The turn's evidence, read for the figures it holds."""
    from app.agents import provenance_trail as pt
    from app.agents.driver.sheet import ASSUMPTION

    # S-12a PR-2: a composed project-rate calc (delay_damages_daily) is
    # mirrored as a credited turn so its rate + ACA read project_data, not
    # "unresolved". Display is untouched; this only adds provenance.
    from app.agents.runtime import credit_composed_rate_turns
    credit_composed_rate_turns(messages)
    ev = build_evidence(rag_sys_msg, messages, tool_passages=tool_passages)
    user_vals: set[float] = set()
    for rec in ev.records:
        if rec.kind == "user":
            user_vals = set(_nums(rec.text))  # the latest operator turn wins
    from app.core import llm_memory

    # A told note's figures, read as every told check reads them
    # (llm_memory.note_figures): its values, never its key names.
    told_notes = [json.loads(rec.text) for rec in ev.records if rec.kind == "user_note"]
    told_vals = {n for note in told_notes for n in llm_memory.note_figures(note)}
    retrievals = [r for r in ev.records if r.kind == "retrieval" and r.text]
    # B11: the words of the ask a cited sentence must name when a chunk
    # carries competing figures in the same unit. Derived only on the
    # enforced (exit) path; the record path stays unchanged.
    subject_tokens: set[str] = set()
    if enforce:
        from app.agents.runtime import _latest_operator_ask

        subject_tokens = _asked_subject_tokens(_latest_operator_ask(messages))
    calc_entries: list[tuple[set[float], dict[str, Any]]] = []
    # Every sheet write and step hands the whole sheet back, so the newest
    # one holds every result; the older copies are read by nothing.
    handed = [p["sheet"] for r in ev.records if r.kind == "tool_run"
              for p in [_parse_dict(r.text)] if p and isinstance(p.get("sheet"), dict)]
    sheets: list[dict[str, Any]] = handed[-1:]
    # What the model worked out itself, and what of it rests on an assumption.
    own_figures, assumed_figures, chain = _own_marks(_own_runs(ev), sheets[0] if sheets else None)
    own = [(pt.SOURCE_OWN, own_figures), (ASSUMPTION, assumed_figures)]
    # A tool's stated figures are matched directly and by nothing else:
    # they stay out of the pool the pairwise working is built from.
    stated_entries: list[tuple[set[float], dict[str, Any]]] = []
    for credit in _calculator_credits(ev):
        # A figure is credited to a tool for the number it RETURNED, never
        # for a value it was merely GIVEN: an input came from the user or
        # a document and is already accounted as such. Pooling the inputs
        # let an unrelated attempt (a BOQ op the answer disavows, a probe
        # it did not use) steal the operator's own figure into "Why this
        # answer" (M13 / UI R6).
        nums = set(credit.result_numbers)
        meta: dict[str, Any] = {
            "source": pt.SOURCE_CALCULATOR, "formula": credit.calculation,
            "inputs": _input_rows(credit.calculation, credit.inputs, user_vals,
                                  retrievals, credit.input_sources, own)}
        # The weakest source among a calculation's inputs is its own.
        given_by = {row["source"] for row in meta["inputs"]}
        meta["source"] = next((s for s in (ASSUMPTION, pt.SOURCE_OWN) if s in given_by), meta["source"])
        # Thread the envelope_provenance badge + the default lines onto the
        # entry so "Why this answer" can state WHERE the figure came from
        # (kernel / reference_table / improvised, the standard, certified)
        # and which inputs the formula had to default. S-12a.
        if credit.envelope:
            meta["provenance"] = credit.envelope.get("provenance")
            meta["standard"] = credit.envelope.get("standard")
            meta["certified"] = credit.envelope.get("certified")
        defaults = list(credit.default_lines) + [line for _code, line in credit.currency_defaults]
        if defaults:
            meta["defaults"] = defaults
        calc_entries.append((nums, meta))
    # A platform workflow's own result is a source too: the figures its
    # answer carries (an EVM's CV and EAC, a cash flow's month rows) were
    # produced by the run, not by the model.
    # What the calculators returned, before the workflows are added: the
    # given check below reads a workflow's answer itself, with its signs.
    calculator_numbers = [set(nums) for nums, _meta in calc_entries]
    for rec in ev.records:
        if rec.kind != "tool_run":
            continue
        try:
            payload = json.loads(rec.text or "")
        except (TypeError, ValueError):
            continue
        if (isinstance(payload, dict) and payload.get("ok") and payload.get("workflow")
                and isinstance(payload.get("answer"), str)):
            nums = set(_nums(payload["answer"]))
            if nums:
                calc_entries.append((nums, {"source": pt.SOURCE_CALCULATOR,
                                            "formula": str(payload["workflow"]), "inputs": {}}))
        if isinstance(payload, dict):
            # What the tool declares its result states (``statement=``):
            # only a figure stated with the source rows behind it.
            stated_entries.extend(_statement_credits(rec.tool, payload, pt.SOURCE_CALCULATOR))
            stated_entries.extend(_refusal_credits(payload, pt.SOURCE_CALCULATOR, rec.inputs))
    # A working sheet handed back by a tool run carries the results code
    # wrote on it (a step run by the formula registry). The step is code's
    # arithmetic, but on numbers the model put on the sheet, so a result
    # is a figure from code only when every number it rests on was given
    # by the user (any turn), read from a retrieved passage, or produced
    # by a calculator or workflow run. Otherwise it is the model's own
    # number passed through a formula, and it gets no credit.
    if sheets:
        from app.agents.driver import sheet as working_sheet

        users_gave, tools_gave, passages_gave = _given_sources(
            ev, calculator_numbers, _workflow_answers(ev))
        worked = own_figures + assumed_figures
        # A given a tool result of the turn holds (a table's total, a
        # looked-up rate) was given by that tool.
        tools_gave = tools_gave + [(n, u) for n, u in tool_quantities(ev) if u is not None]
        # A given code marked as the user's own (checked when it was
        # written, possibly in an earlier turn whose message is not in
        # front of this check) is the user's figure when the answer
        # quotes it.
        for sheet_payload in sheets:
            user_vals |= {abs(v) for v in working_sheet.user_givens(sheet_payload)}

        for sheet_payload in sheets:
            for row in working_sheet.code_results(sheet_payload):
                rests = working_sheet.rests_quantities(sheet_payload, row["step"])
                # A number written in the plan that only the model's own
                # working gave makes the step own working too.
                loose = [(n, unit) for n, unit in rests
                         if not _quantity_given(n, unit, users_gave, tools_gave, passages_gave)]
                if all(_quantity_given(n, unit, [], worked, []) for n, unit in loose):
                    mark = chain.get(row["step"]) or pt.SOURCE_CALCULATOR
                    if loose and mark == pt.SOURCE_CALCULATOR:
                        mark = (pt.SOURCE_OWN if all(_quantity_given(n, unit, [], own_figures, [])
                                                     for n, unit in loose) else ASSUMPTION)
                    # The answer's figures are matched on size, so a
                    # result is pooled by its size and credited only to
                    # a figure written with the same sign.
                    calc_entries.append(({abs(row["value"])}, {
                        "source": mark, "formula": row["entry"], "inputs": {},
                        "step": row["step"], "unit": row["unit"],
                        _RESULT_SIGN: row["value"] < 0}))
    calc_pool: set[float] = set()
    for nums, _meta in calc_entries:
        calc_pool |= nums
    # "Working" lets a substitution line through: a pairwise sum, product,
    # difference or quotient of the sizes of grounded numbers. A turn that
    # carries a working sheet has none: there every arithmetic step is a
    # step code ran, so a figure is a tool's result, a passage's figure,
    # the user's own, or a step's result written with the sign code
    # wrote. A figure that is none of these is the model's own -- a step
    # result with its sign turned, or the result of a step that ran on a
    # quantity nobody gave -- and sizes worked pairwise would let exactly
    # those back in (43 and 10 make 33 and 53 whatever the signs were).
    working = _working(_rescaled(calc_pool | user_vals)) if calc_entries and not sheets else set()
    return _TurnFigures(subject_tokens, retrievals, calc_entries, stated_entries, user_vals, told_vals,
                        told_notes, working, tool_quantities(ev), _step_results(sheets), own)


def _mark_figures(text: str, turn: _TurnFigures, enforce: bool) -> list[dict[str, Any]]:
    """Every figure of ``text`` with its source among what the turn holds."""
    from app.agents import provenance_trail as pt

    (subject_tokens, retrievals, calc_entries, stated_entries, user_vals, told_vals,
     told_notes, working, tools_hold, steps, own) = turn
    # A figure present in several retrieved chunks belongs to the chunk
    # the answer CITES, not the first chunk that happens to contain it
    # (an uncited chunk must not steal the credit from the cited one).
    # When the answer cites nothing, the pool is unchanged, so a figure
    # restated without a citation still grounds to the chunk it came from.
    cited = [r for r in retrievals if _answer_cites_record(text, r)]
    attrib_pool = cited + [r for r in retrievals if r not in cited]
    entries: list[dict[str, Any]] = []
    for m, value in _figure_mentions(text):
        fig = m.group(0).strip()
        entry: dict[str, Any] | None = None
        # S1a: attribute a figure to its SOURCE before crediting the user.
        # "user_input" is a claim and must be proved against the user's own
        # numbers only -- but a contract figure gets folded into the operator
        # turn (RAG fold / predispatch), so user_vals is polluted with
        # document numbers. Checking the calculator and the retrieved chunks
        # FIRST means a figure that came from a project/general chunk is
        # credited to that chunk, and user_input is reached only when the
        # value matches the user's numbers AND nothing else produced it. A
        # figure the user never typed can therefore never read user_input.
        written = -value if _written_negative(text, m) else value
        decimals = _written_decimals(m.group("num"))
        sizes = _sizes_written(text, m, value)
        for nums, meta in (*calc_entries, *stated_entries):
            if _RESULT_SIGN in meta:
                # A step's result is one quantity: the answer's figure is
                # it only at the precision written, in a unit of its kind,
                # with the sign code wrote.
                result = [(-n if meta[_RESULT_SIGN] else n, str(meta.get("unit") or "")) for n in nums]
                if not (_held_as_written(text, m, written, decimals, result)
                        or _step_holding(text, m, written, decimals,
                                         [s for s in steps if s[0] == meta["step"]])):
                    continue
            elif not any(_match(size, _rescaled(nums)) for size in sizes):
                continue
            entry = {"figure": fig, **{k: v for k, v in meta.items() if k != _RESULT_SIGN}}
            break
        if entry is None:
            for rec in attrib_pool:
                held = [size for size in sizes if _match(size, _nums(rec.text))]
                if held:
                    if enforce:
                        # B11: sentence-level grounding. The chunk's own
                        # sentence for the figure is recorded with its
                        # subject score -- the share of the ask's content
                        # tokens it names -- kept on every chunk-credited
                        # entry. A chunk holding competing figures in the
                        # same unit caps the credit to the general tier
                        # when that sentence names the subject only weakly,
                        # and when a competing figure's sentence names it
                        # strictly better, the answer gains one line
                        # surfacing that figure as the clause's figure
                        # instead of silently headlining the wrong one.
                        sentence = _sentence_containing(rec.text, held[0])
                        score = _subject_score(sentence, subject_tokens)
                        details = _competing_figure_sentences(
                            rec.text, held[0], _figure_unit(m), subject_tokens)
                        competing = [shown for shown, _sent, _sc in details]
                        entry = _entry_for_record(rec, fig, sentence=sentence)
                        entry["subject_score"] = score
                        if competing:
                            entry["competing"] = competing
                            best = max(details, key=lambda d: d[2])
                            surfaced = best[2] > score
                            if score < 0.5 or surfaced:
                                entry["source"] = pt.SOURCE_GENERAL
                            if surfaced:
                                entry["clause_figure"] = best[0]
                                entry["clause_sentence"] = best[1]
                    else:
                        entry = _entry_for_record(rec, fig)
                    break
        if entry is None and any(_match(size, _rescaled(user_vals)) for size in sizes):
            entry = {"figure": fig, "source": pt.SOURCE_USER}
        if entry is None and any(_match(size, _rescaled(told_vals)) for size in sizes):
            entry = {"figure": fig, "source": pt.SOURCE_USER_NOTE, "doc_name": pt.USER_NOTE_LABEL,
                     "sentence": _told_words(value, told_notes)}
        if entry is None and working and _match(value, working):
            entry = {"figure": fig, "source": pt.SOURCE_CALCULATOR, "working": True}
        # A figure a tool result of this turn holds -- the number at the
        # precision the answer writes it to, in a unit of the same kind --
        # is that tool's figure, whichever tool returned it.
        if entry is None and _held_as_written(text, m, written, decimals, tools_hold):

            entry = {"figure": fig, "source": pt.SOURCE_CALCULATOR, "tool_result": True}
        # Last, because it is the weakest: what the model worked out itself.
        for source, figures in own:
            if entry is None and _held_as_written(text, m, written, decimals, figures):
                entry = {"figure": fig, "source": source, "tool_result": True}
        entries.append(_flagged(entry or {"figure": fig, "source": None},
                                _step_holding(text, m, written, decimals, steps)))
    return entries


def figure_marks(pieces: list[str], messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The marks of an answer's pieces, each read as the exit check reads it
    (``figure_provenance`` with ``enforce`` and ``tool_passages``), with the
    turn's evidence read once for all of them. Never raises."""
    try:
        turn = _turn_figures(None, messages, enforce=True, tool_passages=True)
        return [entry for piece in pieces for entry in _mark_figures(piece, turn, True)]
    except Exception:  # noqa: BLE001 -- a mark must never break an answer
        _LOG.exception("figure_marks failed; the answer carries no marks")
        return []


def figure_provenance(
    text: str,
    rag_sys_msg: dict[str, Any] | None,
    messages: list[dict[str, Any]] | None,
    *,
    enforce: bool = True,
    tool_passages: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Return ``(answer, provenance)``: every figure credited to its source --
    the user's own words, a calculator run (formula and inputs), or a
    retrieved chunk (layer, document, page). The answer is always returned as
    written: a figure that matches none of them stays, on the record with no
    source. Each entry carries ``traces_to`` and the ``flag`` shown with it
    (``_flagged``). With ``enforce`` (the exit check) a figure credited to a
    chunk is also graded on the sentence it came from. Never raises -- on
    failure the answer passes through with an empty record."""
    try:
        # Empty/whitespace text yields no figure mentions, so the normal flow
        # already returns no record; a non-branching guard keeps None-safety
        # without an early-return `if` (which would be an equivalent mutant).
        text = text or ""
        turn = _turn_figures(rag_sys_msg, messages, enforce=enforce, tool_passages=tool_passages)
        return text, _mark_figures(text, turn, enforce)
    except Exception:  # noqa: BLE001 -- a gate must never break an answer
        _LOG.exception("figure_provenance failed; passing answer through")
        return text, []


def _step_results(sheets: list[dict[str, Any]]) -> list[tuple[str, float, list[str]]]:
    """Every step result on the turn's working sheets, the newest sheet first:
    ``(step id, value, units)``. The units are the ones the result can be read
    in: the unit code wrote on it and, when that is a plain count (what a
    formula that works in the caller's own unit declares), the units of the
    quantities the step was worked from."""
    from app.agents.driver import sheet as working_sheet

    out: list[tuple[str, float, list[str]]] = []
    for payload in reversed(sheets):
        for row in working_sheet.code_results(payload):
            units = [row["unit"]]
            if (_unit_kind(row["unit"]) or ("",))[0] == "count":
                units += working_sheet.input_units(payload, row["step"])
            out.append((row["step"], row["value"], units))
    return out


def _quantity_kind(unit: str) -> str | None:
    """What a unit the converter knows counts, before any "per": "volume" for
    m3, m3/week and m3/d/day."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    head = _unit_kind(str(parse_unit(str(unit).strip()).written).split("/")[0])
    return head[0] if head is not None else None


def _another_kind(unit: str, other: str) -> bool:
    """True when two written units clearly name different kinds of quantity
    (a length and a sum of money), or two currencies. The label on a step's
    result can be wrong where its number is right, so units that differ only
    in scale or in what they are per are not another kind; nor is a unit the
    converter does not know."""
    if _two_currencies(unit, other):
        return True
    here, there = _unit_kind(unit), _unit_kind(other)
    if here is None or there is None or here[0] == there[0]:
        return False
    return _quantity_kind(unit) != _quantity_kind(other)


def _step_holding(text: str, m: re.Match, written: float, decimals: int,
                  steps: list[tuple[str, float, list[str]]]) -> str:
    """The id of the first step whose result is the figure ``m`` ("" for
    none): the same number at the digits written, with its sign, whatever the
    unit label says, unless the units name different kinds of quantity
    (``_another_kind``); or the same quantity at another scale."""
    unit = _mention_unit(text, m)
    for step, value, units in steps:
        if _held_as_written(text, m, written, decimals, [(value, u) for u in units]):
            return step
        if ((value < 0) == (written < 0) and _same_figure(abs(value), abs(written), decimals)
                and any(not _another_kind(unit, u) for u in units)):
            return step
    return ""


def _flagged(entry: dict[str, Any], step: str) -> dict[str, Any]:
    """``entry`` with the step its figure traces to (else the calculator or
    tool run credited with it) and the words shown beside the figure."""
    from app.agents import provenance_trail as pt
    from app.agents.driver.sheet import ASSUMPTION

    run = ""
    if entry.get("source") == pt.SOURCE_CALCULATOR:
        run = str(entry.get("step") or entry.get("formula") or "a tool result")
    elif entry.get("source") in (pt.SOURCE_OWN, ASSUMPTION):
        run = str(entry.get("step") or entry.get("formula")
                  or (pt.OWN_LABEL if entry["source"] == pt.SOURCE_OWN else ASSUMPTION))
    traces_to = step or run
    return {**entry, "traces_to": traces_to or None,
            "flag": pt.FLAG_TRACES.format(traces_to) if traces_to else pt.FLAG_UNHELD}


def _finite(value: Any) -> float | None:
    """``value`` as a finite float, None when it is not one (NaN, inf, an
    int too large for a float)."""
    try:
        number = float(value)
    except (OverflowError, ValueError):
        _LOG.debug("citation_provenance: a %s in a tool result is no finite number", type(value).__name__)
        return None
    return number if math.isfinite(number) else None


def _json_quantities(obj: Any, out: list[tuple[float, str | None]]) -> None:
    """Every quantity a tool's result holds, into ``out``: a number with the
    unit its own object names beside it (``"unit"``), "" when it names none;
    text is read as ``_given_quantities`` reads a passage."""
    if isinstance(obj, dict):
        unit = obj.get("unit")
        unit = unit.strip() if isinstance(unit, str) else ""
        for value in obj.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = _finite(value)
                if number is not None:
                    out.append((number, unit))
            else:
                _json_quantities(value, out)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _json_quantities(value, out)
    elif isinstance(obj, str) and not _is_an_identifier(obj):
        out.extend(_given_quantities(obj))


#: A machine name: one token that starts with a letter and joins its words
#: with an underscore ("asphalt.compaction_trial_30m", "formula:rebar_weight").
#: Nobody writes a quantity with an underscore, so a figure inside such a name
#: is part of the name, not a figure of the call or of its result.
_IDENTIFIER = re.compile(r"[A-Za-z][\w.:/-]*_[\w.:/-]*")


def _is_an_identifier(text: str) -> bool:
    """True when ``text`` is a whole machine name (``_IDENTIFIER``)."""
    return _IDENTIFIER.fullmatch(text.strip()) is not None


def _stated_numbers(ev: Any) -> list[float]:
    """The figures the turn's computed tools state of their own: a
    calculator's result numbers and what each declared statement states with
    the rows behind it (``_statement_credits``)."""
    out = [float(n) for credit in _calculator_credits(ev) for n in credit.result_numbers]
    for rec in ev.records:
        payload = _parse_dict(rec.text or "") if rec.kind == "tool_run" else None
        if isinstance(payload, dict):
            for nums, _meta in _statement_credits(rec.tool, payload, ""):
                out.extend(float(n) for n in nums)
    return out


def tool_quantities(ev: Any) -> list[tuple[float, str | None]]:
    """What the turn's tool results hold, as quantities: each number a tool
    RETURNED, with the unit the result gives it. By the kind of result the
    tool declares (``tool_registry``), never by its name:

    * a result that did not return (``ok`` false) holds nothing;
    * notes are the model's own and hold nothing;
    * a computed tool holds what it states (``_stated_numbers``) and nothing
      else of its result: a figure worked on numbers nobody gave, or one its
      statement cannot read, is not stated;
    * a search tool holds what it read;
    * a tool that declares no kind holds its result only when every number
      the call was given was itself given (by the user, a passage, or a tool
      result before it): otherwise the result may be worked on the model's
      own numbers.

    The model's own numbers are not a tool's: a number the call was GIVEN
    (its arguments) is left out of that call's result, where a tool only
    repeats it; and a working sheet handed back by a sheet tool is left out
    whole -- its givens are what the model wrote, and its step results are
    credited by the step check, which asks what each rests on."""
    from app.agents.core import tool_registry

    out: list[tuple[float, str | None]] = []
    stated: list[float] | None = None
    users, _tools, passages = _given_sources(ev, [])
    for rec in ev.records:
        if rec.kind != "tool_run" or not rec.text:
            continue
        payload = _parse_dict(rec.text)
        if isinstance(payload, dict) and (isinstance(payload.get("sheet"), dict) or payload.get("ok") is False):
            continue
        kind = getattr(tool_registry.result_spec(str(rec.tool or "")), "kind", "")
        if kind == "notes":
            continue
        held: list[tuple[float, str | None]] = []
        _json_quantities(payload if payload is not None else rec.text, held)
        given: list[tuple[float, str | None]] = []
        _json_quantities(_parse_dict(rec.inputs or "") or (rec.inputs or ""), given)
        if kind == "computed":
            stated = _stated_numbers(ev) if stated is None else stated
            held = [(n, u) for n, u in held if any(_same_figure(abs(n), abs(s), 12) for s in stated)]
        elif kind != "search":
            before = [(n, u) for n, u in out if u is not None]
            if not all(_quantity_given(n, u or "", users, before, passages) for n, u in given):
                continue
        asked = [abs(n) for n, _u in given]
        out.extend((n, u) for n, u in held if not any(_same_figure(abs(n), a, 12) for a in asked))
    return out


def _same_figure(held: float, written: float, decimals: int) -> bool:
    """True when ``held`` is ``written`` at the precision it was written to:
    ``held`` rounded to ``decimals`` places gives ``written`` (12.79 for
    12.7879, 13,528,032 for 13528032.0000002; never 12.8 for 12.7)."""
    return abs(held - written) <= 0.5 * 10 ** (-decimals) + 1e-9 * max(1.0, abs(written))


def _written_decimals(token: str) -> int:
    """The decimals a figure is written with ("1,250.50" -> 2, "40" -> 0)."""
    return len(token.split(".")[1]) if "." in token else 0


def held_by_a_tool(number: float, unit: str, decimals: int,
                   held: Iterable[tuple[float, str | None]]) -> bool:
    """True when a tool result of the turn holds the quantity ``number
    unit``, written to ``decimals`` places, with its sign.

    * The result names a unit of the same kind: the same quantity at this
      unit's scale (0.5 h for 30 min; 0.1279 for 12.79 %).
    * The result names a unit of another kind, or another currency: another
      quantity, never this one, whatever the digits.
    * The result gives the number bare: the unit is a reading of it; and a
      share written in percent (or any unit of a pure number) is that pure
      number at the unit's scale.
    * ``unit`` is none the converter compares: the number alone."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    kind = _unit_kind(unit)
    pure = parse_unit("%").dimension  # the kind of a unit that scales a pure number
    for n, u in held:
        if u is None or (n < 0) != (number < 0):
            continue  # a digit inside a written unit; or the other sign
        other = _unit_kind(u)
        if kind is not None and other is not None:
            if (other[0] == kind[0] and not _two_currencies(unit, u)
                    and _same_figure(abs(n) * other[1] / kind[1], abs(number), decimals)):
                return True
            continue
        if _same_figure(abs(n), abs(number), decimals):
            return True
        if kind is not None and kind[0] == pure and _same_figure(abs(n) / kind[1], abs(number), decimals):
            return True
    return False


def _mention_unit(text: str, m: re.Match) -> str:
    """The unit a figure mention is written with, as the converter reads it:
    as written, else singular and lowercase ("days" -> "day"); "" for none.

    The mention pattern stops at the first unit it knows, which may be only
    the head of the unit written ("m" of "m*m", of "m/day"). The unit is the
    longest run of words after the number the converter reads as one, so a
    unit written in words ("m3 per day", "m3 a day") is the unit it reads
    ("m3/day"); else the whole word after the number: read by the converter
    when it knows it, and otherwise no unit the converter compares ("": the
    number alone) -- never its head, which names another kind of quantity."""
    post = (m.group("post") or "").strip()
    tail = text[m.end("num"):m.end("num") + 48]
    word = _UNIT_AFTER_FIGURE.match(tail) if post else None
    whole = (_unit_written_after(tail) or word.group(1).split()[0].rstrip(".")) if word else post
    if whole.lower() != post.lower():
        return whole if _unit_kind(whole) is not None else ""
    raw = post or (m.group("pre") or "").strip()
    return raw if _unit_kind(raw) is not None else _figure_unit(m)


def _given_pools(ev: Any, produced: Iterable[Iterable[float]]) -> tuple[set[float], list[list[float]]]:
    """What was given to the platform in ``ev``: the figures of every user
    message, each with the sign it was written with, and of every
    ``produced`` set (calculator and workflow results), rescaled, and the
    figures of each retrieved passage."""
    pool = _rescaled(n for rec in ev.records if rec.kind == "user" for n in _given_figures(rec.text))
    for nums in produced:
        pool |= _rescaled(nums)
    return pool, [_given_figures(r.text) for r in ev.records if r.kind == "retrieval" and r.text]


#: On a sheet step's entry: whether its result is negative (not shown).
_RESULT_SIGN = "_negative"


def _written_negative(text: str, mention: re.Match) -> bool:
    """True when the figure ``mention`` found in ``text`` is written with a
    minus, by the formula registry's rule for a sign inside a sentence (a
    hyphen after a digit or a word is a range or a compound, not a minus)."""
    from app.lib import formula_registry

    for start in {mention.start("num"), mention.start()}:
        head = text[:start].replace("\u2212", "-")
        sign = re.search(formula_registry.FIGURE_SIGN + r"$", head)
        if sign and sign.group(0) == "-":
            return True
    return False


def _given_figures(text: str) -> list[float]:
    """The figures written in ``text``, each with its sign, read with the
    formula registry's own rule for a sign inside a sentence (a hyphen after
    a digit or a word is a range or a compound, not a minus); a decimal
    written without its zero (".5") is read as one."""
    from app.lib import formula_registry

    figure = formula_registry.FIGURE_SIGN + r"(?:\d[\d,]*(?:\.\d+)?|(?<![\w.,])\.\d+)"
    return [float(tok.replace(",", "")) for tok in re.findall(figure, (text or "").replace("−", "-"))]


_FIGURE_WRITTEN = (r"(?:\d[\d,]*(?:\.\d+)?|(?<![\w.,])\.\d+)")
_UNIT_WORD = r"[A-Za-z%\u00b0\u00b5\u03bc\u2030][^\s,;:()\[\]]*"
_UNIT_AFTER_FIGURE = re.compile(rf"[ \t]?({_UNIT_WORD}(?:[ \t]{_UNIT_WORD}){{0,2}})")


def _unit_written_after(tail: str) -> str:
    """The unit written straight after a figure (``tail`` is the text that
    follows it): the longest run of up to three words the unit converter
    knows ("m", "kN/m2", "working days"); "" when the figure stands bare or
    is followed by words that are no unit ("12 long", "67 per m3")."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    m = _UNIT_AFTER_FIGURE.match(tail or "")
    if not m:
        return ""
    words = m.group(1).split()
    for end in range(len(words), 0, -1):
        head = " ".join(words[:end]).rstrip(".")
        if head and parse_unit(head) is not None:
            return head
    return ""


_UNIT_LETTERS_BEFORE = re.compile(r"[A-Za-z\u00b0\u00b5\u03bc/]+$")


def _part_of_a_unit(source: str, start: int, end: int) -> bool:
    """True when the figure at [start, end) is the tail of a written unit:
    the 3 of "m3", the 2 of "kN/m2". It is read as a figure (as
    ``_given_figures`` reads it) but nobody gave it as a number."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    lead = _UNIT_LETTERS_BEFORE.search(source[max(0, start - 16):start])
    return bool(lead) and parse_unit(lead.group(0) + source[start:end].rstrip(",")) is not None


def _given_quantities(text: str) -> list[tuple[float, str | None]]:
    """The quantities written in ``text``: each figure with its sign (as
    ``_given_figures`` reads it) and the unit written straight after it --
    "" for a bare figure, None for a figure that is itself part of a unit
    ("m3")."""
    from app.lib import formula_registry

    source = (text or "").replace("\u2212", "-")
    out: list[tuple[float, str | None]] = []
    for m in re.finditer(formula_registry.FIGURE_SIGN + _FIGURE_WRITTEN, source):
        unit = (None if _part_of_a_unit(source, m.start(), m.end())
                else _unit_written_after(source[m.end():m.end() + 48]))
        out.append((float(m.group(0).replace(",", "")), unit))
    return out


def _unit_kind(unit: str) -> tuple[str, float] | None:
    """What kind of quantity a written unit measures and its scale to that
    kind's base unit ("mm" -> length, 0.001). None for no unit, for one the
    converter does not know, and for one a scale alone does not convert (an
    offset, or a conversion that needs another input): such a figure is held
    to the number check alone."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    head = str(unit or "").strip()
    parsed = parse_unit(head) if head else None
    if parsed is None or parsed.needs or parsed.offset or not parsed.scale:
        return None
    return parsed.dimension, float(parsed.scale)


def _currencies(unit: str) -> set[str]:
    """The currencies a written unit names: the code of "SAR", of "SAR/m2".
    The word "currency" itself names none (an amount in whichever one)."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit, unit_key

    head = str(unit or "").strip()
    parsed = parse_unit(head) if head else None
    out: set[str] = set()
    for part in str(parsed.written if parsed is not None else "").split("/"):
        atom = parse_unit(part.strip()) if part.strip() else None
        if atom is not None and atom.dimension == "currency" and unit_key(part) != unit_key(atom.dimension):
            out.add(part.strip())
    return out


def _two_currencies(unit: str, other: str) -> bool:
    """True when two written units name different currencies. The converter
    reads every currency code as one kind at one scale: it holds no rate
    between two of them, so the same number in SAR and in USD (in SAR/m2 and
    in USD/m2) is two quantities, never one."""
    named, others = _currencies(unit), _currencies(other)
    return bool(named) and bool(others) and named != others


def _workflow_answers(ev: Any) -> list[str]:
    """The answer text of every platform workflow that ran in ``ev``."""
    out: list[str] = []
    for rec in ev.records:
        if rec.kind != "tool_run":
            continue
        try:
            payload = json.loads(rec.text or "")
        except (TypeError, ValueError):
            continue
        if (isinstance(payload, dict) and payload.get("ok") and payload.get("workflow")
                and isinstance(payload.get("answer"), str)):
            out.append(payload["answer"])
    return out


def _given_sources(ev: Any, produced: Iterable[Iterable[float]], produced_texts: Iterable[str] = ()
                   ) -> tuple[list[tuple[float, str]], list[tuple[float, str]], list[list[tuple[float, str]]]]:
    """What was given to the platform in ``ev``, as quantities: the users'
    messages; what the tools gave (each ``produced`` number, bare, and the
    quantities written in each of ``produced_texts`` -- a workflow's answer,
    read with its signs); and each retrieved passage."""
    users = [q for rec in ev.records if rec.kind == "user" for q in _given_quantities(rec.text)]
    tools = [(float(n), "") for nums in produced for n in nums]
    tools += [q for text in produced_texts for q in _given_quantities(text)]
    passages = [_given_quantities(r.text) for r in ev.records if r.kind == "retrieval" and r.text]
    return users, tools, passages


def _quantity_given(number: float, unit: str, users: list[tuple[float, str]],
                    tools: list[tuple[float, str]], passages: list[list[tuple[float, str]]]) -> bool:
    """True when the quantity ``number unit`` was given to the platform.

    A number with no unit (or one whose kind the converter cannot compare) is
    held to the number check alone, as ``_given_to_us`` does it. A number
    WITH a unit is a quantity, and it was given only when
    * a source wrote that very quantity -- the same kind of unit and, at this
      unit's scale, the same number ("12 m" for 12 m, for 12,000 mm), or
    * a source wrote the number bare, so the unit is a reading of it.
    A number the sources wrote only with another unit is another quantity:
    12 mm is not the user's when the user wrote 12 m, and nor is 12,000 m;
    nor is an amount in one currency one in another (``_two_currencies``)."""
    kind = _unit_kind(unit)
    if kind is None:
        return _given_to_us(number, _rescaled(n for n, _u in list(users) + list(tools)),
                            [[n for n, _u in passage] for passage in passages])
    written = list(users) + list(tools) + [q for passage in passages for q in passage]
    for n, u in written:
        other = _unit_kind(u or "")
        if (other is not None and other[0] == kind[0] and not _two_currencies(unit, u or "")
                and _close(n * other[1] / kind[1], number)):
            return True
    bare = _rescaled(n for n, u in list(users) + list(tools) if _bare(u))
    return _given_to_us(number, bare, [[n for n, u in passage if _bare(u)] for passage in passages])


def _bare(unit: str | None) -> bool:
    """A figure written with no unit the converter can compare -- and not a
    digit inside a unit ("m3"), which is no figure of its own."""
    return unit is not None and _unit_kind(unit) is None


def given_check(messages: list[dict[str, Any]] | None, *, tool_passages: bool = True):
    """A check ``(number, unit="") -> str`` for a turn's messages so far: who
    gave the quantity -- ``"user"`` (a user message), ``"calculator"`` (a
    calculator's result or a workflow's answer), ``"passage"`` (a retrieved
    passage), ``"tool"`` (another tool result of the turn,
    ``tool_quantities``), ``SOURCE_OWN`` (the model's own working,
    ``_own_runs``) -- or ``""`` when nobody did (``_quantity_given``). The working
    sheet marks a given with it when the given is written, so a given checked
    in one turn stays checked in the next, where the message that carried it
    is no longer in front of the check."""
    from app.agents.provenance_trail import SOURCE_OWN

    ev = build_evidence(None, messages, tool_passages=tool_passages)
    users, tools, passages = _given_sources(
        ev, [set(c.result_numbers) for c in _calculator_credits(ev)], _workflow_answers(ev))
    held = [(n, u) for n, u in tool_quantities(ev) if u is not None]
    own = [q for run in _own_runs(ev) for q in run.figures]

    def check(number: float, unit: str = "") -> str:
        if _quantity_given(number, unit, users, [], []):
            return "user"
        if _quantity_given(number, unit, [], tools, []):
            return "calculator"
        if _quantity_given(number, unit, [], [], passages):
            return "passage"  # a passage a search read is the passage's, cited as one
        if _quantity_given(number, unit, [], held, []):
            return "tool"
        return SOURCE_OWN if _quantity_given(number, unit, [], own, []) else ""

    return check


def _given_to_us(number: float, given_pool: set[float], passages: list[list[float]]) -> bool:
    """True when ``number`` was given to the platform, with its sign: it is in
    ``given_pool`` (the users' messages and the calculator and workflow
    results, rescaled) or in one of the retrieved ``passages``. A number
    found in neither is the model's own -- and so is a given figure with its
    sign turned (-43 written as 43)."""
    return _match(number, given_pool) or any(_match(number, nums) for nums in passages)
