"""What a driver answer shows as its sources: the passages its own searches
returned, in the shape the chat page's Sources panel reads, and a line
naming each calculation tool it ran.

The same fixed rules as the old path's panel: confidence bands by score
(High >= 0.75, Medium >= 0.5, else Low), a layer label, and names of
documents outside the user's own project scrubbed of identifiers.
Passages that back a figure in the answer come first; otherwise the best
few by score.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from app.agents.core.tool_registry import is_notes

#: Retrieval and navigation tools: their results are passages, not figures.
RETRIEVAL_TOOLS = frozenset({"search_project_documents", "search_general_knowledge",
                             "fetch_document", "list_project_documents", "bill_section_map",
                             "bill_rows_read", "table_rows_read", "programme_file_read",
                             "drawing_measures_read", "drawing_sheet_read", "look_at_page"})


def page_view_tools() -> frozenset:
    """Tools whose reply names a page the model was shown as an image."""
    from app.agents.base import page_view  # lazy: page_view imports the registry

    return frozenset({page_view.LOOK})


def pages_shown(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every page a tool showed the model this turn, in order:
    ``{document_id, filename, page, call_id}``. The picture is never in the
    messages; the tool's reply that names the page is the record of it."""
    by_call = {c.get("id"): (c.get("function") or {}).get("name")
               for m in msgs if m.get("role") == "assistant"
               for c in m.get("tool_calls") or [] if isinstance(c, dict) and isinstance(c.get("function") or {}, dict)}
    out: List[Dict[str, Any]] = []
    for m in msgs:
        if m.get("role") != "tool" or by_call.get(m.get("tool_call_id")) not in page_view_tools():
            continue
        try:
            held = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        res = held.get("result") if isinstance(held, dict) and held.get("ok") else None
        if isinstance(res, dict) and res.get("filename") and isinstance(res.get("page"), int):
            out.append({"document_id": res.get("document_id"), "filename": res["filename"],
                        "page": res["page"], "call_id": m.get("tool_call_id")})
    return out


#: The look-up of encoded knowledge: the entries it matched are the model's
#: reading matter, never rows of the answer nor a calculation.
KNOWLEDGE_LOOKUP = "construction_advisor"
#: Tools whose credit is written elsewhere (the attribution gate credits
#: construction_calc) or that produce no figures.
_NO_CREDIT_LINE = frozenset({"select_hat", "construction_calc", "remember_fact", "delegate_to_agent"})

_LAYER_LABELS = {"own": "Project document", "master_corpus": "Master Corpus",
                 "general_knowledge": "Knowledge base"}
_MAX_SOURCES = 5


def _hits(trail: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in trail:
        if m.get("role") != "tool" or m.get("name") not in RETRIEVAL_TOOLS:
            continue
        try:
            payload = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        out.extend(passages(payload))
    return out


def passages(payload: Any) -> List[Dict[str, Any]]:
    """The passages one retrieval tool's result holds."""
    result = payload.get("result") if isinstance(payload, dict) else None
    found = result.get("results") if isinstance(result, dict) else None
    return [hit for hit in found if isinstance(hit, dict)] if isinstance(found, list) else []


def _confidence(score: float) -> str:
    return "High" if score >= 0.75 else "Medium" if score >= 0.5 else "Low"


def _page(hit: Dict[str, Any]) -> str:
    """A page or section a user can open: a positive page number or a named
    section. -1 / 0 / empty mean "no page" and are never shown."""
    page = hit.get("page")
    if isinstance(page, (int, float)) and not isinstance(page, bool):
        return str(int(page)) if page > 0 else ""
    text = str(page or hit.get("page_or_section") or "").strip()
    return "" if text.lstrip("-").isdigit() and int(text) <= 0 else text


def panel(
    trail: List[Dict[str, Any]],
    provenance: List[Dict[str, Any]],
    answer: str = "",
    calculated: bool = False,
) -> List[Dict[str, Any]]:
    """Sources for the Sources panel, one per document.

    When ``answer`` uses a working document's text (a file read on this
    turn, not a retrieved hit), that file is listed by its shown name and
    hits the answer did not use are left out. With no such use, the best
    retrieved hits stay.
    """
    backing = {str(e.get("doc_id") or "") for e in provenance if e.get("doc_id")}
    backing |= {str(e.get("doc_name") or "") for e in provenance if e.get("doc_name")}
    hits = _hits(trail)
    used_rows: List[Dict[str, Any]] = []
    if (answer or "").strip():
        from app.agents.runtime import _answer_quotes_passage, _working_document_sources

        used_rows = _working_document_sources(answer, trail, {})
        if used_rows:
            def _hit_used(hit: Dict[str, Any]) -> bool:
                doc_id = str(hit.get("document_id") or hit.get("doc_id") or "")
                name = _hit_name(hit)
                if doc_id in backing or name in backing or str(hit.get("filename") or "") in backing:
                    return True
                snippet = str(hit.get("snippet") or hit.get("text") or "")
                return bool(snippet) and _answer_quotes_passage(answer, snippet)

            hits = [hit for hit in hits if _hit_used(hit)]
    if calculated and (answer or "").strip():
        # A calculator answered: only passages the answer actually used are
        # its sources, never the best of whatever the searches returned.
        from app.agents.runtime import _answer_quotes_passage

        def _backs(hit: Dict[str, Any]) -> bool:
            doc_id = str(hit.get("document_id") or hit.get("doc_id") or "")
            name = _hit_name(hit)
            snippet = str(hit.get("snippet") or hit.get("text") or "")
            return bool({doc_id, name, str(hit.get("filename") or "")} & backing) or (bool(snippet) and _answer_quotes_passage(answer, snippet))
        hits = [hit for hit in hits if _backs(hit)]
    hits.sort(key=lambda h: (
        not ({str(h.get("document_id") or h.get("doc_id") or ""), str(h.get("filename") or "")} & backing),
        -float(h.get("score") or 0.0)))
    seen, out = set(), []
    for h in hits:
        doc_id = str(h.get("document_id") or h.get("doc_id") or "")
        layer = str(h.get("origin") or h.get("layer") or "own")
        name = _display_name(h, layer) or doc_id
        if not name or (doc_id or name) in seen:
            continue
        seen.add(doc_id or name)
        score = float(h.get("score") or 0.0)
        out.append({
            "doc_id": doc_id,
            "doc_name": library_title(name) if layer in LIBRARY_LAYERS else name,
            "page_or_section": _page(h),
            "score": round(score, 3),
            "confidence": _confidence(score),
            "layer": layer,
            "layer_label": _LAYER_LABELS.get(layer, "Knowledge base"),
            "ocr": bool(h.get("ocr", False)),
        })
        if len(out) >= _MAX_SOURCES:
            break
    if used_rows and not calculated:
        seen_ids = {str(row.get("doc_id") or "") for row in out}
        seen_names = {str(row.get("doc_name") or "") for row in out}
        extra = [
            row for row in used_rows
            if str(row.get("doc_id") or "") not in seen_ids
            and str(row.get("doc_name") or "") not in seen_names
        ]
        out = [*extra, *out][:_MAX_SOURCES]
    entries = cited_entry_rows(trail, answer)
    if entries:
        out = [*out[:_MAX_SOURCES - min(len(entries), _MAX_SOURCES)], *entries][:_MAX_SOURCES]
    return out


#: How deep a tool result is read for cited entries: a result, its lists of
#: groups and their records.
_ENTRY_DEPTH = 5


def _cited_entries(value: Any, depth: int = 0) -> List[Dict[str, Any]]:
    """Every mapping inside a tool result that names its own source: a
    ``provenance`` with a non-empty ``source`` and a ``credibility_tier``.
    Read to a bounded depth (a result, its lists, their records); deeper
    nesting is another record's payload, not an entry the tool returned."""
    if depth > _ENTRY_DEPTH:
        return []
    if isinstance(value, list):
        return [e for item in value for e in _cited_entries(item, depth + 1)]
    if not isinstance(value, dict):
        return []
    prov = value.get("provenance")
    if (isinstance(prov, dict) and str(prov.get("source") or "").strip()
            and value.get("credibility_tier") is not None):
        return [value]
    return [e for v in value.values() for e in _cited_entries(v, depth + 1)]


def _entry_used(entry: Dict[str, Any], answer: str, written: List[float]) -> bool:
    """The answer used the entry: it writes the entry's computed figure, or
    it quotes the entry's statement."""
    from app.agents.driver.render import _near

    figure = entry.get("result")
    if isinstance(figure, (int, float)) and not isinstance(figure, bool):
        if any(_near(w, float(figure)) for w in written):
            return True
    statement = str(entry.get("statement") or "").strip()
    if statement:
        from app.agents.runtime import _answer_quotes_passage

        return _answer_quotes_passage(answer, statement)
    return False


def cited_entry_rows(trail: List[Dict[str, Any]], answer: str) -> List[Dict[str, Any]]:
    """Panel rows for the cited entries (rules, formulas) the answer used,
    whatever tool returned them. Retrieval passages are rows already.

    The entry's tier travels as given. With no retrieval score, confidence is
    Medium at most, and Low when the entry is unverified or carries a
    warning: a tier is never shown stronger than it is.
    """
    from app.agents.driver.render import _numbers

    written = _numbers(answer)
    entries: List[Dict[str, Any]] = []
    for m in trail:
        if m.get("role") != "tool" or m.get("name") in RETRIEVAL_TOOLS or is_notes(m.get("name")):
            continue
        try:
            payload = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        entries.extend(_cited_entries(payload.get("result") if isinstance(payload, dict) else None))

    def _id(entry: Dict[str, Any]) -> str:
        return str(entry.get("id") or entry.get("rule_id") or "")

    # An evaluation names its rule by id only; the matched entry of the same
    # id carries the title a reader opens.
    titles = {_id(e): str(e.get("title") or "").strip() for e in entries if e.get("title")}
    out: List[Dict[str, Any]] = []
    seen = set()
    for entry in entries:
        entry_id = _id(entry)
        source = str(entry["provenance"]["source"]).strip()
        key = entry_id or source
        if key in seen or not _entry_used(entry, answer, written):
            continue
        seen.add(key)
        unverified = (not entry["provenance"].get("verified_against_standard")
                      or bool(entry.get("warnings")))
        out.append({
            "doc_id": entry_id,
            "doc_name": source,
            "page_or_section": titles.get(entry_id, ""),
            "score": 0.0,
            "confidence": "Low" if unverified else "Medium",
            "layer": "general_knowledge",
            "layer_label": _LAYER_LABELS["general_knowledge"],
            "ocr": False,
            "credibility_tier": entry.get("credibility_tier"),
        })
    return out


# Layers whose files the platform curates, not a user: their stored file
# names are storage keys ("design_values_metric.md") and read as their words.
# A user's own document keeps the name its owner gave it.
LIBRARY_LAYERS = frozenset({"general_knowledge"})
_STORED_NAME_RE = re.compile(r"^(?:.*[\\/])?([^\\/]+?)(?:\.[A-Za-z0-9]{1,5})?$")


def library_title(name: str) -> str:
    """A library file's stored name as words: no folder, no extension, no
    underscores."""
    m = _STORED_NAME_RE.match((name or "").strip())
    base = m.group(1) if m else (name or "")
    if " " in base or "_" not in base:
        return name  # already written as words ("Formwork notes.md")
    return re.sub(r"_+", " ", base).strip() or name


def library_names(trail: List[Dict[str, Any]]) -> Dict[str, str]:
    """{stored file name: title} for every library passage this turn read."""
    out: Dict[str, str] = {}
    for hit in _hits(trail):
        layer = str(hit.get("origin") or hit.get("layer") or "")
        stored = str(hit.get("filename") or hit.get("doc_name") or "").strip()
        if layer in LIBRARY_LAYERS and stored:
            out[stored] = str(hit.get("title") or "").strip() or library_title(stored)
    return out


def document_title(hit: Dict[str, Any]) -> str:
    """The document a passage is from, as the Sources panel names it."""
    layer = str(hit.get("origin") or hit.get("layer") or "own")
    name = _display_name(hit, layer)
    return library_title(name) if layer in LIBRARY_LAYERS else name


def _hit_name(hit: Dict[str, Any]) -> str:
    """What a reader calls a passage's document: its title when the hit
    carries one, then its source label, then the stored file name."""
    for key in ("title", "source_label", "original_name", "filename", "doc_name"):
        value = str(hit.get(key) or "").strip()
        if value:
            return value
    return ""


def _display_name(hit: Dict[str, Any], layer: str) -> str:
    """The name the Sources panel shows for a hit.

    A user's own document keeps the name its owner gave it
    (``original_name`` / ``filename``), never a content-derived title.
    A curated library file (general_knowledge) is titled by its content,
    so ``title`` wins there and ``library_title`` cleans it up afterward.
    """
    if layer in LIBRARY_LAYERS:
        return _hit_name(hit)  # title first
    for key in ("original_name", "filename", "source_label", "title", "doc_name"):
        value = str(hit.get(key) or "").strip()
        if value:
            return value
    return ""


def evaluation_refused(result_of_call: Dict[str, Any]) -> bool:
    """True when the encoded knowledge returned a rule but did not compute it
    (its own ``evaluation_error``)."""
    result = result_of_call.get("result")
    return isinstance(result, dict) and bool(result.get("evaluation_error"))


def tool_credit_lines(calls: List[Dict[str, Any]], said: str = "") -> str:
    """'Calculated with: <tool's display name> (<inputs>)' for each
    calculation tool run -- the name the tool declares, never its id. The
    encoded rules a turn evaluated share one line that names each rule once
    by its own title, however many times it ran. A workflow is credited as
    'Prepared with: <its name>'. A tool that ``said`` (the
    answer and its closing notes) already credits by name is not credited
    again. A tool that reads and does not calculate is credited only where
    ``said`` names what it read: read and left out of the answer, it gave
    the answer nothing."""
    from app.agents.core import tool_registry
    from app.agents.driver import routes
    from app.agents.provenance_trail import OWN_LABEL
    from app.blocks import _knowledge
    from app.lib.source_labels import tool_label

    titles: List[str] = []
    for name, args in calls:
        if name == KNOWLEDGE_LOOKUP and args.get("values"):
            title = str((_knowledge.get_rule(str(args.get("rule_id") or "")) or {}).get("title") or "").strip()
            if title and title not in titles:
                titles.append(title)
    lines = []
    for name, args in calls:
        tool, _, workflow = name.partition(":")
        if tool == routes.RUN_WORKFLOW:
            shown_as = routes.display_name(workflow or str(args.get("workflow") or ""))
            line = f"Prepared with: {shown_as}"
            if shown_as and line not in lines and not _credited(shown_as, said):
                lines.append(line)
            continue
        if (name in RETRIEVAL_TOOLS or name in _NO_CREDIT_LINE or is_notes(name) or (name == KNOWLEDGE_LOOKUP and not args.get("values"))):
            continue
        shown = {k: v for k, v in args.items() if k not in ("message", "user_message", "text", "brief", "code")}
        if name == KNOWLEDGE_LOOKUP:
            shown = {}
        spec = tool_registry.get(name)
        reads = getattr(spec, "credit", "")
        if reads and tool_label(name, {}).lower() not in said.lower():
            continue
        lead = reads or (OWN_LABEL.capitalize() if getattr(spec, "own_working", False) else "Calculated with")
        line = lead + ": " + tool_label(name, shown)
        if name == KNOWLEDGE_LOOKUP and titles:
            line += f" ({'; '.join(titles)})"
        if line not in lines and not _credited(tool_label(name, {}), said):
            lines.append(line)
    return "\n".join(lines)


def _credited(name: str, said: str) -> bool:
    """A credit line of ``said`` ("Source: <name> ...", "Calculated with:
    <name> ...") is this tool's, whatever inputs it lists."""
    return any(rest == name or rest.startswith(name + " (")
               for line in said.split("\n")
               for start, _, rest in [line.strip().partition(": ")] if start in ("Source", "Calculated with", "Prepared with"))
