"""The catalogue: one JSON entry, in one format, for every formula, tool,
workflow, skill and knowledge file the platform registers -- the whole
registry, not a chosen few -- built by code from the registries themselves.

The model is given the short index (``index_lines``: one line per entry,
``id | kind | name | for``, in a fixed order) and the ``catalogue_lookup``
tool, which returns the full entries for the ids it names. Nothing here
reads a question; nothing here is typed per entry. An optional declaration
an entry's registry does not carry yet is listed in that entry's ``gaps``.

Entry fields: ``id`` (``<kind>:<registry name>``), ``kind``, ``name``,
``for`` (one line; also the index line), ``inputs`` (name, label, type,
unit, range ``[lo, hi]`` with either bound null when not declared, required,
basis; ``lower_bound_excluded: true`` only on an input whose range begins
above its lower bound), ``outputs`` (name, unit, main),
``when_to_use``, ``when_not``, ``standard``, ``examples`` (invented figures
only), ``feeds`` / ``fed_by`` (formulas: an output that is another formula's
input of the same name and unit), ``code`` (how the entry is called),
``source`` (the registry and the file the entry was generated from),
``stamps`` (``verified`` / ``tested`` / ``approved``; ``tested`` is the
registry's own certification, the other two are never set here) and
``gaps``.

``kernel`` is a kind of the format with no registry on this build: it holds
no entries until one exists. ``document_type`` holds one entry, read from the
document-type table: what each kind of project document holds.
"""
from __future__ import annotations

import copy
import functools
import inspect
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from app.agents.driver.catalogue_knowledge import (
    is_file, kb_entries, markdown_headings, markdown_sections, with_own_text,
)

#: Every kind an entry may have, in index order.
KINDS = ("formula", "tool", "workflow", "skill", "kernel", "knowledge", "document_type")

#: The optional declarations an entry is checked for; a missing one is a gap.
DECLARED = ("when_to_use", "when_not", "examples")

#: The kind of a calculator's entry: its id is ``formula:<calculation>``.
FORMULA = "formula"

#: The kind of a workflow's entry: its id is ``workflow:<name>``.
WORKFLOW = "workflow"

LOOKUP = "catalogue_lookup"
#: What a user reads while the model looks entries up.
LOOKUP_NAME = "Platform catalogue"

#: At most this many entries per lookup: the tool is never the whole
#: catalogue.
MAX_LOOKUP = 12

#: ... and at most this many characters of entries. The whole result (the
#: entries and the ``not_returned`` / ``unknown`` names on top of them) is
#: then held to the loop's tool-result limit by ``lookup`` itself, so the
#: loop never cuts it (app.agents.driver.loop._TOOL_RESULT_CHARS, 20000,
#: less the 2000 kept for those names: ``LOOKUP_MARGIN``).
LOOKUP_CHARS = 18000

#: An index line's ``for`` text is cut to this many characters.
FOR_CHARS = 160

_LOG = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _one_line(text: Any, limit: int = FOR_CHARS) -> str:
    line = re.sub(r"\s+", " ", str(text or "")).strip()
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def _source_file(obj: Any) -> str:
    """The file that holds the callable's own body. A wrapper made with
    functools.wraps (range hold, default disclosure) is looked through:
    which wrapper is outermost depends on import order, the body does not."""
    try:
        path = inspect.getsourcefile(inspect.unwrap(obj)) or ""
    except (TypeError, ValueError):
        # A built-in or a C callable has no source file: the entry says so.
        _LOG.debug("catalogue: no source file for %r", obj, exc_info=True)
        return ""
    return os.path.relpath(path, _ROOT).replace(os.sep, "/") if path else ""


#: On an input whose declared range does not include its lower bound
#: ("more than 0"): present and true only then.
LOWER_BOUND_EXCLUDED = "lower_bound_excluded"


def _input(name: str, p: Any) -> Dict[str, Any]:
    unit = getattr(p, "unit", "") or ""
    lo, hi = getattr(p, "lo", None), getattr(p, "hi", None)
    entry = {"name": name, "label": getattr(p, "label", "") or name.replace("_", " "),
             "type": getattr(p, "kind", "") or "",
             "unit": "" if unit == "-" else unit,
             "range": [lo, hi] if lo is not None or hi is not None else None,
             "required": bool(getattr(p, "required", False)),
             "basis": getattr(p, "basis", "") or ""}
    if lo is not None and getattr(p, "above_lo", False):
        # The range begins ABOVE its lower bound: said in the entry, so the
        # reader of "range": [0, 5] is not told that 0 is accepted.
        entry[LOWER_BOUND_EXCLUDED] = True
    if getattr(p, "choices", ()):
        entry["choices"] = [{"value": value, "means": meaning} for value, meaning in p.choices]
    return entry


def _gaps(entry: Dict[str, Any], extra: Tuple[str, ...] = ()) -> List[str]:
    gaps = [k for k in DECLARED if not entry.get(k)]
    if not entry.get("for"):
        gaps.insert(0, "for")
    return gaps + list(extra)


def _entry(kind: str, key: str, **fields: Any) -> Dict[str, Any]:
    entry = {"id": f"{kind}:{key}", "kind": kind, "name": "", "for": "", "inputs": [],
             "outputs": [], "when_to_use": "", "when_not": "", "standard": None,
             "examples": [], "feeds": [], "fed_by": [], "code": {}, "source": {},
             "stamps": {"verified": None, "tested": None, "approved": None}, "gaps": []}
    entry.update(fields)
    return entry


def _formula_entries() -> List[Dict[str, Any]]:
    from app.lib import formula_registry as fr

    out = []
    copies: Dict[str, set] = {}
    for spec in fr.all_specs():
        params = fr.parameters(spec)
        entry = _entry(
            "formula", spec.name, name=spec.display_name,
            inputs=[_input(k, p) for k, p in params.items()],
            outputs=[{"name": k, "unit": "" if u == "-" else u, "main": k == spec.main_output}
                     for k, u in spec.outputs.items()],
            when_to_use=spec.when_to_use, when_not=spec.when_not,
            standard=spec.standard or None,
            examples=[dict(e) for e in spec.examples],
            code={"tool": "construction_calc", "calculation": spec.name},
            source={"registry": "formula", "owner": spec.owner, "file": _source_file(spec.fn)},
            stamps={"verified": None,
                    "tested": {"by": "formula_registry.certified"} if fr.certified(spec.name) else None,
                    "approved": None})
        entry["for"] = _one_line(spec.description)
        gaps = ("standard",) if not spec.standard else ()
        entry["gaps"] = _gaps(entry, gaps)
        out.append(entry)
        copies[entry["id"]] = copied_outputs(spec.fn, params)
    _link_formulas(out, copies)
    return out


def copied_outputs(fn: Any, inputs: Any) -> set:
    """The outputs a formula hands back as one of its own inputs, unchanged:
    an output named like an input, or a key of a returned dict literal whose
    value is a bare parameter of the function. Such an output is what the
    caller gave, not a result, so it feeds nothing. Read from the code's own
    structure; a function whose source cannot be read copies only by name."""
    import ast
    import textwrap

    names = set(inputs)
    copied = set(names)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError) as exc:
        _LOG.debug("catalogue: no source for %r (%s); copies read by name only", fn, exc)
        return copied
    params = set(inspect.signature(fn).parameters) | names
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            for key, value in zip(node.value.keys, node.value.values):
                if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                        and isinstance(value, ast.Name) and value.id in params):
                    copied.add(key.value)
    return copied


def _link_formulas(entries: List[Dict[str, Any]], copies: Optional[Dict[str, set]] = None) -> None:
    """``feeds`` / ``fed_by``: formula A feeds formula B when one of A's
    outputs is one of B's inputs by the same name and the same unit, and A
    works that output out: an output A only hands back from its own inputs
    (``copied_outputs``) is the caller's figure, not A's, and links nothing."""
    copies = copies or {}
    takes: Dict[Tuple[str, str], List[str]] = {}
    for e in entries:
        for i in e["inputs"]:
            if i["unit"]:
                takes.setdefault((i["name"], i["unit"]), []).append(e["id"])
    by_id = {e["id"]: e for e in entries}
    for e in entries:
        copied = copies.get(e["id"], set()) | {i["name"] for i in e["inputs"]}
        for o in e["outputs"]:
            if o["name"] in copied:
                continue
            for target in takes.get((o["name"], o["unit"]), []):
                if target != e["id"] and target not in e["feeds"]:
                    e["feeds"].append(target)
                    by_id[target]["fed_by"].append(e["id"])
    for e in entries:
        e["feeds"].sort()
        e["fed_by"].sort()


def _tool_entries() -> List[Dict[str, Any]]:
    from app.agents.core import tool_registry

    tool_registry.load()
    # Only what the driver path offers: a tool that declares it is not for
    # this path is neither indexed nor explained (the same declaration the
    # tool list and the executor read).
    offered = set(tool_registry.driver_tools())
    out = []
    for name, spec in sorted(tool_registry._TOOLS.items()):
        if name not in offered:
            continue
        described = ((tool_registry.schema_of(spec) or {}).get("function") or {}).get("description") or ""
        entry = _entry(
            "tool", name, name=spec.display_name,
            inputs=[_input(k, p) for k, p in tool_registry.params_of(spec).items()],
            outputs=[{"name": "result", "unit": "", "kind": spec.kind}] if spec.kind else [],
            when_to_use=spec.when_to_use, when_not=spec.when_not,
            examples=[dict(e) for e in spec.examples],
            code={"tool": name},
            source={"registry": "tool", "owner": spec.owner, "file": _source_file(spec.handler)})
        entry["for"] = _one_line(described)
        entry["gaps"] = _gaps(entry, ("params",) if spec.params is None else ())
        out.append(entry)
    return out


def _workflow_entries() -> List[Dict[str, Any]]:
    from app.agents.driver import routes

    declared = routes.cards()
    out = []
    for name in routes.catalogue():
        card = declared.get(name) or {}
        entry = _entry(
            "workflow", name, name=routes.display_name(name),
            inputs=[{"name": k, "label": str(v), "type": "", "unit": "", "range": None,
                     "required": False, "basis": ""} for k, v in (card.get("inputs") or {}).items()],
            outputs=[{"name": "deliverable", "unit": "", "main": True}] if card.get("produces") else [],
            when_to_use=str(card.get("use_when") or "").strip(),
            code={"tool": routes.RUN_WORKFLOW, "workflow": name},
            source={"registry": "workflow", "file": "config/workflow_cards.yaml" if card else ""})
        entry["for"] = _one_line(card.get("produces"))
        entry["gaps"] = _gaps(entry, () if card else ("card",))
        if card.get("needs"):
            entry["needs"] = str(card["needs"]).strip()
        out.append(entry)
    return out


def _skill_entries() -> List[Dict[str, Any]]:
    from app.agents import catalog

    out = []
    for hat in sorted(catalog.list_hats(), key=lambda h: h.discipline.value):
        for proc in (hat.playbook.procedures or []) if hat.playbook else []:
            name = f"{hat.discipline.value}.{proc.id}"
            entry = _entry(
                "skill", name, name=proc.title,
                inputs=[{"name": "inputs", "label": proc.inputs.strip(), "type": "text", "unit": "",
                         "range": None, "required": True, "basis": ""}] if proc.inputs.strip() else [],
                outputs=[{"name": "output", "unit": "", "main": True, "label": proc.output.strip()}],
                when_to_use=proc.purpose.strip(),
                # A procedure's refusals are what it must not do: its when-not.
                when_not=proc.refusals.strip(),
                code={"hat": hat.discipline.value, "procedure": proc.id},
                fed_by=sorted(set(proc.runs_on)),
                source={"registry": "skill", "file": f"app/agents/manifests/{hat.id}.json",
                        "lineage": proc.lineage},
                # The method itself, under the manifest's own field names and
                # in its order: the steps, when it is done, and the hat's
                # binding rules over every procedure it holds.
                steps=list(proc.steps), done_when=proc.done_when.strip(),
                rules=(hat.playbook.rules or "").strip())
            # The procedure's worked example is words: shown as invented and
            # not run (no calculator checks a chain of words).
            if proc.example.strip():
                entry["examples"] = [{"invented": True, "run": False, "chain": proc.example.strip()}]
            entry["for"] = _one_line(f"{proc.title}: {proc.purpose}")
            entry["gaps"] = _gaps(entry, ("inputs:structured",))
            out.append(entry)
    return out


def knowledge_dir() -> str:
    from app.core.knowledge_seed import KNOWLEDGE_DIR

    return KNOWLEDGE_DIR


def _knowledge_summary(text: str) -> Tuple[str, str]:
    """The file's first heading (the one ``markdown_sections`` leaves out
    as the file's name: both read ``markdown_headings``), and its first
    line of prose."""
    title = next(iter(markdown_headings(text)), "")
    prose = ""
    for stripped in (line.strip() for line in text.splitlines() if line.strip()):
        if stripped.startswith(("#", "|", ">", "-", "*", "```")):
            continue
        prose = stripped
        break
    return title, prose


def _knowledge_entries() -> List[Dict[str, Any]]:
    root = knowledge_dir()
    out = []
    names = sorted(f for f in os.listdir(root) if f.endswith(".md")) if os.path.isdir(root) else []
    for filename in names:
        with open(os.path.join(root, filename), encoding="utf-8", errors="replace") as f:
            text = f.read()
        title, prose = _knowledge_summary(text)
        stem = filename[:-3]
        entry = _entry(
            "knowledge", stem, name=title or stem.replace("_", " "),
            code={"tool": "search_general_knowledge"},
            source={"registry": "knowledge", "file": f"docs/knowledge/{filename}",
                    "sections": markdown_sections(text)})
        entry["for"] = _one_line(prose)
        entry["gaps"] = _gaps(entry)
        out.append(entry)
    return out


def _document_kind_entries() -> List[Dict[str, Any]]:
    """ONE entry for the project document index: every kind the index types
    a document as (``app.core.doc_types``: ``config/document_types.yaml``
    plus the runtime custom types), each with its own description and what
    the table says a document of that kind ``holds``, so the model knows in
    which kind of document a date, a rate, a quantity or a bill row is to be
    searched for. After the kinds come the table's ``reading`` lines: how
    a figure read from the documents is used, whatever its kind. Read from
    the table, never from a project's documents; the document list (``list_project_documents``) gives each document's
    kind. No kind in the table: no entry."""
    from app.core import doc_types

    kinds = []
    for t in sorted(doc_types.list_types(), key=lambda t: str(t.get("name") or "")):
        name = str(t.get("name") or "").strip()
        if not name:
            continue
        kinds.append({"kind": name, "is": str(t.get("description") or "").strip(),
                      "holds": [str(h).strip() for h in (t.get("holds") or []) if str(h).strip()],
                      "fields": [str(f) for f in (t.get("expected_fields") or [])]})
    if not kinds:
        return []
    entry = _entry("document_type", "project_documents", name="Project document kinds",
                   code={"tool": "list_project_documents"},
                   source={"registry": "document_type", "file": "config/document_types.yaml"})
    entry["kinds"] = kinds
    entry["for"] = _one_line("Which kind of project document holds what: "
                             + ", ".join(k["kind"] for k in kinds if k["holds"]))
    entry["when_to_use"] = " ".join(
        f"A {k['kind']} document ({k['is'] or k['kind']}) holds {'; '.join(k['holds'])}."
        for k in kinds if k["holds"])
    entry["when_to_use"] = " ".join([entry["when_to_use"]] + doc_types.reading()).strip()
    entry["gaps"] = _gaps(entry)
    return [entry]


_BUILDERS = (_formula_entries, _tool_entries, _workflow_entries, _skill_entries, _knowledge_entries,
             kb_entries, _document_kind_entries)

#: One state of what the builders read -> (the registries' own entries, the
#: same entries with the approved files' hints), each in the fixed order;
#: and, under ``_stored_entries``' keys, the kernel and sheet entries lookup
#: reads for that state.
_CACHE: Dict[Any, Any] = {}
_CACHE_LOCK = threading.RLock()


def one_thread(fn):
    """``fn`` fills and clears a store that every turn reads: one thread at a time."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with _CACHE_LOCK:
            return fn(*args, **kwargs)
    return run


def _knowledge_state() -> Tuple[Tuple[str, int, int], ...]:
    root = knowledge_dir()
    if not os.path.isdir(root):
        return ()
    state = []
    for name in sorted(f for f in os.listdir(root) if f.endswith(".md")):
        st = os.stat(os.path.join(root, name))
        state.append((name, st.st_mtime_ns, st.st_size))
    return tuple(state)


def _state_key() -> Any:
    """What every builder reads: the formula and tool registries, the
    workflows and their cards, the hats' procedures and the knowledge
    files. A change in any of them is a new key, so no kind is stale."""
    from app.agents import catalog
    from app.agents.core import tool_registry
    from app.agents.driver import routes
    from app.blocks import _knowledge
    from app.agents.driver import catalogue_files, kernel_packs, sheets
    from app.core import doc_types
    from app.lib import formula_registry

    tool_registry.load()
    return (tuple((s.name, id(s)) for s in formula_registry.all_specs()),
            tuple((n, id(s)) for n, s in sorted(tool_registry._TOOLS.items())),
            # A block switched on or off changes which tools are explained.
            tuple(tool_registry.unavailable()), tuple(tool_registry.params_off()),
            tuple(routes.catalogue()), id(routes.cards()),
            tuple(id(h) for h in catalog.list_hats()),
            _knowledge_state(),
            # The knowledge base reloads when its file changes; the file's
            # identity (path, mtime, size, inode) is part of the state.
            _knowledge.kb_identity(),
            # The catalogue files' hints are read into the entries; a file
            # added, removed or rewritten is a new state.
            catalogue_files.identity(),
            # The kernel packs' approved lines are read into the entries the
            # same way; a pack added, removed or rewritten is a new state.
            kernel_packs.identity(),
            # The sheet layout decides which switched-on lines a turn
            # carries and which wait on a sheet; a rewritten layout is a new
            # state.
            sheets.identity(),
            # The document-type table (built-in file and custom types).
            doc_types.identity())


def order(entry: Dict[str, Any]) -> Tuple[int, str]:
    """The fixed order: by kind (``KINDS``), then by id."""
    return KINDS.index(entry["kind"]), entry["id"]


@one_thread
def _built() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The three lists for the current state, built once per state of what
    the builders read (``_state_key``: a registered, replaced or removed
    formula, tool, workflow, card, skill, knowledge file, catalogue file or
    kernel pack is never stale): the registries' own entries, the entries
    with the catalogue files' approved hints, and those with the packs'
    approved lines on top."""
    key = _state_key()
    if key not in _CACHE:
        _CACHE.clear()
        from app.agents.driver import catalogue_files

        registry = sorted((e for build in _BUILDERS for e in build()), key=order)
        # An approved file's hint fills a when_to_use / when_not the registry
        # leaves empty and gives the entry its approved purpose as ``for``
        # (``catalogue_files.enrich``); nothing else changes.
        hinted = sorted(catalogue_files.enriched(registry), key=order)
        # An approved, non-stale pack line feeds the same fields through the
        # same build (``catalogue_files.apply_pack_lines``); a line that is
        # not approved or is stale changes nothing.
        taught = sorted(catalogue_files.apply_pack_lines(
            hinted, _packs_or_empty()), key=order)
        _CACHE[key] = (registry, hinted, taught)
    return _CACHE[key]


def _packs_or_empty() -> Dict[str, Any]:
    """Every shipped kernel pack, or none when they cannot be loaded (the
    fault is logged; the entries then keep the registries' and files'
    text)."""
    from app.agents.driver import kernel_packs

    try:
        return kernel_packs.load()
    except kernel_packs.KernelPackError as exc:
        import logging

        logging.getLogger(__name__).error(
            "kernel packs not used (the entries keep the registries' and files' text): %s", exc)
        return {}


@one_thread
def switched_off() -> frozenset:
    """Every catalogue id (``tool:x``, ``workflow:x``, ``formula:x`` ...) that
    has a line in a shipped kernel pack, loaded here, and no line of it says
    ``approved``: the owner's switch alone. A stale line (its fingerprint no
    longer that of the code facts) is a fault the pack check reports; its
    teaching is not used (``kernel_packs.approved_lines``), but it does not
    switch the item off. The one source both the teaching and the offer read: what this names is not
    offered to the model. An id with no pack line is not named here. Built
    once per state of the packs and the registries."""
    from app.agents.driver import kernel_packs

    from app.agents.core import tool_registry
    from app.agents.driver import routes
    from app.lib import formula_registry

    # Keyed on what this reads and nothing more: the packs, and the
    # registries that say which lines are loaded here. The whole catalogue
    # state (``_state_key``) also stats every catalogue and knowledge file,
    # and this is asked on every step of a turn.
    tool_registry.load()
    key = ("switched_off", kernel_packs.identity(),
           tuple((s.name, id(s)) for s in formula_registry.all_specs()),
           tuple((n, id(t)) for n, t in sorted(tool_registry._TOOLS.items())),
           tuple(routes.catalogue()))
    if key not in _CACHE:
        for old in [k for k in _CACHE if isinstance(k, tuple) and k[:1] == ("switched_off",)]:
            del _CACHE[old]
        packs = _packs_or_empty()
        basis = kernel_packs._entries() if packs else {}
        lined, on = set(), set()
        for pack in packs.values():
            for part, line in kernel_packs._lines(pack):
                lined.add(line["id"])
                if line["approved"]:
                    on.add(line["id"])
            away = {ref.split("/", 1)[1] for ref in kernel_packs.not_loaded(pack, basis)}
            lined -= away
        _CACHE[key] = frozenset(lined - on)
    return _CACHE[key]


def registry_entries() -> List[Dict[str, Any]]:
    """Every entry as the registries alone declare it, no file's hint and no
    pack line read in, in the fixed order: what a catalogue file's facts are
    checked against. Each caller gets its own copy."""
    return copy.deepcopy(_built()[0])


def hinted_entries() -> List[Dict[str, Any]]:
    """Every entry with the approved files' hints but no pack line, in the
    fixed order: the basis a kernel pack is stamped against and checked
    against (``kernel_packs._entries``), so an approved line never changes
    the facts it is stamped by. Each caller gets its own copy."""
    return copy.deepcopy(_built()[1])


def entries() -> List[Dict[str, Any]]:
    """Every entry, with the approved files' hints and the approved,
    non-stale pack lines, in the fixed order: what the model reads (the
    index and ``lookup``). Each caller gets its own copy."""
    return copy.deepcopy(_built()[2])


def kernel_entries() -> List[Dict[str, Any]]:
    """One entry per kernel, by the id a turn's teaching groups it under
    (``kernel:<id>``): every discipline kernel (``catalogue_files.kernel_entries``)
    and every shipped pack's kernel, each carrying under ``teaching`` that
    kernel's switched-on teaching whole, chains included -- the very items a
    turn carries under the kernel id (``kernel_packs.kernel_teaching``).
    What lookup returns for a kernel id; not in the index (the turn's
    teaching already names every kernel id that has any)."""
    from app.agents.driver import catalogue_files, kernel_packs

    packs = _packs_or_empty()
    out = {e["id"]: e for e in catalogue_files.kernel_entries()}
    for kid in packs:
        out.setdefault(kid, _entry("kernel", kid.split(":", 1)[-1]))
    basis = kernel_packs._entries() if packs else {}
    # A chain on with a step that is off is held here as on every turn.
    held = kernel_packs._held(packs, basis) if packs else {}
    for kid, entry in out.items():
        teaching = kernel_packs.kernel_teaching(packs[kid], basis, held=held.get(kid)) if kid in packs else []
        if teaching:
            entry["teaching"] = teaching
    return sorted(out.values(), key=order)


def index_line(entry: Dict[str, Any]) -> str:
    return " | ".join((entry["id"], entry["kind"], _one_line(entry["name"], 80), entry["for"] or "-"))


def index_lines(items: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """One line per entry, ``id | kind | name | for``, in the fixed order."""
    return [index_line(e) for e in sorted(items if items is not None else entries(), key=order)]


def table_row(entry: Dict[str, Any]) -> str:
    """An entry's row in the table of contents: ``id | name | for`` (its
    kind is the group the row sits under)."""
    return f"{entry['id']} | {_one_line(entry['name'], 80)} | {entry['for'] or '-'}"


def offered_ids(text: Any) -> List[str]:
    """The ids of the entries whose table row is a line of ``text`` (the
    input the model was sent), in the index's order: read from the input,
    not assumed."""
    rows = {line.strip() for line in text.splitlines()} if isinstance(text, str) else set()
    return [e["id"] for e in sorted(entries(), key=order) if table_row(e) in rows]


def asked_ids(ids: Any) -> List[str]:
    """The ids a lookup call names, once each, in the order named: a list
    of strings, or one string. Anything else names none."""
    if isinstance(ids, str):
        ids = [ids]
    if not isinstance(ids, (list, tuple)):
        return []
    return list(dict.fromkeys(i.strip() for i in ids if isinstance(i, str) and i.strip()))


def _result_limit() -> int:
    from app.agents.driver.loop import _TOOL_RESULT_CHARS

    return _TOOL_RESULT_CHARS


def _size(result: Dict[str, Any]) -> int:
    import json

    return len(json.dumps(result, default=str))


def _cap_names(result: Dict[str, Any], keys: Any, limit: int) -> None:
    """Keep as many names of each list in ``keys`` (one key or several, in
    the order given), in order, as fit the result in ``limit`` characters;
    the rest of a list are counted under ``<key>_more``.

    Every list's count is held at its largest before any name is kept, so a
    later list's count always has room: keeping names only ever shrinks a
    count, and dropping a count that is not needed only frees room."""
    import json

    keys = (keys,) if isinstance(keys, str) else tuple(keys)
    lists = {key: list(result.get(key) or []) for key in keys}
    for key, names in lists.items():
        if names:
            result[key] = []
            result[f"{key}_more"] = len(names)  # sized at its largest; shrinks below
    for key, names in lists.items():
        if not names:
            continue
        more_key = f"{key}_more"
        size = _size(result)
        kept: List[str] = []
        for name in names:
            add = len(json.dumps(name)) + (2 if kept else 0)
            if size + add > limit:
                break
            kept.append(name)
            size += add
        result[key] = kept
        if len(kept) < len(names):
            result[more_key] = len(names) - len(kept)
        else:
            del result[more_key]


def read_ids(result: Any) -> Dict[str, Any]:
    """What a lookup call gave the model, for the turn's trace, read from the
    lookup's own result: the ids of the entries it returned (what the model
    read), how many held ids it named or counted without returning, and how
    many asked ids the catalogue does not hold. An id the catalogue does not
    hold is the model's own text, so it is only ever counted. Nothing is
    read from the catalogue again: this is the result, re-told."""
    result = result if isinstance(result, dict) else {}
    returned = [e for e in result.get("entries") or [] if isinstance(e, dict)]

    def count(key: str) -> int:
        return len(result.get(key) or []) + int(result.get(f"{key}_more") or 0)

    return {"ids": [str(e.get("id") or "") for e in returned],
            "not_returned": count("not_returned"), "unknown": count("unknown")}


def sheet_entries() -> List[Dict[str, Any]]:
    """One entry per teaching sheet that holds switched-on items
    (``app.agents.driver.sheets``), carrying under ``teaching`` the sheet's
    items whole, kernel by kernel: what lookup returns for a sheet id. Not
    in the index (every turn's teaching names each sheet)."""
    from app.agents.driver import kernel_packs, sheets

    packs = _packs_or_empty()
    layout = sheets.load()
    basis = kernel_packs._entries() if packs else {}
    out = []
    for sheet in layout.get("sheets") or []:
        teaching = kernel_packs.sheet_teaching(sheet, packs, basis, layout)
        if teaching:
            entry = _entry("sheet", sheet["id"].split(":", 1)[-1], name=sheet["title"],
                           source={"registry": "sheet", "kernels": list(sheet["kernels"])})
            entry["teaching"] = teaching
            out.append(entry)
    return out


def _fit_teaching(entry: Dict[str, Any], start: int, room: int, key: str = "teaching") -> Tuple[Dict[str, Any], int]:
    """A copy of ``entry`` holding its ``key`` items from ``start`` on, as
    many whole items as fit in ``room`` characters of JSON (at least one,
    so a lookup always moves on), with ``parts_from`` (1-based),
    ``parts_returned`` and ``parts_total`` stated. Returns the copy and the
    index of the first item not returned. No item is ever cut."""
    import json

    items = list(entry.get(key) or [])
    start = max(0, min(start, len(items)))
    out = dict(entry)
    out[key] = []
    out.update(parts_from=start + 1, parts_returned=0, parts_total=len(items))
    at = start
    while at < len(items):
        out[key].append(items[at])
        out["parts_returned"] += 1
        if out["parts_returned"] > 1 and len(json.dumps(out, default=str)) > room:
            out[key].pop()
            out["parts_returned"] -= 1
            break
        at += 1
    return out, at


#: Characters kept free in a lookup result for its other fields (ok,
#: not_returned, unknown, next) when teaching parts are fitted.
LOOKUP_MARGIN = 2000

#: The kinds whose ``teaching`` is many items and comes in whole parts: a
#: kernel's and a sheet's. Any other entry's teaching is its own few lines.
PAGED_KINDS = ("kernel", "sheet")


@one_thread
def _stored_entries(which: str, build) -> List[Dict[str, Any]]:
    """A copy of what ``build`` (``kernel_entries`` or ``sheet_entries``)
    gives, built once per state: the catalogue's state (``_state_key``,
    which holds the packs' and the sheet layout's file identities) and the
    pack and layout loaders and the builder in use, so a pack or layout added,
    removed or rewritten, or a swapped loader or builder, is built again. Kept in ``_CACHE``, so
    whatever drops the catalogue's stored entries drops these too. Each
    caller gets its own copy."""
    from app.agents.driver import kernel_packs, sheets

    _built()  # drops what an older state stored
    key = ("lookup", which, build, kernel_packs.load, sheets.load, _state_key())
    if key not in _CACHE:
        built = build()
        for old in [k for k in _CACHE if isinstance(k, tuple) and k[:2] == ("lookup", which)]:
            del _CACHE[old]
        _CACHE[key] = built
    return copy.deepcopy(_CACHE[key])


def _bare_size(entry: Dict[str, Any]) -> int:
    """The characters of ``entry`` as JSON without the text that is paged."""
    import json

    paged = "states" if is_file(entry) else "teaching" if entry.get("kind") in PAGED_KINDS else ""
    return len(json.dumps({k: v for k, v in entry.items() if k != paged}, default=str))


def _first_part_chars(entry: Dict[str, Any], start: int) -> int:
    """The characters of the first part of a knowledge file's text that a
    lookup would return from ``start``; 0 when there is none."""
    import json

    items = entry.get("states") or []
    return len(json.dumps(items[start], default=str)) if 0 <= start < len(items) else 0


def _document_part(entry: Dict[str, Any], later: List[Dict[str, Any]], start: int,
                   free: int) -> Tuple[Dict[str, Any], int]:
    """The knowledge file ``entry`` with as many whole parts of its text as
    its share of ``free`` characters holds, and never none (``_fit_teaching``):
    a rule asked for is not returned as a title. The entries asked for after
    it (``later``) keep their place, and the files among them an equal share;
    one that no longer fits after the file's first part is named under
    ``not_returned`` by ``lookup``."""
    files = 1 + sum(1 for e in later if is_file(e))
    spare = free - _bare_size(entry) - sum(map(_bare_size, later))
    return _fit_teaching(entry, start, _bare_size(entry) + max(spare, 0) // files, "states")


def with_practice(entry: Dict[str, Any]) -> Dict[str, Any]:
    """A workflow's entry as it is opened: with ``practice``, every approved
    chain and note whose own text names the workflow, each whole and by its
    id. Derived from the packs' text, never listed. Any other entry, and a
    workflow no approved text names, is returned as it is."""
    kind, _, name = str(entry.get("id") or "").partition(":")
    if kind != "workflow" or not name:
        return entry
    named = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    # The taught items as lookup itself holds them: built once per state of the
    # packs and the layout (``_stored_entries``), never again for every entry.
    practice = [{"id": item["id"], "text": item["text"]}
                for item in _stored_entries("taught", taught_item_entries)
                if named.search(item["text"])]
    return dict(entry, practice=practice) if practice else entry


#: On an optional input of a calculator's entry as it is opened: what the
#: calculator runs on when the input is not given.
WHEN_NOT_GIVEN = "when_not_given"


def with_defaults(entry: Dict[str, Any]) -> Dict[str, Any]:
    """A calculator's entry as it is opened: each optional input that takes
    one of a closed set of values also says which the calculator runs on
    when it is not given (``when_not_given``), the one fact about an input
    the registry's entry does not hold. Added when the entry is read, never
    to the entry the packs are stamped against. Any other entry, and a
    calculator with no such input, is returned as it is."""
    kind, _, name = str(entry.get("id") or "").partition(":")
    if kind != FORMULA or not name:
        return entry
    from app.lib import formula_registry

    spec = formula_registry.get(name)
    if spec is None:
        return entry
    params = formula_registry.parameters(spec)

    def told(given: Dict[str, Any]) -> Dict[str, Any]:
        declared = params.get(given.get("name"))
        if declared is None or declared.required or not getattr(declared, "choices", ()):
            return given
        return dict(given, **{WHEN_NOT_GIVEN: declared.default})

    inputs = [told(i) for i in entry.get("inputs") or []]
    return dict(entry, inputs=inputs) if inputs != (entry.get("inputs") or []) else entry


def with_inputs(entry: Dict[str, Any]) -> Dict[str, Any]:
    """A workflow's entry as it is opened: with every input the workflow
    is said to take (``routes.card_inputs``: its card's, then every Param
    the same-named registry tool declares). Any other entry, and a
    workflow whose entry already lists them all, is returned as it is."""
    kind, _, name = str(entry.get("id") or "").partition(":")
    if kind != WORKFLOW or not name:
        return entry
    from app.agents.driver import routes

    have = {i.get("name") for i in entry.get("inputs") or []}
    more = [{"name": key, "label": label, "type": "", "unit": "", "range": None,
             "required": False, "basis": ""}
            for key, label in routes.card_inputs(name).items() if key not in have]
    return dict(entry, inputs=[*(entry.get("inputs") or []), *more]) if more else entry


def lookup(ids: Any, limit: Optional[int] = None, from_part: Any = None) -> Dict[str, Any]:
    """The full entries for ``ids`` (entry ids from the index, kernel ids or
    sheet ids), in the order asked: at most ``MAX_LOOKUP`` entries and
    ``LOOKUP_CHARS`` characters of them; the rest are named under
    ``not_returned`` and ids the catalogue does not hold under ``unknown``.
    Never the whole catalogue. An encoded rule comes with its own full text
    (``catalogue_knowledge.with_own_text``), a knowledge file with its text,
    in whole parts like a kernel's teaching: as many as its share of the room
    the other entries asked for leave within ``LOOKUP_CHARS``, and never fewer
    than one (``_document_part``); the entries after it that no longer fit are
    named under ``not_returned``.
    A workflow comes with the approved practice that names it
    (``with_practice``) and every input it is said to take (``with_inputs``),
    a calculator with what each optional choice runs on when not given
    (``with_defaults``).

    A kernel's or a sheet's teaching is never cut: it comes in whole items,
    as many as fit, with ``parts_from``, ``parts_returned`` and
    ``parts_total`` on the entry; when items are left, ``next`` names the id
    and the ``from_part`` to ask for next. ``from_part`` (1-based) starts
    the first id asked at that item.

    The whole result, as JSON, is at most ``limit`` characters (the loop's
    tool-result limit by default), so the loop never cuts it: names under
    ``not_returned`` and then ``unknown`` that do not fit are counted under
    ``not_returned_more`` / ``unknown_more`` instead of named."""
    import json

    limit = _result_limit() if limit is None else limit
    asked = asked_ids(ids)
    if not asked:
        return {"ok": False, "error": "Name the entry ids to look up, as a list (ids from the table of contents)."}
    try:
        first_part = max(0, int(from_part) - 1) if from_part not in (None, "") else 0
    except (TypeError, ValueError):
        first_part = 0
    held = {e["id"]: e for e in entries()}
    if any(i not in held for i in asked):
        held.update((e["id"], e) for e in _stored_entries("kernel", kernel_entries) if e["id"] not in held)
    if any(i not in held for i in asked):
        held.update((e["id"], e) for e in _stored_entries("sheet", sheet_entries) if e["id"] not in held)
    if any(i not in held for i in asked):
        held.update((e["id"], e) for e in _stored_entries("taught", taught_item_entries) if e["id"] not in held)
    found = [held[i] for i in asked if i in held]
    unknown = [i for i in asked if i not in held]
    returned: List[Dict[str, Any]] = []
    following: Optional[Dict[str, Any]] = None
    size = 0
    opened = [with_inputs(with_defaults(with_practice(with_own_text(e)))) for e in found[:MAX_LOOKUP]]
    for n, entry in enumerate(opened):
        if is_file(entry) and entry.get("states"):
            # The file's text takes whole parts in what is free when it is
            # reached, never fewer than one. A file whose shell and first part
            # would pass the loop's hard limit is named under not_returned, so
            # it gets its room on the next call.
            start = first_part if n == 0 else 0
            free = min(limit, LOOKUP_CHARS) - LOOKUP_MARGIN - size
            hard = limit - LOOKUP_MARGIN - size
            if returned and _bare_size(entry) + _first_part_chars(entry, start) > hard:
                break
            part, at = _document_part(entry, opened[n + 1:], start, free)
            returned.append(part)
            size += len(json.dumps(part, default=str))
            if at < part["parts_total"] and following is None:
                following = {"ids": [entry["id"]], "from_part": at + 1}
            continue
        if entry.get("kind") in PAGED_KINDS and entry.get("teaching"):
            room = max(limit - LOOKUP_MARGIN - size, 0)
            if returned and room < len(json.dumps(dict(entry, teaching=[]), default=str)) + 200:
                break
            part, at = _fit_teaching(entry, first_part if n == 0 else 0, room)
            returned.append(part)
            size += len(json.dumps(part, default=str))
            if at < part["parts_total"]:
                following = {"ids": [entry["id"]], "from_part": at + 1}
                break
            continue
        size += len(json.dumps(entry, default=str))
        if returned and size > LOOKUP_CHARS:
            break
        returned.append(entry)
    result: Dict[str, Any] = {"ok": bool(found), "entries": returned, "unknown": []}
    rest = [e["id"] for e in found[len(returned):]]
    if rest:
        result["not_returned"] = rest
    if following:
        result["next"] = following
    if not found:
        result["error"] = "None of these ids is in the table of contents."
    # The found ids still to ask for come first; then the unknown ones.
    result["unknown"] = unknown
    _cap_names(result, ("not_returned", "unknown"), limit)
    return result


LOOKUP_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": LOOKUP,
        "description": "Read the full catalogue entries for ids from the table of contents: inputs with "
                       "units and ranges, outputs, when to use and when not, examples, what each feeds "
                       f"and how to call it. At most {MAX_LOOKUP} ids per call; found ids past that come "
                       "back under not_returned (counted under not_returned_more when too many to "
                       "list): ask for them in another call. A kernel id (kernel:<id>) returns "
                       "that kernel's teaching whole, a sheet id (sheet:<id>) that sheet's, a chain or "
                       "note id its text as the teaching carries it; long "
                       "teaching comes in whole parts, with parts_returned of parts_total, and next "
                       "names the ids and from_part to ask for the rest.",
        "parameters": {
            "type": "object",
            "properties": {"ids": {"type": "array", "items": {"type": "string"},
                                   "description": "Entry ids exactly as the index writes them, kernel ids or sheet ids."},
                           "from_part": {"type": "integer", "minimum": 1,
                                         "description": "With next from an earlier lookup: the part to start the first id at."}},
            "required": ["ids"],
        },
    },
}


# -- the master table ---------------------------------------------------------

# The groups under a kernel, in this order: an entry's kind names its group.
TABLE_GROUPS = (("formulas", ("formula",)), ("knowledge", ("knowledge", "document_type")),
                ("skills", ("skill",)), ("tools and workflows", ("tool", "workflow")))


def _opening_sentence(text: Any) -> str:
    """The first sentence of ``text``, on one line."""
    flat = " ".join(str(text or "").split())
    for n, ch in enumerate(flat):
        if ch in ".!?" and (n + 1 == len(flat) or flat[n + 1] == " "):
            return flat[:n + 1]
    return flat


def _taught_items() -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, Dict[str, List[Any]]]]:
    """The kernels in the table's order and, per kernel, the switched-on
    items its pack holds: ``lines`` (catalogue ids its approved, non-stale
    lines name), ``chains`` and ``craft`` (approved), as the turn's teaching
    lets them through (``kernel_packs.kernel_teaching``)."""
    from app.agents.driver import kernel_packs

    packs = _packs_or_empty()
    basis = kernel_packs._entries()
    held = kernel_packs._held(packs, basis)
    out: Dict[str, Dict[str, List[Any]]] = {}
    for kid, pack in packs.items():
        let = set(kernel_packs.approved_lines(pack, basis)) - {f"chains/{c}" for c in held.get(kid) or ()}
        out[kid] = {
            "lines": [line["id"] for part, line in kernel_packs._lines(pack)
                      if part != "chains" and f"{part}/{line['id']}" in let],
            "chains": [c for c in pack.get("chains") or [] if f"chains/{c['id']}" in let],
            "craft": [e for e in pack.get("craft") or [] if e.get("approved") is True],
        }
    return list(packs.items()), out


def master_table() -> str:
    """The one table of contents every turn carries, built from the state
    alone (no question, project or wording): every entry the index lists
    (``entries``) that is not switched off (``switched_off``), every approved chain and every approved craft note, each
    once. First the items of every job: the base kernel, the kernels on no
    sheet, and the entries no pack line names. Then each sheet of
    config/teaching_sheets.json by its title, its kernels in the sheet's
    order, each kernel's items by kind. An entry named by more than one
    pack sits under the first kernel in that order."""
    from app.agents.driver import kernel_packs, sheets

    layout = sheets.load()
    on_sheets = [(s, list(s["kernels"])) for s in layout.get("sheets") or []]
    sheet_kernels = [k for _, ks in on_sheets for k in ks]
    # What the owner's packs switch off is not offered, so it is not listed.
    off = switched_off()
    listed = {e["id"]: e for e in entries() if e["id"] not in off}
    _, taught = _taught_items()
    base = kernel_packs.base_kernel_id()
    job_kernels = sorted((k for k in taught if k not in sheet_kernels), key=lambda k: (k != base, k))
    placed: Dict[str, List[str]] = {}
    seen: set = set()
    for kid in job_kernels + sheet_kernels:
        mine = [i for i in (taught.get(kid) or {}).get("lines", []) if i in listed and i not in seen]
        seen.update(mine)
        placed[kid] = mine

    def group_lines(ids: List[str], kid: Optional[str]) -> List[str]:
        out: List[str] = []
        for label, kinds in TABLE_GROUPS:
            rows = sorted((listed[i] for i in ids if listed[i]["kind"] in kinds), key=order)
            if rows:
                out.append(f"  {label}:")
                out += [f"    {table_row(e)}" for e in rows]
        items = taught.get(kid) or {} if kid else {}
        if items.get("chains"):
            out.append("  chains:")
            out += [f"    {c['id']}: " + " > ".join(s["formula"] for s in c["steps"]) for c in items["chains"]]
        if items.get("craft"):
            out.append("  notes:")
            out += [f"    {e['id']}: {_opening_sentence(e.get('text'))}" for e in items["craft"]]
        return out

    def kernel_section(kid: str) -> List[str]:
        body = group_lines(placed.get(kid) or [], kid)
        if not body:
            return []
        return [kid] + body

    lines = ["Every job"]
    for kid in job_kernels:
        lines += kernel_section(kid)
    loose = [i for i in listed if i not in seen]
    if loose:
        lines += ["not in a kernel"] + group_lines(loose, None)
    for sheet, kids in on_sheets:
        section: List[str] = []
        for kid in kids:
            section += kernel_section(kid)
        if section:
            lines += [f"Sheet {sheet['id']}: {sheet['title']}"] + section
    return "\n".join(lines)


def master_table_block() -> str:
    """The master table as the model reads it in the system message."""
    return ("Table of contents: every formula, knowledge file, skill, tool, workflow, chain and note, "
            "each once, by subject (id | name | what it is for; a chain by its steps; a note by its "
            "opening sentence). Find the item here first, then read it in full with "
            f"{LOOKUP} and its id; a whole sheet or kernel with its id.\n" + master_table())


def taught_item_entries() -> List[Dict[str, Any]]:
    """One entry per approved chain and approved craft note, by its own id,
    carrying under ``text`` the item as a turn carries it
    (``kernel_packs.chain_text`` / ``craft_text``): what lookup returns for
    a chain or note id the table shows."""
    from app.agents.driver import kernel_packs

    _, taught = _taught_items()
    out: List[Dict[str, Any]] = []
    for kid, items in taught.items():
        out += [{"id": c["id"], "kind": "chain", "kernel": kid, "text": kernel_packs.chain_text(c)}
                for c in items["chains"]]
        out += [{"id": e["id"], "kind": "note", "kernel": kid, "text": kernel_packs.craft_text(e)}
                for e in items["craft"]]
    return out
