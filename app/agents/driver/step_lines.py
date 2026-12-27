"""The words of one step of a running turn, as the user reads it: ``what`` a
tool call sets out to do, and what was ``found``.

Built only from what is declared -- a formula's display name and its inputs'
labels and units, a tool's display name and the inputs it marks for a reader
(``Param.for_reader``), a workflow's card, a catalogue entry's name -- and from
the figures and document names the tools return. An input nobody declared is
left out, so no id or code shows. A passage, a tool's own error (written for
the model) and the model's reasoning are never shown.

A line that cannot be built is logged and left empty: it never ends a turn.
Both functions read registries and results whole: call them off the event loop.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional

from app.agents.driver import catalogue, context, render, routes, sheet, sources, tools
from app.lib import source_labels

_LOG = logging.getLogger(__name__)

#: A row is one line on the page: past this it is cut.
LINE_CHARS = 160

#: How many names (documents, catalogue entries, figures) a row lists.
NAMES_SHOWN = 3

#: The aside a label may end in ("operator (add, subtract, ...)"): it tells
#: how to give the value, and a row shows the value itself.
_ASIDE = re.compile(r"\s*\([^()]*\)$")

#: A search that came back empty is the row a user most wants to correct.
NOTHING_FOUND = "Nothing found"


def what(name: str, args: Dict[str, Any], work: Optional[Dict[str, Any]]) -> str:
    """What the call ``name(args)`` sets out to do; ``work`` is the turn's
    working sheet, which holds the inputs of a step."""
    try:
        if _private(name):
            return _shown(source_labels.tool_display_name(name) or "")
        line = _shown(_WHAT.get(name, _tool_line)(name, args, work))
    except Exception:  # noqa: BLE001 -- a line is help, never a failure
        _LOG.warning("step line: what %s does could not be told", name, exc_info=True)
        return ""
    if not line:
        _LOG.info("step line: nothing declared tells what %s does", name)
    return line


def found(name: str, result: Dict[str, Any]) -> str:
    """What the call came back with; "" when there is nothing to show."""
    try:
        if _private(name):
            return ""
        return _shown(_FOUND.get(name, _tool_found)(name, result))
    except Exception:  # noqa: BLE001 -- a line is help, never a failure
        _LOG.warning("step line: what %s found could not be told", name, exc_info=True)
        return ""


def _private(name: str) -> bool:
    """A tool whose arguments and result are kept out of the turn's records
    (``ToolSpec.private``): its row says that it ran, never what it was asked
    or what it gave back."""
    from app.agents.core import tool_registry

    return tool_registry.is_private(name)


def _shown(line: str) -> str:
    """``line`` through the platform's exit check (no id, no machine name),
    cut to one row."""
    from app.agents import answer_exit

    return catalogue._one_line(answer_exit.check_text(line, turn=answer_exit.Turn()), LINE_CHARS)


# -- the parts of a line ----------------------------------------------------

def _dicts(value: Any) -> List[Dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _names(names: List[str]) -> str:
    """The first few names, each once, and how many more there are."""
    each = list(dict.fromkeys(n for n in names if n))
    more = len(each) - NAMES_SHOWN
    return ", ".join(each[:NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _counted(count: int, thing: str) -> str:
    return f"{count:,} {thing}" + ("" if count == 1 else "s")


def _after(head: str, tail: str) -> str:
    return f"{head}: {tail}" if head and tail else head or tail


def _quantity(value: Any, unit: str = "") -> str:
    """One value as a reader writes it: a figure with its unit, a text in
    words, a list by its items; a table only by its size. "" for no value."""
    if isinstance(value, dict) and "value" in value:  # as the sheet holds it
        return _quantity(value["value"], "" if value.get("kind") else str(value.get("unit") or ""))
    if isinstance(value, list) and not any(isinstance(v, (list, dict)) and "value" not in v for v in value):
        return ", ".join(filter(None, (_quantity(v, unit) for v in value)))
    if isinstance(value, (list, dict)):
        return _counted(len(value), "item")
    if value is None:
        return ""
    if isinstance(value, str):
        return source_labels.readable_value(value)
    words = source_labels.input_phrase("", value, unit)
    if isinstance(value, bool) or not math.isfinite(value):
        return words
    return words.replace(source_labels._fmt_value(value), render.shown_number(value), 1)


def _label(calculation: str, parameter: str) -> str:
    return _ASIDE.sub("", source_labels.parameter_label(calculation, parameter))


def _inputs(calculation: str, values: Any) -> str:
    """The inputs a formula declares, each by its label and value."""
    from app.lib import formula_registry

    spec = formula_registry.get(calculation)
    if spec is None or not isinstance(values, dict):
        return ""
    declared = formula_registry.parameters(spec)
    pairs = [(_label(calculation, k), _quantity(v, declared[k].unit))
             for k, v in values.items() if k in declared]
    return ", ".join(f"{label} {value}" for label, value in pairs if value)


def _states(label: str, value: Any, unit: str = "") -> str:
    label = label or "result"
    return f"{label[:1].upper()}{label[1:]} is {_quantity(value, unit)}"


def _formula_of(entry: Any) -> str:
    """The formula a plan entry (``formula:<name>``) runs."""
    return str(entry or "").partition(":")[2]


# -- what a call sets out to do ---------------------------------------------

def _tool_line(name: str, args: Dict[str, Any], _work: Any) -> str:
    """A registered tool: its display name and the inputs meant for a reader."""
    from app.agents.core import tool_registry

    spec = tool_registry.get(name)
    if spec is None:
        return ""
    told = [_quantity(args.get(key)) for key, p in (spec.params or {}).items() if p.for_reader]
    return _after(spec.display_name, ", ".join(filter(None, told)))


def _calculation_line(name: str, args: Dict[str, Any], _work: Any) -> str:
    calculation = str(args.get("calculation") or "")
    return _after(source_labels.formula_display_name(calculation) or source_labels.tool_display_name(name) or "",
                  _inputs(calculation, args.get("params")))


def _step_line(_name: str, args: Dict[str, Any], work: Optional[Dict[str, Any]]) -> str:
    """A step of the plan: its calculation, on the values the sheet holds. An
    input that points at nothing yet is left out."""
    step_id = str(args.get("step") or "")
    planned = next((p for p in (work or {}).get("plan") or [] if p.get("id") == step_id), None)
    if planned is None:
        return ""
    values, _problems = sheet.resolve_inputs(work or {}, step_id)
    calculation = _formula_of(planned.get("entry"))
    return _after(source_labels.formula_display_name(calculation) or "", _inputs(calculation, values))


def _sheet_line(_name: str, args: Dict[str, Any], _work: Any) -> str:
    """What the model writes on its sheet: the givens, the inputs it still
    misses, and the calculations it plans."""
    givens = [f"{str(g.get('what') or '').strip()} {_quantity(g)}".strip() for g in _dicts(args.get("givens"))]
    missing = [str(m.get("label") or "").strip() for m in _dicts(args.get("missing"))]
    planned = [source_labels.formula_display_name(_formula_of(p.get("entry"))) or "" for p in _dicts(args.get("plan"))]
    parts = [", ".join(filter(None, givens)), _after("still missing", ", ".join(filter(None, missing))),
             _after("to work out", ", ".join(dict.fromkeys(filter(None, planned))))]
    # A part with no names of its own is not told ("still missing" alone).
    told = [part for part, names in zip(parts, (givens, missing, planned)) if any(names)]
    return _after(tools.SHEET_NAME, "; ".join(told))


def _hat_line(_name: str, args: Dict[str, Any], _work: Any) -> str:
    hat = next((h["name"] for h in context.hats() if h["discipline"] == args.get("hat")), "")
    return _after(tools.SELECT_HAT_NAME, hat)


def _lookup_line(_name: str, args: Dict[str, Any], _work: Any) -> str:
    asked = catalogue.asked_ids(args.get("ids"))
    return _after(catalogue.LOOKUP_NAME, f"{len(asked)} {'entry' if len(asked) == 1 else 'entries'}" if asked else "")


def _workflow_line(_name: str, args: Dict[str, Any], _work: Any) -> str:
    return str((routes.cards().get(str(args.get("workflow") or "")) or {}).get("produces") or "")


_WHAT = {
    "construction_calc": _calculation_line,
    tools.RUN_STEP: _step_line,
    tools.SHEET_UPDATE: _sheet_line,
    tools.SELECT_HAT: _hat_line,
    catalogue.LOOKUP: _lookup_line,
    routes.RUN_WORKFLOW: _workflow_line,
}


# -- what came back ---------------------------------------------------------

def _tool_found(name: str, result: Dict[str, Any]) -> str:
    """A registered tool's result, by the kind it declares: the figures of a
    computed one, the documents of a search, else the titles of the entries it
    cites. Notes and changes to the project say nothing here."""
    from app.agents.core import computed_answer, tool_registry

    spec = tool_registry.result_spec(name)
    if spec is None or not result.get("ok", True):
        return ""
    if spec.kind == "search":
        return _documents_found(result)
    if spec.kind == "computed":
        words = computed_answer.labels_for(computed_answer.DEFAULT_LANGUAGE)
        stated = [_after(computed_answer._what(s, words), _quantity(s.figure, s.unit))
                  for s in spec.statement(result) if s.figure is not None]
        return "; ".join(stated[:NAMES_SHOWN])
    return _names([str(e.get("title") or "").strip() for e in sources._cited_entries(result)])


def _documents_found(result: Dict[str, Any]) -> str:
    """The documents a search or a reader returned: how many passages and from
    where, a listing of documents, or the one document that was read."""
    body = result.get("result")
    if not isinstance(body, dict):
        return ""
    if isinstance(body.get("results"), list):
        passages = sources.passages(result)
        if passages:
            return _after(_counted(len(passages), "passage"), _names([sources.document_title(p) for p in passages]))
        read = body.get("already_handed")
        return f"Nothing new: {_counted(read, 'passage')} found, already read" if read else NOTHING_FOUND
    if isinstance(body.get("documents"), list):
        count = body.get("matching", body.get("total_documents")) or 0
        listed = _names([str(d.get("filename") or "") for d in _dicts(body["documents"])])
        return _after(_counted(count, "document"), listed) if count else NOTHING_FOUND
    return str(body.get("filename") or "")


def _calculation_found(_name: str, result: Dict[str, Any]) -> str:
    """The figure the calculation leads with, or what the calculator asks:
    the inputs it was not given, else its own question (a value out of range)."""
    envelope = result.get("result")
    if not isinstance(envelope, dict):
        return ""
    if envelope.get("status") != "success":
        calculation = str(envelope.get("calculation") or "")
        missing = _names([_label(calculation, str(m)) for m in envelope.get("missing") or []])
        return _after("Still needs", missing) if missing else str(envelope.get("question") or "")
    figure = render.primary_figure(envelope)
    return _states(str(figure.get("label") or ""), figure["value"], str(figure.get("unit") or "")) if figure else ""


def _step_found(_name: str, result: Dict[str, Any]) -> str:
    step = result.get("step") or {}
    if step.get("needs"):
        return _after("Still needs", ", ".join(map(str, step["needs"])))
    # A step keeps one figure or several (``result`` or ``results``), and
    # the run's other figures beside them (``also``): each is told by its own
    # name, the first few, and how many more there are.
    kept = [held for held in sheet._held_values(step) if isinstance(held, dict)]
    told = [_states(render._label_without_unit(str(held.get("name") or ""), str(held.get("unit") or "").strip()),
                    held.get("value"), "" if held.get("kind") else str(held.get("unit") or ""))
            for held in kept[:NAMES_SHOWN]]
    more = len(kept) - NAMES_SHOWN
    return "; ".join(told) + (f" and {more} more" if more > 0 else "")


def _lookup_found(_name: str, result: Dict[str, Any]) -> str:
    return _names([str(e.get("name") or "") for e in _dicts(result.get("entries"))]) or NOTHING_FOUND


def _workflow_found(_name: str, result: Dict[str, Any]) -> str:
    """What a workflow that did not run still needs: its question, else its
    card's words."""
    if result.get("needs_input"):
        return str(result["needs_input"])
    return _after("Still needs", str(result["needs"])) if result.get("needs") else ""


_FOUND = {
    "construction_calc": _calculation_found,
    tools.RUN_STEP: _step_found,
    catalogue.LOOKUP: _lookup_found,
    routes.RUN_WORKFLOW: _workflow_found,
}
