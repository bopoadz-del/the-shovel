"""The per-turn working sheet: the single state of a chained answer.

One JSON object per turn, handed back to the model on every round until the
chain is done::

    {"turn": "...", "question": "...",
     "givens":  [{"id": "g1", "what": "...", "value": 20, "unit": "nr", "source": "user"}],
     "plan":    [{"id": "s1", "entry": "formula:<name>", "inputs": {"<input>": "g1"}}],
     "steps":   [{"id": "s1", "call_id": "...", "status": "done",
                  "result": {"name": "...", "value": 1.5, "unit": "m3"}},
                 {"id": "s2", "call_id": "...", "status": "done",
                  "results": [{"name": "...", "value": 2, "unit": "m"}, ...]}],
     "missing": [{"for": "s2", "input": "...", "label": "...", "asked": true}],
     "done": false}

Who writes what -- the point of the sheet:

* the model writes ``givens``, ``plan`` and ``missing`` (``apply_update``);
* code writes every ``steps[].result`` from the tool's own result
  (``record_result``); an update from the model that carries a step or a
  result is refused, so no figure on the sheet was typed by the model;
* every write (``apply_update``, ``run_step``, ``record_result``) closes a
  missing input whose step has its result (``close_answered``), so what is
  left in ``missing`` is always waiting on a step that has not run;
* a plan input names a given (``g1``) or an earlier step (``s1``); code
  resolves the reference (``resolve_inputs``), so a value is never re-typed;
* a step whose plan names no output of a formula that gives several keeps
  every one of them (``results``); a later step says which one it reads by
  its name (``s2.<name>``);
* a result is code's arithmetic on numbers the model put on the sheet (the
  givens, a number written in the plan), so each result carries the numbers
  it rests on (``rests_on``) for the exit check to hold against what the
  user and the tools gave.

``run_step`` runs a plan step whose entry is a registered formula
(``formula:<name>``): code resolves its inputs from the sheet, holds them to
the formula's declared units and ranges, runs it and writes the result. An
in-between step (a sum, a difference, a product, a quotient) is the
``arithmetic_step`` formula like any other: arithmetic is never done in the
model's text.

Nothing here names a formula, a project or a document: the sheet holds what
the model and the tools put on it.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Sequence
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.agents.provenance_trail import SOURCE_OWN

#: Fields of the sheet the model may write. ``steps`` and ``done`` are code's.
MODEL_FIELDS = ("givens", "plan", "missing")

STEP_STATUSES = ("done", "failed", "waiting_input")

#: The ``source`` of a given that is the model's own assumption (a general
#: factor neither the project nor the platform gives; its reason is in ``what``).
ASSUMPTION = "assumption"

_GIVEN_ID = re.compile(r"^g\d+$")
_STEP_ID = re.compile(r"^s\d+$")
#: A step's id, alone or with the name of one of the figures it keeps.
_STEP_REF = re.compile(r"^(s\d+)(?:\.[A-Za-z_]\w*)?$")


def new_sheet(turn: str, question: str, previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A fresh sheet for ``turn``. The previous turn's givens and missing
    inputs carry over (a later value or a correction replaces a given by its
    id), so an input already asked for is not asked again."""
    sheet: Dict[str, Any] = {"turn": str(turn), "question": str(question or ""),
                             "givens": [], "plan": [], "steps": [], "missing": [],
                             "done": False}
    if isinstance(previous, dict):
        sheet["givens"] = [dict(g) for g in previous.get("givens") or [] if isinstance(g, dict)]
        sheet["missing"] = [dict(m) for m in previous.get("missing") or [] if isinstance(m, dict)]
    return sheet


def _number(value: Any) -> Optional[float]:
    from app.agents.base.formulas.arithmetic import finite_number

    return finite_number(value)


def _given_word(value: Any) -> Any:
    """The word or the yes/no a given holds, as it is held; None for
    anything else, and for a figure written with its unit ("10 h"): that
    is a number whose unit belongs in ``unit``."""
    from app.lib.formula_registry import value_and_unit

    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip() and value_and_unit(value) is None:
        return value.strip()
    return None


def _given_is_list(value: Any) -> bool:
    """Whether a given's value is a list, or a list written as text."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except RecursionError:
            return True  # brackets nested past what can be read: no word is written so
        except ValueError:
            pass  # words that open with a bracket: still the text it was
    return isinstance(value, (list, tuple))


def _given_problems(given: Any) -> List[str]:
    if not isinstance(given, dict):
        return ["a given must be an object"]
    gid = str(given.get("id") or "")
    problems = []
    if not _GIVEN_ID.match(gid):
        problems.append(f"given id {gid!r} must look like g1, g2, ...")
    unit = str(given.get("unit") or "").strip()
    if _date(given.get("value")) is not None:
        return problems  # a date carries no unit of its own: it is held as a date
    if _given_is_list(given.get("value")):
        problems.append(f"given {gid or '?'} is a list, and a list is not a given: "
                        "write it in the step's inputs")
        return problems
    if unit.lower() == DATE_UNIT:
        # A date is text under its tag, never a number: 20410310 is a number.
        problems.append(f"given {gid or '?'} is a date: write its value as text, YYYY-MM-DD")
    elif _number(given.get("value")) is None:
        if _given_word(given.get("value")) is None:
            problems.append(f"given {gid or '?'} holds a number, a date (text, YYYY-MM-DD), a word or "
                            "a yes/no; a figure written with its unit goes in as the number, with "
                            "the unit in unit")
        elif unit not in ("", "-"):
            # A unit says the value is a figure: a figure written in words
            # ("twenty", nr) is written as the number.
            problems.append(f"given {gid or '?'} is a word or a yes/no, which has no unit: write its "
                            "unit as '-', or write a figure as the number, with the unit in unit")
        return problems  # a word or a yes/no carries no unit: it is held as it is
    if not unit:
        problems.append(f"given {gid or '?'} has no unit (write '-' for a pure number)")
    return problems


#: The unit shown beside a held date.
DATE_UNIT = "date"


def _date(value: Any) -> Optional[str]:
    """The ISO day a held value is -- a tagged date, or a day written in ISO
    text -- else None. The one reader of dates on the sheet; a number is
    never a date and a date is never a number (``_number`` gives None)."""
    from app.lib.formula_registry import date_value

    tagged = date_value(value)
    return tagged["value"] if tagged else None


def _held(entry: Any) -> Any:
    """The value a given or a step result holds, as it crosses to a formula:
    under its tag for a date, a text or a yes/no, otherwise ``{"value", "unit"}``."""
    if entry.get("kind"):
        # A date, a text or a yes/no crosses under its tag: the input
        # boundary gives it to an input that takes it and refuses it for
        # one that takes a number.
        return {"kind": entry["kind"], "value": entry.get("value")}
    return {"value": entry["value"], "unit": entry.get("unit") or "-"}


def _figure(entry: Any) -> Optional[float]:
    """The number a given or a step result holds, or None when it holds
    another kind (a date, a text, a flag): only an entry with no ``kind`` is
    a figure, whatever its value looks like."""
    if not isinstance(entry, dict) or entry.get("kind"):
        return None
    return _number(entry.get("value"))


def _plan_problems(step: Any, known: set) -> List[str]:
    if not isinstance(step, dict):
        return ["a plan step must be an object"]
    sid = str(step.get("id") or "")
    problems = []
    if not _STEP_ID.match(sid):
        problems.append(f"plan step id {sid!r} must look like s1, s2, ...")
    if not str(step.get("entry") or "").strip():
        problems.append(f"plan step {sid or '?'} names no catalogue entry")
    inputs = step.get("inputs")
    if not isinstance(inputs, dict):
        problems.append(f"plan step {sid or '?'} inputs must be an object")
        return problems
    for name, ref in inputs.items():
        if _holds_non_finite(ref):
            # NaN and the infinities are no figure, and JSON cannot carry
            # them: the sheet goes to the model and to the browser as JSON.
            problems.append(f"plan step {sid} input {name} holds a number that is not finite "
                            "(NaN or infinity); write the figure itself")
        for item in _refs(ref):
            if item not in known:
                problems.append(f"plan step {sid} input {name} refers to {item}, which is not on the sheet")
            elif item == sid:
                problems.append(f"plan step {sid} input {name} refers to itself")
    return problems


def _refs(value: Any) -> List[str]:
    """The pointers (given or step ids) an input holds: the input itself when
    it is one, or each pointer among a list's items. A list input names its
    numbers by pointer as a single input does, so a correction, the check
    for an unknown id and the trace of what a step rests on follow both. A
    pointer to one figure of a step (``s1.<name>``) is that step's id."""
    items = value if isinstance(value, list) else [value]
    return [_step_named(item) or item for item in items if _pointer(item)]


def _step_named(ref: Any) -> str:
    """The step id a pointer names (``s1`` for ``s1`` and ``s1.<name>``), or
    "" when it is no pointer to a step."""
    found = _STEP_REF.match(ref) if isinstance(ref, str) else None
    return found.group(1) if found else ""


def _kept(step: Any) -> List[Dict[str, Any]]:
    """The results a done step holds: its one result, or each of the several
    it kept; [] for a step that is not done or holds none. The one reader of
    a step's result on the sheet."""
    if not isinstance(step, dict) or step.get("status") != "done":
        return []
    held = step["results"] if isinstance(step.get("results"), list) else [step.get("result")]
    return [r for r in held if isinstance(r, dict) and r]


def _held_values(step: Any) -> List[Dict[str, Any]]:
    """Every value a done step holds: its own result (``_kept``), then each
    other figure or date of the same run held beside it (``also``). What
    shows a step or gives a figure its source reads these; a bare step id
    still means the step's own result alone."""
    if not _kept(step):
        return []
    also = step.get("also") if isinstance(step.get("also"), list) else []
    return _kept(step) + [r for r in also if isinstance(r, dict) and r]


def _holds_non_finite(value: Any) -> bool:
    """True when ``value`` is, or holds at any depth (an object's values, a
    list's items), a float that is NaN or an infinity."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_holds_non_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_non_finite(v) for v in value)
    return False


def apply_update(sheet: Dict[str, Any], update: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Apply the model's ``sheet_update``. Returns ``(new sheet, problems)``.

    Only ``givens``, ``plan`` and ``missing`` are read. An update that carries
    ``steps``, ``done`` or a result is refused whole -- results are code's.
    A given or plan step with the id of an existing one replaces it (a
    correction); a new id is appended. When a correction changes a given or
    a plan step, that step and every step depending on it (directly or
    through another step, by the plan's inputs) go back to open: their
    results are cleared and the sheet is not done. On any problem the sheet
    is returned unchanged with the problems, so the model can correct its
    update."""
    if not isinstance(update, dict):
        return sheet, ["sheet_update takes an object with givens, plan and missing"]
    foreign = sorted(k for k in update if k not in MODEL_FIELDS)
    if foreign:
        return sheet, [f"only {', '.join(MODEL_FIELDS)} can be written; "
                       f"{', '.join(foreign)} are written by code from the tool results"]
    for key in MODEL_FIELDS:
        if key in update and not isinstance(update[key], list):
            return sheet, [f"{key} must be a list"]
    out = copy.deepcopy(sheet)
    problems: List[str] = []
    replaced: set = set()  # ids whose given or plan step now differs
    for given in update.get("givens") or []:
        found = _given_problems(given)
        if found:
            problems.extend(found)
            continue
        entry = {"id": given["id"], "what": str(given.get("what") or ""),
                 "value": _number(given["value"]), "unit": str(given["unit"]).strip(),
                 "source": str(given.get("source") or "").strip()}
        day = _date(given["value"])
        if day is not None:
            entry.update(kind="date", value=day, unit=DATE_UNIT)
        elif entry["value"] is None:
            word = _given_word(given["value"])
            entry.update(kind="flag" if isinstance(word, bool) else "text", value=word, unit="-")
        if _changed(out["givens"], entry, ("value", "unit", "kind")):
            replaced.add(entry["id"])
        else:
            kept = next((g for g in out["givens"] if g.get("id") == entry["id"]), {})
            if kept.get("checked"):
                entry["checked"] = kept["checked"]  # the same value and unit: code's mark stays
            if kept.get("origin") and kept.get("source") == entry["source"]:
                entry["origin"] = kept["origin"]
        _put(out["givens"], entry)
    known = {g["id"] for g in out["givens"]} | {s.get("id") for s in out["plan"]}
    known |= {s.get("id") for s in update.get("plan") or [] if isinstance(s, dict)}
    for step in update.get("plan") or []:
        found = _plan_problems(step, known)
        if found:
            problems.extend(found)
            continue
        planned = {"id": step["id"], "entry": str(step["entry"]).strip(),
                   "inputs": dict(step["inputs"])}
        if str(step.get("output") or "").strip():
            planned["output"] = str(step["output"]).strip()
        if _changed(out["plan"], planned, ("entry", "inputs", "output")):
            replaced.add(planned["id"])
        _put(out["plan"], planned)
    if "missing" in update:
        # The model's list replaces the old one (an input it now has is left
        # off); an item already asked for keeps its mark, so it is not
        # asked a second time.
        asked = {(m.get("for"), m.get("input")) for m in out["missing"] if m.get("asked")}
        missing: List[Dict[str, Any]] = []
        for item in update.get("missing") or []:
            if not isinstance(item, dict) or not str(item.get("input") or "").strip():
                problems.append("a missing item must name the input it needs")
                continue
            if not _STEP_ID.match(str(item.get("for") or "")):
                # Without its step nothing can tell when the input stops
                # being missing: the step's result is what closes it.
                problems.append(f"missing input {str(item['input'])!r} must say which plan step it is "
                                "for (for: s1, s2, ...)")
                continue
            key = (str(item.get("for") or ""), str(item["input"]))
            if any((m["for"], m["input"]) == key for m in missing):
                continue
            missing.append({"for": key[0], "input": key[1],
                            "label": str(item.get("label") or item["input"]),
                            "asked": key in asked})
        out["missing"] = missing
    if problems:
        return sheet, problems
    stale = dependents(out, replaced) | {i for i in replaced if _STEP_ID.match(i)}
    out["steps"] = [st for st in out["steps"] if st.get("id") not in stale]
    out = close_answered(out)
    out["done"] = is_done(out)
    return out, []


def _changed(items: List[Dict[str, Any]], entry: Dict[str, Any], fields: Tuple[str, ...]) -> bool:
    """True when ``entry`` replaces an item of the same id whose ``fields``
    differ (a correction); a new id or the same content is no change."""
    old = next((i for i in items if i.get("id") == entry["id"]), None)
    return old is not None and any(old.get(f) != entry.get(f) for f in fields)


def dependents(sheet: Dict[str, Any], ids: Any) -> set:
    """Plan steps that depend on any of ``ids`` (a given or a step), directly
    or through another step. Dependency is read from the plan's own inputs
    and nothing else."""
    found: set = set()
    frontier = set(ids)
    while frontier:
        nxt = {p["id"] for p in sheet.get("plan") or []
               if p["id"] not in found
               and any(r in frontier for v in (p.get("inputs") or {}).values() for r in _refs(v))}
        found |= nxt
        frontier = nxt
    return found


def _put(items: List[Dict[str, Any]], entry: Dict[str, Any]) -> None:
    for i, existing in enumerate(items):
        if existing.get("id") == entry["id"]:
            items[i] = entry
            return
    items.append(entry)


def _step(sheet: Dict[str, Any], sid: str) -> Optional[Dict[str, Any]]:
    return next((s for s in sheet.get("steps") or [] if s.get("id") == sid), None)


def resolve_inputs(sheet: Dict[str, Any], step_id: str) -> Tuple[Dict[str, Any], List[str]]:
    """The values a plan step runs on: each reference to a given or to an
    earlier step's result replaced by ``{"value", "unit"}``; a literal input
    (a text option, a number the model wrote) is passed as written.
    A reference to a step that is not done, or to a step that keeps several
    figures without saying which, is a problem, never a guess."""
    plan = next((p for p in sheet.get("plan") or [] if p.get("id") == step_id), None)
    if plan is None:
        return {}, [f"{step_id} is not a plan step"]
    givens = {g["id"]: g for g in sheet.get("givens") or []}
    values: Dict[str, Any] = {}
    problems: List[str] = []
    for name, ref in (plan.get("inputs") or {}).items():
        if _pointer(ref):
            held, problem = _fetch(sheet, givens, ref)
            if problem:
                problems.append(f"{name}: {problem}")
                continue
            values[name] = held
        elif isinstance(ref, list) and any(_pointer(item) for item in ref):
            # A list input (low, likely and high durations) names its numbers
            # one by one, as givens or earlier steps: each is fetched from the
            # sheet by its pointer, as a single input is.
            items: List[Any] = []
            for i, item in enumerate(ref):
                if not _pointer(item):
                    items.append(item)
                    continue
                held, problem = _fetch(sheet, givens, item)
                if problem:
                    problems.append(f"{name} item {i + 1}: {problem}")
                    continue
                items.append(held)
            values[name] = items
        else:
            values[name] = ref
    return values, problems


def _pointer(item: Any) -> bool:
    """A given id (g1), a step id (s1) or one figure of a step (s1.<name>)."""
    return isinstance(item, str) and bool(_GIVEN_ID.match(item) or _STEP_REF.match(item))


def _fetch(sheet: Dict[str, Any], givens: Dict[str, Any], ref: str) -> Tuple[Any, str]:
    """What a pointer holds, or the problem that it holds nothing yet."""
    if _GIVEN_ID.match(ref):
        given = givens.get(ref)
        return (None, f"given {ref} is not on the sheet") if given is None else (_held(given), "")
    # A bare step id is the step's own result; ``s1.<name>`` also finds a
    # value the same run holds beside it (``also``).
    sid = _step_named(ref)
    wanted = ref[len(sid) + 1:]
    step = _step(sheet, sid)
    kept = _kept(step)
    if not kept:
        return None, f"step {sid} has no result yet"
    named = _held_values(step)
    found = [r for r in named if r.get("name") == wanted] if wanted else kept
    if len(found) == 1:
        return _held(found[0]), ""
    what = f"keeps no figure named {wanted!r}" if wanted else "keeps several figures and the input names none"
    return None, f"step {sid} {what}; write one of: " + ", ".join(f"{sid}.{r.get('name')}" for r in named)


def record_result(sheet: Dict[str, Any], step_id: str, call_id: str,
                  tool_result: Any, output: str = "") -> Dict[str, Any]:
    """Write a step's result from the tool's own result (code, never the
    model). ``output`` names the result field to keep; without it the tool's
    main ``result`` is used. A tool error or a missing / non-numeric output
    marks the step failed with the tool's own words."""
    out = copy.deepcopy(sheet)
    entry: Dict[str, Any] = {"id": step_id, "call_id": str(call_id or "")}
    value, unit, name, error = _result_value(tool_result, output)
    if error:
        entry.update(status="failed", error=error)
    else:
        entry.update(status="done", result={"name": name, "value": value, "unit": unit})
    _put(out["steps"], entry)
    out = close_answered(out)
    out["done"] = is_done(out)
    return out


def stated_value_unit(result: Dict[str, Any], output: str, declared: str = "") -> str:
    """The unit a result states for its own ``value``: when the kept output
    is ``value`` and the result holds both ``value`` and ``unit``, that
    ``unit`` is the unit of that number (the formula's own record, which can
    follow a switch input). A ``unit`` with no ``value`` beside it describes
    something else (a work item's measure) and is never read; so is the
    ``unit`` of a result whose kept output is another key. "" otherwise.
    The sheet keeps an output only when the result holds it, and ``render``
    prints a unit only beside a figure the result holds, so neither reads
    this for a ``value`` that is absent. The sheet's steps and the
    calculator's rendered answer both take the unit from here.

    A recorded unit is read twice: by the answer, and by the next step that
    takes the figure as an input (written "<number> <unit>"). So the stated
    unit is taken only when the registry's reader reads that written figure
    back with the same unit; one it cannot read ("/hr", a rate with no
    measure) would reach the next step as a bad number rather than as a
    unit it can convert or refuse, and the declared unit stands instead.
    A stated unit that is the declared unit under another spelling (MPa for
    N/mm2) adds nothing, and the declared spelling stands."""
    if output != "value":
        return ""
    unit = result.get("unit")
    unit = unit.strip() if isinstance(unit, str) else ""
    if not _reads_back(unit) or _same_unit(unit, declared):
        return ""
    return unit


def result_unit(result: Dict[str, Any], output: str, declared: str = "") -> str:
    """The unit of one output of a result, by the one rule every reader of a
    figure takes it from: the unit the result states for it (its own
    ``<output>_unit``, or ``unit`` for ``value``), else the declared one. A
    formula whose unit follows an input declares only one of them. A stated
    unit the unit table cannot read ("/hr") does not replace a declared one."""
    own = str(result.get(f"{output}_unit") or "").strip()
    if own and (declared in ("", "-") or _reads_back(own)):
        return own
    return stated_value_unit(result, output, declared) or declared


def _same_unit(a: str, b: str) -> bool:
    """True when the unit table reads ``a`` and ``b`` as one unit."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    ua, ub = parse_unit(a), parse_unit(b)
    return (ua is not None and ub is not None and ua.dimension == ub.dimension
            and ua.scale == ub.scale and ua.offset == ub.offset)


def _reads_back(unit: str) -> bool:
    """True when a figure written with ``unit`` the way a step passes it on
    is read back by the registry as a number carrying that same unit."""
    from app.lib.formula_registry import value_and_unit

    got = value_and_unit(_written_figure(1, unit))
    return got is not None and got[1] == unit


def _written_figure(number: Any, unit: str) -> str:
    """A sheet value with a unit as it is passed to a formula's input, every
    digit written so the registry reads back the same number."""
    from app.lib.formula_registry import written_in_full

    return f"{written_in_full(number)} {unit}"


def _result_value(tool_result: Any, output: str) -> Tuple[Optional[float], str, str, str]:
    if not isinstance(tool_result, dict):
        return None, "", "", "the tool returned no result object"
    if tool_result.get("error") or tool_result.get("status") == "error":
        return None, "", "", str(tool_result.get("error") or "the tool reported an error")
    body = tool_result.get("result", tool_result)
    unit = str(tool_result.get("unit") or "")
    units = tool_result.get("units") if isinstance(tool_result.get("units"), dict) else {}
    if output:
        if not isinstance(body, dict) or output not in body:
            return None, "", "", f"the tool result has no output {output!r}"
        number = _number(body[output])
        name = output
        unit = str(units.get(output) or stated_value_unit(body, output) or unit or "-")
    else:
        number = _number(body)
        name = str(tool_result.get("name") or "result")
        unit = unit or "-"
    if number is None:
        return None, "", "", f"output {name!r} is not a number"
    return number, unit, name, ""


def is_done(sheet: Dict[str, Any]) -> bool:
    """Done when the plan has at least one step and every step is done."""
    plan = sheet.get("plan") or []
    if not plan:
        return False
    return all((_step(sheet, p["id"]) or {}).get("status") == "done" for p in plan)


def close_answered(sheet: Dict[str, Any]) -> Dict[str, Any]:
    """The sheet with every missing input whose step has its result taken
    off: the step ran, so what it was waiting for is no longer missing (a
    fact code reads from the steps, not a judgment). An item for a step
    without a result stays as the model wrote it (every item names its
    step: ``apply_update`` refuses one that does not)."""
    out = copy.deepcopy(sheet)
    ran = {st.get("id") for st in out.get("steps") or [] if _kept(st)}
    out["missing"] = [m for m in out.get("missing") or [] if not m.get("for") or m.get("for") not in ran]
    return out


def code_results(sheet: Any) -> List[Dict[str, Any]]:
    """The results code wrote on the sheet: every figure of each done step,
    its own and those held beside them (``_held_values``), with its step id, entry, output name, value and unit exactly as written. The
    model cannot write a step (``apply_update`` refuses it), so every row
    here is a figure from code. Anything not shaped like a sheet gives []."""
    if not isinstance(sheet, dict):
        return []
    rows: List[Dict[str, Any]] = []
    for st in sheet.get("steps") or []:
        for result in _held_values(st):
            value = _figure(result)
            if value is None:
                continue
            rows.append({"step": str(st.get("id") or ""), "entry": str(st.get("entry") or ""),
                         "name": str(result.get("name") or ""), "value": value,
                         "unit": str(result.get("unit") or ""),
                         "rests_on": rests_on(sheet, str(st.get("id") or ""))})
    return rows


def mark_given(sheet: Dict[str, Any], is_given: Any, origin_of: Any = None) -> Dict[str, Any]:
    """The sheet with, on every given, where it comes from (``origin``) and
    whether it was given at all (``checked``).

    ``origin_of(given, sheet)`` checks the source the model wrote on the given
    against what the turn holds: a document and its page, the user, a tool, a
    step; or the words written, when nothing named by them holds the figure.
    ``checked`` says who gave it (``"user"``, ``"calculator"``, ``"passage"``,
    ``"tool"``, and ``SOURCE_OWN`` for the model's own working): the kind of a
    source that was confirmed, else what ``is_given`` finds. Both are code's: an
    update from the model cannot set them, a given whose value or unit changes
    loses them (``apply_update`` writes the given anew), and one that stays the
    same keeps them into the next turn. Own working and an assumption are the
    weakest: whoever else gives the same quantity takes their place, and own
    working never turns an assumption into a given."""
    from app.agents.figure_sources import CHECKED

    out = copy.deepcopy(sheet)
    for given in out.get("givens") or []:
        number = _figure(given)
        if number is None:
            continue
        origin = given.get("origin") or {}
        weak = origin.get("source") in (SOURCE_OWN, ASSUMPTION)
        if origin_of is not None and (weak or not origin.get("source")):
            found = origin_of(given, out) or {}
            if found and (found.get("source") or not weak):
                origin = given["origin"] = found
        if given.get("checked") not in (None, "", SOURCE_OWN) or origin.get("source") == ASSUMPTION:
            continue
        by = (CHECKED[origin["kind"]] if origin.get("source") and not origin.get("in_words")
              else is_given(number, str(given.get("unit") or "")))
        if by and not (by == SOURCE_OWN and is_assumption(given)):
            given["checked"] = by if isinstance(by, str) else True
    return out


def is_assumption(given: Any) -> bool:
    """True for a given the model wrote as its assumption and that nobody
    else gave: the user, a passage or a checked tool that gives the same
    quantity makes it theirs (``mark_given``)."""
    return (isinstance(given, dict) and str(given.get("source") or "").strip().lower() == ASSUMPTION
            and given.get("checked") in (None, "", SOURCE_OWN))


def givens_under(sheet: Dict[str, Any], step_id: str) -> List[Dict[str, Any]]:
    """Every given ``step_id`` rests on, its own and those of the steps it is
    worked from, each once."""
    plan = {p.get("id"): p for p in sheet.get("plan") or [] if isinstance(p, dict)}
    read = {ref for sid in [step_id, *_upstream(sheet, step_id)]
            for value in ((plan.get(sid) or {}).get("inputs") or {}).values() for ref in _refs(value)}
    return [g for g in sheet.get("givens") or [] if isinstance(g, dict) and g.get("id") in read]


def rests_on(sheet: Dict[str, Any], step_id: str) -> List[float]:
    """The numbers of ``rests_quantities``, without their units."""
    return [number for number, _unit in rests_quantities(sheet, step_id)]


def for_panel(sheet: Dict[str, Any]) -> Dict[str, Any]:
    """The sheet with, beside every given's and result's unit, that unit as
    the panel prints it (``unit_shown``, from the one renderer). The sheet the
    model reads, and the one kept, hold the unit alone."""
    from app.agents.base.formulas import unit_tokens

    out = copy.deepcopy(sheet)
    held = [g for g in out.get("givens") or [] if isinstance(g, dict)]
    held += [r for s in out.get("steps") or [] for r in _held_values(s)]
    for item in held:
        item["unit_shown"] = unit_tokens.shown(str(item.get("unit") or ""), item.get("value"))
    return out


def input_units(sheet: Dict[str, Any], step_id: str) -> List[str]:
    """The units written on every quantity a step's result rests on, checked
    or not, followed back as ``rests_quantities`` follows them."""
    unchecked = [{k: v for k, v in g.items() if k not in ("checked", "source")}
                 for g in sheet.get("givens") or [] if isinstance(g, dict)]
    return list(dict.fromkeys(unit for _n, unit in rests_quantities({**sheet, "givens": unchecked}, step_id) if unit))


def rests_quantities(sheet: Dict[str, Any], step_id: str) -> List[Tuple[float, str]]:
    """The quantities a step's result rests on that nothing has checked yet,
    each as (number, unit): every given it reads that code has not marked
    ``checked`` (``mark_given``) and that is not written as an assumption
    (``is_assumption``: known for what it is), with the unit the model wrote on it, and
    every quantity written in the plan itself, followed back through the
    earlier steps it reads. The model wrote each of them, so a result is
    only as sourced as these are; who reads this list checks each one --
    number and unit -- against what the user and the tools gave. Read from
    the plan's own inputs and nothing else."""
    plan = {p.get("id"): p for p in sheet.get("plan") or [] if isinstance(p, dict)}
    givens = {g.get("id"): g for g in sheet.get("givens") or [] if isinstance(g, dict)}
    found: List[Tuple[float, str]] = []
    seen: set = set()
    frontier = [step_id]
    while frontier:
        sid = frontier.pop()
        if sid in seen:
            continue
        seen.add(sid)
        for name, ref in ((plan.get(sid) or {}).get("inputs") or {}).items():
            if isinstance(ref, list) and any(_pointer(item) for item in ref):
                # A list that names its numbers: each pointer is followed as a
                # single input is; a number typed in the list is the model's
                # own and is read as written.
                for item in ref:
                    if _step_named(item):
                        frontier.append(_step_named(item))
                    elif isinstance(item, str) and _GIVEN_ID.match(item):
                        given = givens.get(item) or {}
                        number = _figure(given)
                        if number is not None and not given.get("checked") and not is_assumption(given):
                            found.append((number, str(given.get("unit") or "")))
                    else:
                        found.extend(written_quantities(item) if written_numbers(item) else [])
                continue
            if _step_named(ref):
                frontier.append(_step_named(ref))
            elif isinstance(ref, str) and _GIVEN_ID.match(ref):
                given = givens.get(ref) or {}
                number = _figure(given)
                if number is not None and not given.get("checked") and not is_assumption(given):
                    found.append((number, str(given.get("unit") or "")))
            else:
                # A literal the reader below finds no number in, while the
                # formula ran on one, is taken as the formula ran it: the
                # check never reads less than the step did.
                inputs = (plan.get(sid) or {}).get("inputs") or {}
                ran = ((_step(sheet, sid) or {}).get("inputs") or {}).get(name)
                read = written_quantities(ref) if written_numbers(ref) else []
                # A number written bare, with its unit written beside it in
                # the plan (``<input>_unit``), is that quantity: the step
                # runs it in that unit, so the check reads it in that unit.
                beside = _unit_beside(inputs, name)
                found.extend([(n, unit or beside) for n, unit in read]
                             or [(n, beside) for n in _ran_numbers(ran)])
    return found


def _unit_beside(inputs: Dict[str, Any], name: str) -> str:
    """The unit a plan step writes beside its input ``name`` as the literal
    ``<name>_unit`` ("" when it writes none, or writes "-" for a pure
    number)."""
    beside = inputs.get(f"{name}_unit")
    unit = beside.strip() if isinstance(beside, str) else ""
    return "" if unit == "-" else unit


def _ran_numbers(value: Any) -> List[float]:
    """The numbers a step ran on for one input, as the formula received them
    (a number, or a series of them); an option or a flag is none."""
    numbers = [_number(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
    return [n for n in numbers if n is not None]


def written_numbers(literal: Any) -> List[float]:
    """The numbers of ``written_quantities``, without their units."""
    return [number for number, _unit in written_quantities(literal)]


def written_quantities(literal: Any) -> List[Tuple[float, str]]:
    """Every quantity a plan literal carries, as (number, unit), read by the
    formula registry's own readers: a bare number, a quantity written as
    text ("43 m", "-7", ".5 m", "AED 5,000"), a ``{"value": ..., "unit":
    ...}`` object, a list of any of these. The unit is "" where none is
    written. Text that carries no number (an operator, a named option) and
    a flag carry none."""
    from app.lib import formula_registry

    if isinstance(literal, (int, float)):  # a flag is no number: _number refuses it
        number = _number(literal)
        return [] if number is None else [(number, "")]
    if isinstance(literal, str):
        number = _number(literal)
        if number is not None:
            return [(number, "")]
        with_unit = formula_registry.value_and_unit(literal)
        if with_unit:
            return [(with_unit[0], str(with_unit[1] or ""))]
        lead = re.match(rf"\s*({formula_registry.SIGNED_NUMBER})", literal)
        number = _number(lead.group(1).replace(",", "")) if lead else None
        return [] if number is None else [(number, "")]
    if isinstance(literal, dict):
        with_unit = formula_registry.value_and_unit(literal)
        if with_unit:
            return [(with_unit[0], str(with_unit[1] or ""))]
        return [q for value in literal.values() for q in written_quantities(value)]
    if isinstance(literal, (list, tuple)):
        return [q for value in literal for q in written_quantities(value)]
    return []


def mark_asked(sheet: Dict[str, Any]) -> Dict[str, Any]:
    """Every missing input has now been asked for (once, this turn)."""
    out = copy.deepcopy(sheet)
    for item in out["missing"]:
        item["asked"] = True
    return out


def unasked(sheet: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Missing inputs not yet asked for in any turn."""
    return [m for m in sheet.get("missing") or [] if not m.get("asked")]


def render(sheet: Dict[str, Any]) -> str:
    """The sheet as the model reads it each round: compact JSON, keys in a
    fixed order, so two runs of the same turn see the same bytes. The checked
    origin of a given is for the panel: the model reads the source it wrote."""
    sheet = {**sheet, "givens": [{k: v for k, v in g.items() if k != "origin"} if isinstance(g, dict) else g
                                 for g in sheet.get("givens") or []]}
    return json.dumps(sheet, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


#: The kind of catalogue entry a plan step runs through ``run_step``.
FORMULA_ENTRY = "formula"


def entry_name(entry: Any) -> str:
    """The calculation an entry names: "pile_volume" for "formula:pile_volume",
    and the entry itself when it is written with no kind."""
    text = str(entry or "").strip()
    return text.partition(":")[2].strip() or text


def open_steps(sheet: Dict[str, Any]) -> List[str]:
    """Plan steps that are not done yet (never run, failed, or waiting for an
    input). While any is open the turn keeps its tools."""
    return [p["id"] for p in sheet.get("plan") or []
            if (_step(sheet, p["id"]) or {}).get("status") != "done"]


def _formula_values(spec: Any, values: Dict[str, Any]) -> Dict[str, Any]:
    """Resolved sheet values as they are handed to the one input boundary
    (``formula_registry.normalise_inputs``). A value with a unit goes to an
    input that is a bare number with its unit declared beside it
    (``formula_registry.unit_beside``) as the number plus that unit;
    otherwise it is written with its unit, so the registry's declared units
    convert it (or refuse a unit of another kind). A held date goes as its
    tag: the boundary gives it to an input that takes text and refuses it
    for one that takes a number.

    A value read from the sheet (a given, an earlier step's result) keeps
    the unit it carries there: a ``<input>_unit`` the plan writes beside it
    does not replace that unit, in whatever order the plan lists the two.
    The plan's own ``<input>_unit`` is the unit of a number the plan itself
    wrote bare."""
    from app.lib import formula_registry

    params = formula_registry.parameters(spec)
    out: Dict[str, Any] = {}
    carried: Dict[str, Any] = {}
    for name, value in values.items():
        if isinstance(value, list):
            # A list's fetched items go each as its figure: the number, with
            # its unit written beside it when it has one, for the registry to
            # convert item by item.
            out[name] = [_item_figure(v) for v in value]
            continue
        if not (isinstance(value, dict) and "value" in value) or value.get("kind"):
            out[name] = value  # a literal, or a tagged date: read at the input boundary
            continue
        number, unit = value["value"], str(value.get("unit") or "-").strip() or "-"
        beside = formula_registry.unit_beside(params, name)
        if beside:
            # The sheet holds the number and its unit apart already: they go
            # to the input and to the unit beside it, where the input
            # boundary puts a figure written "<number> <unit>" as well.
            out[name] = number
            carried[beside] = unit
        elif unit == "-":
            out[name] = number
        else:
            out[name] = _written_figure(number, unit)
    out.update(carried)
    return out


def _item_figure(item: Any) -> Any:
    """One list item as the input boundary reads it: a fetched figure as its
    number (and unit), anything else as written."""
    if not (isinstance(item, dict) and "value" in item) or item.get("kind"):
        return item
    unit = str(item.get("unit") or "-").strip() or "-"
    return item["value"] if unit == "-" else _written_figure(item["value"], unit)


def _own_results(spec: Any, result: Any, supplied: Any) -> List[str]:
    """The declared outputs this run returned as a figure or a date of its
    own: not the unit written beside another output, not an input handed
    back, not a label or a table."""
    from app.lib import formula_registry

    if not isinstance(result, dict):
        return []
    return [k for k in spec.outputs
            if not k.endswith("_unit") and k not in (supplied or {})
            and formula_registry.result_kind(result.get(k)) in ("number", formula_registry.DATE_KIND)]


def _output_of(spec: Any, chosen: str, result: Any = None, supplied: Any = None) -> str:
    """The output a step keeps: the one the plan names; else the formula's
    declared main output, when this run returned it; else its only declared
    output; else, once it has run, the only figure or date of its own that
    this run returned (a formula that returns one result or another by its
    inputs)."""
    if chosen:
        return chosen
    if spec.main_output and (not isinstance(result, dict) or spec.main_output in result):
        return spec.main_output
    numeric = [k for k in spec.outputs if not k.endswith("_unit")]
    if len(numeric) == 1:
        return numeric[0]
    own = _own_results(spec, result, supplied)
    return own[0] if len(own) == 1 else ""


def _several_outputs(spec: Any, result: Any, supplied: Any) -> List[str]:
    """The outputs a step keeps when its plan names none of several: every
    declared output this run returned as one value (a figure, a date, a text,
    a yes/no) that is not an input handed back; else, when it returned none
    under a declared name, the figures and dates it did return."""
    from app.lib import formula_registry

    if not isinstance(result, dict):
        return []
    own = [k for k in result if not k.endswith("_unit") and k not in (supplied or {})]
    declared = [k for k in own if k in spec.outputs
                and formula_registry.result_kind(result[k]) in formula_registry.HELD_KINDS]
    return declared or [k for k in own if formula_registry.result_kind(result[k])
                        in ("number", formula_registry.DATE_KIND)]


def _held_output(spec: Any, result: Dict[str, Any], output: str) -> Optional[Dict[str, Any]]:
    """One output of a run as a step holds it: name, value and unit; None for
    a table or for nothing at all, which a step cannot hold as one value."""
    from app.lib import formula_registry

    kind = formula_registry.result_kind(result[output])
    if kind == "number":
        declared = spec.outputs.get(output) or "-"
        unit = result_unit(result, output, declared).strip() or "-"
        return {"name": output, "value": _number(result[output]), "unit": unit}
    if kind == formula_registry.DATE_KIND:
        return {"name": output, "kind": kind, "value": _date(result[output]), "unit": DATE_UNIT}
    if kind in formula_registry.HELD_KINDS:
        return {"name": output, "kind": kind, "value": result[output], "unit": "-"}
    return None


#: The longest text a step carries beside its values; a longer one is cut to
#: this length and ends with "…".
SAID_CHARS = 200
#: The most items of a list of words a step carries; a longer list is named.
SAID_ITEMS = 20


def _short(text: str) -> str:
    """``text`` stripped, cut to SAID_CHARS with "…" as its last character
    when it is longer."""
    text = text.strip()
    return text if len(text) <= SAID_CHARS else text[:SAID_CHARS - 1].rstrip() + "…"


def _word(value: Any) -> bool:
    """A yes/no, or a text that is not blank: what a run says in words."""
    return isinstance(value, bool) or (isinstance(value, str) and bool(value.strip()))


def _also(spec: Any, result: Dict[str, Any], supplied: Any, kept: List[str]) -> List[Dict[str, Any]]:
    """Every other figure or date this run returned that a step can hold, as
    a held value (name, value, unit), beside the outputs the step keeps. A
    text or a yes/no is what the run says in words (``_said``), not a value
    held beside the step's own."""
    from app.lib import formula_registry

    held = (_held_output(spec, result, k) for k in _several_outputs(spec, result, supplied) if k not in kept)
    return [h for h in held if h is not None and h.get("kind") in (None, formula_registry.DATE_KIND)]


def _said(result: Dict[str, Any], held_names: List[str], supplied: Any) -> Tuple[Dict[str, Any], List[str]]:
    """What a run says in words beside the values the step holds, and the
    names of what it returned that is held nowhere. A text is carried, cut
    at SAID_CHARS and marked when longer. A record gives its texts and
    yes/no members; its other members are named, never carried: a figure
    reaches the model only as a held value with its source. A list of texts
    or yes/no of at most SAID_ITEMS items is carried item by item; any other
    list is named. None, an empty record, an empty list and a blank text are
    absence: neither carried nor named. An input handed back unchanged is
    the step's own input, already on the step."""
    said: Dict[str, Any] = {}
    left: List[str] = []
    for key, value in result.items():
        if value is None or (isinstance(value, (dict, list)) and not value):
            continue
        if key in held_names or key.endswith("_unit") or key == "method":
            continue
        if key in (supplied or {}) and supplied[key] == value:
            continue
        if isinstance(value, bool):
            said[key] = value
        elif isinstance(value, str):
            if value.strip():
                said[key] = _short(value)
        elif isinstance(value, dict):
            words = {k: (_short(v) if isinstance(v, str) else v) for k, v in value.items() if _word(v)}
            if words:
                said[key] = words
            left.extend(f"{key}.{k}" for k, v in value.items() if k not in words and v is not None)
        elif isinstance(value, list) and len(value) <= SAID_ITEMS and all(map(_word, value)):
            said[key] = [_short(v) if isinstance(v, str) else v for v in value]
        else:
            left.append(key)
    return said, left


#: The word the unit table reads as money in no currency named.
_ANY_CURRENCY = "currency"


def _currencies(unit: str) -> set:
    """The currencies a unit names, by the unit table ("SAR/m3" -> SAR); the
    generic word is itself, no unit and any other unit name none."""
    from app.agents.base.formulas import unit_tokens
    from app.agents.base.formulas.construction_formulas_planning import unit_dimension, unit_key

    token = unit_tokens.read(unit)
    return {_ANY_CURRENCY if unit_key(n) == _ANY_CURRENCY else n
            for n in (*token.of, *token.per) if unit_dimension(n) == _ANY_CURRENCY}


def _one_currency(sheet: Dict[str, Any], step_id: str, spec: Any) -> str:
    """The one currency every money quantity the step rests on names, or ""
    when they name none, more than one, or one of them names none (a bare
    figure given to an input declared in money, the generic word)."""
    from app.lib import formula_registry

    named = {c for unit in input_units(sheet, step_id) for c in _currencies(unit)}
    params = formula_registry.parameters(spec)
    givens = {g["id"]: g for g in sheet.get("givens") or []}
    inputs = next((p.get("inputs") or {} for p in sheet.get("plan") or [] if p.get("id") == step_id), {})
    for name, ref in inputs.items():
        money = name in params and _currencies(params[name].unit)
        for item in ref if isinstance(ref, list) else [ref]:
            held = _fetch(sheet, givens, item)[0] if _pointer(item) else item
            for _number_read, unit in written_quantities(held) if written_numbers(held) else []:
                found = _currencies(unit or _unit_beside(inputs, name))
                named |= found or ({_ANY_CURRENCY} if money else set())
    return named.pop() if len(named) == 1 and _ANY_CURRENCY not in named else ""


def _in_currency(unit: str, code: str) -> str:
    """``unit`` with the generic word for money written as ``code``."""
    from app.agents.base.formulas import unit_tokens
    from app.agents.base.formulas.construction_formulas_planning import unit_key

    if not code or _ANY_CURRENCY not in _currencies(unit):
        return unit
    token = unit_tokens.read(unit)
    of, per = (tuple(code if unit_key(n) == _ANY_CURRENCY else n for n in names) for names in token)
    return unit_tokens.name(unit_tokens.Token(of, per))


def _no_output_error(name: str, output: str, result: Any, supplied: Any = None) -> str:
    """Why a step that ran kept no result, with the outputs the formula did
    return (those a step can keep), so the step can be re-planned with one
    of them. The names come from the formula's own result."""
    from app.lib import formula_registry

    returned = sorted(k for k, v in result.items()
                      if not k.endswith("_unit") and k not in (supplied or {})
                      and formula_registry.result_kind(v) in ("number", formula_registry.DATE_KIND)
                      ) if isinstance(result, dict) else []
    what = f"has no output {output!r}" if output else "has several outputs and the plan step names none"
    if not returned:
        return f"{name} {what}"
    return f"{name} {what}; set the step's output to one of: {', '.join(returned)}"


def _refusal_words(name: str, rejected: list[dict[str, Any]], missing: Sequence[str] = ()) -> str:
    """The calculator path's sentence for inputs a formula would not run on
    (source_labels.input_question), naming each input by its label."""
    from app.lib.source_labels import input_question

    return input_question(name, rejected, missing)


def run_step(sheet: Dict[str, Any], step_id: str, call_id: str = "",
             _under: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Run plan step ``step_id`` and write its result (code, never the model).

    The step's entry names a registered formula (``formula:<name>``). Its
    inputs are resolved from the sheet, converted to the formula's declared
    units and held to its declared ranges; a formula that gives several
    figures of which the plan names none leaves them all on the step
    (``results``); a required input that is absent
    leaves the step ``waiting_input`` with the inputs' labels; a refused
    value, an unknown entry or the formula's own error leaves it ``failed``
    with the reason. Returns the new sheet.

    The plan says which steps this one is worked from. One of those that has
    not run yet is run first, so steps may be called in any order; one that
    ran and failed is not run again (``_under``: the steps waiting on this
    one, so a plan that goes round in a circle ends)."""
    from app.lib import formula_registry

    out = copy.deepcopy(sheet)
    plan = next((p for p in out.get("plan") or [] if p.get("id") == step_id), None)
    planned = {p.get("id") for p in out.get("plan") or []}
    for ref in [r for v in ((plan or {}).get("inputs") or {}).values() for r in _refs(v)]:
        if ref in planned and ref not in (*_under, step_id) and _step(out, ref) is None:
            out = run_step(out, ref, call_id, (*_under, step_id))
    if plan is None:
        _put(out["steps"], {"id": step_id, "call_id": str(call_id or ""), "status": "failed",
                            "error": f"{step_id} is not a plan step"})
        out["done"] = is_done(out)
        return out
    kind, _, name = str(plan.get("entry") or "").partition(":")
    spec = formula_registry.get(name) if kind == FORMULA_ENTRY else None

    def _end(**fields: Any) -> Dict[str, Any]:
        _put(out["steps"], {"id": step_id, "call_id": str(call_id or ""), "entry": plan["entry"], **fields})
        closed = close_answered(out)
        closed["done"] = is_done(closed)
        return closed

    if spec is None and formula_registry.get(entry_name(plan.get("entry"))) is not None:
        return _end(status="failed", error=(f"{plan.get('entry')!r} is not written as a step runs it: "
                                            f"write the entry as {FORMULA_ENTRY}:<name>"))
    if spec is None:
        from app.agents.driver.tools import no_such_calculator

        told = no_such_calculator(entry_name(plan.get("entry")))
        return _end(status="failed", error=told["error"], use=told["use"])
    if spec is not None:
        from app.agents.driver import tools

        if tools.calculator_is_off(spec.name):
            told = tools.switched_off_calculator(spec.name)
            return _end(status="failed", error=told["error"], use=told["use"])
    values, problems = resolve_inputs(out, step_id)
    if problems:
        return _end(status="failed", error="; ".join(problems))
    params = formula_registry.parameters(spec)
    unknown = sorted(k for k in values if k not in params)
    if unknown:
        return _end(status="failed", error=f"{', '.join(unknown)} are not inputs of {name}")
    # The one reading of supplied inputs, shared with the direct calculator
    # (formula_registry.normalise_inputs): what one accepts or refuses, so
    # does the other.
    read = formula_registry.normalise_inputs(name, _formula_values(spec, values))
    supplied, rejected = read.values(), read.refusals()
    if rejected:
        # Said in a sentence, as the calculator path says it (input_question):
        # the input, the value read and what the calculator wants instead.
        return _end(status="failed", error=_refusal_words(name, rejected) or "; ".join(
            f"{r.get('label') or r.get('parameter')}: {r.get('reason')}" + (
                f" (a percentage is written with its % sign: {r['percent']['written']} reads as "
                f"the {r['percent'].get('reads', 'factor')} {formula_registry.written_in_full(r['percent']['factor'])})"
                if r.get("percent") else "") + (
                f" ({r.get('value')} on a factor can mean that much more or that much of the "
                f"whole, so it is not read; write the factor itself, 1 for none)"
                if r.get("reason") == "percent_whole_or_more" else "") + (
                f" ({r.get('value')} is not read: this input is not a percentage; "
                f"write the figure itself)"
                if r.get("reason") == "percent_not_read" else "")
            for r in rejected),
            refused=[{"input": r.get("parameter"), "reason": r.get("reason")} for r in rejected])
    absent = [p for k, p in params.items() if p.required and k not in supplied]
    if absent:
        return _end(status="waiting_input", needs=[(p.label or p.name) + (
            f" ({p.name}: one of {', '.join(value for value, _ in p.choices)})" if p.choices else "") for p in absent])
    try:
        result = spec.fn(**supplied)
    except Exception as exc:  # noqa: BLE001 -- the formula's failure is the step's, in its words
        return _end(status="failed", error=f"{name} could not run: {exc}")
    # A formula that returns a bare value or a record is held like one that
    # returns named outputs, as the direct calculator reads it.
    result = formula_registry.named_result(spec, result)
    if isinstance(result, dict) and result.get("error"):
        # A formula that names the inputs it still needs has them asked for by
        # their labels, as the calculator path asks (input_question).
        needs = result.get("needs_input")
        asked = (_refusal_words(name, [], [str(n) for n in needs if str(n) in params])
                 if isinstance(needs, list) else "")
        return _end(status="failed", error=str(result["error"]) + (f". {asked}" if asked else ""))
    output = _output_of(spec, str(plan.get("output") or ""), result, supplied)
    if not output and isinstance(result, dict) and list(result) == ["value"]:
        output = "value"
    kept = [output] if output else _several_outputs(spec, result, supplied)
    if not isinstance(result, dict) or not kept or kept[0] not in result:
        return _end(status="failed", error=_no_output_error(name, output, result, supplied))
    held = [_held_output(spec, result, k) for k in kept]
    if held[0] is None:  # a single output; several are chosen from the kinds a step holds
        kind = formula_registry.result_kind(result[kept[0]])
        return _end(status="failed", error=(
            f"output {kept[0]!r} of {name} is {'a table' if kind == 'table' else 'empty'}: "
            "a step keeps one value (a number, a date, a text or a yes/no)"))
    # The run's other figures and dates, held beside the step's own (a later
    # step reads them as s1.<name>).
    others = _also(spec, result, supplied, kept)
    # Money whose formula declares no currency of its own is in the one
    # currency the step's own money quantities name: the step's own result
    # and those held beside it alike.
    code = (_one_currency(out, step_id, spec)
            if any(_currencies(h["unit"]) for h in (*held, *others)) else "")
    held = [{**h, "unit": _in_currency(h["unit"], code)} for h in held]
    done = {"status": "done", **({"result": held[0]} if len(held) == 1 else {"results": held}),
            "inputs": supplied}
    if result.get("method"):
        done["method"] = str(result["method"])
    # Nothing the run returned disappears: its other figures and dates are
    # held beside the step's own, what it said in words is carried, and what
    # the step holds nowhere is named.
    if others:
        done["also"] = [{**h, "unit": _in_currency(h["unit"], code)} for h in others]
    said, left = _said(result, [*kept, *(h["name"] for h in others)], supplied)
    if said:
        done["says"] = said
    if left:
        done["not_kept"] = left
    # An optional input this run took from the formula's default, found by
    # the rule the calculator path uses, so the model reading the step back
    # can re-plan with the value the user meant; and every step this one
    # rests on that took one, so the assumption travels with the figure.
    taken = defaults_taken(spec, name, supplied, result)
    if taken:
        done["defaults_used"] = taken
    # A value the plan gave and this run never read (its other design code's)
    # is named, as the calculator path names it.
    unread = [k for k in result.get("not_read") or () if supplied.get(k) not in (None, "")]
    if unread:
        done["not_applied"] = unread
    # A given it reads that is the model's own assumption is recorded as a
    # default is: the step runs, and the answer says what was assumed.
    own_refs = {ref for value in (plan.get("inputs") or {}).values() for ref in _refs(value)}
    assumed = [{k: g.get(k) for k in ("id", "what", "value", "unit")}
               for g in out.get("givens") or [] if g.get("id") in own_refs and is_assumption(g)]
    if assumed:
        done["assumptions_used"] = assumed
    upstream = rests_on_defaults(out, step_id)
    if upstream:
        done["rests_on_defaults"] = upstream
    return _end(**done)


def defaults_taken(spec: Any, name: str, supplied: Dict[str, Any], result: Any = None) -> List[Dict[str, Any]]:
    """The declared optional inputs a run with ``supplied`` takes from the
    formula's defaults, as the calculator path finds them and the answer
    states them. An input supplied, even at the default's own value, is not
    taken; nor is a None default, a bool, or an input the formula does not
    declare to its users, or one ``result`` says ran on another value."""
    from app.agents.driver import render
    from app.lib.construction_formulas import _defaults_taken

    returned = result if isinstance(result, dict) else {}
    rows = render.assumed_defaults(name, [
        r for r in _defaults_taken(spec.fn, supplied, name, result)
        if returned.get(r["parameter"], r["value"]) == r["value"]])
    return [{k: r[k] for k in ("parameter", "value", "label", "said") if k in r} for r in rows]


def _upstream(sheet: Dict[str, Any], step_id: str) -> List[str]:
    """Every plan step that ``step_id`` rests on, nearest first, each once."""
    plan = {str(p.get("id")): p for p in sheet.get("plan") or [] if isinstance(p, dict)}
    seen: List[str] = []
    frontier = [step_id]
    while frontier:
        sid = frontier.pop(0)
        for value in ((plan.get(sid) or {}).get("inputs") or {}).values():
            for ref in _refs(value):
                if ref in plan and ref != step_id and ref not in seen:
                    seen.append(ref)
                    frontier.append(ref)
    return seen


def rests_on_defaults(sheet: Dict[str, Any], step_id: str) -> List[Dict[str, Any]]:
    """The done steps ``step_id`` rests on that took a default or read an
    assumption: each with what it keeps (``result`` or ``results``) and the
    defaults and assumptions it took."""
    out = []
    for sid in _upstream(sheet, step_id):
        st = _step(sheet, sid) or {}
        if _kept(st) and (st.get("defaults_used") or st.get("assumptions_used")):
            out.append({"step": sid, **{k: copy.deepcopy(st[k]) for k in (
                "result", "results", "defaults_used", "assumptions_used") if k in st}})
    return out


def _figure_label(step: Dict[str, Any]) -> str:
    """What a step works out, named in words, without any value: the line that
    tells the user what was assumed never prints a figure itself, so it
    cannot bring back one the answer's check removed. A step that keeps one
    figure is named by it, one that keeps several by its calculation."""
    from app.agents.driver import render
    from app.lib import formula_registry

    kept = _kept(step)
    if len(kept) > 1:
        name = str(step.get("entry") or "").partition(":")[2]
        spec = formula_registry.get(name)
        return "figures of " + (spec.display_name if spec else name.replace("_", " "))
    return render._label_without_unit(str(kept[0].get("name") or ""), str(kept[0].get("unit") or "").strip())


def _assumption_words(sheet: Dict[str, Any], step: Dict[str, Any]) -> List[str]:
    """The assumptions a step read, each as "<what, with its reason>: <value>".
    One that somebody has given since is theirs and is not said."""
    from app.agents.base.formulas import unit_tokens
    from app.agents.driver import render

    still = {g.get("id") for g in sheet.get("givens") or [] if is_assumption(g)}
    out = []
    for row in step.get("assumptions_used") or []:
        if row.get("id") in still:
            unit = unit_tokens.shown(str(row.get("unit") or ""), row.get("value"))
            what = str(row.get("what") or "").strip().rstrip(".:;") or "a general figure"
            out.append(f"{what}: {render._value(row.get('value')) or row.get('value')} {unit}".strip())
    return out


def defaults_stated(sheet: Any) -> List[Tuple[str, str, Any]]:
    """The defaults the sheet's finished steps took, as (calculation, input,
    value): those ``assumed_lines`` states."""
    from app.agents.driver import render

    steps = sheet.get("steps") or [] if isinstance(sheet, dict) else []
    return [row for st in steps if _kept(st) for row in render.defaults_taken(
        {"calculation": str(st.get("entry") or "").partition(":")[2], "defaults_used": st.get("defaults_used")})]


def assumed_lines(sheet: Any, said: Iterable[Tuple[str, str, Any]] = ()) -> List[str]:
    """What the turn assumed, for the user: each assumption (an input and the
    value taken for it, or a given the model wrote as its assumption, with its
    reason) is said once, with every figure it touches named once
    -- the figures of the steps that took it, then those carried from them.
    Assumptions that touch the same figures share one line. An assumption is
    said because a step took the default, a fact the sheet holds; nothing
    about the answer's wording decides it. ``said``: the defaults a result
    block of this answer already states, left out here. Anything not shaped
    like a sheet gives []."""
    from app.agents.driver import render

    if not isinstance(sheet, dict):
        return []
    done, told = [st for st in sheet.get("steps") or [] if _kept(st)], list(said)
    touched: Dict[str, Tuple[List[str], List[str]]] = {}  # assumption -> its figures, those carried from them
    for st in done:
        later = [_figure_label(s) for s in done
                 if any(r.get("step") == st.get("id") for r in s.get("rests_on_defaults") or [])]
        entry = str(st.get("entry") or "").partition(":")[2]
        taken = [render.assumed_words([row]) for row in render.assumed_defaults(entry, st.get("defaults_used"))
                 if (entry, str(row["parameter"]), row.get("value")) not in told]
        for words in taken + _assumption_words(sheet, st):
            figures, carried = touched.setdefault(words, ([], []))
            figures.append(_figure_label(st))
            carried.extend(later)
    lines: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[str]] = {}
    for words, (figures, carried) in touched.items():
        own = tuple(dict.fromkeys(figures))
        lines.setdefault((own, tuple(c for c in dict.fromkeys(carried) if c not in own)), []).append(words)
    return [f"Assumed, not given, for the {', the '.join(own)}: {'; '.join(words)}"
            + (f"; carried into the {', the '.join(carried)}" if carried else "") + "."
            for (own, carried), words in lines.items()]
