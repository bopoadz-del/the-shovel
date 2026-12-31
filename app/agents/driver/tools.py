"""The tools a driver turn offers: ``select_hat`` and every tool the base
package and the hat packages register. A hat changes the order, never what
is offered: the worn hat's tools come first, then the base package's, then
the other hats'. The schemas are the agent's own; which tools exist is the
package registry's answer, never a choice made from the question's words."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

SELECT_HAT = "select_hat"
#: What a user reads while the model picks a hat.
SELECT_HAT_NAME = "Point of view"


def select_hat_schema(disciplines: List[str]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": SELECT_HAT,
            "description": "Wear the hat whose description fits the question. Its point of view "
                           "is added for the rest of the turn and its tools are listed first; "
                           "every tool stays offered whichever hat is worn.",
            "parameters": {
                "type": "object",
                "properties": {"hat": {"type": "string", "enum": sorted(disciplines)}},
                "required": ["hat"],
            },
        },
    }


def offered(agent: Any, project_id: Optional[str], hat: Optional[str], disciplines: List[str]) -> List[Dict[str, Any]]:
    import dataclasses

    from app.agents.core import tool_registry

    # Every package's tools, whichever hat is worn (or none): a hat is focus,
    # never access. A tool the turn needs is never out of reach.
    # A tool that declares it is not for this path is left out where it is
    # defined (``driver=False``), never by a list of names here.
    # Nor one that saves something in a turn nobody is present at. The index of
    # what there is stays the same for every turn; only the offer differs.
    names = {n for n in tool_registry.driver_tools() if not tool_registry.held_back(tool_registry.get(n))}
    # The package tools' schemas are written next to the construction block's
    # in tool_definitions and emitted only when that block is allowed; in
    # driver mode the registry, not the agent's block list, decides.
    schema_source = dataclasses.replace(
        agent, allowed_blocks=sorted(set(agent.allowed_blocks) | {"construction"}))
    tools = [t for t in schema_source.tool_definitions(project_id=project_id)
             if (t.get("function") or {}).get("name") in names]
    # The calculator's schema comes from the registry, for this hat.
    tools = [calculator_schema(hat) if (t.get("function") or {}).get("name") == "construction_calc" else t
             for t in tools]
    # Tools that declare their schema where they are defined (e.g. general
    # knowledge) are offered from the registry.
    have = {(t.get("function") or {}).get("name") for t in tools}
    for name in sorted(names - have):
        spec = tool_registry.get(name)
        if spec is not None and spec.schema:
            tools.append(tool_registry.schema_of(spec))
    from app.agents.driver import catalogue, routes

    # What the packs switch off is not offered: one source for the teaching
    # and the offer (``catalogue.switched_off``), never a list here.
    off = catalogue.switched_off()
    tools = [t for t in tools if f"tool:{(t.get('function') or {}).get('name')}" not in off]
    listed = routes.catalogue()
    every_workflow = set(listed)
    workflows = [w for w in listed if f"workflow:{w}" not in off and not routes.held_back(w)]
    workflow = routes.schema(workflows)
    if workflow:
        # A package tool named like a catalogue workflow runs that workflow
        # by a second door; with two doors the model's choice between them
        # varies. The workflow is offered once, through run_workflow.
        tools = [t for t in tools if (t.get("function") or {}).get("name") not in every_workflow]

    # The catalogue's lookup comes last: the worn hat's tools still lead.
    return ([select_hat_schema(disciplines)] + lead_first(tools, hat)
            + ([workflow] if workflow else []) + [catalogue.LOOKUP_SCHEMA])


def lead_rank(name: str, hat: Optional[str]) -> int:
    """0 for a tool the worn hat owns, 1 for a base tool, 2 for another
    hat's tool. A name the registry does not know ranks as base."""
    from app.agents.core import tool_registry

    spec = tool_registry.get(name or "")
    owner = spec.owner if spec is not None else "base"
    if hat and owner == hat:
        return 0
    return 1 if owner == "base" else 2


def lead_first(tools: List[Dict[str, Any]], hat: Optional[str]) -> List[Dict[str, Any]]:
    """The worn hat's tools first, then the base package's, then the other
    hats' -- each group in its existing order. Nothing is added or removed."""
    return sorted(tools, key=lambda t: lead_rank((t.get("function") or {}).get("name") or "", hat))


#: Calculations listed in full (inputs with units and ranges) at most: base
#: plus one hat stays well under it; a larger offer is cut by registry order,
#: never silently. Every other registered calculator is still listed, briefly.
_MAX_CALCULATIONS = 80


#: How an input's declared basis reads in the offer. A to-date figure bound
#: to a period input is counted twice once earlier payments are taken off, so
#: the line says which reading the input takes.
BASIS_WORDS = {
    "period": "this period's amount only, not a total to date",
    "cumulative": "total to date, including earlier periods",
}


def _input_line(key: str, p: Any) -> str:
    bits = [p.unit] if p.unit and p.unit != "-" else []
    if p.lo is not None and p.hi is not None:
        bits.append(f"more than {p.lo:g}, up to {p.hi:g}" if getattr(p, "above_lo", False)
                    else f"{p.lo:g} to {p.hi:g}")
    if getattr(p, "basis", ""):
        bits.append(BASIS_WORDS[p.basis])
    choices = getattr(p, "choices", ())
    if choices:
        bits.append("one of " + ", ".join(f"{value}: {meaning}" for value, meaning in choices))
    if not p.required:
        bits.append(f"optional, {p.default} when not given" if choices else "optional")
    label = p.label or key.replace("_", " ")
    return f"{key} = {label}" + (f" ({', '.join(bits)})" if bits else "")


_SCHEMA_CACHE: Dict[Any, Dict[str, Any]] = {}


def calculator_schema(hat: Optional[str]) -> Dict[str, Any]:
    """The calculator schema for ``hat``, built once per registry state: it
    was rebuilt on every turn, on the event loop (a 268 ms LOOP_STALL in
    production). Keyed on the hat and the registry's exact contents, so a
    registered, replaced or removed formula is never stale; each caller gets
    its own copy."""
    import copy

    from app.lib import formula_registry

    from app.agents.driver import catalogue

    key = (hat, tuple((spec.name, id(spec)) for spec in formula_registry.all_specs()),
           catalogue.switched_off())
    if key not in _SCHEMA_CACHE:
        _SCHEMA_CACHE[key] = _build_calculator_schema(hat)
    return copy.deepcopy(_SCHEMA_CACHE[key])


def calculator_line(spec: Any) -> str:
    """One calculator as the model is told it, on one line: its name, display
    name and what it does; every input's label, unit, range, whether it is
    required and what it runs on when not given; and what it gives. The one
    line the default chat path's calculator tool lists for each calculator;
    the driver path reads the same facts from the calculator's catalogue
    entry (``catalogue.lookup``)."""
    from app.lib import formula_registry

    params = formula_registry.parameters(spec)
    inputs = "; ".join(_input_line(k, p) for k, p in params.items())
    # What the formula returns of its own (an input it hands back is not a result):
    # the names a working-sheet step can keep, so a plan need not guess them.
    gives = ", ".join(k for k in (getattr(spec, "outputs", None) or {})
                      if not k.endswith("_unit") and k not in params)
    return (f"- {spec.name}: {spec.display_name}. {spec.description} Inputs: {inputs or 'none'}."
            + (f" Gives: {gives}." if gives else ""))


def calculator_catalogue(hat: Optional[str]) -> "tuple[List[Any], List[str]]":
    """Every registered calculator as the model is offered it, one line each:
    name, display name and every input's label, unit, range and whether it is
    required -- built from the formula registry, the one source both chat paths
    (driver and default) read. A hat is focus, never content: the worn hat's
    formulas come first, and every calculator carries the same line whichever
    hat is worn or none -- what it does and its labelled inputs, units and
    ranges -- so the model can choose any of them by what it does and fill
    ``params`` by label and unit. Returns ``(specs, lines)`` in offer order."""
    from app.lib import formula_registry

    specs = formula_registry.specs_for(hat)[:_MAX_CALCULATIONS]
    line = calculator_line
    lines = [line(spec) for spec in specs]
    # Every other registered calculator stays callable before its hat is
    # chosen: a calculator the turn needs is never out of reach, so the model
    # never works its figure by hand or reaches for a different tool.
    listed = {s.name for s in specs}
    others = [s for s in formula_registry.all_specs() if s.name not in listed]
    # The same line for every one of them: what a calculator does is not
    # the worn hat's to withhold. Only the order differs.
    lines += [line(spec) for spec in others]
    return specs + others, lines


def _build_calculator_schema(hat: Optional[str]) -> Dict[str, Any]:
    """The platform calculator as the model sees it in driver mode: how a
    calculator is called, and the name of every calculator that can be (the
    worn hat's first; one the owner's packs switch off is not among them).

    The calculators themselves are not listed here. Each is in the table of
    contents every turn carries, once, by subject, with its name and what it
    is for (``catalogue.master_table``); its inputs with labels, units and
    ranges and what it gives are its catalogue entry, read with the lookup;
    and a call with an input missing or under another name is answered by the
    calculator with the inputs it takes. This tool is sent on every round of
    a turn, so the list is said once, not on each of them."""
    from app.agents.driver import catalogue

    specs, _lines = calculator_catalogue(hat)
    off = catalogue.switched_off()
    specs = [s for s in specs if f"{catalogue.FORMULA}:{s.name}" not in off]
    return {
        "type": "function",
        "function": {
            "name": "construction_calc",
            "description": (
                "Run one of the platform's deterministic calculators. Choose the calculation "
                "that does what the user asks, then fill params from the user's own words: "
                "match each figure to an input by its label and unit. Give each figure exactly as "
                "the user wrote it, as a string with its sign and unit (\"-120 m2 per day\", "
                "\"21,528 sq ft\"): never change its sign, never convert or normalise its unit. "
                "The calculator reads the sign and unit from that text, converts what it can, and "
                "decides whether a negative or zero figure can be used. Leave out an input "
                "the user did not give: a required one the calculator asks for; an optional one "
                "runs on the calculator's own declared default, and the answer states that "
                "default. A figure read from a document goes in only when the user asks for "
                "that document's or project's figures. Never invent a value. "
                "In the answer, name inputs and the calculator by their labels and display "
                "name, never by their identifiers. "
                "Every calculator is in the table of contents once, by subject, as "
                f"{catalogue.FORMULA}:<calculation> with its name and what it is for. Its inputs "
                "(label, unit, range, which are required) and what it gives are its entry, read "
                f"with {catalogue.LOOKUP} and that id. A call with an input missing or under "
                "another name comes back naming the inputs the calculator takes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "calculation": {"type": "string", "enum": [s.name for s in specs],
                                    "description": "Which calculator to run."},
                    "params": {"type": "object", "additionalProperties": True,
                               "description": ("The calculator's inputs, keyed as listed for it; each "
                                               "figure as the user wrote it, sign and unit included.")},
                },
                "required": ["calculation", "params"],
            },
        },
    }


def no_such_calculator(name: str) -> Dict[str, Any]:
    """What a call or a plan step on a name the formula registry does not hold
    is answered with: that it is no calculator, and what can be called."""
    from app.agents.base.code_runner import NAME

    return {"status": "no_such_calculator", "error": f"{name} is not a platform calculator", "use": NAME}


#: The plan-time gate's reason for a name the registry does not hold.
UNKNOWN_FORMULA = "unknown_formula"


def refusal_code(unsupported: Optional[Dict[str, Any]]) -> str:
    """The plan-time gate's reason code for ``unsupported_calculation``'s
    answer: ``registered`` when the name runs, ``unknown_formula`` when the
    registry does not hold it, else the refusal's own status."""
    if not unsupported:
        return "registered"
    status = str((unsupported.get("result") or {}).get("status") or "")
    return UNKNOWN_FORMULA if status == "no_such_calculator" else status


def switched_off_calculator(name: str) -> Dict[str, Any]:
    """What a call or a plan step on a calculator the owner's packs switch off
    is answered with: that it is switched off, and what can be called."""
    from app.agents.base.code_runner import NAME

    return {"status": "switched_off", "error": f"{name} is switched off on this platform", "use": NAME}


def calculator_is_off(name: str) -> bool:
    """True for a registered calculator the owner's packs switch off
    (``catalogue.switched_off``, the one source the offer reads)."""
    from app.agents.driver import catalogue

    return f"{catalogue.FORMULA}:{name}" in catalogue.switched_off()


def refused_calculator(name: str) -> Optional[Dict[str, Any]]:
    """Why nothing runs under ``name``, else None: the formula registry does
    not hold it (``no_such_calculator``) or the owner's packs switch it off
    (``switched_off_calculator``)."""
    from app.lib import formula_registry

    if formula_registry.get(name) is None:
        return no_such_calculator(name)
    if calculator_is_off(name):
        return switched_off_calculator(name)
    return None


def unsupported_calculation(calculation: Any) -> Optional[Dict[str, Any]]:
    """The plan-time answer for a calculation that cannot be called
    (``refused_calculator``), else None: nothing runs under that name. A
    missing or blank name is None here -- the calculator's own missing-input
    ask answers that, not this one."""
    if not isinstance(calculation, str) or not calculation.strip():
        return None
    told = refused_calculator(calculation.strip())
    return {"ok": False, "result": told} if told else None


#: The working-sheet tools a catalogue-path turn adds (DESIGN V2).
SHEET_UPDATE = "sheet_update"
RUN_STEP = "run_step"
#: What a user reads while the model writes the sheet. A step is read by the
#: name of the calculation it runs.
SHEET_NAME = "Working sheet"


def own() -> List[str]:
    """The tools the loop runs itself: choosing a hat, the working sheet and
    its steps, and the table of contents. None of them reads a document."""
    from app.agents.driver import catalogue

    return [SELECT_HAT, SHEET_UPDATE, RUN_STEP, catalogue.LOOKUP]


def sheet_schemas() -> List[Dict[str, Any]]:
    """``sheet_update`` (the model writes givens, plan and missing) and
    ``run_step`` (code runs one planned formula step and writes its result).
    The same two schemas for every turn and project."""
    given = {"type": "object", "properties": {
        "id": {"type": "string", "description": "g1, g2, ..."},
        "what": {"type": "string"},
        "value": {"type": ["number", "string", "boolean"],
                  "description": "the figure alone, as a number, its unit apart in unit (50 and mm, never "
                                 "\"50 mm\"); a date is written as text, YYYY-MM-DD, never as a number; "
                                 "a word (a status, a weekday, a wording) or a yes/no is held as it is "
                                 "written. A list is not a given: write it in the step's inputs"},
        "unit": {"type": "string", "description": "the value's unit, written the way the formula's "
                                                  "input takes it in the calculator list (a percentage "
                                                  "is %, whatever period the document says it runs "
                                                  "over); '-' for a pure number, a word or a yes/no; "
                                                  "'date' for a date"},
        "source": {"type": "string", "description": (
            "user; or the id or file name of what it was read from, as the platform printed it, "
            "then the page or clause; own_working for a run_code result; "
            "assumption for a general factor neither the project nor the platform gives "
            "(the reason goes in `what`)")}},
        "required": ["id", "value", "unit"]}
    step = {"type": "object", "properties": {
        "id": {"type": "string", "description": "s1, s2, ..."},
        "entry": {"type": "string", "description": "formula:<calculation name>, e.g. formula:arithmetic_step"},
        "inputs": {"type": "object", "additionalProperties": True,
                   "description": "each input of the formula: a given id (g1), an earlier step id (s1; "
                                  "s1.<name> when that step keeps several figures), or a literal: an "
                                  "operator, a grade, a code, a wording; a list input "
                                  "names each of its figures the same way, as given or step "
                                  "ids ([\"g1\", \"g2\", \"g3\"])"},
        "output": {"type": "string", "description": "which output of the formula this step keeps, "
                                                    "by its name after 'Gives' in the calculator list: "
                                                    "name it when one of several figures is wanted; "
                                                    "a step that names none keeps every figure"}},
        "required": ["id", "entry", "inputs"]}
    missing = {"type": "object", "properties": {
        "for": {"type": "string", "description": "the plan step id (s1, s2, ...) that needs this input"},
        "input": {"type": "string"}, "label": {"type": "string"}},
        "required": ["for", "input"]}
    return [
        {"type": "function", "function": {
            "name": SHEET_UPDATE,
            "description": ("Write this turn's working sheet: the givens (each figure with its unit and "
                            "source), the plan (one step per formula, inputs by reference) and the inputs "
                            "still missing. A given or step with an existing id replaces it. Results are "
                            "never written here: run_step writes them. You are given the sheet as it "
                            "stands before every reply."),
            "parameters": {"type": "object", "properties": {
                "givens": {"type": "array", "items": given},
                "plan": {"type": "array", "items": step},
                "missing": {"type": "array", "items": missing}}}}},
        {"type": "function", "function": {
            "name": RUN_STEP,
            "description": ("Run one plan step. Code resolves its inputs from the sheet, converts them to "
                            "the formula's units, runs the formula and writes the result on the sheet. "
                            "A step "
                            "keeps single values: a calculator whose result is a table is called directly. "
                            "Beside the step's own result the step holds the run's other figures and dates "
                            "(also: a later step reads one as s1.<name>), what the run said in words (says) "
                            "and the names of what it returned that the step holds nowhere (not_kept)."),
            "parameters": {"type": "object", "properties": {"step": {"type": "string"}},
                           "required": ["step"]}}},
    ]
