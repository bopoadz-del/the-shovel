"""Tools register themselves where they are defined, under the package that owns them.

A tool is ``@tool("name", owner="base" | "<hat>", display_name="...",
stores=True | False)`` on an
``async def handle(call: ToolCall) -> dict`` in its owner's package
(``app.agents.base`` or ``app.agents.hats.<hat>``). The agent's tool loop
looks the name up here; a hat's manifest lists exactly the tools its package
registers. Adding a hat is a new package -- no core edit. ``display_name`` is
what a user reads when an answer credits the tool; the name is internal.
``stores`` says whether the tool writes, replaces or deletes anything saved; it
has no default. A call to a storing tool that leaves out a required argument is
refused before it runs (``left_out``).

A tool may declare the KIND of result it returns (``kind=``, one of
``RESULT_KINDS``). A ``"computed"`` tool returns figures it worked out
deterministically and declares ``statement=``: a function from its result to
the figures it states (``Statement``). When the model's synthesis is missing,
that statement is the answer -- by kind, never by a list of tool names. A
``"search"`` tool returns passages: its result is evidence for an answer and
is never shown as the answer itself. A ``"notes"`` tool returns the model's
own working notes: never a figure, never evidence for one, never a source and
never credited in an answer (``is_notes``).

A computed tool also DECLARES the reason codes its failures carry
(``reason_codes=``). Only a declared code is ever shown to a user (as
"code: X"); any other error text a tool returns is never shown at all.

A block that needs its arguments shaped before it runs registers an adapter
the same way, in its owner's ``blocks`` module: ``@block_args("name",
owner=...)`` on ``async def adapt(call, block_input, block_params)``, which
returns the new ``(block_input, block_params)`` -- or a result dict when it
answers the call itself.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, Union

OWNERS = ("base", "commercial", "contracts", "design", "planning", "procurement",
          "qaqc", "quantities", "safety")


@dataclass
class ToolCall:
    """Everything a tool handler may read about the call it is answering."""
    agent: Any
    name: str
    args: Dict[str, Any]
    tool_call: Dict[str, Any] = field(default_factory=dict)
    api_key: Optional[str] = None
    project_id: Optional[str] = None
    conversation_id: Optional[str] = None
    depth: int = 0
    call_stack: List[str] = field(default_factory=list)
    user_message: Optional[str] = None
    history: Optional[list] = None
    #: The turn's ``app.core.rag.handed_set.SearchTurn`` (search cap and the
    #: chunks already handed), when the chat loop runs one.
    search_turn: Any = None


Handler = Callable[[ToolCall], Awaitable[Dict[str, Any]]]

#: "computed": deterministic figures (needs ``statement``); "search":
#: passages, never an answer on their own; "": undeclared.
RESULT_KINDS = ("", "computed", "search", "notes")

#: The shape of a reason code a tool may declare.
_REASON_CODE_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def _reason_codes(owner_kind: str, name: str, codes: Any) -> Tuple[str, ...]:
    out = tuple(codes or ())
    for code in out:
        if not isinstance(code, str) or not _REASON_CODE_RE.fullmatch(code):
            raise ValueError(f"{owner_kind} {name!r}: reason code {code!r} is not a snake_case code")
    return out


@dataclass(frozen=True)
class Statement:
    """One figure a computed tool states, in the answer contract's terms:
    the figure and its unit, what was counted or summed, the source it was
    computed from, and the source rows behind it."""
    #: None: this part of the result did not return (see ``failure``).
    figure: Optional[float]
    #: What the figure is. For ``basis`` "count"/"sum" it is the measure
    #: (a data word); otherwise the tool's own name for the figure.
    what: str
    unit: str = ""
    source: str = ""
    rows: Tuple[str, ...] = ()
    #: The figure is a count of rows, not a sum of a measure.
    count: Optional[int] = None
    #: "count" or "sum" over matching rows; "" for any other figure. The
    #: answer's wording for a basis comes from the labels of the question's
    #: language (app.agents.core.computed_answer), never from the tool.
    basis: str = ""
    #: The words the rows were matched on, and the section words.
    terms: Tuple[str, ...] = ()
    within: Tuple[str, ...] = ()
    #: Why this part did not return: a reason code or the tool's error.
    failure: str = ""
    #: The tool's own working for the figure (e.g. a calculator's note),
    #: shown as data under the figure.
    working: str = ""
    #: The figure each row in ``rows`` carries, in the same order, where the
    #: tool states it (None for a row it states without one). Empty when the
    #: tool states no per-row figure.
    row_figures: Tuple[Optional[float], ...] = ()
    #: False when the rows were not chosen by ``terms``/``within`` (the tool
    #: says something else chose them): the words still name the part of the
    #: question this figure is for, but are not shown as what matched.
    words_matched: bool = True
    #: The model's own words for what the named rows are, shown beside the
    #: figure as written. Never read: it chooses, matches and checks nothing.
    label: str = ""


Stater = Callable[[Dict[str, Any]], List[Statement]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    owner: str
    handler: Handler
    #: What a user reads when an answer credits this tool.
    display_name: str = ""
    #: The tool's function schema, when it declares one where it is defined.
    schema: Optional[Dict[str, Any]] = None
    #: Each parameter as declared (app.lib.formula_registry.Param: label,
    #: kind, unit, range, required). None until the tool declares them.
    params: Optional[Dict[str, Any]] = None
    #: The kind of result the tool returns (``RESULT_KINDS``).
    kind: str = ""
    #: For a ``"computed"`` tool: its result -> the figures it states.
    statement: Optional[Stater] = None
    #: The reason codes the tool's failures carry; the only error words of
    #: the tool a user may be shown.
    reason_codes: Tuple[str, ...] = ()
    #: Catalogue declarations, as on a formula (app.lib.formula_registry):
    #: optional; a missing one is listed in the catalogue entry's ``gaps``.
    when_to_use: str = ""
    when_not: str = ""
    examples: Tuple[Dict[str, Any], ...] = ()
    #: Offered on the driver path. A tool whose store the driver path does
    #: not read back declares False where it is defined.
    driver: bool = True
    #: For a tool not offered on the driver path: the tool that does its
    #: work there, named in the refusal the model reads if it calls it.
    driver_instead: str = ""
    #: The language this tool's error/refusal wording is canonical in
    #: (a computed_answer.LABELS key). Empty: the question's language.
    error_language: str = ""
    #: The tool writes, replaces or deletes something saved. A call to it
    #: that leaves out a required argument is refused before it runs.
    stores: bool = False
    #: The figures this computed tool returns are the model's own working (code
    #: it wrote for this ask), never a checked calculator's: marked as such.
    own_working: bool = False
    #: Asked each time the tools are listed or one is run: False means the
    #: tool's block is switched off here (app.core.features), so it is not
    #: offered, not explained and not run. None: always there.
    available: Optional[Callable[[], bool]] = None
    #: What the tool is asked and what it returns is the user's own and is
    #: kept out of every record of the turn: the trace keeps that it ran,
    #: with ids and counts, never its arguments or its result, and a turn
    #: that ran one never becomes a training row.
    private: bool = False
    #: The tool hands over nothing of what is in a document: a list of the
    #: files there are, a calculation on the numbers it was given.
    opens_no_document: bool = False
    #: A tool that stores, but only what belongs to the chat it is called in.
    #: A turn nobody is present at (app.core.turn_facts) may use it; any other
    #: storing tool is held back from such a turn.
    stores_in_chat: bool = False
    #: The words before the tool's name on the line under an answer that used
    #: it, for a tool that reads and does not calculate. Empty: the line of a
    #: calculation ("Calculated with").
    credit: str = ""


_TOOLS: Dict[str, ToolSpec] = {}


def tool(name: str, *, owner: str, display_name: str, stores: bool,
         schema: Optional[Dict[str, Any]] = None,
         params: Optional[Dict[str, Any]] = None, kind: str = "",
         statement: Optional[Stater] = None,
         reason_codes: Tuple[str, ...] = (),
         when_to_use: str = "", when_not: str = "",
         examples: Tuple[Dict[str, Any], ...] = (),
         driver: bool = True, driver_instead: str = "",
         error_language: str = "",
         own_working: bool = False,
         available: Optional[Callable[[], bool]] = None,
         private: bool = False, opens_no_document: bool = False,
         stores_in_chat: bool = False, credit: str = "") -> Callable[[Handler], Handler]:
    from app.lib.formula_registry import declared_examples

    if owner not in OWNERS:
        raise ValueError(f"unknown tool owner {owner!r}; one of {OWNERS}")
    if not (display_name or "").strip():
        raise ValueError(f"tool {name!r} needs a display_name")
    if kind not in RESULT_KINDS:
        raise ValueError(f"tool {name!r}: unknown result kind {kind!r}; one of {RESULT_KINDS}")
    if (kind == "computed") != (statement is not None):
        raise ValueError(f"tool {name!r}: a computed tool, and only a computed tool, declares a statement")
    if own_working and kind != "computed":
        raise ValueError(f"tool {name!r}: only a computed tool returns the model's own working")
    if driver and driver_instead:
        raise ValueError(f"tool {name!r}: only a tool not offered on the driver path names one instead")
    if not isinstance(stores, bool):
        raise ValueError(f"tool {name!r}: say whether it stores, stores=True or stores=False")
    if stores_in_chat and not stores:
        raise ValueError(f"tool {name!r}: only a tool that stores can say that it stores in its chat alone")
    if stores and params is None:
        raise ValueError(f"tool {name!r} stores, so it declares its parameters and which are required")
    if credit and kind:
        raise ValueError(f"tool {name!r}: only a tool with no result kind of its own words its credit line")
    codes = _reason_codes("tool", name, reason_codes)
    if error_language:
        from app.agents.core import computed_answer

        if error_language not in computed_answer.LABELS:
            raise ValueError(f"tool {name!r}: error_language {error_language!r} is not a "
                             f"computed_answer.LABELS language")
    shown = declared_examples("tool", name, examples)

    def register(fn: Handler) -> Handler:
        existing = _TOOLS.get(name)
        if existing is not None and existing.handler is not fn:
            raise ValueError(f"tool {name!r} is registered twice")
        _TOOLS[name] = ToolSpec(name, owner, fn, display_name.strip(), schema,
                                dict(params) if params is not None else None,
                                kind, statement, codes,
                                (when_to_use or "").strip(), (when_not or "").strip(), shown,
                                bool(driver), (driver_instead or "").strip(),
                                (error_language or "").strip(), stores, own_working,
                                available, bool(private), bool(opens_no_document),
                                bool(stores_in_chat), (credit or "").strip())
        return fn
    return register


def left_out(spec: ToolSpec, args: Any) -> List[str]:
    """The required arguments a call to a storing tool did not send (absent or
    null). A tool that stores reads nothing into the gap, so the caller gets
    the names back and nothing runs. Empty for a tool that does not store."""
    if not spec.stores:
        return []
    sent = args if isinstance(args, dict) else {}
    return [n for n, p in (spec.params or {}).items() if p.required and sent.get(n) is None]


Adapter = Callable[[ToolCall, Any, Any], Awaitable[Union[Tuple[Any, Any], Dict[str, Any]]]]


@dataclass(frozen=True)
class BlockArgsSpec:
    name: str
    owner: str
    adapt: Adapter


_BLOCK_ARGS: Dict[str, BlockArgsSpec] = {}


def block_args(name: str, *, owner: str) -> Callable[[Adapter], Adapter]:
    if owner not in OWNERS:
        raise ValueError(f"unknown block owner {owner!r}; one of {OWNERS}")

    def register(fn: Adapter) -> Adapter:
        existing = _BLOCK_ARGS.get(name)
        if existing is not None and existing.adapt is not fn:
            raise ValueError(f"block {name!r} has two argument adapters")
        _BLOCK_ARGS[name] = BlockArgsSpec(name, owner, fn)
        return fn
    return register


def get_block_args(name: str) -> Optional[BlockArgsSpec]:
    load()
    return _BLOCK_ARGS.get(name)


def block_args_of(owner: str) -> List[str]:
    load()
    return sorted(n for n, s in _BLOCK_ARGS.items() if s.owner == owner)


@dataclass(frozen=True)
class ResultSpec:
    """The declared result kind of a name the model calls that is not a
    registered tool (a block, or a manifest action aliased to one)."""
    name: str
    owner: str
    display_name: str
    kind: str
    statement: Optional[Stater] = None
    reason_codes: Tuple[str, ...] = ()


_RESULTS: Dict[str, ResultSpec] = {}
# While a deferred declarer runs, its declarations are collected here (per
# thread) and committed to _RESULTS only when it returns: one that raises
# part-way leaves nothing behind, so its retry cannot hit "declared twice".
_STAGE = threading.local()


def declare_result(name: str, *, owner: str, display_name: str, kind: str,
                   statement: Optional[Stater] = None,
                   reason_codes: Tuple[str, ...] = ()) -> None:
    """Declare what a block's (or an aliased action's) result is, with the
    same rules as ``tool(kind=, statement=)``. A registered tool declares
    its kind on ``tool`` instead."""
    if owner not in OWNERS:
        raise ValueError(f"unknown result owner {owner!r}; one of {OWNERS}")
    if not (display_name or "").strip():
        raise ValueError(f"result {name!r} needs a display_name")
    if kind not in RESULT_KINDS or not kind:
        raise ValueError(f"result {name!r}: unknown result kind {kind!r}; one of {RESULT_KINDS[1:]}")
    if (kind == "computed") != (statement is not None):
        raise ValueError(f"result {name!r}: a computed result, and only a computed result, declares a statement")
    spec = ResultSpec(name, owner, display_name.strip(), kind, statement,
                      _reason_codes("result", name, reason_codes))
    staged = getattr(_STAGE, "results", None)
    existing = _RESULTS.get(name)
    if existing is None and staged is not None:
        existing = staged.get(name)
    if (existing is not None and existing != spec) or name in _TOOLS:
        raise ValueError(f"result {name!r} is declared twice")
    (_RESULTS if staged is None else staged)[name] = spec


_DEFERRED: List[Callable[[], None]] = []


def declare_results_when_read(declarer: Callable[[], None]) -> None:
    """Run ``declarer`` (which calls ``declare_result``) on the first read of
    the result declarations, not at import. For a declaration that needs
    another registry -- one that imports libraries too heavy for app start --
    so ``load()`` at boot stays cheap."""
    _DEFERRED.append(declarer)


_DEFERRED_LOCK = threading.RLock()
_DEFERRED_RUNNING = False
_LOG = logging.getLogger(__name__)
#: After a declarer fails it is not run again for this many seconds: a
#: declarer that always fails (a heavy import that breaks) must not be re-run,
#: under the lock, by every tool call. Reads in between see what is declared.
DEFERRED_RETRY_INTERVAL_S = 30.0
#: The clock the back-off reads (monotonic; a test substitutes a fake one).
_clock: Callable[[], float] = time.monotonic
_RETRY_AT: Dict[Callable[[], None], float] = {}
# Set while a worker thread drains the list for a read made on an event loop.
_OFFLOOP_LOCK = threading.Lock()
_OFFLOOP_RUNNING = False


def _due() -> bool:
    """Is any pending declarer allowed to run now? Unlocked: a read while
    every pending declarer is backing off must not touch the lock."""
    now = _clock()
    return any(_RETRY_AT.get(d, 0.0) <= now for d in list(_DEFERRED))


def _on_event_loop() -> bool:
    """Is this thread running an event loop? (``_get_running_loop`` is the
    non-raising form of ``get_running_loop``, exported by asyncio.)"""
    return asyncio._get_running_loop() is not None


def _drain_off_loop() -> None:
    global _OFFLOOP_RUNNING
    try:
        _run_pending()
    finally:
        with _OFFLOOP_LOCK:
            _OFFLOOP_RUNNING = False


def _start_off_loop() -> None:
    """Hand the pending declarers to a worker thread (at most one at a time)."""
    global _OFFLOOP_RUNNING
    with _OFFLOOP_LOCK:
        if _OFFLOOP_RUNNING:
            return
        _OFFLOOP_RUNNING = True
    threading.Thread(target=_drain_off_loop, name="deferred-declarers", daemon=True).start()


def _run_pending() -> None:
    global _DEFERRED_RUNNING
    with _DEFERRED_LOCK:
        if _DEFERRED_RUNNING:
            return
        _DEFERRED_RUNNING = True
        try:
            for declarer in list(_DEFERRED):
                if _RETRY_AT.get(declarer, 0.0) > _clock():
                    continue
                _STAGE.results = staged = {}
                try:
                    declarer()
                    for name, spec in staged.items():
                        if _RESULTS.get(name, spec) != spec:
                            raise ValueError(f"result {name!r} is declared twice")
                except Exception as exc:  # retried after the back-off interval
                    _RETRY_AT[declarer] = _clock() + DEFERRED_RETRY_INTERVAL_S
                    _LOG.warning("deferred result declarer %s failed (%s); retried in %.0f s",
                                 getattr(declarer, "__qualname__", "?"), type(exc).__name__,
                                 DEFERRED_RETRY_INTERVAL_S)
                    continue
                finally:
                    _STAGE.results = None
                _RESULTS.update(staged)        # commit: all of it, only on success
                _DEFERRED.remove(declarer)
                _RETRY_AT.pop(declarer, None)
        finally:
            _DEFERRED_RUNNING = False


def declare_deferred_results() -> None:
    """Run every waiting declarer, under one lock, so a second thread's first
    read waits until the declarations exist. A declarer's declarations are
    collected and committed only when it SUCCEEDS: one that raises leaves
    nothing declared, stays in the list, is logged by its exception class, and
    is tried again no sooner than ``DEFERRED_RETRY_INTERVAL_S`` later. A read
    made from inside a declarer (same thread) does not re-enter the loop.

    The lock is taken ONLY while a pending declarer is due: every tool call
    reads the declarations, so once the list is empty (or everything left is
    backing off) a read must never queue on it.

    A read made ON an event loop never runs a declarer itself (the declarers
    import heavy libraries; seconds of import there stall every user) and
    never waits on the lock: it hands the work to a worker thread and reads
    what is declared now. The app declares before it serves (app.main's
    lifespan, off the loop), so such a read is only the fallback."""
    if not _DEFERRED or not _due():
        return
    if _on_event_loop():
        _start_off_loop()
        return
    _run_pending()


def get(name: str) -> Optional[ToolSpec]:
    load()
    return _TOOLS.get(name)


def result_spec(name: str) -> Optional[Union[ToolSpec, ResultSpec]]:
    """What ``name`` declares about its result: the tool's spec, else the
    block's result declaration, else None."""
    load()
    declare_deferred_results()
    return _TOOLS.get(name) or _RESULTS.get(name)


def is_notes(name: Any) -> bool:
    """True when the tool ``name`` declares its result as the model's own
    notes (kind ``"notes"``)."""
    if not isinstance(name, str) or not name:
        return False
    spec = result_spec(name)
    return spec is not None and spec.kind == "notes"


def tools_of_kind(kind: str) -> List[str]:
    load()
    declare_deferred_results()
    names = {n for n, s in _TOOLS.items() if s.kind == kind}
    names.update(n for n, s in _RESULTS.items() if s.kind == kind)
    return sorted(names)


def tools_of(owner: str) -> List[str]:
    load()
    return sorted(n for n, s in _TOOLS.items() if s.owner == owner)


def is_available(spec: Optional[ToolSpec]) -> bool:
    """Whether the tool's block is switched on now (``ToolSpec.available``).
    A tool that declares nothing is always there."""
    return spec is None or spec.available is None or bool(spec.available())


def params_of(spec: Optional[ToolSpec]) -> Dict[str, Any]:
    """The tool's parameters without those of a block that is off."""
    return {name: p for name, p in ((spec.params if spec else None) or {}).items()
            if getattr(p, "available", None) is None or p.available()}


def schema_of(spec: Optional[ToolSpec]) -> Optional[Dict[str, Any]]:
    """The tool's declared schema as it is offered now (``params_of``)."""
    schema = spec.schema if spec else None
    off = set(((spec.params if spec else None) or {})) - set(params_of(spec))
    if not schema or not off:
        return schema
    function = schema["function"]
    kept = {n: p for n, p in function["parameters"]["properties"].items() if n not in off}
    return {**schema, "function": {**function, "parameters": {**function["parameters"], "properties": kept}}}


def params_off() -> List[str]:
    """The parameters that are not offered now, each as ``tool:parameter``."""
    load()
    return sorted(f"{n}:{p}" for n, s in _TOOLS.items() for p in set(s.params or {}) - set(params_of(s)))


def held_back(spec: Optional[ToolSpec]) -> bool:
    """Whether the tool saves something nobody is there to agree to: this turn
    has no one present, and the tool stores more than its own chat's things."""
    from app.core import turn_facts

    return (spec is not None and spec.stores and not spec.stores_in_chat
            and not turn_facts.current().present)


def unavailable() -> List[str]:
    """Every registered tool whose block is switched off now."""
    load()
    return sorted(n for n, s in _TOOLS.items() if not is_available(s))


def unavailable_refusal(name: Any) -> str:
    """Why ``name`` does not run on any path, as the model reads it in the
    call's result: its block is switched off, or it stores and nobody is
    present (``held_back``). Empty when it may run."""
    load()
    spec = _TOOLS.get(name) if isinstance(name, str) else None
    if held_back(spec):
        return f"{name} saves something, and nobody is here to agree to it: it did not run and nothing was stored."
    if is_available(spec):
        return ""
    return f"{name} is switched off here and did not run; nothing was stored."


def is_private(name: Any) -> bool:
    """Whether ``name`` is a tool whose arguments and result are kept out of
    the turn's records (``ToolSpec.private``)."""
    load()
    spec = _TOOLS.get(name) if isinstance(name, str) else None
    return spec is not None and spec.private


def opens_documents(name: Any) -> bool:
    """Whether a call of the tool ``name`` counts as opening a document. True
    for every tool unless it declares otherwise (``ToolSpec.opens_no_document``,
    or notes, which are never a source)."""
    spec = result_spec(name) if isinstance(name, str) and name else None
    return not (is_notes(name) or getattr(spec, "opens_no_document", False))


def driver_tools() -> List[str]:
    """Every registered tool the driver path offers (each declares it), less
    any whose block is switched off now."""
    load()
    return sorted(n for n, s in _TOOLS.items() if s.driver and is_available(s))


def driver_refusal(name: Any) -> str:
    """Why the driver path does not run ``name``, as the model reads it in
    the call's result: empty when it may run it. The tool's own ``driver``
    declaration decides, the same one ``driver_tools`` reads; a name that
    is not a registered tool is not this function's to refuse."""
    load()
    spec = _TOOLS.get(name) if isinstance(name, str) else None
    if spec is None:
        return ""
    if held_back(spec) or not is_available(spec):
        return unavailable_refusal(name)
    if spec.driver:
        return ""
    instead = f" Use {spec.driver_instead} instead." if spec.driver_instead else ""
    return f"{name} is not offered on this path and did not run; nothing was stored.{instead}"


_loaded = False


def tool_modules() -> List[str]:
    """Every module of ``app.agents.base`` and of each ``app.agents.hats.<hat>``
    (sub-packages such as ``formulas`` excepted) -- discovered, so a new hat
    is a new package and no core edit."""
    import importlib
    import pkgutil

    import app.agents.hats as hats

    packages = ["app.agents.base"] + [
        f"app.agents.hats.{info.name}"
        for info in sorted(pkgutil.iter_modules(hats.__path__), key=lambda i: i.name)
        if info.ispkg
    ]
    mods = []
    for pkg in packages:
        try:
            package = importlib.import_module(pkg)
        except ModuleNotFoundError:
            continue
        mods.extend(f"{pkg}.{info.name}"
                    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda i: i.name)
                    if not info.ispkg)
    return mods


def load() -> None:
    global _loaded
    if _loaded:
        return
    import importlib

    for mod in tool_modules():
        importlib.import_module(mod)
    _loaded = True
