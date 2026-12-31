"""Formula registry: every calculation declares who owns it and what it does.

A formula is registered by declaring it where it is defined::

    @formula(owner="base", display_name="Rectangular volume",
             description="Volume of a rectangular prism.",
             inputs={"length_m": "m", "width_m": "m", "depth_m": "m"},
             outputs={"volume_m3": "m3"})
    def some_volume(length_m, width_m, depth_m): ...

``owner`` is ``"base"`` (general formulas every hat is offered: unit
conversion, geometry, areas, volumes, percentages, simple rates) or one hat
(``design``, ``quantities``, ``commercial``, ``contracts``, ``planning``,
``procurement``, ``qaqc``, ``safety``). A turn wearing a hat is offered the
base formulas plus that hat's own.

The declaration holds descriptions only -- never a project's value, rate or
worked example. ``display_name`` is what a user reads when an answer credits
the formula ("Delay damages per day -- platform calculator"); the function
name is an internal identifier and never shown. Built-in factors a formula falls back to are returned flagged
as indicative defaults by the formula itself.

Each input is declared as a :class:`Param`: its unit, the range a supplied
value must lie in, the words a user reads for it, and -- for a strength --
the material whose grade label states it ("C30" states a concrete strength
of 30 MPa). The input's type is its annotation in the function signature.
A supplied value of the wrong type or outside the range is never run; the
user is asked for it by its label.

The schema every registry entry carries (formulas here, tools in
app.agents.core.tool_registry), enforced by tests/test_registry_schema.py:

* the entry: ``display_name``;
* each parameter: ``label`` (its display label -- the words a user reads),
  type (a formula's from its signature annotation; a tool's declared as
  ``kind``), ``unit`` and an inclusive range ``lo``..``hi`` for a numeric
  input, and required / optional (a formula's from whether its signature
  gives a default; a tool's declared as ``required``).

``schema_gaps()`` lists what an entry is still missing. The model fills a
calculator's arguments from these declarations, never from per-formula
phrase lists.
"""
from __future__ import annotations

import contextvars
import decimal as _decimal
import inspect
import json as _json
import logging as _logging
import math
import os as _os
import re
import sys as _sys
from dataclasses import dataclass, field, replace
from functools import lru_cache as _lru_cache
from pathlib import Path as _Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

BASE = "base"
HATS = ("design", "quantities", "commercial", "contracts", "planning",
        "procurement", "qaqc", "safety")
OWNERS = (BASE,) + HATS

_log = _logging.getLogger(__name__)


#: Kinds an input's annotation gives it. Only numeric kinds carry a range.
NUMERIC_KINDS = ("number", "integer", "series")


@dataclass(frozen=True)
class Param:
    """One input as declared: unit, inclusive range of a supplied value (in
    the unit the function receives), the words a user reads, and the
    material whose grade label states this input (``grade``)."""
    unit: str = "-"
    lo: Optional[float] = None
    hi: Optional[float] = None
    label: str = ""
    grade: str = ""
    #: The range begins above ``lo``: ``lo`` itself is not accepted ("more
    #: than 0"). For a quantity that must be positive but has no smallest
    #: value worth naming.
    above_lo: bool = False
    #: A tool parameter's type (``number``, ``integer``, ``series``, ``text``,
    #: ``boolean``, ``list``, ``object``); a formula's comes from its signature.
    kind: str = ""
    #: A tool parameter's required / optional; a formula's comes from its
    #: signature (no default = required).
    required: Optional[bool] = None
    #: For an amount that can be stated either way, which one this input
    #: takes (``BASES``): this period's amount or the total to date. Empty
    #: when the amount has only one reading.
    basis: str = ""
    #: The knowledge-read constant this input falls back to when it is not
    #: given (a :class:`KnowledgeConstant`; see its ``as_input``). A
    #: description of the input names that entry and its value.
    default_from: Any = None
    #: The input whose value is this input's unit (``quantity_unit`` for
    #: ``quantity``). A unit written in this input's value is converted into
    #: that input's unit when it is the same kind, refused naming both when
    #: it is not, and taken as that input's value when it is blank. Empty
    #: when the unit is the fixed ``unit`` above.
    unit_from: str = ""
    #: For an input that is one of a closed set (a design code, a support
    #: condition): each value the calculator holds, with what it means. The
    #: call gives it; it is never read out of the user's words.
    choices: Tuple[Tuple[str, str], ...] = ()
    #: An input that means something only beside such a choice (where the
    #: supports of an overhang are): the call's to give in the same way.
    from_call: bool = False
    #: A tool parameter whose value says, in words a user reads, what the call
    #: is after (what is searched for, a file's name): it is shown while the
    #: tool runs. One that holds an id, code or a position is not.
    for_reader: bool = False
    #: A tool parameter of a block that can be switched off: whether it is on
    #: now. While it is not, the tool is offered and explained without it.
    available: Optional[Callable[[], bool]] = None

    def __post_init__(self) -> None:
        if self.basis and self.basis not in BASES:
            raise ValueError(f"basis must be one of {BASES}, not {self.basis!r}")

    @property
    def display_label(self) -> str:
        return self.label


#: The bases an amount input can declare: the amount for this period alone,
#: or the total to date (which includes every earlier period).
BASES = ("period", "cumulative")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str
    unit: str
    lo: Optional[float]
    hi: Optional[float]
    label: str
    grade: str
    required: bool
    default: Any = None
    basis: str = ""
    above_lo: bool = False
    unit_from: str = ""
    choices: Tuple[Tuple[str, str], ...] = ()
    from_call: bool = False

    @property
    def display_label(self) -> str:
        return self.label


@dataclass(frozen=True)
class FormulaSpec:
    name: str
    fn: Callable[..., Any]
    owner: str
    description: str
    display_name: str = ""
    inputs: Dict[str, str] = field(default_factory=dict)
    outputs: Dict[str, str] = field(default_factory=dict)
    params: Dict[str, Param] = field(default_factory=dict)
    #: The one output an answer leads with (empty: none declared).
    main_output: str = ""
    #: Alternative-required input sets: at least one name in each inner group
    #: must be supplied (e.g. EVM accepts ``pv`` OR ``bcws``). Declared on the
    #: formula so the requirement lives with the kernel, not a central table.
    required_groups: Tuple[Tuple[str, ...], ...] = ()
    #: The published standard / code the formula implements, declared with
    #: the kernel (empty: none declared). Half of what "certified" needs.
    standard: str = ""
    #: Catalogue declarations (all optional; a missing one is listed in the
    #: catalogue entry's ``gaps``): when the formula is the right one, when it
    #: is not and what to use instead -- type-level conditions only -- and
    #: worked examples with invented figures (``declared_examples``).
    when_to_use: str = ""
    when_not: str = ""
    examples: Tuple[Dict[str, Any], ...] = ()
    #: Input names in a convention this formula does not take (an old name,
    #: or a fraction where the formula takes a percent): name -> the message
    #: that names the form it does take. A call that passes one is refused
    #: with that message, never read in another unit.
    refuses: Dict[str, str] = field(default_factory=dict)


_REGISTRY: Dict[str, FormulaSpec] = {}


#: Registry-level name -> unit DEFAULTS: a last-resort fallback consulted only
#: when a parameter carries no declared unit and its name suffix infers none.
#: Every entry whose parameter the registry now declares is redundant (see
#: tests/test_kt1b_unit_fallback.py), so this table shrinks toward deletion as
#: declarations cover the names; it must never override a declared unit.
NAME_UNIT_DEFAULTS: Dict[str, str] = {
    "pv": "currency", "ev": "currency", "ac": "currency",
    "bcws": "currency", "bcwp": "currency", "acwp": "currency", "bac": "currency",
    "rate_percent": "%", "contract_amount": "currency",
    "water_depth": "m", "raft_thickness": "m", "floor_count": "floors",
    "floor_thickness": "m", "time_days": "d", "time_constant_days": "d",
    "ultimate_shrinkage_microstrain": "µε", "udl_w_kn_m": "kN/m",
    "central_point_load_kn": "kN", "quantity_m3": "m3", "w_c_ratio": "ratio",
    "floor_area_m2": "m2", "panel_length": "m", "wall_thickness": "m",
    "excavation_depth": "m", "total_cost": "currency", "area": "m2",
    "gross_valuation": "currency", "temperature_history_c": "°C",
    "time_intervals_hours": "h", "axial_load_kn": "kN", "column_diameter_mm": "mm",
}


def name_unit_default(name: str) -> str:
    """The last-resort name -> unit default for ``name`` (``""`` if none)."""
    return NAME_UNIT_DEFAULTS.get(str(name), "")


def _declared_param(value: Union[str, Param]) -> Param:
    return value if isinstance(value, Param) else Param(unit=str(value or "-"))


def formula(
    *,
    owner: str,
    description: str,
    display_name: str,
    inputs: Dict[str, Union[str, Param]],
    outputs: Dict[str, str],
    name: Optional[str] = None,
    main_output: str = "",
    required_groups: Tuple[Tuple[str, ...], ...] = (),
    standard: str = "",
    when_to_use: str = "",
    when_not: str = "",
    examples: Tuple[Dict[str, Any], ...] = (),
    refuses: Optional[Dict[str, str]] = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare a formula. Raises at import on an unknown owner, an empty
    description, an empty display name or a duplicate name -- a formula
    without an owner, a description or a name a user can read cannot be
    registered at all."""
    if owner not in OWNERS:
        raise ValueError(f"unknown formula owner {owner!r}; one of {OWNERS}")
    if not (description or "").strip():
        raise ValueError("a formula needs a description")
    if not (display_name or "").strip():
        raise ValueError("a formula needs a display_name")
    if main_output and main_output not in outputs:
        raise ValueError(f"main_output {main_output!r} is not one of the declared outputs")
    for old, message in (refuses or {}).items():
        if old in inputs:
            raise ValueError(f"refused input {old!r} is also a declared input")
        if not (message or "").strip():
            raise ValueError(f"refused input {old!r} needs the message that names the right form")

    def _register(fn: Callable[..., Any]) -> Callable[..., Any]:
        key = name or fn.__name__
        shown = declared_examples("formula", key, examples)
        existing = _REGISTRY.get(key)
        if existing is not None and existing.fn is not fn:
            raise ValueError(f"formula {key!r} is declared twice")
        params = {k: _declared_param(v) for k, v in inputs.items()}
        _REGISTRY[key] = FormulaSpec(key, fn, owner, description.strip(),
                                     display_name.strip(),
                                     {k: p.unit for k, p in params.items()},
                                     dict(outputs), params, main_output,
                                     tuple(tuple(g) for g in required_groups),
                                     (standard or "").strip(),
                                     (when_to_use or "").strip(), (when_not or "").strip(),
                                     shown, {k: v.strip() for k, v in (refuses or {}).items()})
        fn.__formula__ = _REGISTRY[key]  # type: ignore[attr-defined]
        return fn

    return _register


#: The keys a declared example carries. ``invented`` must be True: an
#: example's figures are made up for the example, never a document's figure
#: and never a test question's.
EXAMPLE_KEYS = ("invented", "given", "chain", "result")


def declared_examples(kind: str, name: str, examples: Any) -> Tuple[Dict[str, Any], ...]:
    """Check a registry entry's declared ``examples``: a sequence of dicts,
    each with ``invented: True``, a non-empty ``given`` and ``result`` text
    and an optional ``chain`` list of strings, and no other key. Raises
    ``ValueError`` at declaration on anything else."""
    if isinstance(examples, (str, bytes, dict)) or (examples is not None and not hasattr(examples, "__iter__")):
        raise ValueError(f"{kind} {name!r}: examples must be a sequence of dicts")
    out = []
    for example in examples or ():
        if not isinstance(example, dict):
            raise ValueError(f"{kind} {name!r}: an example must be a dict")
        extra = set(example) - set(EXAMPLE_KEYS)
        if extra:
            raise ValueError(f"{kind} {name!r}: unknown example keys {sorted(extra)}")
        if example.get("invented") is not True:
            raise ValueError(f"{kind} {name!r}: an example must say invented: True")
        for key in ("given", "result"):
            if not isinstance(example.get(key), str) or not example[key].strip():
                raise ValueError(f"{kind} {name!r}: an example needs a {key} text")
        chain = example.get("chain", [])
        if not isinstance(chain, (list, tuple)) or not all(isinstance(c, str) for c in chain):
            raise ValueError(f"{kind} {name!r}: an example's chain is a list of strings")
        out.append({"invented": True, "given": example["given"].strip(),
                    "chain": list(chain), "result": example["result"].strip()})
    return tuple(out)


def all_specs() -> List[FormulaSpec]:
    _load_all()
    return [spec for _key, spec in sorted(_REGISTRY.items())]


def specs_for(hat: Optional[str]) -> List[FormulaSpec]:
    """Formulas offered to a turn wearing ``hat``: base plus that hat's own.
    ``hat=None`` (no hat selected) is base only."""
    return [s for s in all_specs() if s.owner == BASE or (hat and s.owner == hat)]


def calculators() -> Dict[str, Callable[..., Any]]:
    """name -> function for every declared formula (what construction_calc runs)."""
    return {s.name: s.fn for s in all_specs()}


def get(name: str) -> Optional[FormulaSpec]:
    _load_all()
    return _REGISTRY.get(name)


@dataclass(frozen=True)
class Constant:
    """A fixed number a calculator's body applies (a unit weight, a code
    factor, a waste allowance): its value, unit, what it is, and the written
    source that states it. ``source`` None means no source is recorded yet;
    the result then says the constant still needs one (D2), never hides it."""

    value: float
    unit: str
    meaning: str
    source: Optional[str] = None

    @classmethod
    def from_knowledge(cls, entry_id: str, field_path: str, meaning: str, *, within: Param) -> "KnowledgeConstant":
        """A constant whose value the shipped knowledge base states.

        ``field_path`` is a dotted path inside the entry (``thresholds.x``).
        ``within`` is the calculator input the figure stands in for: its
        unit is the constant's unit and its declared range is the range the
        figure must fall in, exactly as a value the caller gives would.
        Nothing is read here: the value is read from the entry every time a
        calculator applies it (see :meth:`KnowledgeConstant.resolve`), so
        the run's constants record names the figure and the entry it came
        from, and an entry that is missing or broken fails the one
        calculator that applies it, never the module that declares it."""
        if not isinstance(within, Param):
            raise TypeError("a knowledge-read constant must name the input it stands in for")
        return KnowledgeConstant(entry_id, field_path, meaning, within)

    def resolve(self) -> "Constant":
        """The constant as applied now: a literal constant is itself."""
        return self


def _range_words(lo: Optional[float], hi: Optional[float], unit: str, above_lo: bool = False) -> str:
    """The declared range as a reader sees it (``1 to 5 ratio``; with a
    lower bound that is not itself accepted, ``more than 0, up to 5 ratio``)."""
    if lo is not None and hi is not None:
        span = f"more than {lo:g}, up to {hi:g}" if above_lo else f"{lo:g} to {hi:g}"
    elif lo is not None:
        span = f"more than {lo:g}" if above_lo else f"at least {lo:g}"
    else:
        span = f"at most {hi:g}"
    return f"{span} {unit}" if unit and unit != "-" else span


@dataclass(frozen=True)
class KnowledgeConstant:
    """A declared constant whose number lives in a shipped knowledge entry,
    read when it is applied, never copied into the calculator at import."""

    entry_id: str
    field_path: str
    meaning: str
    #: The calculator input this figure stands in for (unit and range).
    within: Param

    @property
    def unit(self) -> str:
        return self.within.unit

    def as_input(self) -> Param:
        """The input declaration whose unstated value is this constant."""
        return replace(self.within, default_from=self)

    def _fault(self, what: str) -> LookupError:
        return LookupError(f"knowledge entry {self.entry_id!r} {what}")

    def resolve(self) -> Constant:
        """Read the entry now. A missing entry or field, a value that is not
        a number, a number that is not finite (NaN, infinity, too large for
        a float) or a number outside the input's declared range raises,
        naming the entry: a calculator never falls back to a figure nobody
        wrote down, never applies one no calculation can use, and a fault in
        the knowledge base is never reported as a fault in the user's input."""
        from app.blocks import _knowledge

        entry = _knowledge.shipped_entry(self.entry_id)
        if entry is None:
            raise self._fault("is not in the shipped knowledge base")
        node: Any = entry
        for key in self.field_path.split("."):
            if not isinstance(node, dict) or key not in node:
                raise self._fault(f"has no field {self.field_path!r}")
            node = node[key]
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            raise self._fault(f"field {self.field_path!r} is not a number")
        try:
            value = float(node)
        except OverflowError:
            value = math.inf
        if not math.isfinite(value):
            raise self._fault(f"field {self.field_path!r} is not a finite number")
        lo, hi, above = self.within.lo, self.within.hi, self.within.above_lo
        if (lo is not None and (value <= lo if above else value < lo)) or (hi is not None and value > hi):
            raise self._fault(
                f"field {self.field_path!r} states {value:g}, outside what the calculator "
                f"accepts for {self.within.label or 'this input'} "
                f"({_range_words(lo, hi, self.unit, above)})"
            )
        prov = entry.get("provenance") or {}
        written = prov.get("course_reference") or prov.get("source")
        source = f"knowledge entry {self.entry_id}" + (f" ({written})" if written else "")
        return Constant(value, self.unit, self.meaning, source=source)

    def describe(self) -> str:
        """Where an unstated input's value comes from, for a description
        offered before the run: ``from knowledge entry X (1.2)``. When the
        entry cannot be applied the reason is given instead of a value."""
        try:
            return f"from knowledge entry {self.entry_id} ({self.resolve().value:g})"
        except LookupError as exc:
            return f"from knowledge entry {self.entry_id}, which cannot be applied: {exc}"


_CONSTANT_READS: "contextvars.ContextVar[Optional[List[Tuple[str, Constant]]]]" = (
    contextvars.ContextVar("formula_constant_reads", default=None)
)


class Constants:
    """A calculator module's declared constants, read as attributes::

        _K = Constants(soil_unit_weight=Constant(18.0, "kN/m3", "soil unit weight"))
        net_q = q - depth_m * _K.soil_unit_weight

    A read returns the plain value. While the door records (see
    :func:`recording_constants`), each read is noted, so the result states
    exactly the constants this run applied -- not every one declared.
    """

    def __init__(self, **declared: Constant) -> None:
        for key, c in declared.items():
            if not isinstance(c, (Constant, KnowledgeConstant)):
                raise TypeError(f"constant {key} must be declared as a Constant")
        object.__setattr__(self, "_declared", dict(declared))

    def __getattr__(self, name: str) -> float:
        declared = object.__getattribute__(self, "_declared")
        if name not in declared:
            raise AttributeError(name)
        c = declared[name].resolve()
        reads = _CONSTANT_READS.get()
        if reads is not None:
            reads.append((name, c))
        return c.value

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("declared constants are read-only")

    def declared(self) -> Dict[str, Union[Constant, KnowledgeConstant]]:
        return dict(object.__getattribute__(self, "_declared"))


class recording_constants:
    """Context manager: the rows of every declared constant read inside it,
    once each, in first-read order (``rows`` after exit)."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self._token: Any = None
        self._reads: List[Tuple[str, Constant]] = []

    def __enter__(self) -> "recording_constants":
        self._token = _CONSTANT_READS.set(self._reads)
        return self

    def __exit__(self, *exc: Any) -> None:
        _CONSTANT_READS.reset(self._token)
        seen: set = set()
        for name, c in self._reads:
            if name in seen:
                continue
            seen.add(name)
            row: Dict[str, Any] = {
                "name": name, "value": c.value, "unit": c.unit, "meaning": c.meaning,
            }
            if c.source:
                row["source"] = c.source
            else:
                row["needs_source"] = True
            self.rows.append(row)


def written_method(fn: Callable[..., Any]) -> str:
    """The method a calculator states in its own words: its docstring's first
    paragraph plus every paragraph that writes an equation (holds ``=``).

    A coefficient or factor the body applies (the 384 of 5wL^4/384EI, a
    partial factor) is stated where the calculator writes its formula; the
    door carries that text so the result says how it was computed. Paragraphs
    with no equation after the first are left out. Empty when the calculator
    has no docstring.
    """
    doc = inspect.getdoc(inspect.unwrap(fn)) or ""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", doc)]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return ""
    kept = [paragraphs[0]] + [p for p in paragraphs[1:] if "=" in p]
    return "\n".join(kept)


def formula_modules() -> List[str]:
    """Every module of ``app.agents.base.formulas`` and of each
    ``app.agents.hats.<hat>.formulas`` -- discovered, so a hat's formulas are
    files in its own package and adding one is no core edit."""
    import importlib
    import pkgutil

    import app.agents.hats as hats

    packages = ["app.agents.base.formulas"] + [
        f"app.agents.hats.{info.name}.formulas"
        for info in sorted(pkgutil.iter_modules(hats.__path__), key=lambda i: i.name)
        if info.ispkg
    ]
    mods: List[str] = []
    for pkg in packages:
        try:
            package = importlib.import_module(pkg)
        except ModuleNotFoundError:
            continue
        mods.extend(f"{pkg}.{info.name}"
                    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda i: i.name))
    return mods


_loaded = False


def _load_all() -> None:
    global _loaded
    if _loaded:
        return
    import importlib

    for mod in formula_modules():
        importlib.import_module(mod)
    _loaded = True


def annotation_kind(annotation: Any, default: Any = inspect.Parameter.empty) -> str:
    """``number``, ``integer``, ``series`` (a list of numbers), ``flag``,
    ``table`` (rows or a mapping) or ``text`` -- read from the signature."""
    if annotation is inspect.Parameter.empty:
        if isinstance(default, bool):
            return "flag"
        if isinstance(default, int):
            return "integer"
        return "number" if isinstance(default, float) else "text"
    if isinstance(annotation, type):
        raw = annotation.__name__
    else:
        raw = str(annotation)
    low = raw.replace("typing.", "").replace(" ", "").lower()
    if "bool" in low:
        return "flag"
    if "dict" in low:
        return "table"
    if "list[" in low or low in ("list", "optional[list]"):
        return "series"
    if "float" in low:
        return "number"
    if "int" in low:
        return "integer"
    return "text"


def parameters(spec: FormulaSpec) -> Dict[str, ParamSpec]:
    """Every declared input of ``spec`` with its kind from the signature."""
    sig = inspect.signature(spec.fn)
    out: Dict[str, ParamSpec] = {}
    for key, declared in spec.params.items():
        param = sig.parameters.get(key)
        if param is None:
            continue
        no_default = param.default is inspect.Parameter.empty
        # A declared required / optional wins over the signature: an input
        # can carry a default for the function's own sake and still be a
        # figure the user must give.
        required = no_default if declared.required is None else bool(declared.required)
        out[key] = ParamSpec(
            name=key, kind=annotation_kind(param.annotation, param.default),
            unit=declared.unit, lo=declared.lo, hi=declared.hi,
            label=declared.label, grade=declared.grade, required=required,
            default=None if no_default else param.default,
            basis=declared.basis, above_lo=declared.above_lo,
            unit_from=declared.unit_from, choices=declared.choices,
            from_call=declared.from_call or bool(declared.choices),
        )
    return out


# A grade label states a strength in MPa: the letter names the material and
# the first number is the strength (EN 206 / BS 8500 concrete C<cylinder>[/<cube>],
# EN 10025 structural steel S<yield>, BS 4449 / EN 10080 reinforcement B<yield>[A-C]).
_GRADE_FAMILIES: Dict[str, Tuple[str, float, float]] = {
    "c": ("concrete", 8.0, 120.0),
    "s": ("steel", 185.0, 1100.0),
    "b": ("rebar", 250.0, 700.0),
}
# Steel and reinforcement grades are written in capitals; a lowercase b or s
# before a number is a section width or a spacing.
GRADE_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])([CSBc])(\d{1,4})(?:/(\d{1,4}))?([A-C])?(?![A-Za-z0-9/])",
)


def _grade_from_match(match: "re.Match[str]") -> Optional[Tuple[str, float, str]]:
    letter, first, second, suffix = match.groups()
    family, lo, hi = _GRADE_FAMILIES[letter.lower()]
    if (second and family != "concrete") or (suffix and family != "rebar"):
        return None
    strength = float(first)
    if not lo <= strength <= hi:
        return None
    return family, strength, f"{letter.upper()}{first}"


def grade_label(value: Any) -> Optional[Tuple[str, float, str]]:
    """``(material, strength_mpa, short_label)`` when ``value`` is a grade label."""
    if not isinstance(value, str):
        return None
    match = GRADE_LABEL_RE.fullmatch(value.strip())
    return _grade_from_match(match) if match else None


def grade_labels_in(text: str) -> List[Tuple[Tuple[int, int], str, float, str]]:
    """Every grade label written in ``text``: ``(span, material, strength, label)``."""
    found = []
    for match in GRADE_LABEL_RE.finditer(text or ""):
        grade = _grade_from_match(match)
        if grade:
            found.append((match.span(), *grade))
    return found


def _fmt_strength(strength: float) -> str:
    return str(int(strength)) if float(strength).is_integer() else str(strength)


def grade_value(spec: ParamSpec, strength: float, label: str) -> Any:
    """What a grade label supplies to an input of its material."""
    return strength if spec.kind in NUMERIC_KINDS else label


def _place_grade_labels(params: Dict[str, ParamSpec], values: Dict[str, Any]) -> Dict[str, Any]:
    """A grade label goes to the input of its own material, never to another."""
    out = dict(values)
    for key, value in list(values.items()):
        spec = params.get(key)
        if spec is None:
            continue
        if spec.grade and spec.kind == "text" and _number(value) is not None:
            letter = next(k for k, v in _GRADE_FAMILIES.items() if v[0] == spec.grade)
            value = f"{letter.upper()}{_fmt_strength(_number(value))}"
            out[key] = value
        grade = grade_label(value)
        if grade is None:
            continue
        family, strength, label = grade
        if spec.grade == family:
            out[key] = grade_value(spec, strength, label)
            continue
        owners = [k for k, p in params.items() if p.grade == family and out.get(k) in (None, "")]
        if len(owners) == 1:
            out[owners[0]] = grade_value(params[owners[0]], strength, label)
            del out[key]
    return out


_YES = ("true", "yes", "y", "1", "on")
_NO = ("false", "no", "n", "0", "off")


def _rejection(spec: ParamSpec, value: Any, reason: str) -> Dict[str, Any]:
    return {"parameter": spec.name, "label": spec.label, "unit": spec.unit, "value": value,
            "reason": reason, "lo": spec.lo, "hi": spec.hi, "kind": spec.kind,
            "above_lo": spec.above_lo}


_SIGN_SPACE_RE = re.compile(r"^([+\-])\s+")


#: The smallest whole number a float cannot hold: the largest float plus half
#: of its last place, where rounding goes to infinity. Read from the
#: platform's own float format, not written out.
_PAST_FLOAT = 2 ** _sys.float_info.max_exp - 2 ** (
    _sys.float_info.max_exp - _sys.float_info.mant_dig - 1)


def figure_value(value: Any) -> Optional[float]:
    """The finite number a figure writes ("1,250", "- 3e1") or a caller
    passes (an int or a float), or None. None for a bool, for text that is
    not a number, and for any figure with no finite size: nan, inf, a whole
    number or an exponent past what a float holds. The one place a figure
    becomes a number; it never raises, so every caller can refuse what it
    could not read in words instead of failing."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = _SIGN_SPACE_RE.sub(r"\1", value.strip()).replace(",", "")
        try:
            # float() of text has no digit limit: a figure past a float is inf.
            number = float(text)
        except ValueError:
            _log.debug("figure_value: %.40r is not a number", value)
            return None
    elif isinstance(value, float):
        number = value
    elif isinstance(value, int):
        # A whole number at or past the halfway point above the largest float
        # rounds to infinity: no float holds it. Decided by integer
        # comparison, so nothing here can overflow.
        if abs(value) >= _PAST_FLOAT:
            return None
        number = float(value)
    else:
        return None
    return number if math.isfinite(number) else None


#: From this size on a float no longer holds every whole number: the float
#: format's own significand width, read from the platform, not written out.
_EXACT_WHOLE = 2 ** _sys.float_info.mant_dig


def scaled_figure(text: str, factor: float) -> Optional[float]:
    """A written figure times its magnitude word ("2.5 million" -> 2500000),
    worked out in decimal at the figure's own length so nothing is rounded
    before the product is known. None when the product cannot be shown as
    the user wrote it: the figure is not finite, or the product is not finite
    or at or above the size where a float stops holding every whole number;
    the caller then leaves the text as written. A whole product below that
    size is taken from the decimal product, so every digit is kept
    ("9007199254740.991 thousand" -> 9007199254740991). A product with a
    fraction is the float nearest it, the same float the product written
    plainly is read as ("1.23456789012345678 thousand" reads as
    "1234.56789012345678")."""
    if figure_value(text) is None:
        return None
    digits = _SIGN_SPACE_RE.sub(r"\1", str(text).strip()).replace(",", "")
    with _decimal.localcontext() as ctx:
        ctx.prec = len(digits) + 20
        exact = _decimal.Decimal(digits) * _decimal.Decimal(factor)
    # The float nearest the decimal product, never the float multiply: below
    # the limit a whole product is held exactly, every digit kept.
    number = float(exact)
    if not math.isfinite(number) or abs(number) >= _EXACT_WHOLE:
        return None
    return number


#: How many leading digits a whole number too long to show is shown with.
_LEADING_DIGITS = 6


def written_figure(value: int) -> str:
    """A whole number as a person reads it; one too long to print in full
    ("10**5000") as its leading digits and its length, worked out by
    integer arithmetic so it never meets the interpreter's digit limit."""
    if figure_value(value) is not None:
        return f"{value:,}"
    size = abs(value)
    digits = int(size.bit_length() * math.log10(2))
    while 10 ** digits <= size:
        digits += 1
    while digits > 1 and 10 ** (digits - 1) > size:
        digits -= 1
    lead = size // 10 ** (digits - _LEADING_DIGITS)
    return f"{'-' if value < 0 else ''}{lead}\u2026 (a whole number of {digits:,} digits)"


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return figure_value(value)


def _in_range(spec: ParamSpec, number: float) -> bool:
    # Written as "is it inside", never "is it outside": NaN compares False to
    # every bound, so it is inside no range that has one.
    if spec.lo is not None and not (number > spec.lo if spec.above_lo else number >= spec.lo):
        return False
    return spec.hi is None or number <= spec.hi


_SI_PREFIX = {"G": 1e9, "M": 1e6, "k": 1e3, "": 1.0, "c": 1e-2, "m": 1e-3}
_SI_UNIT_RE = re.compile(r"^(G|M|k|c|m|)(m|N|Pa|g)([1-4])?$")


def percent_reading(spec: ParamSpec) -> Optional[str]:
    """How a percentage reads on this input, from the formula's declared unit
    alone, never its name, label, wording or range: "factor" for an input
    declared in the unit ``factor`` (a multiplier, 1 for none: 25% is 1.25);
    "share" for a declared fraction, or a ratio declared within 0 to 1 (25%
    is 0.25, as main already read it); None for anything else, where a
    percentage is not read as a factor (a safety factor, a slenderness limit
    or any other ratio is never 1 plus a share)."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    declared = parse_unit(spec.unit or "")
    if declared is None:
        return None
    if declared.dimension == "factor":
        return "factor"
    if declared.dimension == "fraction":
        return "share"
    if (declared.dimension == "ratio" and spec.hi is not None and spec.hi <= 1
            and (spec.lo is None or spec.lo >= 0)):
        return "share"
    return None


def _is_factor(spec: ParamSpec) -> bool:
    """An input a percentage reads on as 1 plus that share (``percent_reading``)."""
    return percent_reading(spec) == "factor"


def percent_as_factor(spec: ParamSpec, number: float, written: Any) -> Optional[float]:
    """The factor a percentage written with its sign stands for on a factor
    input (``_is_factor``): 25% is 1.25. None for any figure not written as a
    percentage, and for a share of 100% or more, which is refused by name
    (``percent_whole_or_more``)."""
    if written is None or getattr(written, "dimension", "") != "fraction" or not _is_factor(spec):
        return None
    share = number * written.scale
    if share >= 1:
        return None
    # A negative percentage is 1 less that share (-5% is 0.95): it is read so
    # that the declared range, not a wrong reason, refuses it where 1 is the
    # least the factor can be.
    return round(1 + share, 12)


def percent_whole_or_more(spec: ParamSpec, number: float, written: Any) -> bool:
    """A percentage written with its sign on a factor input that is 100% or
    more: it can say the uplift (200% more, a factor of 3) or the whole
    (200% of, a factor of 2), so it is refused with that reason named and
    never read either way."""
    if written is None or getattr(written, "dimension", "") != "fraction" or not _is_factor(spec):
        return False
    return number * written.scale >= 1


def factor_hint(spec: ParamSpec, number: float) -> Optional[Dict[str, Any]]:
    """For a bare figure refused on a factor input (``percent_reading``, from
    the declared unit and range): the form that reads it as a percentage, the
    figure with its % sign, and the factor that gives (25% is 1.25), when that
    factor is in range. None otherwise, a share input included: a share
    refusal names its range alone. The figure itself is never read this way:
    only the refusal names the form."""
    # A figure below 1 is not written as a percentage (0.15 is not 0.15%),
    # so it gets no hint: the refusal names the range alone.
    if percent_reading(spec) != "factor" or not 1 <= number < 100:
        return None
    value = round(1 + number / 100, 12)
    if not _in_range(spec, value):
        return None
    return {"written": f"{written_in_full(number)}%", "factor": value, "reads": "factor"}


#: A content per unit volume whose amount is often written in the larger unit
#: (a mix content of 1.839 t per m3 for 1839 kg per m3): the declared unit,
#: the other unit it is written in, and how many declared units one of that
#: unit is. Owner's policy 12 Dec, P4: the figure is refused in the declared
#: unit and the refusal names what it would be.
_PER_VOLUME_SCALES = {
    "kg/m3": ("t/m3", 1000.0),
    "L/m3": ("m3/m3", 1000.0),
    "l/m3": ("m3/m3", 1000.0),
}


def scale_hint(spec: ParamSpec, number: float) -> Optional[Dict[str, Any]]:
    """The other prefix of the declared SI unit under which an out-of-range
    figure lands in range -- the one nearest the middle of the range when
    several do -- or None. A content per m3 (kg/m3, L/m3) is also read in
    its larger unit (t/m3, m3/m3) when that puts it in range."""
    per_volume = _PER_VOLUME_SCALES.get(spec.unit or "")
    if per_volume is not None:
        other, factor = per_volume
        converted = number * factor
        if number > 0 and _in_range(spec, converted):
            return {"unit": other, "value": converted, "exponent": round(math.log10(factor))}
        return None
    m = _SI_UNIT_RE.match(spec.unit or "")
    if not m or number <= 0 or spec.lo is None or spec.hi is None or spec.hi <= 0:
        return None
    prefix, base, power = m.group(1), m.group(2), int(m.group(3) or 1)
    centre = (math.log10(max(spec.lo, spec.hi * 1e-12)) + math.log10(spec.hi)) / 2
    best: Optional[Dict[str, Any]] = None
    for other, size in _SI_PREFIX.items():
        if other == prefix:
            continue
        factor = (size / _SI_PREFIX[prefix]) ** power
        converted = number * factor
        if not _in_range(spec, converted) or converted <= 0:
            continue
        distance = abs(math.log10(converted) - centre)
        if best is None or distance < best["distance"]:
            best = {"unit": f"{other}{base}{power if power > 1 else ''}",
                    "value": converted, "exponent": round(math.log10(factor)), "distance": distance}
    if best is not None:
        best.pop("distance")
    return best


#: The exponent of a figure, part of the figure: "1.25e+06" is 1250000. A
#: figure never ends in front of a written exponent, so no pattern built on
#: these can give the exponent back and read "4e2 (approx)" as 4 with a unit
#: "e2 (approx)". Every figure pattern below ends with it.
EXPONENT = r"(?:[eE][-+]?\d+|(?![eE][-+]?\d))"

#: A signed figure as people write it: "-0.2", "1,250", ".5", "3e-4".
#: A comma groups thousands, three digits to a group ("1,250", "12,500").
#: A comma that is not a group of three digits is not part of a number.
#: The grouped form needs at least one comma group and the whole integer
#: ends on a digit boundary, so no branch can match a strict prefix of a
#: longer digit run ("2041" is never read as "204" where nothing anchors
#: the end of the match).
_THOUSANDS = r"\d{1,3}(?:,\d{3})+"
SIGNED_NUMBER = r"[-+]?(?:(?:" + _THOUSANDS + r"|\d+)(?!\d)(?:\.\d*)?|\.\d+)" + EXPONENT

#: The sign of a figure inside a sentence. A hyphen after a digit or a word
#: is a range or a compound ("10-12", "B-12"), not a minus; after a space,
#: an "x" or "by" it is the figure's sign ("15 x 8 x -0.2").
FIGURE_SIGN = r"(?:(?<![0-9.,])(?<![A-WYZa-wyz])[-+])?"

#: A figure inside a sentence, without its sign: "0.2", "1,250", "3e1".
FIGURE = r"\d[\d,]*(?:\.\d+)?" + EXPONENT

#: A figure inside a sentence, with its sign: "-0.2", "1,250", "8".
SIGNED_FIGURE = FIGURE_SIGN + FIGURE

_VALUE_UNIT_RE = re.compile(
    rf"^\s*({SIGNED_NUMBER})\s*((?:1\s*/|[A-Za-z%°µμ‰'\"]).*?)?\s*[.,;]?\s*$")
_UNIT_VALUE_RE = re.compile(
    rf"^\s*([A-Z]{{3}})\s*({SIGNED_NUMBER})\s*([A-Za-z/][\w /\-]*?)?\s*$")


def _unit_head(text: str) -> str:
    """The unit at the start of ``text``: "m long" -> "m"; the whole text
    when no leading run of words is a unit the converter knows."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    words = text.split()
    for end in range(len(words), 0, -1):
        head = " ".join(words[:end])
        if parse_unit(head) is not None:
            return head
    return text.strip()


# A figure in the user's words that no float holds exactly as written: a
# finite whole part at or past _EXACT_WHOLE, the limit every reader here
# keeps. Digits after the point only round in the last place and are never
# refused; a figure with no finite size is refused by the readers in words.
# A power of ten is read in both written forms the text readers take:
# "5.4e9" and "5.4 x 10^9".
_FIGURE = (r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
           r"(?:[eE][+-]?\d+|\s*[x×*]\s*10\s*\^\s*[+-]?\d+)?")
_TEN_POWER_RE = re.compile(r"\s*[x×*]\s*10\s*\^\s*")
# A figure in the user's words counts only where it stands alone, so a
# reference such as "REF-2024..." or "#4400..." is not read as a quantity;
# a "-" with nothing joined before it is the figure's own sign and is quoted.
_STANDALONE_FIGURE_RE = re.compile(r"(?<![\w.\-/#])-?" + _FIGURE + r"(?![\w\-/#])")


def _quoted(text: str) -> str:
    return text if len(text) <= 32 else f"{text[:12]}… ({len(text)} characters)"


def outside_envelope(text: Any) -> Optional[str]:
    """One sentence refusing the first figure standing alone in ``text`` (a
    string, or strings at any depth) that is finite and at least
    _EXACT_WHOLE in size, quoting it as written; None when there is none."""
    if isinstance(text, dict):
        text = list(text.values())
    if isinstance(text, (list, tuple)):
        return next(filter(None, map(outside_envelope, text)), None)
    if not isinstance(text, str):
        return None
    for match in _STANDALONE_FIGURE_RE.finditer(text):
        # float() reads every match of _FIGURE; an exponent past any float
        # reads as 0 or inf, never an error.
        written = _TEN_POWER_RE.sub("e", match.group(0).replace(",", ""))
        number = float(written)
        if math.isfinite(number) and abs(number) >= _EXACT_WHOLE:
            return (f"I cannot calculate with {_quoted(match.group(0))}: a figure must be "
                    f"smaller than {_EXACT_WHOLE:,} to be carried exactly as written.")
    return None


def value_and_unit(value: Any) -> Optional[Tuple[float, str]]:
    """``"20 ft"`` -> (20.0, "ft"); ``{"value": 20, "unit": "ft"}`` likewise;
    ``"AED 5,000"`` -> (5000.0, "AED"). None for anything without a written unit."""
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate
    if isinstance(value, dict) and "value" in value and value.get("unit"):
        number = _number(value["value"])
        if number is None and isinstance(value["value"], str):
            parsed = value_and_unit(value["value"])
            number = parsed[0] if parsed else None
        return (number, str(value["unit"]).strip()) if number is not None else None
    if not isinstance(value, str) or unapplied_magnitude(value):
        return None
    m = _UNIT_VALUE_RE.match(value)
    # "SAR 1,200 per day" / "Per Day" / "perday" / "daily": the currency,
    # then what it is per, in the one spelling normalise_rate gives. A tail
    # that is not a rate is not this form.
    rate = normalise_rate(m.group(3)) if m and m.group(3) else ""
    if m and (not m.group(3) or rate.startswith("/")):
        number = figure_value(m.group(2))
        return (number, m.group(1) + rate) if number is not None else None
    m = _VALUE_UNIT_RE.match(value)
    if not m or not m.group(2):
        return None
    number = figure_value(m.group(1))
    return (number, _unit_head(m.group(2))) if number is not None else None


def conversion_context(values: Dict[str, Any]) -> Dict[str, Any]:
    """Crew size, working hours per day and working days per week, as numbers, when given."""
    from app.agents.base.formulas.construction_formulas_planning import CONVERSION_CONTEXT

    out: Dict[str, Any] = {}
    for key in CONVERSION_CONTEXT:
        raw = values.get(key)
        number = _number(raw)
        if number is None:
            parsed = value_and_unit(raw)
            number = parsed[0] if parsed else None
            if number is None and isinstance(raw, str):
                number = figure_value(raw)
        if number is not None:
            out[key] = number
    return out


def written_in_full(number: Any) -> str:
    """The figure written out in full, so a reader gets back the same number:
    every digit the float holds, never an exponent ("1234567890",
    "0.00002"). A value no float holds (inf, nan) is written by its name."""
    from decimal import Decimal

    value = float(number)
    if value != value or value in (float("inf"), float("-inf")):
        return repr(value)
    if value.is_integer():
        return str(int(value))
    return format(Decimal(repr(value)), "f")


def percent_from_fraction(fraction: Any) -> str:
    """The percent a fraction stands for, written out in full from the exact
    decimal the reader typed ("0.15" -> "15", "1e-13" -> "0.00000000001",
    "0.123456789012345" -> "12.3456789012345"): no float noise, no rounding
    away, never an exponent. Used where a fraction typed into a percent field
    is refused with the figure to write instead."""
    from decimal import Decimal

    shown = Decimal(repr(float(fraction))) * 100
    return format(shown.normalize(), "f")


def written_number(number: float) -> str:
    """``number`` as a person writes it: "3,200,000", "0.00001", "6.3"."""
    if float(number).is_integer() and abs(number) < 1e15:
        return f"{int(number):,}"
    text = f"{number:.6g}"
    if "e" in text:
        text = f"{number:.12f}".rstrip("0").rstrip(".")
    return text


def _unit_rejection(spec: ParamSpec, value: Any, reason: str, **extra: Any) -> Dict[str, Any]:
    row = _rejection(spec, value, reason)
    row.update(extra)
    return row


# Declared units that carry no dimension: a figure in them is a plain number.
_DIMENSIONLESS = frozenset({"count", "ratio", "factor"})

#: Dimensions that measure an amount of work/material. A "count" input here
#: means "units of work, as per the rate" (m2 of blockwork, m3 of concrete),
#: so a stated measurement in one of these is accepted and carried through.
#: "count" itself is the declared dimension and is handled above without a
#: conversion; any other written dimension (a force, a time, a fraction, ...)
#: is refused.
_COUNTABLE_MEASURES = frozenset({"length", "area", "volume", "mass"})


def convert_figure(spec: ParamSpec, number: float, unit: str,
                   context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One figure written in ``unit``, put into the unit ``spec`` declares by
    the base unit-conversion tool. Returns ``value`` (and ``conversion`` when
    the unit changed) or ``rejection``."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit, pe_unit_convert

    shown = f"{written_number(number)} {unit}"
    declared, written = parse_unit(spec.unit), parse_unit(unit)
    dimensionless = declared is not None and declared.dimension in _DIMENSIONLESS
    carries_measure = (
        declared is not None and declared.dimension == "count"
        and written is not None and written.dimension in _COUNTABLE_MEASURES
    )
    carries_rate_measure = (
        declared is not None and declared.dimension == "count/time"
        and written is not None
        and written.dimension.split("/", 1)[0] in _COUNTABLE_MEASURES
        and written.dimension.split("/", 1)[-1] == "time"
    )
    if carries_rate_measure:
        # A rate declared "count per day" carries the unit it is per
        # ("12 m2/crew-day", "12 m3/day"): the number is the rate, the
        # numerator names what is measured and the denominator is the time.
        return {"value": number,
                "conversion": {"parameter": spec.name, "value_in": number,
                               "from_unit": unit, "to_unit": unit, "value_out": number,
                               "note": "rate carries the stated unit"}}
    if declared is None or (dimensionless and (written is None or written.dimension
                                                in (declared.dimension, "fraction")
                                                or carries_measure)):
        # No unit of its own: a count, a ratio, a factor, or a figure in
        # whatever unit its companions use. The written number stands (an
        # unrecognised word after a count names what is counted); a count
        # that states a measurable unit ("1,200 m3", "350 m2") carries that
        # unit through so the answer keeps what was measured. A unit of a
        # non-measurable kind ("5 kN" for a count) is refused below. A
        # percentage only becomes a fraction for an input whose range is a
        # fraction.
        if carries_measure:
            return {"value": number,
                    "conversion": {"parameter": spec.name, "value_in": number,
                                   "from_unit": unit, "to_unit": unit, "value_out": number,
                                   "note": "count carries the stated unit"}}
        if (written is not None and written.dimension == "fraction"
                and spec.hi is not None and spec.hi <= 1):
            value = number * written.scale
            return {"value": value,
                    "conversion": {"parameter": spec.name, "value_in": number, "from_unit": unit,
                                   "to_unit": "fraction", "value_out": value, "note": ""}}
        if percent_whole_or_more(spec, number, written):
            return {"rejection": _unit_rejection(spec, shown, "percent_whole_or_more")}
        factor = percent_as_factor(spec, number, written)
        if factor is not None:
            # A percentage written with its sign on a factor of 1 or more (a
            # bulking or an uplift): 1 plus that share. Only the written sign
            # makes it a percentage; a bare number is held to the range as it is.
            return {"value": factor,
                    "conversion": {"parameter": spec.name, "value_in": number, "from_unit": unit,
                                   "to_unit": "factor", "value_out": factor,
                                   "note": "a percentage on a factor is 1 plus that share"}}
        if written is not None and written.dimension == "fraction":
            # A percentage on an input that is neither a share nor declared
            # a factor (a safety factor, a slenderness limit, a count): it has
            # no reading here, so it is refused by name, never read as the
            # bare number or as 1 plus a share.
            return {"rejection": _unit_rejection(spec, shown, "percent_not_read")}
        return {"value": number}
    if written is None:
        if declared.dimension == "currency" or unit.strip().lower() == spec.unit.strip().lower():
            return {"value": number}
        # "5,000 per day" for a currency-per-time input: the currency is
        # implied, as it is for a bare figure on a currency input. Only a
        # unit that then reads as the declared kind is taken; it begins with
        # currency, so only a currency-per input can match it.
        implied = parse_unit(f"currency {unit}")
        if implied is not None and implied.dimension == declared.dimension:
            return convert_figure(spec, number, implied.written, context)
        return {"rejection": _unit_rejection(spec, shown, "unknown_unit", given_unit=unit)}
    if written.dimension == "currency" and declared.dimension == "currency":
        return {"value": number}
    ctx = dict(context or {})
    out = pe_unit_convert(number, unit, spec.unit, **ctx)
    if "needs_input" in out:
        return {"rejection": _unit_rejection(spec, shown, "needs_conversion_input", given_unit=unit,
                                             needs=list(out["needs_input"]))}
    if "error" in out:
        return {"rejection": _unit_rejection(spec, shown, "wrong_unit", given_unit=unit,
                                             given_dimension=written.dimension,
                                             expected_dimension=declared.dimension)}
    value = out["value_out"]
    if written.scale == declared.scale and written.dimension == declared.dimension \
            and written.offset == declared.offset and not written.needs:
        return {"value": value}
    return {"value": value,
            "conversion": {"parameter": spec.name, "value_in": number, "from_unit": unit,
                           "to_unit": spec.unit, "value_out": value, "note": out.get("note", "")}}


def _convert_to_sibling_unit(spec: ParamSpec, value: Any, values: Dict[str, Any],
                             context: Dict[str, Any]) -> Dict[str, Any]:
    """``value`` of an input whose unit is the value of its sibling input
    ``spec.unit_from``. Returns ``values`` (the inputs to update, with a
    ``conversion`` when the unit changed) or ``rejection``. A written unit
    is never dropped: it is converted into the sibling's unit, refused when
    it is another kind, or becomes the sibling's value when that is blank."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    parsed = value_and_unit(value)
    if parsed is None:
        return {"values": {}}
    number, unit = parsed
    sibling = values.get(spec.unit_from)
    sibling_unit = sibling.strip() if isinstance(sibling, str) else ""
    if sibling_unit in ("", "-"):
        return {"values": {spec.name: number, spec.unit_from: unit}}
    if unit.strip().lower() == sibling_unit.lower():
        return {"values": {spec.name: number}}
    if parse_unit(sibling_unit) is None:
        # The sibling names a unit the conversion tool does not know ("nr",
        # "item"): only the same written unit is that unit.
        return {"rejection": _unit_rejection(
            replace(spec, unit=sibling_unit), f"{written_number(number)} {unit}", "wrong_unit",
            given_unit=unit)}
    target = replace(spec, unit=sibling_unit)
    declared, written = parse_unit(sibling_unit), parse_unit(unit)
    if written is not None and written.dimension != declared.dimension:
        # Another kind of quantity than the sibling names (an area against a
        # count of "nr"): refused, not carried through as a count would be.
        return {"rejection": _unit_rejection(
            target, f"{written_number(number)} {unit}", "wrong_unit", given_unit=unit,
            given_dimension=written.dimension, expected_dimension=declared.dimension)}
    got = convert_figure(target, number, unit, context)
    if "rejection" in got:
        return got
    out = {"values": {spec.name: got["value"]}}
    if "conversion" in got:
        out["conversion"] = got["conversion"]
    return out


def convert_written_units(name: str, values: Dict[str, Any],
                          context: Optional[Dict[str, Any]] = None,
                          ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Every value supplied with a unit, converted to its input's declared
    unit. Returns the values, the conversions made, and a rejection for each
    unit that is not the same kind of quantity or needs a value not given.
    A rejected value is left as supplied, so it is not also reported missing."""
    spec = get(name)
    if spec is None:
        return dict(values), [], []
    params = parameters(spec)
    stated = conversion_context(values)
    out = dict(values)
    conversions: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for key, value in values.items():
        p = params.get(key)
        if p is None or p.kind not in NUMERIC_KINDS:
            continue
        # A context value being converted is not its own context.
        ctx = {k: v for k, v in {**stated, **(context or {})}.items() if k != key}
        if p.unit_from and p.kind != "series":
            got = _convert_to_sibling_unit(p, value, out, ctx)
            if "rejection" in got:
                rejected.append(got["rejection"])
                continue
            out.update(got["values"])
            if "conversion" in got:
                conversions.append(got["conversion"])
            continue
        items = value if p.kind == "series" and isinstance(value, (list, tuple)) else [value]
        converted: List[Any] = []
        failed = False
        for item in items:
            parsed = value_and_unit(item)
            if parsed is None:
                converted.append(item)
                continue
            got = convert_figure(p, parsed[0], parsed[1], ctx)
            if "rejection" in got:
                rejected.append(got["rejection"])
                failed = True
                break
            converted.append(got["value"])
            if "conversion" in got:
                conversions.append(got["conversion"])
        if failed:
            continue
        out[key] = converted if p.kind == "series" and isinstance(value, (list, tuple)) else converted[0]
    # Inputs that share one unit, named by a sibling input: when that unit is
    # not given, a unit written on one of them says nothing about a bare
    # figure on another. The bare one's unit is asked for, never taken from
    # its neighbour.
    for sibling in sorted({p.unit_from for p in params.values() if p.unit_from}):
        if str(values.get(sibling) or "").strip() not in ("", "-"):
            continue
        group = [k for k, p in params.items() if p.unit_from == sibling and values.get(k) is not None
                 and p.kind != "series"]
        with_unit = [k for k in group
                     if str((value_and_unit(values[k]) or (0, ""))[1]).strip() not in ("", "-")]
        if with_unit:
            for key in (k for k in group if k not in with_unit):
                rejected.append(_unit_rejection(params[key], values[key],
                                                "needs_conversion_input", needs=[sibling]))
    # Currency flows from the data: a money (or money-per-time) value carries
    # its currency in its unit ("SAR/day", "AED"). When the formula takes a
    # currency label and none was supplied, adopt the currency of the first
    # such value. Nothing is invented -- no currency anywhere stays absent.
    if "currency" in params and not str(values.get("currency") or "").strip():
        from app.lib.construction_formulas import _CURRENCY_CODES
        codes = {c.upper() for c in _CURRENCY_CODES}
        for ckey, cval in values.items():
            if params.get(ckey) is None:
                continue
            parsed = value_and_unit(cval)
            if parsed is None:
                continue
            head = parsed[1].split("/", 1)[0].strip().upper()
            if head in codes:
                out["currency"] = head
                break
    return out, conversions, rejected


def check_inputs(name: str, values: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Supplied ``values`` for formula ``name`` held to each input's declared
    type and range. Returns the values as the formula receives them and one
    rejection per value that cannot be run."""
    spec = get(name)
    if spec is None:
        return dict(values), []
    params = parameters(spec)
    out = _place_grade_labels(params, values)
    rejected: List[Dict[str, Any]] = []
    for key, value in list(out.items()):
        p = params.get(key)
        if p is None or value is None:
            continue
        if p.kind == "flag":
            if isinstance(value, bool):
                continue
            token = str(value).strip().lower()
            if token in _YES or token in _NO:
                out[key] = token in _YES
            else:
                rejected.append(_rejection(p, value, "not_yes_no"))
            continue
        if p.kind == "series":
            items = value if isinstance(value, (list, tuple)) else [value]
            numbers = [_number(v) for v in items]
            if not items:
                rejected.append(_rejection(p, value, "empty"))
            elif any(n is None for n in numbers):
                rejected.append(_rejection(p, value, "not_a_number"))
            elif not all(_in_range(p, n) for n in numbers):
                rejected.append(_rejection(p, value, "out_of_range"))
            continue
        if p.kind not in ("number", "integer"):
            continue
        number = _number(value)
        if number is None:
            rejected.append(_rejection(p, value, "not_a_number"))
            continue
        if p.kind == "integer":
            if not number.is_integer():
                rejected.append(_rejection(p, value, "not_whole"))
                continue
            out[key] = int(number)
        if not _in_range(p, number):
            row = _rejection(p, value, "out_of_range")
            hint = scale_hint(p, number)
            if hint:
                row["scale"] = hint
            percent = factor_hint(p, number)
            if percent:
                row["percent"] = percent
            rejected.append(row)
    return out, rejected


#: The tag of a calendar date held as a value. A date is
#: ``{"kind": "date", "value": "<ISO-8601 day>"}``: text under a tag, with no
#: number in it. Every reader of numbers here (``_number``, ``figure_value``,
#: the sheet's own) returns None for it, so a date is never read as a figure
#: by any consumer; it is refused where it meets a numeric input.
DATE_KIND = "date"


def iso_day(text: Any) -> Optional[str]:
    """``text`` when it is one calendar day written in full ISO form
    ("2041-03-10"), else None. A number, a compact form ("20410310"), a day
    that does not exist and any other text are not a date."""
    from datetime import date

    if not isinstance(text, str):
        return None
    written = text.strip()
    try:
        parsed = date.fromisoformat(written)
    except ValueError:
        _log.debug("iso_day: %.40r is not a calendar day", text)
        return None
    return written if parsed.isoformat() == written else None


def date_value(value: Any) -> Optional[Dict[str, str]]:
    """The tagged date ``value`` is -- a tagged date, or a day written in
    ISO text -- else None. There is no reading of a number as a date."""
    if isinstance(value, dict):
        if value.get("kind") != DATE_KIND:
            return None
        value = value.get("value")
    day = iso_day(value)
    return {"kind": DATE_KIND, "value": day} if day else None


def tagged_value(value: Any) -> Optional[Tuple[str, Any]]:
    """``(kind, value)`` when ``value`` is a held value under its tag -- a
    date, a text or a yes/no, each of the shape its kind names -- else None.
    None of them is a number, whatever the value under the tag looks like
    (a text "0042" is a text)."""
    if not isinstance(value, dict) or set(value) != {"kind", "value"}:
        return None
    kind, held = value["kind"], value["value"]
    if kind == DATE_KIND:
        day = iso_day(held)
        return (kind, day) if day else None
    if (kind == "text" and isinstance(held, str)) or (kind == "flag" and isinstance(held, bool)):
        return kind, held
    return None


def dates_as_text(values: Dict[str, Any]) -> Dict[str, Any]:
    """``values`` with every tagged date as its ISO text, for a caller that
    reads its inputs as written text. The text is still no number."""
    out = dict(values)
    for key, value in values.items():
        tagged = date_value(value) if isinstance(value, dict) else None
        if tagged is not None:
            out[key] = tagged["value"]
    return out


def result_kind(value: Any) -> str:
    """What one output of a formula is, as a step holds it: ``number``,
    ``date``, ``flag``, ``text``, or ``table`` (a list or an object: a
    breakdown, never one value). "" for nothing at all (None, blank text)
    and for a number that is not finite."""
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, (int, float)):
        return "number" if _number(value) is not None else ""
    if isinstance(value, str):
        if iso_day(value):
            return DATE_KIND
        return "text" if value.strip() else ""
    if isinstance(value, (list, tuple, dict)):
        return "table"
    return ""


def named_result(spec: Any, result: Any) -> Any:
    """A formula's return as named outputs. A record (a dataclass) is its
    fields; a bare value is the formula's only declared output, or ``value``
    when it declares several or none, as the direct calculator names it.
    A dict is returned as it is."""
    import dataclasses

    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return dataclasses.asdict(result)
    if isinstance(result, dict) or result is None:
        return result
    names = [k for k in spec.outputs if not k.endswith("_unit")]
    return {(names[0] if len(names) == 1 else "value"): result}


#: The kinds of result a step holds as one value.
HELD_KINDS = ("number", DATE_KIND, "flag", "text")


@dataclass(frozen=True)
class Accepted:
    """One input as the formula receives it, with the unit it is held in
    ("" for an input that carries none: an option, a flag, a date)."""
    value: Any
    unit: str = ""


@dataclass(frozen=True)
class Refused:
    """One input the formula does not run on: the reason by its code and the
    whole refusal row (label, declared unit, the value as written, range)."""
    reason: str
    row: Dict[str, Any]


@dataclass(frozen=True)
class Inputs:
    """What ``normalise_inputs`` returns: every supplied input either
    ``Accepted`` or ``Refused``, and the unit conversions made. Never a bare
    number: a caller reads ``values()`` to run and ``refusals()`` to refuse."""
    held: Dict[str, Any]
    conversions: Tuple[Dict[str, Any], ...] = ()

    def values(self) -> Dict[str, Any]:
        """Every supplied input as the formula would receive it. A refused
        value stays as it was written, so it is not also reported missing."""
        return {k: (h.value if isinstance(h, Accepted) else h.row.get("supplied"))
                for k, h in self.held.items()}

    def refusals(self) -> List[Dict[str, Any]]:
        return [{k: v for k, v in h.row.items() if k != "supplied"}
                for h in self.held.values() if isinstance(h, Refused)]


def _carried_units(params: Dict[str, ParamSpec], values: Dict[str, Any]) -> Dict[str, Any]:
    """A figure written with its unit, given to an input that is a bare
    number with its unit declared beside it (``<input>_unit``): the number
    goes to the input and the unit it was written with goes beside it. The
    written unit is the figure's own, so it stands over one typed beside it."""
    out = dict(values)
    for key, value in values.items():
        beside = unit_beside(params, key)
        parsed = value_and_unit(value) if beside else None
        if parsed is not None:
            out[key], out[beside] = parsed
    return out


def unit_beside(params: Dict[str, ParamSpec], key: str) -> str:
    """The input that holds ``key``'s unit beside it (``<key>_unit``), when
    ``key`` is declared a bare number and that input is declared; else "".
    An input declared in a unit of its own is converted into that unit, and
    one that names its unit's input itself (``unit_from``) is read by that
    rule; neither is this."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    p, beside = params.get(key), f"{key}_unit"
    if p is None or p.kind not in ("number", "integer") or p.unit_from or beside not in params:
        return ""
    declared = parse_unit(p.unit)
    return beside if declared is not None and declared.dimension in _DIMENSIONLESS else ""


def _rates_of_a_stated_count(params: Dict[str, ParamSpec], values: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """A figure written per a measure ("4,300 AED/m") given to an input
    declared without that measure (a price), when the same call states its
    count in exactly that measure ("850 m"): the figure is the rate of
    that count, so it is taken in the unit above the line and the reading is
    recorded. Per any other measure than the count's (per m2 against a count
    in m), per a measure when no count states one, or when two counts could
    be meant, nothing is read here and the unit check refuses it whole: the
    measure under the line is never dropped."""
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate, parse_unit

    counts = []
    for key, value in values.items():
        p = params.get(key)
        declared = parse_unit(p.unit) if p is not None and p.kind in ("number", "integer") else None
        parsed = value_and_unit(value) if declared is not None and declared.dimension == "count" else None
        unit = parse_unit(parsed[1]) if parsed else None
        if unit is not None and unit.dimension in _COUNTABLE_MEASURES and not unit.needs:
            counts.append((key, unit))
    out = dict(values)
    readings: List[Dict[str, Any]] = []
    if len(counts) != 1:
        return out, readings
    count_key, count_unit = counts[0]
    for key, value in values.items():
        p = params.get(key)
        if p is None or key == count_key or p.kind not in ("number", "integer"):
            continue
        declared, parsed = parse_unit(p.unit), value_and_unit(value)
        if declared is None or parsed is None or "/" in declared.dimension:
            continue
        number, unit = parsed
        above, slash, below = normalise_rate(unit).partition("/")
        per, top = parse_unit(below) if slash and "/" not in below else None, parse_unit(above)
        if (per is None or top is None or top.dimension != declared.dimension
                or per.dimension != count_unit.dimension or per.scale != count_unit.scale or per.needs):
            continue
        out[key] = {"value": number, "unit": above.strip()}
        readings.append({"parameter": key, "value_in": number, "from_unit": unit,
                         "to_unit": above.strip(), "value_out": number,
                         "note": f"a rate of the {params[count_key].label or count_key}, stated in {below.strip()}"})
    return out, readings


def _counts_in_a_named_unit(params: Dict[str, ParamSpec], values: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """A count written with a unit ("30 days") when another input of the
    same call names that very unit as text (a period unit of "day"): the
    call itself says what the count is a count of, so the number stands.
    A count written in any other unit than the one named is left for the
    unit check, which refuses it."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    named = [unit for key, value in values.items()
             if isinstance(value, str) and key in params and params[key].kind == "text"
             and (unit := parse_unit(value)) is not None]
    out = dict(values)
    readings: List[Dict[str, Any]] = []
    for key, value in values.items():
        p = params.get(key)
        declared = parse_unit(p.unit) if p is not None and p.kind in ("number", "integer") else None
        parsed = value_and_unit(value) if declared is not None and declared.dimension == "count" else None
        unit = parse_unit(parsed[1]) if parsed else None
        if unit is None or unit.dimension == "count" or unit.dimension in _COUNTABLE_MEASURES:
            continue
        if any(n.dimension == unit.dimension and n.scale == unit.scale and n.offset == unit.offset
               for n in named):
            out[key] = parsed[0]
            readings.append({"parameter": key, "value_in": parsed[0], "from_unit": parsed[1],
                             "to_unit": parsed[1], "value_out": parsed[0],
                             "note": "a count of the unit the call names"})
    return out, readings


def _figures_written_as_text(params: Dict[str, ParamSpec], values: Dict[str, Any]) -> Dict[str, Any]:
    """A bare figure written as text ("0.25", "1,250") for a numeric input,
    as its number: one reading for every caller, so a figure typed in
    quotes is the same figure. Text that is not a figure stays as written
    and is refused by the type check."""
    def read(value: Any) -> Any:
        # Only a figure written whole in the registry's own number grammar
        # (its thousands in threes): "12,5" is not one and stays text.
        if isinstance(value, str) and _WHOLE_FIGURE_RE.match(value):
            number = figure_value(value)
            return value if number is None else number
        return value

    out = dict(values)
    for key, value in values.items():
        p = params.get(key)
        if p is None or p.kind not in NUMERIC_KINDS:
            continue
        if p.kind == "series" and isinstance(value, (list, tuple)):
            out[key] = [read(v) for v in value]
        else:
            out[key] = read(value)
    return out


_WHOLE_FIGURE_RE = re.compile(rf"^\s*{SIGNED_NUMBER}\s*$")


def wrong_convention(name: str, key: str, value: Any) -> Dict[str, Any]:
    """The refusal row for ``key``, an input name in a convention formula
    ``name`` does not take: the formula's own message names the right form."""
    spec = get(name)
    message = spec.refuses.get(key, "") if spec is not None else ""
    return {"parameter": key, "label": key.replace("_", " "), "unit": "", "value": value,
            "reason": "wrong_convention", "lo": None, "hi": None, "kind": "",
            "above_lo": False, "message": message, "supplied": value}


def normalise_inputs(name: str, values: Dict[str, Any],
                     context: Optional[Dict[str, Any]] = None,
                     after_units: Any = None) -> Inputs:
    """The one reading of a formula's supplied inputs, for every caller (the
    calculator called directly and a working-sheet step): each value comes
    back ``Accepted`` -- in the input's declared unit, held to its type and
    range -- or ``Refused`` with the reason. In order:

    * a tagged date becomes its ISO text for an input that takes text, and
      is refused for an input that takes a number;
    * a figure written with its unit, for a bare number whose unit is
      declared beside it, is split into the two;
    * a rate written per the measure the call's count is stated in is read
      as that count's rate;
    * every written unit is converted to the declared one or refused
      (``convert_written_units``);
    * every value is held to its declared type and range (``check_inputs``).

    ``after_units`` is a caller's own reading between the last two (the
    direct calculator reads the user's words there); it is given the values
    and the conversions and returns the values."""
    spec = get(name)
    if spec is None:
        return Inputs({k: Accepted(v) for k, v in values.items()})
    params = parameters(spec)
    work: Dict[str, Any] = {}
    refused: Dict[str, Refused] = {}
    for key, value in values.items():
        if key in spec.refuses:
            refused[key] = Refused("wrong_convention", wrong_convention(name, key, value))
            continue
        tagged = tagged_value(value)
        p = params.get(key)
        if tagged is None:
            work[key] = value
        elif p is not None and p.kind in NUMERIC_KINDS:
            # A date, a text or a yes/no has no number in it: refused here,
            # at the one boundary, whatever the value under the tag looks like.
            refused[key] = Refused("not_a_number", {**_rejection(p, tagged[1], "not_a_number"),
                                                    "supplied": value})
        else:
            work[key] = tagged[1]
    work = _carried_units(params, work)
    work, readings = _rates_of_a_stated_count(params, work)
    work, named = _counts_in_a_named_unit(params, work)
    work, conversions, unit_rejected = convert_written_units(name, work, context)
    conversions = readings + named + conversions
    work = _figures_written_as_text(params, work)
    if after_units is not None:
        work = after_units(work, conversions)
    work, rejected = check_inputs(name, work)
    for row in unit_rejected + rejected:
        key = row["parameter"]
        if key not in refused:
            refused[key] = Refused(str(row.get("reason") or ""), {**row, "supplied": work.get(key)})
    held: Dict[str, Any] = {}
    for key, value in work.items():
        p = params.get(key)
        beside = work.get(f"{key}_unit") if f"{key}_unit" in params else None
        unit = (str(beside).strip() if isinstance(beside, str) and beside.strip()
                else (p.unit if p is not None and p.kind in NUMERIC_KINDS and p.unit != "-" else ""))
        held[key] = refused.get(key) or Accepted(value, unit)
    for key, refusal in refused.items():
        held.setdefault(key, refusal)  # refused before any reading: never read further
    return Inputs(held, tuple(conversions))


#: Kinds a tool parameter may declare.
TOOL_KINDS =NUMERIC_KINDS + ("text", "boolean", "list", "object")


def _param_gaps(where: str, kind: str, p: Any, required: Optional[bool]) -> List[str]:
    gaps = []
    if not (p.label or "").strip():
        gaps.append(f"{where}:label")
    if not kind:
        gaps.append(f"{where}:type")
    if required is None:
        gaps.append(f"{where}:required")
    if kind in NUMERIC_KINDS:
        # An input whose unit is its sibling input's value declares it there.
        if (not p.unit or p.unit == "-") and not getattr(p, "unit_from", ""):
            gaps.append(f"{where}:unit" + (" (a pure number is a count or a ratio)" if p.unit == "-" else ""))
        if p.lo is None or p.hi is None:
            gaps.append(f"{where}:range")
    return gaps


def schema_gaps() -> List[str]:
    """Every field a registry entry is still missing, as
    ``formula:<name>.<param>:<field>`` / ``tool:<name>[.<param>]:<field>``.
    A dimensionless numeric input declares its unit as ``ratio`` or ``count``,
    never ``-``."""
    from app.agents.core import tool_registry

    gaps: List[str] = []
    for spec in all_specs():
        if not spec.display_name.strip():
            gaps.append(f"formula:{spec.name}:display_name")
        for key, p in parameters(spec).items():
            gaps += _param_gaps(f"formula:{spec.name}.{key}", p.kind, p, p.required)
    tool_registry.load()
    for name, t in sorted(tool_registry._TOOLS.items()):
        if not t.display_name.strip():
            gaps.append(f"tool:{name}:display_name")
        if t.params is None:
            gaps.append(f"tool:{name}:params")
            continue
        for key, p in t.params.items():
            kind = p.kind if p.kind in TOOL_KINDS else ""
            gaps += _param_gaps(f"tool:{name}.{key}", kind, p, p.required)
    return sorted(gaps)


def _key_form(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


#: Magnitude words a figure may carry. The bare letter "m" is not one: it is
#: a metre.
_MAGNITUDE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "mio": 1e6,
              "billion": 1e9, "bn": 1e9}
_MAGNITUDE_RE = re.compile(
    r"^(?P<pre>\s*(?:[A-Za-z]{3}|[$€£¥])?\s*)(?P<num>" + SIGNED_NUMBER + r")\s*"
    r"(?P<mag>" + "|".join(sorted(_MAGNITUDE, key=len, reverse=True)) + r")\b(?P<post>.*)$",
    re.IGNORECASE)


def _with_magnitude(value: Any) -> Any:
    """"2 million" -> 2000000; "SAR 1.5 bn" -> "SAR 1500000000". Anything else unchanged."""
    if not isinstance(value, str):
        return value
    m = _MAGNITUDE_RE.match(value)
    if not m:
        return value
    number = scaled_figure(m.group("num"), _MAGNITUDE[m.group("mag").lower()])
    if number is None:
        # No finite figure ("1e400 million"), or a product a float cannot
        # show digit for digit once scaled: left as written, so it is read
        # or refused as written.
        return value
    shown = int(number) if number.is_integer() else number
    pre, post = m.group("pre").strip(), m.group("post").strip()
    return shown if not pre and not post else " ".join(x for x in (pre, str(shown), post) if x)


def unapplied_magnitude(value: Any) -> bool:
    """True for text whose magnitude word ``_with_magnitude`` leaves on its
    figure because the product cannot be shown ("1e305 billion",
    "SAR 9007199254740993 thousand"): a reader that took the figure and
    dropped the word would read a size the user did not write, so every
    reader refuses it instead. Whether the word was left is decided by
    ``scaled_figure``, the same call that applies it, so the two cannot
    disagree: a word it can apply ("3 k"), or the same letters read as a
    unit ("32 mn" on a force), is not left unapplied."""
    if not isinstance(value, str):
        return False
    m = _MAGNITUDE_RE.match(value)
    return m is not None and scaled_figure(m.group("num"), _MAGNITUDE[m.group("mag").lower()]) is None


def bind_declared(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Arguments bound by the formula's own declarations, the same way for
    every formula: a key that names one input by its name, its declared label,
    the label's initials ("PV" for "planned value") or its name in words
    (case, spaces and separators ignored) is moved onto
    that input, and a figure written with a magnitude word is expanded. An
    input already given, or a key that could name two inputs, is left alone."""
    spec = get(name or "")
    if spec is None or not isinstance(params, dict):
        return params
    from app.lib.source_labels import parameter_words

    forms: Dict[str, List[str]] = {}
    for key, p in spec.params.items():
        words = re.findall(r"[A-Za-z]+", p.label or "")
        initials = "".join(w[0] for w in words) if len(words) >= 2 else ""
        for form in {_key_form(key), _key_form(p.label), _key_form(parameter_words(key, p.unit)),
                     _key_form(initials)}:
            if form:
                forms.setdefault(form, []).append(key)
    out = dict(params)
    for given in list(params):
        if given in spec.params:
            continue
        # A one-character key is a symbol (E, I, w): the symbol binder owns
        # it, unit conversion included.
        if len(_key_form(given)) < 2:
            continue
        targets = sorted(set(forms.get(_key_form(given), [])))
        if len(targets) == 1 and targets[0] not in out:
            out[targets[0]] = out.pop(given)
    # A magnitude word scales an amount with no physical unit (money, a
    # count, a ratio); after an engineering figure "MN" is a meganewton.
    for key, p in spec.params.items():
        if key in out and _norm_unit(p.unit) in _AMOUNT_UNITS:
            out[key] = _with_magnitude(out[key])
    return out


_AMOUNT_UNITS = frozenset({"", "-", "currency", "count", "ratio", "factor", "no", "nr"})


def _norm_unit(unit: str) -> str:
    return (unit or "").strip().lower()


# ---------------------------------------------------------------------------
# Certified means verified (KS-1).
#
# A formula is *certified* only when BOTH hold:
#   * it declares the published standard it implements (``standard=`` on
#     ``@formula``), and
#   * it has at least one hand-value case -- inputs, the expected outputs
#     worked by hand from that standard, and the working -- and the kernel
#     reproduces every one of its cases right now.
# Nothing sets "certified" by hand: it is derived here from the declaration
# and the kernel's own output on the hand cases, so a kernel that drifts from
# its hand value loses the label on the next run.
#
# Hand-value cases are verification data, not product data: they live in
# tests/hand_values/*.json (override with FORMULA_HAND_VALUES_DIR), one list of
# cases per file:
#   [{"formula": "<registered name>", "inputs": {...},
#     "expect": {"<output key>": <value>, ...}, "rel_tol": 0.001,
#     "working": "<the hand working, step by step>"}]
# A missing or unreadable directory certifies nothing (fail closed).
# ---------------------------------------------------------------------------

#: Relative tolerance a hand case is checked to unless it states its own.
HAND_VALUE_REL_TOL = 1e-3


def hand_values_dir() -> _Path:
    """Where the hand-value cases are read from."""
    override = (_os.getenv("FORMULA_HAND_VALUES_DIR") or "").strip()
    if override:
        return _Path(override)
    return _Path(__file__).resolve().parents[2] / "tests" / "hand_values"


def _case_problem(row: Any) -> str:
    """The first field a hand case is missing ("" when it is well formed)."""
    if not isinstance(row, dict):
        return "not_an_object"
    if not str(row.get("formula") or "").strip():
        return "formula"
    if not isinstance(row.get("inputs"), dict):
        return "inputs"
    if not isinstance(row.get("expect"), dict) or not row["expect"]:
        return "expect"
    if not str(row.get("working") or "").strip():
        return "working"
    return ""


@_lru_cache(maxsize=8)
def _load_hand_values(directory: str) -> Tuple[Tuple[Dict[str, Any], ...], Tuple[str, ...]]:
    """(cases, problems) from every ``*.json`` file in ``directory``. Each case
    carries the file and position it came from."""
    cases: List[Dict[str, Any]] = []
    problems: List[str] = []
    root = _Path(directory)
    if not root.is_dir():
        return (), ("hand_value_dir:missing",)
    for path in sorted(root.glob("*.json")):
        try:
            rows = _json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"hand_value:{path.name}:unreadable:{type(exc).__name__}")
            continue
        if not isinstance(rows, list):
            problems.append(f"hand_value:{path.name}:not_a_list")
            continue
        for i, row in enumerate(rows):
            problem = _case_problem(row)
            if problem:
                problems.append(f"hand_value:{path.name}[{i}]:{problem}")
                continue
            cases.append({**row, "_file": path.name, "_index": i})
    return tuple(cases), tuple(problems)


def clear_hand_value_cache() -> None:
    """Forget loaded cases and verdicts (a test that writes a directory)."""
    _load_hand_values.cache_clear()
    _verdict.cache_clear()


def hand_value_cases(name: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every well-formed hand case, or only those for formula ``name``."""
    cases, _problems = _load_hand_values(str(hand_values_dir()))
    return [c for c in cases if name is None or c["formula"] == name]


def _output(result: Any, key: str) -> Any:
    if isinstance(result, dict):
        if key in result:
            return result[key]
        inner = result.get("result")
        if isinstance(inner, dict) and key in inner:
            return inner[key]
    return None


def _matches(actual: Any, expected: Any, rel_tol: float) -> bool:
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=rel_tol, abs_tol=1e-9)


def _case_tolerance(case: Dict[str, Any]) -> float:
    tol = case.get("rel_tol")
    if isinstance(tol, (int, float)) and not isinstance(tol, bool) and tol > 0:
        return float(tol)
    return HAND_VALUE_REL_TOL


def hand_value_failures(name: str) -> List[str]:
    """Why the kernel of ``name`` does not reproduce its hand cases (empty when
    every case is reproduced, or when there is no case -- see
    :func:`verified_by_hand`)."""
    spec = get(name)
    failures: List[str] = []
    for case in hand_value_cases(name):
        where = f"{case['_file']}[{case['_index']}]"
        if spec is None:
            failures.append(f"{where}: no registered formula {name!r}")
            continue
        try:
            result = spec.fn(**case["inputs"])
        except Exception as exc:  # noqa: BLE001 -- a raising kernel is a failed case, said so
            failures.append(f"{where}: kernel raised {type(exc).__name__}: {exc}")
            continue
        tol = _case_tolerance(case)
        for key, expected in case["expect"].items():
            actual = _output(result, key)
            if not _matches(actual, expected, tol):
                failures.append(f"{where}: {key} = {actual!r}, hand value {expected!r}")
    return failures


@_lru_cache(maxsize=512)
def _verdict(directory: str, name: str) -> bool:
    return bool(hand_value_cases(name)) and not hand_value_failures(name)


def verified_by_hand(name: str) -> bool:
    """True when ``name`` has at least one hand case and its kernel reproduces
    every one of them."""
    return _verdict(str(hand_values_dir()), str(name or ""))


def certified(name: str) -> bool:
    """Derived, never declared: a registered formula that states its standard
    AND reproduces its hand values."""
    spec = get(str(name or ""))
    return bool(spec is not None and spec.standard and verified_by_hand(spec.name))


def certification_gaps() -> List[str]:
    """The registry check for "certified means verified":

    * ``formula:<name>:standard_or_hand_value`` -- declares neither a standard
      nor a hand case;
    * ``formula:<name>:hand_value_mismatch`` -- a hand case the kernel does not
      reproduce (never acceptable, whatever else the formula declares);
    * ``hand_value:<file>...`` -- a malformed case, or one naming no
      registered formula.
    """
    cases, problems = _load_hand_values(str(hand_values_dir()))
    gaps: List[str] = list(problems)
    names = {spec.name for spec in all_specs()}
    for case in cases:
        if case["formula"] not in names:
            gaps.append(f"hand_value:{case['_file']}[{case['_index']}]:unknown_formula")
    for spec in all_specs():
        has_cases = bool(hand_value_cases(spec.name))
        if not spec.standard and not has_cases:
            gaps.append(f"formula:{spec.name}:standard_or_hand_value")
        if has_cases and hand_value_failures(spec.name):
            gaps.append(f"formula:{spec.name}:hand_value_mismatch")
    return sorted(gaps)
