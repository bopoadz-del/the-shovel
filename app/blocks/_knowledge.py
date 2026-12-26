"""Construction Knowledge Base loader and evaluator.

A utility module (not a UniversalBlock) that exposes the construction
knowledge base shipped at ``app/knowledge/construction_kb.json``.

Two entry kinds:

* ``formula`` entries carry a sympy-parseable ``expression``; call
  :func:`evaluate` with the formula's variables to get a numeric result
  tagged with provenance and credibility.
* ``workflow`` entries carry a list of guarded ``transitions`` between
  named ``states``; call :func:`validate_transition` to check whether
  a proposed transition is allowed given the current ``context``.

Workflow guards are author-controlled JSON strings but are still
SECURITY-SENSITIVE: they are evaluated with :func:`_safe_guard_eval`,
an AST allowlist walker that refuses anything beyond attribute /
subscript access on ``context``, comparisons, boolean ops, unary ops,
and literal constants. ``ast.Call``, ``ast.Lambda``, imports, names
other than ``context``, and every other node type are rejected.

The KB JSON is loaded once and cached by mtime in the same style as
``app/core/usage_tracker._load_pricing``: the operator can edit the
file without a restart and the next call picks up the change.
"""
from __future__ import annotations

import ast
import json
import logging
import math
import sys
import numbers
import os
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

_LOG = logging.getLogger(__name__)

# sympy is imported lazily in evaluate() — it costs ~1.0s at BOOT and only
# `formula` entries need it, so a service that never evaluates a formula should
# not pay for it. Same pattern as app/blocks/sympy_reasoning.py:22.


_KB_PATH = os.path.join(
    os.path.dirname(__file__), "..", "knowledge", "construction_kb.json"
)
_KB_OVERRIDE_ENV = "CONSTRUCTION_KB_FILE"

#: What a formula line may call, and the one constant it may name.
_FORMULA_FUNCTIONS = frozenset({"Abs", "Max", "Min", "ceiling", "exp", "floor", "log", "sqrt"})
_FORMULA_CONSTANTS = frozenset({"pi"})
_FORMULA_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
                  ast.Pow, ast.UAdd, ast.USub, ast.Load)


def _line_refusal(text: Any, declared: Iterable[str]) -> Optional[str]:
    """Why a formula line is not taken, or None. It may hold numbers, the
    names in ``declared`` and :data:`_FORMULA_FUNCTIONS`, whoever wrote it: a
    name the entry does not declare is an input no check covers. Read as a
    syntax tree, never run."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (AttributeError, SyntaxError, ValueError, RecursionError, MemoryError):    # the last two: nested too deep
        return f"the formula {str(text)[:200]!r} cannot be read"
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    names = set(declared)
    values = names | _FORMULA_CONSTANTS
    functions = _FORMULA_FUNCTIONS - names
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in (functions if id(node) in called else values):
                return f"the formula {text!r} names {node.id}, which the entry does not declare"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                return f"the formula {text!r} calls something other than a listed function"
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                return f"the formula {text!r} holds a value that is not a number"
        elif not isinstance(node, _FORMULA_NODES):
            return f"the formula {text!r} may hold only numbers, declared variables and arithmetic"
    return None


def _entry_refusal(entry: Any) -> Optional[str]:
    """Why an entry is refused when the file is read, or None: one of its
    formula lines (the expression, a variable's ``at_most`` bounds) is not
    taken by :func:`_line_refusal`."""
    if not isinstance(entry, dict):
        return "it is not an object"
    variables = entry.get("variables") or {}
    if not isinstance(variables, dict):
        return "its variables are not an object"
    lines = [entry["expression"]] if entry.get("type") == "formula" and entry.get("expression") else []
    for name, spec in variables.items():
        bounds = (spec.get("at_most") or []) if isinstance(spec, dict) else []
        if not isinstance(bounds, list):
            return f"the at_most of {name} is not a list"
        lines.extend(bounds)
    return next(filter(None, (_line_refusal(line, variables) for line in lines)), None)


def _taken(entries: Any) -> List[Dict[str, Any]]:
    """The entries of a knowledge file that are served; each one refused is
    named in the log."""
    kept = []
    for entry in entries or []:
        refusal = _entry_refusal(entry)
        if refusal:
            name = entry.get("id") if isinstance(entry, dict) else entry
            _LOG.error("knowledge entry %r refused: %s", name, refusal)
        else:
            kept.append(entry)
    return kept


_LOCK = threading.RLock()
_KB_CACHE: Optional[Dict[str, Any]] = None
# What the cached dict was read from: the file's resolved path and its stat
# identity (mtime in ns, size, inode). An mtime alone is not an identity: two
# files share one, and a rewrite inside the clock's resolution keeps it.
_KB_KEY: Optional[Tuple[str, int, int, int]] = None


def _kb_path() -> str:
    return os.getenv(_KB_OVERRIDE_ENV) or _KB_PATH


def _load_kb() -> Dict[str, Any]:
    """Reload the KB JSON when the file it names is not the one cached.

    Returns the parsed top-level dict (``schema_version``, ``kb_version``,
    ``entries``). On error returns an empty-but-structured dict so callers
    never crash; a failed read keeps the last good copy of the SAME file,
    never another file's entries.
    """
    global _KB_CACHE, _KB_KEY
    path = os.path.realpath(_kb_path())
    try:
        st = os.stat(path)
    except OSError:
        return {"schema_version": "0", "kb_version": "missing", "entries": []}
    key = (path, st.st_mtime_ns, st.st_size, st.st_ino)
    with _LOCK:
        if _KB_CACHE is not None and key == _KB_KEY:
            return _KB_CACHE
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "entries" not in data:
                data = {"schema_version": "0", "kb_version": "invalid", "entries": []}
            data["entries"] = _taken(data["entries"])
            _KB_CACHE = data
            _KB_KEY = key
        except (OSError, ValueError):
            same_file = _KB_KEY is not None and _KB_KEY[0] == path
            if not (same_file and _KB_CACHE is not None):
                return {"schema_version": "0", "kb_version": "error", "entries": []}
        return _KB_CACHE


def kb_identity() -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    """The identity of the KB file a read would use now: its resolved path
    and stat (mtime in ns, size, inode); a missing file has no stat. It
    changes exactly when ``_load_kb`` would read a different copy."""
    path = os.path.realpath(_kb_path())
    try:
        st = os.stat(path)
    except OSError:
        return (path, None, None, None)
    return (path, st.st_mtime_ns, st.st_size, st.st_ino)


def load_knowledge(domain: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return entries; filter by domain (in applicability.applies_to) if given."""
    entries = list(_load_kb().get("entries", []))
    if domain is None:
        return entries
    return [
        e
        for e in entries
        if domain in (e.get("applicability", {}).get("applies_to") or [])
    ]


def shipped_entry(rule_id: str) -> Optional[Dict[str, Any]]:
    """Entry by id from the knowledge base shipped with the code, ignoring
    the ``CONSTRUCTION_KB_FILE`` override. Calculator constants that the
    knowledge base states read it here, so swapping the served file never
    changes what a calculator computes. An unreadable shipped file raises
    ``LookupError``: there is no empty knowledge base to fall back on."""
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise LookupError(f"shipped knowledge base is unreadable: {exc}") from exc
    for entry in (data.get("entries") or []) if isinstance(data, dict) else []:
        if isinstance(entry, dict) and entry.get("id") == rule_id:
            return entry
    return None


def get_rule(rule_id: str) -> Optional[Dict[str, Any]]:
    """Return entry by id, or None."""
    for entry in _load_kb().get("entries", []):
        if entry.get("id") == rule_id:
            return entry
    return None


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set:
    return set(_TOKEN_RE.findall((text or "").lower()))


def search_knowledge(
    query: str, top_k: int = 5, domain: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Free-text retrieval over the KB: rank entries by token overlap between
    the query and each entry's id + title + statement, return the top-K.

    Lightweight + dependency-free (no vector index needed) so the construction
    blocks can map a natural-language question to the relevant rule(s). Empty /
    no-match query returns []. ``domain`` restricts to one applies_to namespace.
    """
    qt = _tokens(query)
    if not qt:
        return []
    scored: List[tuple] = []
    for e in load_knowledge(domain):
        hay = (
            _tokens((e.get("id") or "").replace(".", " "))
            | _tokens(e.get("title"))
            | _tokens(e.get("statement"))
        )
        score = len(qt & hay)
        if score:
            # secondary key: id-token hits weigh a touch more (title relevance)
            id_hits = len(qt & _tokens((e.get("id") or "").replace(".", " ")))
            scored.append((score + 0.5 * id_hits, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:top_k]]


def _build_warnings(entry: Dict[str, Any]) -> List[str]:
    """Standard warning list applied to every evaluator response.

    Entries at credibility tier 3 or below (site-experience priors or
    unverified) surface a "verify against your project spec or applicable
    standards" reminder. Entries flagged as region- or project-specific
    in the applicability block surface the same reminder so a prior
    sourced from one project is never silently applied to another.
    """
    warnings: List[str] = []
    tier = entry.get("credibility_tier")
    applic = entry.get("applicability", {}) or {}
    region = applic.get("region_specific")
    project = applic.get("project_specific")
    if isinstance(tier, int) and tier <= 3:
        warnings.append(
            f"credibility tier {tier}; verify against your project spec or applicable standards"
        )
    if region:
        warnings.append(
            f"region_specific={region}; verify against your project spec or applicable standards"
        )
    if project:
        warnings.append(
            f"project_specific={project}; verify against your project spec or applicable standards"
        )
    return warnings


def match_fields(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The fields of an entry a search match carries, as it carries them.
    The one statement of what a call returns OF an entry: the advisor block
    returns exactly these (plus the warnings) for each match, and whoever
    describes an entry (the catalogue) reads them here, so an entry never
    names a part a call does not hand back."""
    return {
        "id": entry.get("id"),
        "type": entry.get("type"),
        "title": entry.get("title"),
        "statement": entry.get("statement"),
        "domain": entry.get("domain"),
        "expression": entry.get("expression"),
        "thresholds": entry.get("thresholds"),
        "provenance": entry.get("provenance", {}),
        "credibility_tier": entry.get("credibility_tier"),
    }


def evaluation_refusal(entry: Dict[str, Any]) -> Optional[str]:
    """Why :func:`evaluate` does not compute this entry, or ``None`` when it
    does. The one statement of what is evaluable: ``evaluate`` raises it,
    and whoever describes an entry (the catalogue) reads it, so an entry is
    never offered values and a result the evaluation then refuses."""
    kind = entry.get("type")
    if kind == "workflow":
        return "use validate_transition for workflows"
    if kind != "formula":
        return f"evaluate() only supports type=formula (got {kind!r})"
    if not entry.get("expression"):
        return f"entry {entry.get('id')!r} has no expression"
    return None


_PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _as_number(value: Any) -> Optional[float]:
    """The value as a finite number when it is one (a real number, or text
    that is a plain number such as "4.45"), else None. None for a bool, for
    text that is not a plain number ("1,000", "320 t/h"), and for a figure
    with no finite size (nan, inf, a whole number past what a float holds):
    the caller refuses such a value by name (owner's policy 12 Dec, P6)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        number: Any = value
    elif isinstance(value, str) and _PLAIN_NUMBER.fullmatch(value.strip()):
        number = value.strip()
    else:
        return None
    if isinstance(number, numbers.Rational) and abs(number) > sys.float_info.max:
        return None  # a whole number past what a float holds has no finite size
    figure = float(number)
    return figure if math.isfinite(figure) else None


def _shown(value: float) -> str:
    """A figure in a refusal, written in full (to 9 decimals, so 0.96 x 100
    reads 96, not 96.00000000000001)."""
    from app.lib.formula_registry import written_in_full

    return written_in_full(round(value, 9))


def _not_a_number_words(value: Any) -> str:
    """How a value that is not a number is named in its refusal: text as the
    user wrote it, in quotes; a number with no finite size in the formula
    lines' own words; anything else by its kind."""
    if isinstance(value, str):
        return f"\u201c{value}\u201d"
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return "a value with no finite size"
    if value is None:
        return "an empty value"
    return f"a {type(value).__name__}"


def _formula(text: str, declared: Iterable[str], **how: Any) -> Any:
    """A formula line as a sympy expression. ``sympify`` runs the text it is
    given as Python, so the line is held to numbers, the entry's declared
    variables and the listed functions first (:func:`_line_refusal`)."""
    import sympy

    symbols = {name: sympy.Symbol(name) for name in declared}
    refusal = _line_refusal(text, symbols)
    if refusal:
        raise ValueError(refusal)
    return sympy.sympify(text.strip(), locals=symbols, **how)


def _bound_by_others(entry: Dict[str, Any], values: Dict[str, Any]) -> Optional[str]:
    """Why a supplied value is refused by a bound that other inputs set, or
    None. A variable may declare ``at_most``: expressions in the entry's
    other variables that it can never exceed (a loose density is never above
    the compacted density of the same material, so a swelling factor is never
    under 1). A bound is checked only when every input it reads is given as
    a number; the refusal names the variable, the bound and both figures."""
    import sympy

    variables = entry.get("variables") or {}
    for name, spec in variables.items():
        v = _as_number(values.get(name))
        bounds = spec.get("at_most") if isinstance(spec, dict) else None
        if v is None or not bounds:
            continue
        form = f": {spec['form']}" if spec.get("form") else ""
        for bound in bounds:
            expr = _formula(bound, variables)
            given = {str(s): values.get(str(s)) for s in expr.free_symbols}
            if any(_as_number(x) is None for x in given.values()):
                continue
            # Worked out from the figures exactly as given, the same figures
            # the result is worked from, so the refusal shows the very bound
            # the figure breaks and a figure at its bound is taken.
            limit = expr.subs({sympy.Symbol(k): _exact_figure(x) for k, x in given.items()})
            typed = _exact_figure(values.get(name))
            if typed > limit:
                return (f"{name} must be at most {bound} (given {name} {_exact_shown(typed)}, "
                        f"{bound} {_exact_shown(limit)}){form}")
    return None


# A figure is read exactly up to 400 digits (and an exponent of 400 either
# way); past that it is read at float precision. 400 digits fit in 1329 bits.
_MAX_FIGURE_DIGITS = 400
_MAX_FIGURE_BITS = 1329


def _lost_at_float_precision(value: Any) -> bool:
    """True for a figure that is not 0 but reads as 0 at float precision: text
    or a fraction so small (past 400 decimal places, or a fraction past 400
    digits) that reading it as its float would drop its size and its sign,
    so -1e-401 would pass "0 or more" and 1e-401 would be refused as 0."""
    if _as_number(value) != 0 or not _past_exact_reading(value):
        return False
    if isinstance(value, numbers.Rational):
        return value != 0
    mantissa = re.split(r"[eE]", value.strip(), maxsplit=1)[0]
    return any(ch in "123456789" for ch in mantissa)


def _past_exact_reading(value: Any) -> bool:
    """True when :func:`_exact_figure` reads the figure at float precision:
    text past 400 digits or an exponent past 400, a fraction past 400
    digits. A value that is neither text nor a fraction is not text past
    the cap (a float is read from its own repr)."""
    from decimal import Decimal, InvalidOperation

    if isinstance(value, numbers.Rational):
        return max(abs(int(value.numerator)), int(value.denominator)).bit_length() > _MAX_FIGURE_BITS
    if isinstance(value, str):
        try:
            typed = Decimal(value.strip())
        except InvalidOperation:
            return True  # an exponent past what Decimal holds
        return (len(typed.as_tuple().digits) > _MAX_FIGURE_DIGITS
                or abs(typed.adjusted()) > _MAX_FIGURE_DIGITS)
    return False


def _exact_figure(value: Any) -> Any:
    """A figure exactly as given, as a sympy Rational: a whole number or a
    fraction from its own numerator and denominator (past 2**53 too), text
    from its own digits ("1.0000000000000000001"), a float from its shortest
    repr (0.1 is one tenth, not the nearest float). A value that is not a
    finite number is passed on as given, for the refusals to name."""
    from decimal import Decimal

    import sympy

    number = _as_number(value)
    if number is None:
        return value
    # Text or a fraction whose digits or exponent run past what any figure
    # needs is read at float precision, so no figure builds or writes out a
    # huge integer (such a figure that reads as 0 is refused by name first).
    if not _past_exact_reading(value):
        if isinstance(value, numbers.Rational):
            return sympy.Rational(int(value.numerator), int(value.denominator))
        if isinstance(value, str):
            numerator, denominator = Decimal(value.strip()).as_integer_ratio()
            return sympy.Rational(numerator, denominator)
    return sympy.Rational(repr(number))


def _typed_words(value: Any) -> str:
    """A figure too small to read, named as given: text as typed, a fraction
    by the size of its terms (its digits would run to thousands)."""
    if isinstance(value, str):
        return f'"{value.strip()}"'
    # Digits counted from the bit length, never by writing the integer out.
    digits = int(int(value.denominator).bit_length() * math.log10(2)) + 1
    return f"a fraction whose denominator runs to about {digits} digits"


def _exact_shown(value: Any) -> str:
    """An exact bound written as a decimal: in full, every digit, when it
    ends (a product or quotient of typed decimals by 100 always does); else
    to 28 significant figures, rounded down so it never reads above the
    true bound."""
    from decimal import ROUND_FLOOR, Decimal, localcontext

    p, q = int(value.p), int(value.q)
    rest = q
    for factor in (2, 5):
        while rest % factor == 0:
            rest //= factor
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        # A quotient that ends has at most len(p) + 4 x len(q) digits.
        context.prec = 28 if rest != 1 else len(str(abs(p))) + 4 * len(str(q)) + 2
        shown = (Decimal(p) / Decimal(q)).normalize()
    return format(shown, "f")


def _input_refusal(entry: Dict[str, Any], values: Dict[str, Any]) -> Optional[str]:
    """Why a supplied value cannot be taken, by the entry's own declaration,
    or None (owner's policy 12 Dec, P4 and P6). A value that is not a finite
    number (text such as "1,000" or "320 t/h", nan, inf) is refused by name.
    A variable in percent takes 5 for 5 percent and refuses a figure below
    0. One that also declares ``refuse_fraction`` (its real values are never
    under 1 percent, such as a compaction or a bitumen content) refuses a
    figure between 0 and 1 as the fraction convention, with the percent form
    named; a variable whose real values can fall under 1 percent (a natural
    moisture of 0.5) does not. A variable declared ``above_zero`` refuses 0
    or less. A variable may also declare ``min`` and ``max`` (inclusive
    bounds of what the real quantity can be: a percent of a whole is at most
    100, a distance or a quantity is never under 0, a soil density in t/m3
    is never above 3), ``at_most`` (bounds other inputs set, see
    :func:`_bound_by_others`) and ``form``, the right form of the figure in
    words ("in metres: 0.25 for 250 mm"), which every refusal of that
    variable names so a figure in the wrong convention is told the right
    one."""
    variables = entry.get("variables") or {}
    for name, spec in variables.items():
        if name not in values:
            continue
        v = _as_number(values[name])
        spec = spec if isinstance(spec, dict) else {}
        form = f": {spec['form']}" if spec.get("form") else ""
        if v is None:
            return f"{name} needs a number, not {_not_a_number_words(values[name])}{form}"
        if _lost_at_float_precision(values[name]):
            return (f"{name} is too small to read: a figure past 400 decimal places "
                    f"(given {_typed_words(values[name])}){form}")
        # Checked on the figure exactly as given, the same figure the result
        # is worked from: a figure a hair past a limit is never read as on it.
        x = _exact_figure(values[name])
        given = _exact_shown(x)
        if spec.get("unit") == "percent":
            if x < 0:
                return f"{name} is in percent and must be 0 or more (given {given}){form}"
            if spec.get("refuse_fraction") and 0 < x < 1:
                percent = _exact_shown(x * 100)
                return (f"{name} {given} reads as a fraction, and {name} is in percent: "
                        f"write {percent} for {percent} percent")
        if spec.get("above_zero") and x <= 0:
            return f"{name} must be more than 0 (given {given}){form}"
        low, high = spec.get("min"), spec.get("max")
        if _as_number(low) is not None and x < _exact_figure(low):
            return f"{name} must be at least {_exact_shown(_exact_figure(low))} (given {given}){form}"
        if _as_number(high) is not None and x > _exact_figure(high):
            return f"{name} must be at most {_exact_shown(_exact_figure(high))} (given {given}){form}"
    return _bound_by_others(entry, values)


def _missing_inputs(expr: Any, values: Dict[str, Any]) -> List[str]:
    """The expression's variables the caller did not give (owner's policy
    12 Dec, P6 and P7): a missing input is named, never left as a symbol.
    A variable given as None (null) is not given."""
    return sorted(str(s) for s in expr.free_symbols if values.get(str(s)) is None)


def _zero_divisors(expr: Any, values: Dict[str, Any]) -> List[str]:
    """The supplied variables, given 0, that the expression divides by: the
    base of a negative power that comes to 0 with the given values."""
    import sympy

    numbers_given = {name: _as_number(v) for name, v in values.items()}
    zeros = {name for name, x in numbers_given.items() if x == 0}
    subs = {sympy.Symbol(n): x for n, x in numbers_given.items() if x is not None}
    names: List[str] = []
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Pow) and node.exp.is_number and node.exp < 0:
            base_zeros = {str(x) for x in node.base.free_symbols} & zeros
            if base_zeros and node.base.subs(subs).evalf() == 0:
                names.extend(sorted(base_zeros))
    return sorted(set(names))


def _extreme_shown(value: float) -> str:
    """A figure that may be far outside everyday sizes: written in full when
    it is, else in powers of ten (1e-320 written in full is 320 digits long,
    and rounded to 9 decimals it would read 0)."""
    if value == 0 or 1e-6 <= abs(value) < 1e15:
        return _shown(value)
    return repr(value)


def _no_finite_result(expr: Any, values: Dict[str, Any]) -> str:
    """The refusal when every input is a finite number but the result is not
    (a divisor so small, or factors so large, that the figure has no finite
    size): the inputs it was worked from are named with their figures."""
    used = sorted(symbol.name for symbol in expr.free_symbols if symbol.name in values)
    figures = ", ".join(f"{name} {_extreme_shown(float(values[name]))}" for name in used)
    return (f"the result has no finite size from {figures}: "
            "check each figure is in the unit the line asks for")


def evaluate(rule_id: str, **values: Any) -> Dict[str, Any]:
    """Evaluate a formula entry.

    For ``type=formula``: parse the sympy expression, substitute the
    supplied variable values, and return a numeric result tagged with the
    threshold unit, provenance, credibility tier, and warnings.

    Any other entry is refused with ``ValueError`` and the reason
    :func:`evaluation_refusal` gives (a workflow: use
    :func:`validate_transition` instead).
    """
    entry = get_rule(rule_id)
    if entry is None:
        raise KeyError(f"unknown rule_id: {rule_id}")
    refusal = evaluation_refusal(entry)
    if refusal:
        raise ValueError(refusal)

    import sympy

    expr_str = entry["expression"]
    # evaluate=False keeps sympy from collapsing the parsed tree before
    # substitution; we run .evalf() once at the end for the final float.
    # The entry's declared variables are symbols, whatever their name: a name
    # sympy reserves (S, Q, E, I, N, O) would else be read as its own object,
    # and the stated value never substituted.
    expr = _formula(expr_str, entry.get("variables") or {}, evaluate=False)
    missing = _missing_inputs(expr, values)
    if missing:
        raise ValueError(f"{', '.join(missing)} not given")
    refused = _input_refusal(entry, values)
    if refused:
        raise ValueError(refused)
    zero_divisors = _zero_divisors(expr, values)
    if zero_divisors:
        names = ", ".join(zero_divisors)
        raise ValueError(f"{names} must not be 0: the formula divides by it")
    # Only the line's own inputs are substituted: a key the line does not
    # read (a "unit": None sent alongside) is not one of its figures.
    # Each figure goes in as the exact decimal typed and the result is
    # rounded once, at the end: the same exact figures the bounds are checked
    # with, so a B exactly at its bound gives a swelling factor of exactly 1,
    # never 0.9999999999999999.
    # Every one is a number: sympy would run a text it is given as Python.
    inputs = [symbol for symbol in expr.free_symbols if symbol.name in values]
    for symbol in inputs:
        if _as_number(values[symbol.name]) is None:
            raise ValueError(f"{symbol.name} needs a number, not {_not_a_number_words(values[symbol.name])}")
    subs = {symbol: _exact_figure(values[symbol.name]) for symbol in inputs}
    result = expr.subs(subs)
    try:
        result_f = float(result)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"formula did not reduce to a number (got {result!r}): a value given is not a number"
        ) from exc
    if not math.isfinite(result_f):
        raise ValueError(_no_finite_result(expr, values))

    out = {
        "rule_id": rule_id,
        "result": result_f,
        "unit": (entry.get("thresholds") or {}).get("unit"),
        "provenance": entry.get("provenance", {}),
        "credibility_tier": entry.get("credibility_tier"),
        "warnings": _build_warnings(entry),
    }
    # A count rounded UP (machines, layers, floors) shows the figure it was
    # rounded from, so a reader sees 2.03 -> 3 and not only 3. Read from the
    # expression's own structure: one ceiling() node, its argument evaluated.
    ceilings = [n for n in sympy.preorder_traversal(expr) if isinstance(n, sympy.ceiling)]
    if len(ceilings) == 1:
        out["unrounded"] = float(ceilings[0].args[0].subs(subs))
    return out


def lookup_table(rule_id: str, **match: Any) -> Dict[str, Any]:
    """Return the rows of a ``type=table`` entry whose cells equal every given value.

    The columns come from the entry's own ``table.columns``; a filter on a
    column the table does not declare is refused, not silently matched to
    nothing. A cell held for the owner's reading is stored as null and named
    in ``table.held``, which is returned with the rows so an answer can say
    the cell is not read rather than present a gap as a value.
    """
    entry = get_rule(rule_id)
    if entry is None:
        raise KeyError(f"unknown rule_id: {rule_id}")
    kind = entry.get("type")
    if kind != "table":
        raise ValueError(f"lookup_table() only supports type=table (got {kind!r})")
    table = entry.get("table") or {}
    columns = table.get("columns") or []
    names = {c.get("name") for c in columns}
    unknown = sorted(set(match) - names)
    if unknown:
        raise ValueError(f"table {rule_id!r} has no column(s) {unknown}")
    rows = [
        row
        for row in table.get("rows") or []
        if all(row.get(name) == value for name, value in match.items())
    ]
    return {
        "rule_id": rule_id,
        "columns": columns,
        "rows": rows,
        "held": table.get("held") or [],
        "provenance": entry.get("provenance", {}),
        "credibility_tier": entry.get("credibility_tier"),
        "warnings": _build_warnings(entry),
    }


# ---------------------------------------------------------------------------
# Safe guard evaluator
# ---------------------------------------------------------------------------

# Only these comparison and boolean operator nodes are allowed. Anything
# else (e.g. arithmetic ``ast.BinOp``) is rejected as out-of-scope for
# transition guards.
_ALLOWED_CMP_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)
_ALLOWED_BOOL_OPS = (ast.And, ast.Or)
_ALLOWED_UNARY_OPS = (ast.Not,)


class GuardEvalError(ValueError):
    """Raised when a guard cannot be parsed or contains a forbidden node."""


def _safe_guard_eval(guard_str: str, context: Dict[str, Any]) -> bool:
    """Evaluate a transition guard expression against ``context``.

    Guards are author-controlled JSON strings, but are still treated as
    untrusted input. We parse the expression with :mod:`ast` and walk the
    tree with a strict allowlist. ``ast.Call``, ``ast.Lambda``, imports,
    attribute access on anything other than ``context``, and any node
    type not explicitly listed below all raise :class:`GuardEvalError`
    BEFORE any value is produced.

    Allowed:
      * literals (``ast.Constant``) — including ``True``/``False``/``None``
      * the bare name ``context``
      * ``context.attr`` (resolved as ``context.get("attr")`` so missing
        keys become ``None`` instead of ``AttributeError``)
      * ``context["attr"]`` (resolved as ``context.get("attr")``)
      * comparisons (Eq, NotEq, Lt, LtE, Gt, GtE, Is, IsNot, In, NotIn)
      * boolean ops (And, Or, Not)
    """
    if not isinstance(guard_str, str) or not guard_str.strip():
        raise GuardEvalError("empty guard")
    try:
        tree = ast.parse(guard_str, mode="eval")
    except SyntaxError as exc:
        raise GuardEvalError(f"guard parse failed: {exc}") from exc

    def _walk(node: ast.AST) -> Any:
        # ast.Expression wrapper from mode="eval".
        if isinstance(node, ast.Expression):
            return _walk(node.body)

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            if node.id != "context":
                raise GuardEvalError(
                    f"name {node.id!r} not allowed in guard"
                )
            return context

        if isinstance(node, ast.Attribute):
            target = _walk(node.value)
            if target is not context:
                raise GuardEvalError(
                    "attribute access only allowed on `context`"
                )
            return context.get(node.attr)

        if isinstance(node, ast.Subscript):
            target = _walk(node.value)
            if target is not context:
                raise GuardEvalError(
                    "subscript access only allowed on `context`"
                )
            key = _walk(node.slice)
            if isinstance(context, dict):
                return context.get(key)
            return None

        if isinstance(node, ast.Compare):
            left = _walk(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                if not isinstance(op, _ALLOWED_CMP_OPS):
                    raise GuardEvalError(
                        f"comparison op {type(op).__name__} not allowed"
                    )
                right = _walk(comparator)
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.Is):
                    ok = left is right
                elif isinstance(op, ast.IsNot):
                    ok = left is not right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                else:  # pragma: no cover — guarded above
                    raise GuardEvalError(
                        f"comparison op {type(op).__name__} not allowed"
                    )
                if not ok:
                    return False
                left = right
            return True

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOL_OPS):
                raise GuardEvalError(
                    f"boolean op {type(node.op).__name__} not allowed"
                )
            if isinstance(node.op, ast.And):
                result = True
                for v in node.values:
                    result = _walk(v)
                    if not result:
                        return result
                return result
            # Or
            result = False
            for v in node.values:
                result = _walk(v)
                if result:
                    return result
            return result

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARY_OPS):
                raise GuardEvalError(
                    f"unary op {type(node.op).__name__} not allowed"
                )
            return not _walk(node.operand)

        raise GuardEvalError(f"node {type(node).__name__} not allowed in guard")

    return bool(_walk(tree))


def validate_transition(
    rule_id: str,
    state: str,
    event: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate a proposed state transition for a workflow entry.

    ``event`` must include ``to`` (the target state). For each transition
    in the entry matching ``from=state`` and ``to=event["to"]``, the
    guard is evaluated with :func:`_safe_guard_eval`. The first guard
    that passes makes the transition allowed.

    ``missing_documents`` and ``missing_approvals`` are present-but-best
    -effort: they list the entry's declared ``required_documents`` and
    ``approval_roles`` minus whatever the caller flagged as supplied via
    ``context["supplied_documents"]`` / ``context["supplied_approvals"]``.
    The presence of the keys is the contract; richer document inference
    is intentionally deferred.
    """
    entry = get_rule(rule_id)
    if entry is None:
        raise KeyError(f"unknown rule_id: {rule_id}")
    if entry.get("type") != "workflow":
        raise ValueError("validate_transition only supports type=workflow")

    target = event.get("to") if isinstance(event, dict) else None
    if not target:
        raise ValueError("event must include a 'to' field")

    allowed = False
    guard_used: Optional[str] = None
    last_guard_error: Optional[str] = None
    for tr in entry.get("transitions", []):
        if tr.get("from") != state or tr.get("to") != target:
            continue
        guard_str = tr.get("guard", "True")
        guard_used = guard_str
        try:
            if _safe_guard_eval(guard_str, context):
                allowed = True
                break
        except GuardEvalError as exc:
            last_guard_error = str(exc)
            continue

    supplied_docs = set(context.get("supplied_documents") or [])
    supplied_approvals = set(context.get("supplied_approvals") or [])
    missing_documents = [
        d for d in (entry.get("required_documents") or []) if d not in supplied_docs
    ]
    missing_approvals = [
        r for r in (entry.get("approval_roles") or []) if r not in supplied_approvals
    ]

    warnings = _build_warnings(entry)
    if last_guard_error and not allowed:
        warnings.append(f"guard parse failed: {last_guard_error}")

    return {
        "rule_id": rule_id,
        "allowed": allowed,
        "guard": guard_used,
        "missing_documents": missing_documents,
        "missing_approvals": missing_approvals,
        "provenance": entry.get("provenance", {}),
        "credibility_tier": entry.get("credibility_tier"),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# A formula entry the ask names AND supplies, chosen without a model.
# Same contract as construction_formulas.formula_completed_by_user_text for
# the registry: the ask is a calculation request, every content word of the
# entry's title is in it, and every declared variable binds to exactly one
# figure. A tie, a missing or an ambiguous input is no selection (None): the
# turn is never guessed.
# ---------------------------------------------------------------------------
_FIGURE_RE = re.compile(
    r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(%|[^\W\d_][\w³²]*(?:\s+[^\W\d_]+)?)?"
)
_POWER_SUFFIX_RE = re.compile(r"^([^\W\d_]+)([23])$")


def _unit_registry():
    import pint
    global _UREG
    try:
        return _UREG
    except NameError:
        _UREG = pint.UnitRegistry()
        return _UREG


def _parse_unit(text: str):
    """pint units for ``text`` or None. ``m3`` reads as ``m**3``."""
    raw = (text or "").strip()
    if not raw:
        return None
    m = _POWER_SUFFIX_RE.match(raw)
    if m:
        raw = f"{m.group(1)}**{m.group(2)}"
    try:
        return _unit_registry().parse_units(raw)
    except Exception:  # noqa: BLE001 -- not a unit: the figure has none
        _LOG.debug("not a unit: %r", raw, exc_info=True)
        return None


def _figures(text: str) -> List[Dict[str, Any]]:
    """Every figure in ``text`` with its span and the unit written after it.

    A two-word unit (``cubic meter``) is tried before its first word, so
    the longest reading wins; a word that is not a unit leaves the figure
    without one (it can then bind only by name).
    """
    out: List[Dict[str, Any]] = []
    for m in _FIGURE_RE.finditer(text or ""):
        value = float(m.group(1).replace(",", ""))
        unit = None
        tail = m.group(2) or ""
        words = tail.split()
        for n in range(len(words), 0, -1):
            unit = _parse_unit(" ".join(words[:n]))
            if unit is not None:
                break
        out.append({"value": value, "unit": unit, "start": m.start(1)})
    return out


def _bind_by_name(text: str, name: str, figures: List[Dict[str, Any]]):
    """The figure written as ``name = n`` / ``name: n`` / ``name of n``."""
    flags = 0 if len(name) < 3 else re.IGNORECASE
    pat = re.compile(rf"(?<![\w.]){re.escape(name)}\s*(?:=|:|\bof\b|\bis\b)\s*", flags)
    hits = []
    for m in pat.finditer(text):
        hits += [f for f in figures if f["start"] == m.end()]
    return hits[0] if len(hits) == 1 else None


def bind_entry_variables(entry: Dict[str, Any], text: str) -> Optional[Dict[str, float]]:
    """Every declared variable of ``entry`` bound from ``text``, or None.

    By name first. A variable left over binds by its declared unit only
    when it is the one left-over variable of that unit and exactly one
    unused figure carries that unit. No unit conversion: a figure in a
    different unit is not this variable's figure.
    """
    variables = entry.get("variables") or {}
    if not isinstance(variables, dict) or not variables:
        return None
    figures = _figures(text)
    bound: Dict[str, float] = {}
    used: set = set()
    for name in variables:
        fig = _bind_by_name(text, name, figures)
        if fig is not None and id(fig) not in used:
            bound[name] = fig["value"]
            used.add(id(fig))
    left = [n for n in variables if n not in bound]
    declared = {n: _parse_unit(str((variables[n] or {}).get("unit") or "")) for n in left}
    for name in left:
        unit = declared[name]
        if unit is None or sum(1 for n in left if declared[n] == unit) != 1:
            return None
        cands = [f for f in figures if id(f) not in used and f["unit"] == unit]
        if len(cands) != 1:
            return None
        bound[name] = cands[0]["value"]
        used.add(id(cands[0]))
    return bound


# A formula title names its result first, then how it is worked: "X from
# A and B". A bracketed aside, anywhere, is another name or the inputs:
# "X (A vs B)", "P (also Q) X". The words left before "from" are
# the title's head.
_TITLE_ASIDE_RE = re.compile(r"\s*\([^)]*\)")
_TITLE_QUALIFIER_RE = re.compile(r"\s+from\s+", re.IGNORECASE)
# A counting head word names no thing of its own: "number of X" is asked
# as "how many X". The phrase the ask uses instead of the head word.
_COUNT_HEAD_ASKED_AS = {"number": "how many", "amount": "how much"}


def _title_head_words(title: str) -> List[str]:
    from app.lib.construction_formulas import _display_content_words
    head = _TITLE_QUALIFIER_RE.split(_TITLE_ASIDE_RE.sub("", title or ""), maxsplit=1)[0]
    return _display_content_words(head)


def _head_named(raw: str, head: List[str]) -> bool:
    """Every head word is in the ask; a leading counting word may be
    asked by its question phrase instead."""
    from app.lib.construction_formulas import _words_all_present
    words = list(head)
    if words and words[0] in _COUNT_HEAD_ASKED_AS:
        asked = _COUNT_HEAD_ASKED_AS[words[0]]
        if re.search(rf"\b{re.escape(asked)}\b", raw.lower()):
            words = words[1:]
    return bool(words) and _words_all_present(raw, words)


def formula_completed_by_user_text(text: str) -> Optional[tuple]:
    """``(rule_id, values)`` for the one formula entry the ask names and
    supplies, or None.

    The ask names an entry when it carries the head of the entry's title
    (its words before "from", bracketed asides left out). Among named entries whose inputs
    all bind, the one with the most title words in the ask wins, then the
    one with fewest title words missing; any tie is no selection.
    """
    raw = text or ""
    from app.lib.construction_formulas import (
        _display_content_words, _words_all_present, explicit_calculation_request,
    )
    if not raw.strip() or not explicit_calculation_request(raw):
        return None
    candidates = []
    for entry in load_knowledge():
        if entry.get("type") != "formula":
            continue
        title = str(entry.get("title") or "")
        if not _head_named(raw, _title_head_words(title)):
            continue
        values = bind_entry_variables(entry, raw)
        if values is None:
            continue
        words = _display_content_words(title)
        present = sum(1 for w in words if _words_all_present(raw, [w]))
        candidates.append((entry["id"], values, (present, present - len(words))))
    if not candidates:
        return None
    best = max(c[2] for c in candidates)
    tied = [c for c in candidates if c[2] == best]
    if len(tied) != 1:
        return None
    return tied[0][0], tied[0][1]
