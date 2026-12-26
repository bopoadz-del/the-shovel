"""Beam statics solver: M(x) derived by double integration, BCs imposed.

P1.2 of the structural-formulas order. The governing moment is a RESULT of
the boundary conditions, never a looked-up coefficient, and the four closed
forms (beam_moment_simple, beam_moment_point_load, beam_moment_fixed_udl,
beam_shear_simple) stay the oracle: CI fails when the solver disagrees with
them on their own cases, and untabulated cases (triangular cantilever,
propped cantilever under UDL) are solved, not looked up.

Statically indeterminate supports are solved through the compatibility
condition -- slope/deflection continuity equations on the integration
constants -- never through an assumed coefficient.

sympy and numpy are declared dependencies (requirements.in); no new
dependency is added here.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import sympy as sp

from app.agents.hats.design.formulas.support_condition import read_support, support_param
from app.lib.formula_registry import Param, formula, written_in_full

logger = logging.getLogger(__name__)

x = sp.Symbol("x", nonnegative=True)
# The coordinate the balance is solved in. It may lie left of the beam: on a
# coordinate that cannot, a step at 0 has always acted and the load is lost.
_X = sp.Symbol("x", real=True)

SUPPORT_CONDITIONS: tuple[str, ...] = (
    "simply_supported",
    "fixed_fixed",
    "cantilever",
    "propped_cantilever",
    "overhang",
)

# Support-condition classifier: structural words, not project phrasing.
_PROP_RE = re.compile(r"\bpropped\s+cantilever\b", re.IGNORECASE)
_FIXED_BOTH_RE = re.compile(
    r"\bfix(?:ed)?\s+(?:at\s+)?both\s+ends\b|\bboth\s+ends\s+fix(?:ed)?\b"
    r"|\bfixed\s*[-]\s*fixed\b",
    re.IGNORECASE,
)
_OVERHANG_RE = re.compile(r"\boverhang(?:ing)?\b", re.IGNORECASE)
_CANTILEVER_RE = re.compile(r"\bcantilever(?:ed)?\b", re.IGNORECASE)
_SIMPLY_RE = re.compile(r"\bsimply\s+supported\b|\bsimple\s+beam\b", re.IGNORECASE)

# A beam-moment ask: a moment word next to beam/member language.
_MOMENT_RE = re.compile(
    r"\b(?:bending\s+)?moment(?:s)?\b|\bM(?:max)?\b", re.IGNORECASE,
)
_BEAM_WORD_RE = re.compile(
    r"\bbeam\b|\bspan\b|\bmember\b|\bsupport(?:ed)?\b|\bfixed\b|\bcantilever\b",
    re.IGNORECASE,
)
_DISTRIBUTED_RE = re.compile(
    r"\bdistributed\b|\budl\b|\buniform(?:ly)?\b|\bevenly\b", re.IGNORECASE,
)

# Dimensional-form operand resolution: a total force (kN NOT followed by a
# per-length "/") over a length (m NOT joined to "/") is an intensity.
_FORCE_TOTAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*kN(?!\s*/)", re.IGNORECASE)
_LENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*m\b(?!\s*/)", re.IGNORECASE)

# The closed-form beam-moment family this resolver may bind.
_BEAM_MOMENT_CALCS = frozenset(
    {
        "beam_moment_simple",
        "beam_moment_point_load",
        "beam_moment_fixed_udl",
        "beam_governing_moment",
    }
)

_BOUND_CONDITION_CALC = {
    "simply_supported": "beam_moment_simple",
    "fixed_fixed": "beam_moment_fixed_udl",
    # Solved from the boundary conditions, never a canned coefficient.
    "cantilever": "beam_governing_moment",
    "propped_cantilever": "beam_governing_moment",
    "overhang": "beam_governing_moment",
}


def selected_condition(text: str | None) -> str | None:
    """The support condition a beam ask names, or None when it names none.

    Structural vocabulary only: propped cantilever first (it contains
    "cantilever"), then fixed-both-ends, overhang, cantilever, and the
    simply-supported fallback is NOT inferred -- a beam ask that names no
    condition returns None so the caller does not guess one.
    """
    raw = text or ""
    if _PROP_RE.search(raw):
        return "propped_cantilever"
    if _FIXED_BOTH_RE.search(raw):
        return "fixed_fixed"
    if _OVERHANG_RE.search(raw):
        return "overhang"
    if _CANTILEVER_RE.search(raw):
        return "cantilever"
    if _SIMPLY_RE.search(raw):
        return "simply_supported"
    return None


def _num(value: Any) -> sp.Expr:
    return sp.nsimplify(sp.Float(float(value)), rational=True)


_LOAD_SHAPE = ('give each load as an object with its kind (udl, partial_udl, point, triangular or moment) and its figures, '
               'such as {"kind": "udl", "w": 12}')


def _loads_not_given(loads: Any) -> dict[str, Any] | None:
    """The question for the loads when none is given: a beam with none stated
    has not been described, and zeros would read as its answer."""
    if _load_list(loads):
        return None
    return {"error": f"loads is needed: no load was given and none is not taken as no load; {_LOAD_SHAPE}.",
            "needs_input": ["loads"]}


def _load_list(loads: Any) -> list[dict[str, Any]]:
    """Normalise the loads input: a list of load dicts, one dict, or None.

    The calc plumbing flattens a single-element list to its dict; the solver
    accepts both shapes rather than iterating a dict's keys. Loads written as
    words or as a bare figure are asked for, never read as no load."""
    if isinstance(loads, dict):
        return [loads]
    if isinstance(loads, (list, tuple)):
        for load in loads:
            if not isinstance(load, dict):
                raise ValueError(f"{load!r} is not a load: {_LOAD_SHAPE}")
        return list(loads)
    if loads not in (None, ""):
        raise ValueError(f"loads {loads!r} is not a list of loads: {_LOAD_SHAPE}")
    return []


#: What each load kind states: its size, then the positions it must give.
_LOAD_FIGURES: dict[str, tuple[str, tuple[str, ...]]] = {
    "udl": ("w", ()),
    "partial_udl": ("w", ()),
    "point": ("P", ("a",)),
    "triangular": ("w_max", ()),
    "moment": ("M", ("a",)),
}


def _load_figures(load: dict[str, Any], span: sp.Expr) -> tuple[str, sp.Expr, sp.Expr, sp.Expr]:
    """``(kind, size, a, b)`` of one load. A partial or triangular load that
    states no start or end runs from 0 or to the span's end; a load whose size
    or position is not stated, or that lies off the beam, is refused."""
    kind = str(load.get("kind") or "")
    if kind not in _LOAD_FIGURES:
        raise ValueError(f"unknown load kind: {kind or 'none given'}; {_LOAD_SHAPE}")
    size_key, needed = _LOAD_FIGURES[kind]
    missing = [key for key in (size_key, *needed) if load.get(key) in (None, "")]
    if missing:
        raise ValueError(f"a {kind} load needs {', '.join(missing)}: it was not given and is not taken as 0")
    a = _num(0 if load.get("a") in (None, "") else load["a"])
    b = _num(span if load.get("b") in (None, "") else load["b"])
    if kind == "udl":
        a, b = _num(0), _num(span)
    if not 0 <= a <= _num(span) or (kind in ("partial_udl", "triangular") and not a < b <= _num(span)):
        raise ValueError(
            f"a {kind} load must lie on the beam, from 0 to {written_in_full(float(span))} m"
            + ("" if kind in ("point", "moment") else ", and start before it ends"))
    return kind, _num(load[size_key]), a, b


def _intensity(loads: list[dict[str, Any]] | None, span: sp.Expr) -> sp.Expr:
    """The transverse load intensity w(x) from a load list.

    Kinds (Macaulay step functions for anything not full-span):
      udl            w over the whole span
      partial_udl    w over [a, b] (defaults 0..L)
      point          P at a
      triangular     linear ramp, w_max at a falling to 0 at b (defaults 0..L)
      moment         applied moment M at a
    """
    w: sp.Expr = sp.Integer(0)
    for load in _load_list(loads):
        kind, size, a, b = _load_figures(load, span)
        if kind == "udl":
            w += size
        elif kind == "point":
            w += size * sp.SingularityFunction(_X, a, -1)
        elif kind == "moment":
            w += -size * sp.SingularityFunction(_X, a, -2)
        elif kind == "partial_udl":
            w += size * (sp.SingularityFunction(_X, a, 0) - sp.SingularityFunction(_X, b, 0))
        else:
            # The ramp (b - x)/(b - a) between a and b, written in step
            # functions only: a step times x does not integrate in every case.
            w += size * (
                sp.SingularityFunction(_X, a, 0)
                - (sp.SingularityFunction(_X, a, 1) - sp.SingularityFunction(_X, b, 1)) / (b - a)
            )
    return w


def _before_beam(expr: sp.Expr) -> sp.Expr:
    """``expr`` just left of the beam: no load, not even one at 0, has acted."""
    return expr.replace(sp.SingularityFunction, lambda var, start, power: sp.Integer(0)).subs(_X, 0)


def _just_left_of(expr: sp.Expr, at: sp.Expr) -> sp.Expr:
    """``expr`` just left of ``at``: what stands exactly there has not acted yet."""
    return expr.replace(
        sp.SingularityFunction,
        lambda var, start, power: (var - start) ** power if power >= 0 and at > start else sp.Integer(0),
    ).subs(_X, at)


def _past_beam(expr: sp.Expr, length: sp.Expr) -> sp.Expr:
    """``expr`` just right of the beam: every load, one at the end included, has acted."""
    return expr.replace(
        sp.SingularityFunction,
        lambda var, start, power: (var - start) ** power if power >= 0 else sp.Integer(0),
    ).subs(_X, length)


def _support_positions(span: sp.Expr, support: str, positions: Any) -> tuple[sp.Expr, sp.Expr]:
    """Where the beam's two ends of support are: the span's ends, or for an
    overhang the two positions the caller gives."""
    given = [] if positions is None else list(positions) if isinstance(positions, (list, tuple)) else [positions]
    if support != "overhang":
        if given:
            raise ValueError(f"support_positions_m is for the overhang support only, not {support}")
        return sp.Integer(0), span
    if len(given) != 2:
        raise ValueError(
            "overhang requires the support positions; the solver does not guess them -- give "
            "support_positions_m, the two supports' distances from the left end in m",
        )
    left, right = sorted(_num(p) for p in given)
    if not 0 <= left < right <= span:
        raise ValueError(f"the two supports must be at different points on the beam, from 0 to {written_in_full(float(span))} m")
    return left, right


def _solve(
    span: float,
    loads: list[dict[str, Any]] | None,
    support: str,
    positions: Any = None,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """``(V, M, left, right)``: the shear and moment fields with the boundary
    conditions imposed, and the reactions at the two supports.

    The conditions are read just outside the beam, so a load or a moment that
    stands exactly on an end is inside the balance, not lost at the edge.
    """
    if support not in SUPPORT_CONDITIONS:
        raise ValueError(f"unknown support condition: {support}")
    L = _num(span)
    at_left, at_right = _support_positions(L, support, positions)
    C1, C2 = sp.symbols("C1 C2")
    unknowns: list[sp.Symbol] = [C1, C2]
    V = -sp.integrate(_intensity(loads, L), _X) + C1
    if support == "overhang":
        # Two pins inside the beam, both ends free: the unknowns are the pins.
        left_pin, right_pin = sp.symbols("left_pin right_pin")
        V = (V - C1) + left_pin * sp.SingularityFunction(_X, at_left, 0) + right_pin * sp.SingularityFunction(_X, at_right, 0)
        M = sp.integrate(V, _X)
        unknowns = [left_pin, right_pin]
        eqs = [_past_beam(M, L), _past_beam(V, L)]
    else:
        M = sp.integrate(V, _X) + C2
        if support == "simply_supported":
            eqs = [_before_beam(M), _past_beam(M, L)]
        elif support == "cantilever":
            # Fixed at x=0, free at x=L: no moment and no shear past the free end.
            eqs = [_past_beam(M, L), _past_beam(V, L)]
        else:
            # Indeterminate: slope and deflection are zero at the fixed left
            # end; at L the deflection is zero, and so is the slope (fixed) or
            # the moment (propped).
            C3, C4 = sp.symbols("C3 C4")
            theta = sp.integrate(M, _X) + C3
            delta = sp.integrate(theta, _X) + C4
            unknowns = [C1, C2, C3, C4]
            eqs = [_before_beam(theta), _before_beam(delta), _past_beam(delta, L),
                   _past_beam(theta if support == "fixed_fixed" else M, L)]
    sol = sp.solve(eqs, unknowns, dict=True)
    if not sol:
        raise ValueError(f"no solution for support={support} with these loads")
    V, M = sp.simplify(V.subs(sol[0])), sp.simplify(M.subs(sol[0]))
    if support == "overhang":
        return V, M, sol[0][unknowns[0]], sol[0][unknowns[1]]
    return V, M, _before_beam(V), -_past_beam(V, L)


def moment_field(
    span: float,
    loads: list[dict[str, Any]] | None,
    support: str = "simply_supported",
    positions: Any = None,
) -> sp.Expr:
    """M(x) derived by double integration with the boundary conditions imposed.

    loads: [{"kind":"udl","w":..}, {"kind":"partial_udl","w":..,"a":..,"b":..},
            {"kind":"point","P":..,"a":..}, {"kind":"triangular","w_max":..},
            {"kind":"moment","M":..,"a":..}]  -- Macaulay step functions.

    support: simply_supported | fixed_fixed | cantilever |
             propped_cantilever | overhang. Indeterminate supports solve the
    compatibility condition on the integration constants -- no assumed
    coefficient. ``overhang`` is two pins at ``positions``, which the solver
    does not guess: without them it errors naming the input.
    """
    return _solve(span, loads, support, positions)[1].subs(_X, x)


def _finite_in_range(value: Any, lo: float, hi: float) -> float | None:
    """The numeric value when it is finite and inside [lo, hi], else None."""
    try:
        v = float(sp.N(value))
    except Exception:  # noqa: BLE001 -- an unevaluable candidate is skipped; the other candidates still govern
        logger.warning(
            "beam solver: candidate point did not evaluate; skipping it",
            exc_info=True,
        )
        return None
    if not math.isfinite(v):
        return None
    if not (lo <= v <= hi):
        return None
    return v


def _between_load_points(expr: sp.Expr, at: sp.Expr) -> sp.Expr:
    """``expr`` as the plain polynomial it is on the stretch holding ``at``:
    every step function is off before its load point and a power after it."""
    return expr.replace(
        sp.SingularityFunction,
        lambda var, start, power: (var - start) ** power if power >= 0 and at > start else sp.Integer(0),
    )


def _candidate_moments(
    M: sp.Expr, span: float, loads: list[dict[str, Any]] | None, positions: Any = None,
) -> list[tuple[float, float]]:
    """``(position, moment)`` wherever the moment can be largest: both ends of
    every stretch between load points and supports, and each place inside a
    stretch where the shear is zero. A stretch is a polynomial, so its zero
    shear is solved, never skipped; a moment that jumps at a point is read on
    both sides."""
    ends = {sp.Integer(0), _num(span)}
    stated = [load[key] for load in _load_list(loads) for key in ("a", "b") if load.get(key) not in (None, "")]
    for value in (*stated, *(positions or ())):
        at = _num(value)
        if 0 < at < _num(span):
            ends.add(at)
    points = sorted(ends)
    found: list[tuple[float, float]] = []
    for start, end in zip(points, points[1:]):
        stretch = sp.expand(_between_load_points(M, (start + end) / 2))
        shear = sp.Poly(sp.diff(stretch, x), x)
        inside = [] if shear.is_zero else [r for r in set(shear.real_roots()) if start < r < end]
        for at in (start, end, *inside):
            position = _finite_in_range(at, 0.0, float(span))
            moment = _finite_in_range(stretch.subs(x, at), -math.inf, math.inf)
            if position is not None and moment is not None:
                found.append((position, moment))
    return found


def governing_moment(
    span: float,
    loads: list[dict[str, Any]] | None,
    support: str = "simply_supported",
    positions: Any = None,
) -> dict[str, Any]:
    """The governing (largest magnitude) moment along the beam and where.

    The divisor is a result of the boundary conditions, never an input; the
    expression is returned so the coefficients can be read off by eye.
    """
    if float(span) <= 0:
        raise ValueError("span must be > 0")
    M = moment_field(span, loads, support, positions)
    best_m: float | None = None
    best_pos: float = 0.0
    for position, moment in _candidate_moments(M, float(span), loads, positions):
        # Equal peaks (both ends of a fixed beam) keep the first position:
        # a difference in the last digits of a float is not a larger moment.
        if best_m is None or abs(moment) > abs(best_m) + 1e-9 * max(1.0, abs(best_m)):
            best_m, best_pos = moment, position
    if best_m is None:
        raise ValueError("the moment field produced no finite value to govern")
    return {
        "moment_kn_m": round(best_m, 3),
        "position_m": round(best_pos, 3),
        "sense": "hogging" if best_m < 0 else "sagging",
        "expression": sp.sstr(M),
        "support": support,
    }


def reactions(
    span: float,
    loads: list[dict[str, Any]] | None,
    support: str = "simply_supported",
    positions: Any = None,
) -> dict[str, Any]:
    """Support reactions from the solved shear field. Absent from the
    platform before this solver -- exposed here, not assumed anywhere.

    The moments are those at the two supports: what a fixed end carries, zero
    at a pin on the beam's end, and the hogging of the overhang over a pin
    inside it."""
    if float(span) <= 0:
        raise ValueError("span must be > 0")
    _V, M, left, right = _solve(span, loads, support, positions)
    at_left, at_right = _support_positions(_num(span), support, positions)
    if support == "overhang":
        moment_left, moment_right = _just_left_of(M, at_left), _just_left_of(M, at_right)
    else:
        moment_left, moment_right = _before_beam(M), _past_beam(M, _num(span))
    return {
        "reaction_left_kn": round(float(sp.N(left)), 3),
        "reaction_right_kn": round(float(sp.N(right)), 3),
        "moment_left_kn_m": round(float(sp.N(moment_left)), 3),
        "moment_right_kn_m": round(float(sp.N(moment_right)), 3),
        "support": support,
    }


def _ask_text(params: dict[str, Any] | None) -> str:
    """The prose a resolver may read: the ask blob keys of a calc call."""
    out: list[str] = []
    for key in ("text", "formula", "message", "query", "ask"):
        val = (params or {}).get(key)
        if val:
            out.append(str(val))
    return " ".join(out)


def _length_and_force(text: str) -> tuple[float | None, float | None]:
    """(length m, total force kN) read by dimensional form from the ask."""
    span_m: float | None = None
    total_kn: float | None = None
    for m in _LENGTH_RE.finditer(text):
        try:
            span_m = float(m.group(1))
        except ValueError:
            continue
        break
    for m in _FORCE_TOTAL_RE.finditer(text):
        try:
            total_kn = float(m.group(1))
        except ValueError:
            continue
        break
    return span_m, total_kn


def _param_number(params: dict[str, Any], *names: str) -> float | None:
    for name in names:
        val = params.get(name)
        if val is None or val == "":
            continue
        try:
            return float(val)
        except ValueError:
            continue
    return None


def resolve_beam_moment_calc(
    name: str | None,
    params: dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any]]:
    """Bind a beam-moment ask to the calculator its support condition names.

    A recognised condition BINDS the selection: cantilever, propped and
    overhang asks go to the boundary-condition solver; simply-supported and
    fixed-fixed distributed asks keep their closed forms. A classified
    condition never falls through to another condition's coefficient -- when
    the load the binding needs is missing, a ValueError names the reason and
    the caller surfaces it as the error.

    A distributed total over a length (force / length, read by dimensional
    form, never by phrasing) resolves to the intensity the calculators need,
    so "100 kN evenly distributed on 10 m" and any rephrasing of it reach a
    number without an asks-for-inputs turn.
    """
    out = dict(params or {})
    text = _ask_text(out)
    cond = selected_condition(text)
    named = str(name or "").strip() or None
    if cond is None:
        return name, out
    if named is not None and named not in _BEAM_MOMENT_CALCS:
        return name, out
    if not text.strip() or not _MOMENT_RE.search(text):
        return name, out
    if not _BEAM_WORD_RE.search(text):
        return name, out

    span_m = _param_number(out, "span_m", "span", "length_m", "length")
    total_kn = _param_number(
        out, "total_load_kn", "total_kn", "udl_total_kn", "load_kn",
    )
    intensity = _param_number(out, "udl_w_kn_m", "w_kn_m", "w", "intensity_kn_m")
    if span_m is None or total_kn is None:
        text_span, text_total = _length_and_force(text)
        if span_m is None:
            span_m = text_span
        if total_kn is None:
            total_kn = text_total
    if intensity is None and _DISTRIBUTED_RE.search(text) and (
        span_m is not None and total_kn is not None and span_m > 0
    ):
        intensity = total_kn / span_m

    point_kn = _param_number(out, "point_load_kn", "P")
    distributed = intensity is not None
    supplied_loads = out.get("loads")
    if isinstance(supplied_loads, (list, tuple)) and supplied_loads:
        # An explicit load list is already resolved -- respect it and route
        # by the classified condition, never re-derive it from prose.
        out["support"] = cond
        return "beam_governing_moment", out
    if not distributed and point_kn is None:
        raise ValueError(
            f"a {cond} moment ask needs a load: a distributed intensity "
            "(or a total over the span) or a point load",
        )

    # The two supports whose distributed closed forms exist keep them; every
    # other condition -- and any point load -- is solved from the boundary
    # conditions.
    if cond in ("simply_supported", "fixed_fixed") and distributed and point_kn is None:
        bound = _BOUND_CONDITION_CALC[cond]
        out["udl_w_kn_m"] = intensity
        if span_m is not None:
            out["span_m"] = span_m
        return bound, out

    loads: list[dict[str, Any]] = []
    if distributed:
        loads.append({"kind": "udl", "w": intensity})
    if point_kn is not None:
        position = _param_number(out, "distance_from_left_m", "a")
        if position is None:
            raise ValueError(
                f"a point load on a {cond} needs its position along the span "
                "-- supply the load position",
            )
        loads.append({"kind": "point", "P": point_kn, "a": position})
    out["loads"] = loads
    out["support"] = cond
    if span_m is not None:
        out["span_m"] = span_m
    return "beam_governing_moment", out


@formula(
    owner="design",
    display_name="Beam governing bending moment",
    description=(
        "Governing bending moment of a beam under the given loads, derived "
        "from the boundary conditions of the support condition -- solved, "
        "never looked up."
    ),
    inputs={
        "span_m": Param("m", 0, 200, label="span"),
        "support": support_param(SUPPORT_CONDITIONS),
        "loads": Param("-", kind="object", label="load list"),
        "support_positions_m": Param("m", 0, 200, from_call=True, label="positions of the two supports of an overhang, from the left end"),
    },
    outputs={
        "moment_kn_m": "kN.m",
        "position_m": "m",
        "sense": "-",
        "support": "-",
        "expression": "-",
    },
)
def beam_governing_moment(
    span_m: float,
    support: str | None = None,
    loads: list[dict[str, Any]] | None = None,
    support_positions_m: list[float] | None = None,
) -> dict[str, Any]:
    """The governing moment of a beam, solved from its boundary conditions."""
    support, refused = read_support(support, SUPPORT_CONDITIONS, "support")
    if refused:
        return refused
    try:
        asked = _loads_not_given(loads)
        if asked:
            return asked
        out = governing_moment(float(span_m), loads, support, support_positions_m)
    except ValueError as exc:
        return {"error": str(exc)}
    return {
        "moment_kn_m": out["moment_kn_m"],
        "position_m": out["position_m"],
        "sense": out["sense"],
        "support": out["support"],
        "expression": out["expression"],
    }


@formula(
    owner="design",
    display_name="Beam support reactions",
    description=(
        "Support reactions of a beam under the given loads, solved from the "
        "boundary conditions of the support condition."
    ),
    inputs={
        "span_m": Param("m", 0, 200, label="span"),
        "support": support_param(SUPPORT_CONDITIONS),
        "loads": Param("-", kind="object", label="load list"),
        "support_positions_m": Param("m", 0, 200, from_call=True, label="positions of the two supports of an overhang, from the left end"),
    },
    outputs={
        "reaction_left_kn": "kN",
        "reaction_right_kn": "kN",
        "moment_left_kn_m": "kN.m",
        "moment_right_kn_m": "kN.m",
        "support": "-",
    },
)
def beam_reactions(
    span_m: float,
    support: str | None = None,
    loads: list[dict[str, Any]] | None = None,
    support_positions_m: list[float] | None = None,
) -> dict[str, Any]:
    """Support reactions of a beam, solved from its boundary conditions."""
    support, refused = read_support(support, SUPPORT_CONDITIONS, "support")
    if refused:
        return refused
    try:
        asked = _loads_not_given(loads)
        if asked:
            return asked
        return reactions(float(span_m), loads, support, support_positions_m)
    except ValueError as exc:
        return {"error": str(exc)}
