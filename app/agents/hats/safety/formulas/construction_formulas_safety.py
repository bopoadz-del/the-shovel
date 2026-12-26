"""Formulas from app.lib.construction_formulas_safety owned by the safety hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
import math
from decimal import Decimal
from typing import Optional

from app.lib.formula_registry import Param, formula


# Scaffold duty rated loads (OSHA 1926.451): light 25 psf, medium 50, heavy 75.
# cf. BS EN 12811-1 service load classes 1-6 (0.75-6.0 kPa) for the EN equivalent.
_SCAFFOLD_DUTY_KPA = {"light": 1.2, "medium": 2.4, "heavy": 3.6}

_OSHA_MAF_KN = 8.0  # OSHA 1926.502 maximum arresting force (body harness)

@formula(
    owner='safety',
    display_name='Scaffold load capacity',
    description='Intended scaffold load and the capacity it must be built to support.',
    inputs={
        'platform_area_m2': Param('m2', 0, 10000, label='platform area'),
        'duty': Param('-', label='scaffold duty'),
        'safety_factor': Param('ratio', 1, 10, label='safety factor'),
    },
    outputs={'duty': '-', 'duty_load_kpa': 'kPa', 'intended_load_kn': 'kN', 'required_capacity_kn': 'kN', 'safety_factor': '-'},
)
def scaffold_load_capacity(
    platform_area_m2: float,
    duty: str = "medium",
    safety_factor: float = 4.0,
) -> dict:
    """Scaffold intended load and the capacity it must be built to support.
    OSHA 1926.451: scaffolds support their own weight + 4x the intended load."""
    d = str(duty or "").strip().lower()
    if d not in _SCAFFOLD_DUTY_KPA:
        return {
            "error": (
                "The scaffold duty must be light, medium or heavy, "
                f"not {duty}. What duty should I use?"
            ),
        }
    duty_kpa = _SCAFFOLD_DUTY_KPA[d]
    area = float(platform_area_m2)
    intended_kn = duty_kpa * area
    required_kn = intended_kn * safety_factor
    return {
        "duty": d,
        "duty_load_kpa": duty_kpa,
        "intended_load_kn": round(intended_kn, 2),
        "required_capacity_kn": round(required_kn, 2),
        "safety_factor": safety_factor,
        "standard": "OSHA 1926.451 Subpart L (4:1); cf. BS EN 12811-1 service load classes 1-6 (0.75-6.0 kPa)",
        "note": (f"Intended = {duty_kpa} kPa * {area} m2 = {intended_kn:.1f} kN; "
                 f"must support {safety_factor}x = {required_kn:.1f} kN."),
    }

@formula(
    owner='safety',
    display_name='Fall arrest force',
    description='Peak arrest force on a falling worker from mass, free-fall distance and deceleration distance.',
    inputs={
        'worker_mass_kg': Param('kg', 20, 300, label='worker mass'),
        'free_fall_m': Param('m', 0, 10, label='free-fall distance: lanyard length plus the height of the harness ring above the anchor (minus, when the anchor is higher)'),
        'deceleration_distance_m': Param('m', 0, 10, label='deceleration distance'),
        'g': Param('-', 9.7, 9.9, label='gravitational acceleration'),
    },
    outputs={'max_arrest_force_kn': 'kN', 'within_osha_limit': '-', 'osha_limit_kn': 'kN'},
)
def fall_arrest_force(
    worker_mass_kg: float = 100.0,
    free_fall_m: float = 1.8,
    deceleration_distance_m: float = 1.0,
    g: float = 9.81,
) -> dict:
    """Peak arresting force from an energy balance: F = W*(1 + H/d), where W =
    m*g, H = free-fall distance, d = deceleration (energy-absorber) distance.
    OSHA 1926.502 caps the maximum arresting force at 8 kN with a body harness."""
    w_n = float(worker_mass_kg) * g
    H = float(free_fall_m)
    d = float(deceleration_distance_m)
    if worker_mass_kg <= 0:
        return {"error": "worker_mass_kg must be > 0."}
    if H < 0:
        return {"error": "free_fall_m must be >= 0."}
    if d <= 0:
        return {"error": "deceleration_distance_m must be > 0."}
    f_n = w_n * (1.0 + H / d)
    f_kn = f_n / 1000.0
    within = f_kn <= _OSHA_MAF_KN
    return {
        "max_arrest_force_kn": round(f_kn, 2),
        "within_osha_limit": within,
        "osha_limit_kn": _OSHA_MAF_KN,
        "standard": "OSHA 1926.502 (MAF <= 8 kN)",
        "note": (
            f"F = W×(1 + H/d) = {w_n:.0f}×(1 + {H}/{d}) = {f_n:.0f} N = "
            f"{f_kn:.2f} kN, "
            f"{'within' if within else 'above'} the 8 kN limit."
        ),
    }

@formula(
    owner='safety',
    display_name='Fall clearance',
    standard='OSHA 1926.502(d)(16)(iii)',
    description=('Whether a worker on a lanyard reaches the level below: the height of the '
                 'anchor above that level against the lanyard, the deceleration distance and '
                 'the height of the harness ring above the feet, with any harness stretch and '
                 'safety margin given.'),
    inputs={
        'anchor_height_above_lower_level_m': Param(
            'm', 0, 500, label='height of the anchor above the level below'),
        'lanyard_length_m': Param('m', 0, 50, label='lanyard length'),
        'deceleration_distance_m': Param('m', 0, 10, label='deceleration distance'),
        'harness_ring_height_above_feet_m': Param(
            'm', 0, 3, label='height of the harness ring above the feet'),
        'harness_stretch_m': Param('m', 0, 2, label='harness stretch'),
        'safety_margin_m': Param('m', 0, 10, label='safety margin'),
    },
    outputs={'distance_needed_below_anchor_m': 'm', 'clearance_left_m': 'm',
             'reaches_lower_level': '-', 'working': '-'},
)
def fall_clearance(
    anchor_height_above_lower_level_m: float,
    lanyard_length_m: float,
    deceleration_distance_m: float,
    harness_ring_height_above_feet_m: float,
    harness_stretch_m: float | None = None,
    safety_margin_m: float | None = None,
) -> dict:
    """Clearance left under the feet when the fall is arrested.

    Everything is measured down from the anchor: at the end of the fall the
    ring hangs one lanyard and one deceleration distance below it, and the
    feet hang one ring height below the ring. Where the ring stood before the
    fall changes the free fall and the force, not this distance, so it is not
    an input. A stretch or a margin not given is left out and said to be."""
    given = {
        'anchor_height_above_lower_level_m': anchor_height_above_lower_level_m,
        'lanyard_length_m': lanyard_length_m,
        'deceleration_distance_m': deceleration_distance_m,
        'harness_ring_height_above_feet_m': harness_ring_height_above_feet_m,
        'harness_stretch_m': harness_stretch_m or 0.0,
        'safety_margin_m': safety_margin_m or 0.0,
    }
    for name, value in given.items():
        if float(value) < 0:
            return {"error": f"{name} must be >= 0."}
    height, lanyard, stop, ring, stretch, margin = (Decimal(repr(float(v))) for v in given.values())
    feet = lanyard + stop + stretch + ring
    left = height - feet - margin
    said = lambda value: _figure_words(float(value))  # noqa: E731 -- one figure, as it is printed
    parts = f"lanyard {said(lanyard)} + deceleration {said(stop)}"
    if harness_stretch_m is not None:
        parts += f" + harness stretch {said(stretch)}"
    parts += f" + ring above feet {said(ring)}"
    not_given = [words for words, value in (("harness stretch", harness_stretch_m),
                                            ("safety margin", safety_margin_m)) if value is None]
    working = [f"Feet below the anchor when stopped = {parts} = {said(feet)} m",
               f"Clearance left = anchor {said(height)} m above the level below - {said(feet)} m"
               + (f" - safety margin {said(margin)} m" if safety_margin_m is not None else "")
               + f" = {said(left)} m"]
    if not_given:
        working.append("Not given, left out: " + ", ".join(not_given) + ".")
    return {
        "distance_needed_below_anchor_m": float(feet + margin),
        "clearance_left_m": float(left),
        "reaches_lower_level": feet >= height,
        "working": working,
        "standard": "OSHA 1926.502(d)(16)(iii)",
    }


def _figure_words(value: float) -> str:
    """A figure as it was used: thousands separators, and no ".0" on a whole one."""
    text = f"{value:,}"
    return text[:-2] if text.endswith(".0") else text


def _rounded_rate(rate: float) -> float:
    """Three decimals, but never fewer than four significant figures, so a
    small rate is not shown as 0."""
    if rate == 0:
        return 0.0
    return round(rate, max(3, 3 - math.floor(math.log10(rate))))


@formula(
    owner='safety',
    display_name='Incident rate per base hours worked',
    description=(
        'Cases per base hours worked: the number of cases times the base, '
        'divided by the hours worked. The base (the hours the rate is stated '
        'per) is given by the user or the document; there is no default.'
    ),
    inputs={
        'cases': Param('count', 0, 1e7, label='number of cases'),
        'hours_worked': Param('man-hour', 0, 1e11, label='hours worked', above_lo=True),
        'base_hours': Param('man-hour', 0, 1e9, label='base hours', above_lo=True),
    },
    outputs={'rate': '-', 'cases': 'count', 'hours_worked': 'man-hour', 'base_hours': 'man-hour'},
)
def case_rate_per_hours_worked(
    cases: float,
    hours_worked: float,
    base_hours: float,
) -> dict:
    """Incident rate = cases x base hours / hours worked.

    The base is a required input: the rate means nothing without the hours
    it is stated per, and the bases in use differ, so none is assumed. Hours
    worked and the base must be more than 0 (declared above, so a missing or
    zero figure is refused in words before this runs); a count of cases that
    is not a whole number is refused here.
    """
    n = float(cases)
    if n != int(n):
        return {
            "error": (
                f"The number of cases must be a whole number, not {cases}."
            ),
        }
    hours = float(hours_worked)
    base = float(base_hours)
    raw = n * base / hours
    if not math.isfinite(raw):
        # hours worked so small against the base that the rate overflows a
        # float: refused in words, never shown as a figure
        return {
            "error": (
                f"The rate of {int(n)} cases per {_figure_words(base)} hours over "
                f"{hours_worked} hours worked is too large to state as a number; "
                "check the hours worked."
            ),
        }
    rate = _rounded_rate(raw)
    return {
        "rate": rate,
        "cases": int(n),
        "hours_worked": hours,
        "base_hours": base,
        "note": (
            f"Rate = {int(n)} x {_figure_words(base)} / {_figure_words(hours)} "
            f"= {_figure_words(rate)} cases per {_figure_words(base)} hours worked."
        ),
    }

_DEFAULT_MAX_UTILIZATION = 0.85


@formula(
    owner='safety',
    display_name='Crane lift capacity and utilisation',
    description="Net crane capacity after rigging deductions, and the lift's utilisation.",
    inputs={
        'chart_capacity_t': Param('t', 0, 10000, label='chart capacity'),
        'deductions_t': Param('t', 0, 10000, label='deductions'),
        'load_t': Param('t', 0, 10000, label='load'),
        'max_utilization': Param('fraction', 0, 1, label='maximum utilisation'),
    },
    outputs={'net_capacity_t': 't', 'utilization_percent': '%', 'passed': '-', 'max_utilization_percent': '%'},
)
def crane_lift_capacity(
    chart_capacity_t: float,
    deductions_t: float,
    load_t: float,
    max_utilization: Optional[float] = None,
) -> dict:
    """Net crane capacity after rigging/block/jib deductions, and the lift
    utilisation. Net = chart - deductions; util = load/net.

    A load above net capacity fails with a reason and stops. A utilisation
    limit the caller did not give is not treated as a project figure; the
    built-in guide is labelled as a default when it is used.
    """
    if float(chart_capacity_t) <= 0:
        return {"error": "chart_capacity_t must be > 0."}
    if float(deductions_t) < 0 or float(load_t) < 0:
        return {"error": "deductions_t and load_t must be >= 0."}
    net = float(chart_capacity_t) - float(deductions_t)
    if net <= 0:
        return {"error": "deductions_t must be less than chart_capacity_t (net capacity would be <= 0)."}
    load = float(load_t)
    util = load / net
    limit_given = max_utilization is not None
    limit = float(max_utilization) if limit_given else _DEFAULT_MAX_UTILIZATION
    if load > net:
        out = {
            "net_capacity_t": round(net, 2),
            "utilization_percent": round(util * 100.0, 2),
            "passed": False,
            "reason": (
                f"The load {load:g} t exceeds the net capacity {net:g} t."
            ),
            "max_utilization_percent": round(limit * 100.0, 1),
            "standard": "crane lift plan (de-rated chart)",
            "note": (
                f"The load {load:g} t exceeds the net capacity {net:g} t."
            ),
        }
        if not limit_given:
            out["max_utilization_is_default"] = True
        return out
    passed = util <= limit
    limit_words = (
        f"the default {limit*100:.0f}% limit"
        if not limit_given
        else f"the {limit*100:.0f}% limit"
    )
    out = {
        "net_capacity_t": round(net, 2),
        "utilization_percent": round(util * 100.0, 2),
        "passed": passed,
        "max_utilization_percent": round(limit * 100.0, 1),
        "standard": "crane lift plan (de-rated chart)",
        "note": (
            f"Net = {chart_capacity_t} − {deductions_t} = {net:.1f} t; "
            f"utilisation = {load_t}/{net:.1f} = {util*100:.1f}%, "
            f"which {'is within' if passed else 'exceeds'} "
            f"{limit_words}."
        ),
    }
    if not limit_given:
        out["max_utilization_is_default"] = True
    return out

ADDITIONAL_CALCULATORS = {
    "scaffold_load_capacity": scaffold_load_capacity,
    "fall_arrest_force": fall_arrest_force,
    "fall_clearance": fall_clearance,
    "case_rate_per_hours_worked": case_rate_per_hours_worked,
    "crane_lift_capacity": crane_lift_capacity,
}

from app.agents.hats.safety.defaults import install_default_disclosure

install_default_disclosure()
