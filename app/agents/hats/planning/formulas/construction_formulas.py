"""Formulas from app.lib.construction_formulas owned by the planning hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Constant, Constants
from app.lib.formula_registry import Param, formula, whole_up
from typing import Any, Dict, Optional


@formula(
    owner='planning',
    display_name='Supervision manpower',
    description='Supervision manpower for given quantities, at the project\'s own supervision ratios.',
    inputs={
        'concrete_m3': Param('m3', 0, 1e8, label='concrete volume'),
        'structural_steel_t': Param('t', 0, 1e6, label='structural steel'),
        'piping_dia_inch': Param('in', 0, 1e9, label='piping'),
        'electrical_cable_km': Param('km', 0, 100000, label='electrical cable'),
        'area_m2': Param('m2', 0, 1e8, label='gross area'),
        'concrete_m3_per_supervisor': Param('m3', 1, 1e8, label='concrete per civil supervisor'),
        'steel_t_per_supervisor': Param('t', 1, 1e6, label='steel per structural supervisor'),
        'dia_inch_per_supervisor': Param('in', 1, 1e9, label='dia-inch per piping supervisor'),
        'cable_km_per_supervisor': Param('km', 1, 100000, label='cable per electrical supervisor'),
        'area_m2_per_supervisor': Param('m2', 1, 1e8, label='area per general supervisor'),
        'supervisors_per_hse_officer': Param('count', 1, 1000, label='supervisors per HSE officer'),
        'supervisors_per_document_controller': Param('count', 1, 1000, label='supervisors per document controller'),
    },
    outputs={'civil_supervisors': '-', 'structural_supervisors': '-', 'piping_supervisors': '-', 'electrical_supervisors': '-', 'general_supervisors': '-', 'total_supervisors': '-', 'hse_officers': '-', 'document_controllers': '-', 'total_supervision_staff': '-'},
    refuses={
        'staff_per_document_controller': (
            'staff_per_document_controller is not taken: the controllers are counted on the supervisors only, '
            'without the HSE officers, so give supervisors_per_document_controller.'),
    },
)
def supervision_ratio(
    concrete_m3: Optional[float] = None,
    structural_steel_t: Optional[float] = None,
    piping_dia_inch: Optional[float] = None,
    electrical_cable_km: Optional[float] = None,
    area_m2: Optional[float] = None,
    concrete_m3_per_supervisor: Optional[float] = None,
    steel_t_per_supervisor: Optional[float] = None,
    dia_inch_per_supervisor: Optional[float] = None,
    cable_km_per_supervisor: Optional[float] = None,
    area_m2_per_supervisor: Optional[float] = None,
    supervisors_per_hse_officer: Optional[float] = None,
    supervisors_per_document_controller: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Supervision manpower from quantities at the PROJECT's own ratios
    (staffing plan / tender). No ratio is built in: each quantity given
    needs its ratio, and the HSE / document-control ratios are needed
    whenever any supervisor results. Only the disciplines whose quantity is
    given are counted and reported: a discipline not given is left out of
    the result, never reported as 0 supervisors.
    """
    pairs = [
        ("civil_supervisors", concrete_m3, "concrete_m3_per_supervisor", concrete_m3_per_supervisor),
        ("structural_supervisors", structural_steel_t, "steel_t_per_supervisor", steel_t_per_supervisor),
        ("piping_supervisors", piping_dia_inch, "dia_inch_per_supervisor", dia_inch_per_supervisor),
        ("electrical_supervisors", electrical_cable_km, "cable_km_per_supervisor", cable_km_per_supervisor),
        ("general_supervisors", area_m2, "area_m2_per_supervisor", area_m2_per_supervisor),
    ]
    given = [(o, float(q), rn, r) for o, q, rn, r in pairs if q not in (None, "")]
    if not given:
        return {"error": "no quantity given: give at least one discipline's quantity",
                "needs_input": ["concrete_m3"]}
    missing = [rn for _o, q, rn, r in given if q > 0 and r in (None, "")]
    if any(q > 0 for _o, q, _rn, _r in given):
        for rn, r in (("supervisors_per_hse_officer", supervisors_per_hse_officer),
                      ("supervisors_per_document_controller", supervisors_per_document_controller)):
            if r in (None, ""):
                missing.append(rn)
    if missing:
        return {"error": "project supervision ratios not given", "needs_input": missing}

    out: Dict[str, Any] = {}
    for o, q, _rn, r in given:
        out[o] = whole_up(q / float(r)) if q > 0 else 0
    total_sup = sum(out.values())
    hse = whole_up(total_sup / float(supervisors_per_hse_officer)) if total_sup else 0
    docs = whole_up(total_sup / float(supervisors_per_document_controller)) if total_sup else 0
    out.update({
        "total_supervisors": total_sup,
        "hse_officers": hse,
        "document_controllers": docs,
        "total_supervision_staff": total_sup + hse + docs,
    })
    return out

@formula(
    owner='planning',
    display_name='Electrical installation programme',
    description='Electrical installation programme: stage durations from first fix to handover, at the project\'s own stage rates.',
    inputs={
        'floor_area_m2': Param('m2', 0, 1e8, label='floor area'),
        'num_floors': Param('count', 1, 300, label='number of floors'),
        'stage_output_rates': Param('m2/day', label='stage output rates, m2 per day by stage'),
    },
    outputs={'total_area_m2': 'm2', 'stages': '-', 'total_days': 'days'},
)
def electrical_installation_sequence(
    floor_area_m2: float, num_floors: int, *, stage_output_rates: Dict[str, float],
) -> Dict[str, Any]:
    """Electrical programme: each stage's days = total area / that stage's
    m2/day, rounded up to whole days; total area = floor area x floors.

    The floors, the stages and their output rates are the PROJECT's
    (programme / subcontractor productivity) -- none is built in, and a
    stage given a rate of 0 or less is refused by name, never dropped."""
    if floor_area_m2 <= 0 or num_floors <= 0:
        return {"error": "floor_area_m2 and num_floors must be > 0"}
    if not isinstance(stage_output_rates, dict) or not stage_output_rates:
        return {"error": "project stage rates not given", "needs_input": ["stage_output_rates"]}
    bad = [k for k, v in stage_output_rates.items() if float(v) <= 0]
    if bad:
        return {"error": f"stage output rate must be more than 0 m2/day: {', '.join(bad)}"}
    total = floor_area_m2 * num_floors
    stages = {k: whole_up(total / float(v)) for k, v in stage_output_rates.items()}
    return {"total_area_m2": total, "stages": stages, "total_days": sum(stages.values())}

#: The plumbing stages in order: (stage, how its days are set). An
#: area-driven stage takes its days from the caller's output rate; a fixed
#: stage takes the caller's days.
_PLUMBING_STAGES = (
    ("material_submittal", "days"), ("procurement", "days"),
    ("1st_fix_marking_piping", "rate"), ("2nd_fix_sanitary_fittings", "rate"),
    ("final_fix_pumps_tanks", "rate"), ("water_connection", "days"),
    ("testing_commissioning", "rate"), ("handover", "days"),
)


@formula(
    owner='planning',
    display_name='Plumbing installation programme',
    description='Plumbing installation programme: stage durations from submittal to handover, at the project\'s own stage rates and days.',
    inputs={
        'floor_area_m2': Param('m2', 0, 1e8, label='floor area', above_lo=True),
        'num_floors': Param('count', 1, 300, label='number of floors'),
        'stage_output_rates': Param('m2/day', label='output rates, m2 per day, of the four fixing and testing stages'),
        'fixed_stage_days': Param('days', label='days of submittal, procurement, water connection and handover'),
    },
    outputs={'stages': '-', 'cumulative_days': 'days', 'total_days': 'days'},
)
def plumbing_flow_programme(
    floor_area_m2: float, num_floors: int, *,
    stage_output_rates: Dict[str, float], fixed_stage_days: Dict[str, float],
) -> Dict[str, Any]:
    """Plumbing flow: submittal -> procure -> 1st/2nd fix -> final fix ->
    connect -> test -> handover. Total area = floor area x floors. The 1st
    fix, 2nd fix, final fix and testing stages take total area / the
    caller's m2/day for that stage, rounded up to whole days (at least 1);
    the submittal, procurement, water connection and handover stages take
    the caller's days. Every rate and every day is the PROJECT's: none is
    built in, and a missing one is asked for by stage name."""
    if floor_area_m2 <= 0 or num_floors <= 0:
        return {"error": "floor_area_m2 and num_floors must be > 0"}
    rates = stage_output_rates if isinstance(stage_output_rates, dict) else {}
    days = fixed_stage_days if isinstance(fixed_stage_days, dict) else {}
    missing = [name for name, how in _PLUMBING_STAGES
               if (rates if how == "rate" else days).get(name) in (None, "")]
    if missing:
        return {"error": "project stage rates or days not given", "needs_input": missing}
    bad = [name for name, how in _PLUMBING_STAGES
           if (how == "rate" and float(rates[name]) <= 0) or (how == "days" and float(days[name]) < 0)]
    if bad:
        return {"error": f"a stage rate must be more than 0 m2/day and a stage's days 0 or more: {', '.join(bad)}"}
    total = floor_area_m2 * num_floors
    result = {"stages": {}, "total_days": 0}
    cum = 0
    for name, how in _PLUMBING_STAGES:
        n = max(1, whole_up(total / float(rates[name]))) if how == "rate" else float(days[name])
        n = int(n) if float(n).is_integer() else n
        cum += n
        result["stages"][name] = {"days": n, "cumulative_days": cum}
    result["total_days"] = cum
    return result
