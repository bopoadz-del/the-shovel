"""Formulas from app.lib.construction_formulas owned by the design hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Constant, Constants
from app.lib.formula_registry import Param, formula, written_in_full
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from app.agents.base.formulas.design_code import EUROCODE, METRIC_TECHNICAL, US, HeldCodes, read_design_code

#: The two forms of the modulus of elasticity.
_MODULUS_CODES = HeldCodes("ACI 318-19", (2,), metric_technical=True, metric_default=False)


#: Declared constants of dewatering_uplift_check: the acceptance factor is the
#: one the course knowledge entry states, read from that entry, not a literal.
_UPLIFT_FOS = Constant.from_knowledge(
    "foundation.uplift_fos", "thresholds.min_fos",
    "least factor of safety of counterweight over uplift before dewatering may stop",
    within=Param('ratio', 1, 5, label='required factor of safety'),
)
_UPLIFT_K = Constants(required_fos=_UPLIFT_FOS)


@dataclass
class DewateringResult:
    uplift_force_t_m2: float
    counter_weight_t_m2: float
    fos: float
    can_stop: bool
    needs_tension_piles: bool
    min_floors_for_stop: int
    notes: List[str] = field(default_factory=list)

@formula(
    owner='design',
    display_name='Uplift check for stopping dewatering',
    description="Whether dewatering can stop: factor of safety of the structure's weight against groundwater uplift.",
    inputs={
        'water_depth': Param('m', 0, 200, label='groundwater head'),
        'raft_thickness': Param('m', 0, 20, label='raft thickness'),
        'floor_count': Param('count', 0, 300, label='number of floors'),
        'floor_thickness': Param('m', 0, 5, above_lo=True, label='floor thickness'),
        'concrete_unit_weight': Param('t/m3', 1, 5, label='concrete unit weight'),
        'water_unit_weight': Param('t/m3', 0.9, 1.1, label='water unit weight'),
        'required_fos': _UPLIFT_FOS.as_input(),
    },
    outputs={'uplift_force_t_m2': 't/m2', 'counter_weight_t_m2': 't/m2', 'fos': '-', 'can_stop': '-', 'needs_tension_piles': '-', 'min_floors_for_stop': '-'},
)
def dewatering_uplift_check(
    water_depth: float,
    raft_thickness: float,
    floor_count: int,
    floor_thickness: float = 0.3,
    concrete_unit_weight: float = 2.5,
    water_unit_weight: float = 1.0,
    required_fos: Optional[float] = None,
) -> DewateringResult:
    """Check if dewatering can stop: FOS = counter-weight / uplift >= required_fos.

    With no ``required_fos`` given, the factor is the one the knowledge
    base's uplift entry states (see ``_UPLIFT_K``), read on this call."""
    if required_fos is None:
        required_fos = _UPLIFT_K.required_fos
    if water_depth < 0:
        raise ValueError("water_depth must be >= 0")
    if raft_thickness < 0 or floor_count < 0:
        raise ValueError("raft_thickness and floor_count must be >= 0")
    if floor_thickness <= 0:
        raise ValueError("floor_thickness must be > 0: the least number of floors is worked from one floor's weight")
    if concrete_unit_weight <= 0 or water_unit_weight <= 0 or required_fos <= 0:
        raise ValueError("unit weights and required_fos must be > 0")
    uplift = water_depth * water_unit_weight
    raft_weight = raft_thickness * concrete_unit_weight
    floor_weight = floor_count * floor_thickness * concrete_unit_weight
    counter_weight = raft_weight + floor_weight
    fos = counter_weight / uplift if uplift > 0 else float("inf")

    notes = [
        f"Uplift = {water_depth} x {water_unit_weight} = {uplift:.3f} T/m2",
        f"Counter = {raft_weight:.3f} + {floor_weight:.3f} = {counter_weight:.3f} T/m2",
        f"FOS = {fos:.3f} (required: {required_fos})",
    ]
    can_stop = fos >= required_fos
    if can_stop:
        notes.append(f"OK - dewatering CAN stop at {floor_count} floors")
    else:
        notes.append(f"NG - dewatering CANNOT stop, FOS {fos:.3f} < {required_fos}")
        notes.append("Tension piles required to anchor against uplift")

    min_counter = uplift * required_fos
    add_floor = floor_thickness * concrete_unit_weight
    min_floors = max(0, math.ceil((min_counter - raft_weight) / add_floor))
    notes.append(f"Minimum floors to stop dewatering: {min_floors}")

    return DewateringResult(
        uplift_force_t_m2=round(uplift, 3),
        counter_weight_t_m2=round(counter_weight, 3),
        fos=round(fos, 3),
        can_stop=can_stop,
        needs_tension_piles=not can_stop,
        min_floors_for_stop=min_floors,
        notes=notes,
    )

#: Declared constants of dewatering_well_point_spacing. The course entry gives
#: one spacing range (1-3 m) and no figure per soil, so the spacings below
#: carry no source.
_WELL_POINT_K = Constants(
    stage_lift_m=Constant(5.0, "m", "water-table lowering of one well-point stage",
                          source="knowledge entry dewatering.method_selection (5-6 m in one stage)"),
    max_stages=Constant(3, "count", "most well-point stages before a deep-well system"),
    spacing_coarse_m=Constant(1.5, "m", "well-point spacing in coarse sand or gravel"),
    spacing_medium_m=Constant(1.2, "m", "well-point spacing in medium sand"),
    spacing_fine_m=Constant(0.9, "m", "well-point spacing in fine sand"),
    spacing_silty_m=Constant(0.6, "m", "well-point spacing in silty sand"),
)


@formula(
    owner='design',
    display_name='Well-point spacing for dewatering',
    description=(
        'Well-point spacing and number of stages for a dewatering depth and soil type, and whether '
        'well points reach that depth at all.'
    ),
    inputs={
        'soil_permeability_m_s': Param('m/s', 1e-12, 1, label='soil permeability'),
        'required_drawdown_m': Param('m', 0, 100, label='required drawdown'),
        'well_point_diameter_m': Param('m', 0, 1, label='well point diameter'),
    },
    outputs={'soil_type': '-', 'permeability_m_s': 'm/s', 'required_drawdown_m': 'm', 'stages_needed': '-', 'max_depth_capacity_m': 'm', 'within_well_point_limit': '-', 'well_point_spacing_m': 'm', 'well_point_diameter_m': 'm'},
)
def dewatering_well_point_spacing(
    soil_permeability_m_s: float,
    required_drawdown_m: float,
    well_point_diameter_m: float = 0.05,
) -> Dict[str, Any]:
    """Well point spacing by soil type. Multi-stage: 5m/stage, max 3 stages (15m).

    Past the last stage the stages needed are still counted, but the depth
    capacity stays at what the allowed stages reach and
    ``within_well_point_limit`` is False."""
    if soil_permeability_m_s <= 0:
        raise ValueError("soil_permeability_m_s must be > 0")
    if required_drawdown_m < 0:
        raise ValueError("required_drawdown_m must be >= 0")
    if soil_permeability_m_s > 1e-3:
        spacing_m, soil_type = _WELL_POINT_K.spacing_coarse_m, "coarse sand/gravel"
    elif soil_permeability_m_s > 1e-4:
        spacing_m, soil_type = _WELL_POINT_K.spacing_medium_m, "medium sand"
    elif soil_permeability_m_s > 1e-5:
        spacing_m, soil_type = _WELL_POINT_K.spacing_fine_m, "fine sand"
    else:
        spacing_m, soil_type = _WELL_POINT_K.spacing_silty_m, "silty sand - consider vacuum well points"

    lift_m, max_stages = _WELL_POINT_K.stage_lift_m, int(_WELL_POINT_K.max_stages)
    stages = math.ceil(required_drawdown_m / lift_m)
    within = stages <= max_stages
    notes = [f"Soil: {soil_type}", f"Spacing: {spacing_m}m", f"Stages: {stages}"]
    if not within:
        reach = written_in_full(max_stages * lift_m)
        notes.append(f"Exceeds {max_stages}-stage limit ({reach}m) - use deep well system: "
                     f"well points cannot lower the water by {written_in_full(required_drawdown_m)}m")

    return {
        "soil_type": soil_type,
        "permeability_m_s": soil_permeability_m_s,
        "required_drawdown_m": required_drawdown_m,
        "stages_needed": stages,
        "max_depth_capacity_m": min(stages, max_stages) * lift_m,
        "within_well_point_limit": within,
        "well_point_spacing_m": spacing_m,
        "well_point_diameter_m": well_point_diameter_m,
        "notes": notes,
    }

@formula(
    owner='design',
    display_name='Concrete mix design',
    description='Concrete mix design by the absolute-volume method from specific gravities and the water/cement ratio.',
    inputs={
        'w_c_ratio': Param('ratio', 0.2, 1, label='water-cement ratio'),
        'cement_sg': Param('ratio', 2, 4, label='cement specific gravity'),
        'fine_agg_sg': Param('ratio', 2, 3.5, label='fine aggregate specific gravity'),
        'coarse_agg_sg': Param('ratio', 2, 3.5, label='coarse aggregate specific gravity'),
        'fine_agg_ratio': Param('ratio', 0, 10, label='fine aggregate parts'),
        'coarse_agg_ratio': Param('ratio', 0, 10, label='coarse aggregate parts'),
        'dune_sand_pct': Param('%', 0, 100, label='dune sand share'),
    },
    outputs={'w_c_ratio': '-', 'cement_kg_m3': 'kg/m3', 'water_litres_m3': 'L/m3', 'fine_aggregate_kg_m3': 'kg/m3', 'coarse_aggregate_kg_m3': 'kg/m3', 'total_weight_kg_m3': 'kg/m3', 'proportions': '-'},
)
def concrete_mix_design_sg(
    w_c_ratio: float,
    cement_sg: float = 3.15,
    fine_agg_sg: float = 2.67,
    coarse_agg_sg: float = 2.54,
    fine_agg_ratio: float = 2.0,
    coarse_agg_ratio: float = 4.0,
    dune_sand_pct: float = 0.0,
) -> Dict[str, float]:
    """Mix design by Specific Gravity (absolute volume method).
    W/(SGw) + C/(SGc) + F/(SGf) + Cr/(SGcr) = 1.0 m3."""
    if w_c_ratio <= 0:
        raise ValueError("w_c_ratio must be > 0")
    if min(cement_sg, fine_agg_sg, coarse_agg_sg) <= 0:
        raise ValueError("specific gravities must be > 0")
    if fine_agg_ratio < 0 or coarse_agg_ratio < 0:
        raise ValueError("aggregate ratios must be >= 0")
    if float(dune_sand_pct) != 0.0:
        raise ValueError(
            "dune_sand_pct is not applied in the absolute-volume mix "
            "(no dune-sand SG is defined). Omit it or pass 0."
        )
    cement_tonnes = 1.0 / (w_c_ratio / 1.0 + 1.0 / cement_sg + fine_agg_ratio / fine_agg_sg + coarse_agg_ratio / coarse_agg_sg)
    cement_kg = round(cement_tonnes * 1000, 0)
    water_litres = round(cement_kg * w_c_ratio, 0)
    fine_kg = round(cement_kg * fine_agg_ratio, 0)
    coarse_kg = round(cement_kg * coarse_agg_ratio, 0)
    return {
        "w_c_ratio": w_c_ratio,
        "cement_kg_m3": cement_kg,
        "water_litres_m3": water_litres,
        "fine_aggregate_kg_m3": fine_kg,
        "coarse_aggregate_kg_m3": coarse_kg,
        "total_weight_kg_m3": cement_kg + water_litres + fine_kg + coarse_kg,
        "proportions": f"1:{written_in_full(fine_agg_ratio)}:{written_in_full(coarse_agg_ratio)}",
    }

#: Declared constants of concrete_mix_slip_form. None has a source on record,
#: so each comes back marked as still needing one.
_SLIP_FORM_K = Constants(
    w_c_ratio=Constant(0.42, "ratio", "water-cement ratio of the slip-form mix"),
    fine_agg_ratio=Constant(2.0, "ratio", "fine aggregate parts per part of cement"),
    coarse_agg_ratio=Constant(2.6, "ratio", "coarse aggregate parts per part of cement"),
    slump_mm=Constant(150, "mm", "target slump"),
    slump_tolerance_mm=Constant(30, "mm", "slump tolerance either way"),
    retarder_20c_lit_m3=Constant(3.8, "L/m3", "retarder dose at 20 degC"),
    retarder_10c_lit_m3=Constant(2.9, "L/m3", "retarder dose at 10 degC"),
    max_concrete_temp_c=Constant(32, "degC", "highest concrete temperature"),
    cube_strength_low_n_mm2=Constant(50, "N/mm2", "28-day cube strength, lower end"),
    cube_strength_high_n_mm2=Constant(55, "N/mm2", "28-day cube strength, upper end"),
)


@formula(
    owner='design',
    display_name='Slip-form concrete mix',
    description=(
        'One fixed, indicative mix for slip-formed concrete. It takes no inputs: the result says it is '
        'indicative and names any figure that was given and not applied.'
    ),
    inputs={},
    outputs={'indicative': '-', 'not_applied': '-', 'cube_strength_n_mm2': 'N/mm2', 'slump_mm': 'mm', 'max_concrete_temp_c': 'degC', 'retarder_10c_lit_m3': 'L/m3', 'retarder_20c_lit_m3': 'L/m3'},
)
def concrete_mix_slip_form(**given: Any) -> Dict[str, Any]:
    """Slip-forming mix: 1:2:2.6, W/C=0.42, slump=150 +/- 30 mm.

    The mix is fixed. A figure given beside the name does not raise (live
    probes send slump/w_c with it) and does not change the mix: the result
    names it under ``not_applied``.
    """
    k = _SLIP_FORM_K
    mix: Dict[str, Any] = concrete_mix_design_sg(
        w_c_ratio=k.w_c_ratio, fine_agg_ratio=k.fine_agg_ratio, coarse_agg_ratio=k.coarse_agg_ratio)
    mix["slump_mm"] = f"{written_in_full(k.slump_mm)} +/- {written_in_full(k.slump_tolerance_mm)}"
    mix["retarder_20c_lit_m3"] = k.retarder_20c_lit_m3
    mix["retarder_10c_lit_m3"] = k.retarder_10c_lit_m3
    mix["max_concrete_temp_c"] = k.max_concrete_temp_c
    mix["cube_strength_n_mm2"] = (f"{written_in_full(k.cube_strength_low_n_mm2)}-"
                                  f"{written_in_full(k.cube_strength_high_n_mm2)} @ 28 days")
    mix["indicative"] = True
    mix["note"] = ("Indicative figures with no source on record, not a designed mix: "
                   "the project's approved mix design comes first.")
    ignored = sorted(key for key, value in given.items() if value not in (None, ""))
    if ignored:
        mix["not_applied"] = ignored
        mix["note"] += f" Given but not applied: {', '.join(ignored)}."
    return mix

@formula(
    owner='design',
    display_name='Concrete modulus of elasticity',
    description=(
        'Modulus of elasticity of concrete from its compressive strength, in MPa: ACI 318-19 by default '
        '(named as the assumed code) and EN 1992-1-1 Table 3.1 when the Eurocode is named; the '
        'metric-technical form, in kg/cm2 with its MPa conversion, only when it is asked for. The result '
        'names its unit. A code that is none of these, such as BS 8110, is refused by name.'
    ),
    inputs={
        'fck_n_mm2': Param('N/mm2', 5, 150, label='characteristic concrete strength', grade='concrete'),
        'code': _MODULUS_CODES.param,
    },
    outputs={'value': 'MPa', 'unit': '-', 'value_mpa': 'MPa'},
)
def modulus_of_elasticity_concrete(
    fck_n_mm2: float, code: str = US,
) -> dict:
    """Concrete modulus of elasticity, with its unit stated.

    * ``aci`` (default): ACI 318-19 Eq. 19.2.2.1b SI form, Ec = 4700 sqrt(f'c)
      in MPa -- for C35, 27,806 MPa.
    * ``eurocode``: EN 1992-1-1 Table 3.1, Ecm = 22 (fcm / 10)^0.3 GPa with
      fcm = fck + 8 MPa, given in MPa -- for C30, 32,837 MPa.
    * ``metric_technical``, only when asked for: Ec = 15000 sqrt(f'c) with
      f'c in kg/cm2 (1 N/mm2 = 10.197 kg/cm2), in kg/cm2 with its MPa
      conversion -- for C35, 283,375 kg/cm2.

    A live concrete-modulus ask once printed the kg/cm2 figure divided by 10
    as MPa; the value carries its unit and every conversion is done here.
    """
    form, refused = read_design_code(code, _MODULUS_CODES)
    if refused:
        return refused
    fck = float(fck_n_mm2)
    if form == EUROCODE:
        fcm = fck + 8.0
        ecm_mpa = round(22000.0 * (fcm / 10.0) ** 0.3, 0)
        return {
            "value": ecm_mpa,
            "unit": "MPa",
            "standard": "EN 1992-1-1 Table 3.1: Ecm = 22*(fcm/10)^0.3 GPa, fcm = fck + 8 MPa",
            "note": f"fcm = {written_in_full(fck)} + 8 = {written_in_full(fcm)} MPa; "
                    f"Ecm = 22*({written_in_full(fcm)}/10)^0.3 = {ecm_mpa / 1000:.2f} GPa = {written_in_full(ecm_mpa)} MPa.",
        }
    if form == METRIC_TECHNICAL:
        ec_kg_cm2 = round(15000 * math.sqrt(fck * 10.197), 0)
        return {
            "value": ec_kg_cm2,
            "unit": "kg/cm2",
            "value_mpa": round(ec_kg_cm2 * 0.0980665, 0),
            "standard": "15000*sqrt(f'c) with f'c in kg/cm2 (metric-technical form)",
        }
    ec_mpa = round(4700 * math.sqrt(fck), 0)
    return {
        "value": ec_mpa,
        "unit": "MPa",
        "standard": "ACI 318-19 Eq. 19.2.2.1b (SI): 4700*sqrt(f'c)",
    }

# A beam's second moment of area is quoted in m4 in a question and consumed in
# mm4 by every formula below -- 1e12 apart. Taking the stated number at face
# value returns a deflection in kilometres and prints it as millimetres, so an
# implausibly small value is refused rather than used. The smallest real
# section is orders above 1 mm4 (a 10 mm square bar is 833).
_I_MM4_FLOOR = 1.0

def _second_moment_mm4(i_mm4: float) -> float:
    """Check the second moment of area is in mm4, refusing a unit mix-up."""
    if i_mm4 <= 0:
        raise ValueError("i_mm4 must be > 0")
    if i_mm4 < _I_MM4_FLOOR:
        raise ValueError(
            f"i_mm4={i_mm4:g} is too small to be mm4 -- a value this size is "
            "in m4; multiply it by 1e12 (1 m4 = 1e12 mm4) and call again")
    return float(i_mm4)

@formula(
    owner='design',
    display_name='Beam deflection under a uniform load',
    description='Midspan deflection of a simply supported beam under a uniformly distributed load.',
    inputs={
        'w_kn_m': Param('kN/m', 0, 100000, label='uniform load'),
        'span_m': Param('m', 0, 200, label='span'),
        'ec_mpa': Param('MPa', 100, 300000, label='modulus of elasticity'),
        'i_mm4': Param('mm4', 1, 1e15, label='second moment of area'),
    },
    outputs={'deflection': 'mm'},
)
def beam_deflection_ss_udl(w_kn_m: float, span_m: float, ec_mpa: float, i_mm4: float) -> float:
    """Simply supported, UDL: delta = 5wL^4 / (384EI). Returns mm."""
    if span_m < 0 or w_kn_m < 0:
        raise ValueError("span_m and w_kn_m must be >= 0")
    if ec_mpa <= 0:
        raise ValueError("ec_mpa must be > 0")
    i_mm4 = _second_moment_mm4(i_mm4)
    w_n_mm = w_kn_m  # kN/m = N/mm
    l_mm = span_m * 1e3
    return round((5 * w_n_mm * l_mm**4) / (384 * ec_mpa * i_mm4), 2)

@formula(
    owner='design',
    display_name='Cantilever deflection under a uniform load',
    description='Tip deflection of a cantilever under a uniformly distributed load.',
    inputs={
        'w_kn_m': Param('kN/m', 0, 100000, label='uniform load'),
        'span_m': Param('m', 0, 200, label='span'),
        'ec_mpa': Param('MPa', 100, 300000, label='modulus of elasticity'),
        'i_mm4': Param('mm4', 1, 1e15, label='second moment of area'),
    },
    outputs={'deflection': 'mm'},
)
def beam_deflection_cantilever_udl(w_kn_m: float, span_m: float, ec_mpa: float, i_mm4: float) -> float:
    """Cantilever, UDL: delta = wL^4 / (8EI). Returns mm."""
    if span_m < 0 or w_kn_m < 0:
        raise ValueError("span_m and w_kn_m must be >= 0")
    if ec_mpa <= 0:
        raise ValueError("ec_mpa must be > 0")
    i_mm4 = _second_moment_mm4(i_mm4)
    w_n_mm = w_kn_m
    l_mm = span_m * 1e3
    return round((w_n_mm * l_mm**4) / (8 * ec_mpa * i_mm4), 2)

@formula(
    owner='design',
    display_name='Cantilever deflection under a point load',
    description='Tip deflection of a cantilever under a point load at its free end.',
    inputs={
        'p_kn': Param('kN', 0, 1e6, label='point load'),
        'span_m': Param('m', 0, 200, label='span'),
        'ec_mpa': Param('MPa', 100, 300000, label='modulus of elasticity'),
        'i_mm4': Param('mm4', 1, 1e15, label='second moment of area'),
    },
    outputs={'deflection': 'mm'},
)
def beam_deflection_cantilever_point_load(p_kn: float, span_m: float, ec_mpa: float, i_mm4: float) -> float:
    """Cantilever, point load at the tip: delta = PL^3 / (3EI). Returns mm.

    Distinct from ``beam_deflection_cantilever_udl``: substituting a point
    load into wL^4/8EI overstates a 4 m / 30 kN tip deflection by half.
    """
    if span_m < 0 or p_kn < 0:
        raise ValueError("span_m and p_kn must be >= 0")
    if ec_mpa <= 0:
        raise ValueError("ec_mpa must be > 0")
    i_mm4 = _second_moment_mm4(i_mm4)
    p_n = p_kn * 1e3
    l_mm = span_m * 1e3
    return round((p_n * l_mm**3) / (3 * ec_mpa * i_mm4), 2)

@formula(
    owner='design',
    display_name='Beam deflection under a central point load',
    description='Midspan deflection of a simply supported beam under a central point load.',
    inputs={
        'p_kn': Param('kN', 0, 1e6, label='point load'),
        'span_m': Param('m', 0, 200, label='span'),
        'ec_mpa': Param('MPa', 100, 300000, label='modulus of elasticity'),
        'i_mm4': Param('mm4', 1, 1e15, label='second moment of area'),
    },
    outputs={'deflection': 'mm'},
)
def beam_deflection_ss_point_load_midspan(p_kn: float, span_m: float, ec_mpa: float, i_mm4: float) -> float:
    """Simply supported, point load at midspan: delta = PL^3 / (48EI). Returns mm."""
    if span_m < 0 or p_kn < 0:
        raise ValueError("span_m and p_kn must be >= 0")
    if ec_mpa <= 0:
        raise ValueError("ec_mpa must be > 0")
    i_mm4 = _second_moment_mm4(i_mm4)
    p_n = p_kn * 1e3
    l_mm = span_m * 1e3
    return round((p_n * l_mm**3) / (48 * ec_mpa * i_mm4), 2)

@formula(
    owner='design',
    display_name='Shrinkage as an equivalent temperature drop',
    description='Converts a shrinkage strain to the equivalent temperature drop.',
    inputs={
        'shrinkage_strain': Param('ratio', 0, 0.01, label='shrinkage strain'),
        'alpha_c': Param('1/degC', 0, 0.001, above_lo=True, label='coefficient of thermal expansion'),
    },
    outputs={'shrinkage_strain': '-', 'equivalent_temp_drop_c': 'degC'},
)
def thermal_shrinkage_equivalence(shrinkage_strain: float = 0.0002, alpha_c: float = 10e-6) -> Dict[str, float]:
    """Convert shrinkage strain to equivalent temperature drop: delta_t = epsilon_sh / alpha_c."""
    if alpha_c <= 0:
        raise ValueError("alpha_c must be > 0")
    return {
        "shrinkage_strain": shrinkage_strain,
        "equivalent_temp_drop_c": round(shrinkage_strain / alpha_c, 1),
    }

#: Declared constants of unit_weight_concrete.
_CONCRETE_WEIGHT_K = Constants(
    reinforced=Constant(2500, "kg/m3", "unit weight of reinforced concrete",
                        source="knowledge entry foundation.floor_counterweight (concrete at 2.5 t/m3)"),
    plain=Constant(2400, "kg/m3", "unit weight of plain concrete"),
    plain_low=Constant(2330, "kg/m3", "unit weight of plain concrete, lower end"),
    plain_high=Constant(2470, "kg/m3", "unit weight of plain concrete, upper end"),
)


@formula(
    owner='design',
    display_name='Concrete unit weight',
    description=(
        'Indicative unit weight of plain or reinforced concrete, flagged as indicative in the result. '
        'It takes no measured or specified figure.'
    ),
    inputs={
        'reinforced': Param('-', label='reinforced concrete'),
    },
    outputs={'unit_weight_kg_m3': 'kg/m3', 'type': '-', 'range_kg_m3': 'kg/m3', 'indicative': '-'},
)
def unit_weight_concrete(reinforced: bool = True) -> Dict[str, Any]:
    """Unit weight: RC = 2500 kg/m3, plain = 2400 kg/m3 (range 2330-2470)."""
    k = _CONCRETE_WEIGHT_K
    flag = {
        "indicative": True,
        "note": "Indicative default, not a measured figure: the project's own unit weight comes first.",
    }
    if reinforced:
        return {"unit_weight_kg_m3": k.reinforced, "type": "Reinforced Concrete", **flag}
    return {"unit_weight_kg_m3": k.plain, "type": "Plain Concrete",
            "range_kg_m3": (k.plain_low, k.plain_high), **flag}

@formula(
    owner='design',
    display_name='Shear stress check',
    description='Nominal shear stress on a section from shear force, width and effective depth.',
    inputs={
        'v_kn': Param('kN', 0, 1e6, label='shear force'),
        'b_mm': Param('mm', 20, 10000, label='section width'),
        'd_mm': Param('mm', 20, 10000, label='effective depth'),
    },
    outputs={'shear_force_kn': 'kN', 'width_mm': 'mm', 'effective_depth_mm': 'mm', 'shear_stress_n_mm2': 'N/mm2'},
)
def shear_stress_check(v_kn: float, b_mm: float, d_mm: float) -> Dict[str, float]:
    """Shear stress: v = V/(b x d) in N/mm2."""
    return {
        "shear_force_kn": v_kn, "width_mm": b_mm, "effective_depth_mm": d_mm,
        "shear_stress_n_mm2": round((v_kn * 1000) / (b_mm * d_mm), 3),
    }

#: Declared constants of post_tensioning_force (D1 rule C).
_PT_K = Constants(
    concrete_unit_weight=Constant(25.0, "kN/m3", "unit weight of reinforced concrete (self-weight when no dead load is given)",
                                  source="EN 1991-1-1 Table A.1 (reinforced concrete, normal weight)"),
    balanced_dead_load_share=Constant(0.75, "ratio", "share of the dead load the tendons balance"),
    strand_fill=Constant(0.78, "ratio", "7-wire strand steel area over its circumscribed circle",
                         source="ASTM A416 / EN 10138 (12.7 mm strand, 98.7 mm2 nominal area)"),
)


@formula(
    owner='design',
    display_name='Post-tensioning force',
    description=(
        'Post-tensioning force that balances a share of the dead load of a slab strip, from span and '
        'tendon drape, and the load left for the strip to carry in bending: the rest of the dead load '
        'and all of the live load. Every figure is for the strip width, 1 m unless given.'
    ),
    inputs={
        'span_m': Param('m', 0, 200, above_lo=True, label='span'),
        'slab_thickness_m': Param('m', 0, 5, above_lo=True, label='slab thickness'),
        'live_load_kn_m2': Param('kN/m2', 0, 100, label='live load'),
        'dead_load_kn_m2': Param('kN/m2', 0, 1000, label='dead load'),
        'tendon_stress_n_mm2': Param('N/mm2', 100, 2500, label='tendon stress'),
        'tendon_diameter_mm': Param('mm', 3, 50, label='tendon diameter'),
        'eccentricity_ratio': Param('ratio', 0, 1, above_lo=True, label='eccentricity ratio'),
        'strip_width_m': Param('m', 0, 100, above_lo=True, label='strip width'),
    },
    outputs={'tendon_force_kn': 'kN', 'tendon_area_mm2': 'mm2', 'num_strands': '-', 'balanced_load_kn_m': 'kN/m', 'unbalanced_load_kn_m': 'kN/m', 'strip_width_m': 'm', 'eccentricity_mm': 'mm', 'cable_profile': '-'},
)
def post_tensioning_force(
    span_m: float, slab_thickness_m: float, live_load_kn_m2: float,
    dead_load_kn_m2: Optional[float] = None,
    tendon_stress_n_mm2: float = 1300.0,
    tendon_diameter_mm: float = 12.7,
    eccentricity_ratio: float = 0.15,
    strip_width_m: float = 1.0,
) -> Dict[str, Any]:
    """PT force: P = w x L^2 / (8 x e), balancing 75% of DL.

    The dead and live loads are pressures (kN/m2); times the strip width
    they are the line loads (kN/m) the tendons and the strip carry. The live
    load does not enter the force: it is part of the unbalanced load.
    """
    for name, size in (("span_m", span_m), ("slab_thickness_m", slab_thickness_m), ("strip_width_m", strip_width_m)):
        if size <= 0:
            raise ValueError(f"{name} must be > 0")
    if dead_load_kn_m2 is None:
        dead_load_kn_m2 = slab_thickness_m * _PT_K.concrete_unit_weight
    e = eccentricity_ratio * slab_thickness_m
    balanced = dead_load_kn_m2 * _PT_K.balanced_dead_load_share * strip_width_m
    unbalanced = (dead_load_kn_m2 + live_load_kn_m2) * strip_width_m - balanced
    if e <= 0 and balanced * span_m > 0:
        return {"error": "With no eccentricity the tendons are straight and balance no load: "
                         "give an eccentricity_ratio and a slab_thickness_m above 0."}
    force_kn = balanced * span_m**2 / (8 * e) if e > 0 else 0
    area_mm2 = (force_kn * 1000) / tendon_stress_n_mm2
    # 7-wire strand fill ≈ 0.78 (ASTM A416 / EN 10138: 12.7 mm → 98.7 mm²).
    strand_area = _PT_K.strand_fill * math.pi * (tendon_diameter_mm / 2)**2
    strands = math.ceil(area_mm2 / strand_area) if strand_area > 0 else 0
    return {
        "tendon_force_kn": round(force_kn, 1),
        "tendon_area_mm2": round(area_mm2, 1),
        "num_strands": strands,
        "balanced_load_kn_m": round(balanced, 2),
        "unbalanced_load_kn_m": round(unbalanced, 2),
        "strip_width_m": strip_width_m,
        "eccentricity_mm": round(e * 1000, 1),
        "cable_profile": f"parabolic, e={e*1000:.0f}mm midspan",
    }

@formula(
    owner='design',
    display_name='Composite column comparison',
    description='Compares a composite column (a structural steel section filled with or encased in concrete) against a reinforced concrete column for a given axial load.',
    inputs={
        'axial_load_kn': Param('kN', 0, 1e7, label='axial load'),
        'column_diameter_mm': Param('mm', 100, 10000, label='column diameter'),
        'concrete_grade_n_mm2': Param('N/mm2', 5, 150, label='concrete strength', grade='concrete'),
        'use_i_beam': Param('-', label='use an I-beam'),
        'i_beam_weight_t': Param('t', 0, 1000, label='steel section weight'),
        'steel_area_mm2': Param('mm2', 0, 1e8, label='structural steel area'),
        'steel_fy_mpa': Param('MPa', 100, 2000, label='structural steel yield strength', grade='steel'),
        'rebar_area_mm2': Param('mm2', 0, 1e8, label='reinforcement area'),
        'rebar_fy_mpa': Param('MPa', 100, 2000, label='reinforcement yield strength', grade='rebar'),
    },
    outputs={'option_a': '-', 'option_b': '-', 'sections_carrying_the_load': '-'},
)
def composite_column_design(
    axial_load_kn: float, column_diameter_mm: float,
    concrete_grade_n_mm2: Optional[float] = None,
    use_i_beam: bool = True, i_beam_weight_t: Optional[float] = None,
    steel_area_mm2: Optional[float] = None, steel_fy_mpa: Optional[float] = None,
    rebar_area_mm2: Optional[float] = None, rebar_fy_mpa: Optional[float] = None,
) -> Dict[str, Any]:
    """Compares two different columns of one diameter under an axial load.

    A composite column is a structural steel section filled with plain concrete
    or encased in concrete: it needs its steel section's area, and any
    reinforcement area given is counted in it too (the As*fsd term below). A
    reinforced concrete column is rebar and concrete cast in a shutter: it is
    worked only from its reinforcement area. Neither stands in for the other,
    so one whose own steel is not given is named, not worked. The strengths of
    the concrete and of each steel given are the project's: one that is not
    given is asked for by name, never assumed.

    Cross-section resistance, EN 1994-1-1 §6.7.3.2:
    Npl,Rd = Aa*fyd + 0.85*Ac*fcd + As*fsd, fcd = fck/γc (γc = 1.5),
    fyd = fy/γM0 (γM0 = 1.0), fsd = fsk/γs (γs = 1.15). Ac is the concrete
    area inside the gross section. A section mass is not an area, so
    ``i_beam_weight_t`` does not change the resistance.
    """
    if column_diameter_mm <= 0:
        raise ValueError("column_diameter_mm must be > 0")
    if axial_load_kn < 0:
        raise ValueError("axial_load_kn must be >= 0")
    if any(v is not None and v <= 0 for v in (concrete_grade_n_mm2, steel_fy_mpa, rebar_fy_mpa)):
        raise ValueError("concrete_grade_n_mm2, steel_fy_mpa and rebar_fy_mpa must be > 0")
    # Either column's own steel is what the call gives; the one not given is None.
    section, rebar = float(steel_area_mm2 or 0), float(rebar_area_mm2 or 0)
    if section < 0 or rebar < 0:
        raise ValueError("steel and reinforcement areas must be >= 0")
    gross = math.pi * (column_diameter_mm / 2) ** 2
    steel = section if use_i_beam else 0.0
    left_out = (f"The {written_in_full(section)} mm2 of structural steel given is not counted, because use_i_beam "
                "is false." if section > steel else "")
    if steel + rebar > gross:
        raise ValueError("steel plus reinforcement area exceeds the gross section")
    if steel <= 0 and rebar <= 0:
        if left_out:
            return {
                "status": "error",
                "missing": ["rebar_area_mm2"],
                "error": (f"{left_out} Give use_i_beam true to work the composite column, or rebar_area_mm2 and "
                          "rebar_fy_mpa for a reinforced concrete column."),
            }
        return {
            "status": "error",
            "missing": ["steel_area_mm2", "rebar_area_mm2"],
            "error": (
                "A column is worked from its steel. Give steel_area_mm2 for a composite column (a "
                "structural steel section filled with or encased in concrete), rebar_area_mm2 for a "
                "reinforced concrete column, or both to compare them, with the strength of each and of "
                "the concrete."
            ),
        }
    unstated = [name for name, value, used in (
        ("concrete_grade_n_mm2", concrete_grade_n_mm2, True),
        ("steel_fy_mpa", steel_fy_mpa, steel > 0),
        ("rebar_fy_mpa", rebar_fy_mpa, rebar > 0),
    ) if used and value is None]
    if unstated:
        return {
            "status": "error",
            "missing": unstated,
            "error": (f"The columns need {' and '.join(unstated)}: the strength is the project's material "
                      "and is not assumed."),
        }
    fcd = float(concrete_grade_n_mm2) / 1.5
    grade = written_in_full(concrete_grade_n_mm2)

    def option(kind: str, steel_area: float, own_steel: float, needs: str) -> Dict[str, Any]:
        if own_steel <= 0:
            return {"type": kind, "not_worked": "use_i_beam is false" if left_out and needs == "steel_area_mm2" else f"needs {needs}"}
        capacity = (
            steel_area * float(steel_fy_mpa or 0)
            + 0.85 * (gross - steel_area - rebar) * fcd
            + rebar * (float(rebar_fy_mpa or 0) / 1.15)
        ) / 1000.0
        return {"type": kind, "capacity_kn": round(capacity, 0), "section_carries_load": capacity >= axial_load_kn}

    options = {
        "A": option(f"composite column, structural steel section with C{grade} concrete",
                    steel, steel, "steel_area_mm2"),
        "B": option(f"reinforced concrete column, C{grade} with rebar", 0.0, rebar, "rebar_area_mm2"),
    }
    note = (
        "EN 1994-1-1 §6.7.3.2, resistance of the cross-section to axial load only: buckling and "
        "bending are separate checks, so it does not say that a column is safe. The concrete factor 0.85 is the one for an encased section; "
        "the code allows 1.0 for a filled one."
    )
    if steel > 0 and rebar > 0:
        note += (
            f" The composite column counts the {written_in_full(rebar)} mm2 of reinforcement as well as its "
            "steel section."
        )
    if left_out:
        note += f" {left_out}"
    if float(i_beam_weight_t or 0) > 0:
        note += (
            f" The section mass of {written_in_full(i_beam_weight_t)} t is not an area and does not "
            "enter the resistance; the structural steel is taken from steel_area_mm2."
        )
    carries = [k for k, o in options.items() if o.get("section_carries_load")]
    if carries:
        sections = " or ".join(carries)
    elif all("not_worked" not in o for o in options.values()):
        # both columns were worked and neither reaches the load
        sections = "NEITHER"
    else:
        # at least one column was not worked: name which falls short and which
        # was not worked, rather than a bare NEITHER that hides the gap
        sections = "; ".join(
            (f"{k} was not worked ({o['not_worked']})" if "not_worked" in o
             else f"the section of {k} does not carry the load")
            for k, o in options.items()
        )
    return {
        "option_a": options["A"],
        "option_b": options["B"],
        "sections_carrying_the_load": sections,
        "note": note,
        "concrete_area_mm2": round(gross - steel - rebar, 1),
    }

@formula(
    owner='design',
    display_name='Foundation bearing pressure',
    description='Bearing pressure under a foundation from load and area, and its factor of safety against the soil capacity.',
    inputs={
        'foundation_width_m': Param('m', 0, 100, label='foundation width'),
        'foundation_length_m': Param('m', 0, 100, label='foundation length'),
        'column_load_kn': Param('kN', 0, 1e7, label='column load'),
        'soil_bearing_capacity_kn_m2': Param('kN/m2', 0, 20000, label='allowable bearing capacity'),
        'foundation_depth_m': Param('m', 0, 50, label='foundation depth'),
        'soil_unit_weight_kn_m3': Param('kN/m3', 5, 30, label='soil unit weight'),
    },
    outputs={'bearing_pressure_kn_m2': 'kN/m2', 'net_pressure_kn_m2': 'kN/m2', 'fos_against_bearing': '-', 'bearing_ok': '-'},
)
def foundation_bearing_pressure(
    foundation_width_m: float, foundation_length_m: float,
    column_load_kn: float, soil_bearing_capacity_kn_m2: float,
    foundation_depth_m: float = 0.0,
    soil_unit_weight_kn_m3: Optional[float] = None,
) -> Dict[str, Any]:
    """q = P/A. The soil value is an allowable pressure, so it already
    includes the factor of safety. The foundation is adequate when the net
    pressure does not exceed that allowable (FOS >= 1). Requiring FOS >= 2
    applies a second factor. The net pressure takes off the soil removed above
    the founding level, so a depth needs the soil's own unit weight."""
    if foundation_width_m <= 0 or foundation_length_m <= 0:
        return {"error": "foundation_width_m and foundation_length_m must be > 0"}
    if foundation_depth_m > 0 and soil_unit_weight_kn_m3 is None:
        return {"error": "A foundation depth takes off the weight of the soil above it: "
                         "give the soil unit weight.",
                "needs_input": ["soil_unit_weight_kn_m3"]}
    area = foundation_width_m * foundation_length_m
    q = column_load_kn / area
    net_q = q - foundation_depth_m * (soil_unit_weight_kn_m3 or 0.0)
    fos = soil_bearing_capacity_kn_m2 / net_q if net_q > 0 else float("inf")
    return {
        "bearing_pressure_kn_m2": round(q, 2),
        "net_pressure_kn_m2": round(net_q, 2),
        "fos_against_bearing": round(fos, 2),
        "bearing_ok": fos >= 1.0,
    }

@formula(
    owner='design',
    display_name='Precast member erection demand',
    description=(
        'Erection demand of a precast member: member weight plus rigging, '
        'times the dynamic allowance, as a share of the allowable pick weight '
        'the caller states for the pick radius. That allowable is an input: it '
        'is not worked out here from the radius or the member length.'
    ),
    inputs={
        'beam_weight_t': Param('t', 0, 1000, label='member weight'),
        'beam_length_m': Param('m', 0, 200, label='member length'),
        'crane_capacity_t': Param('t', 0, 10000, above_lo=True, label='allowable pick weight'),
        'lift_radius_m': Param('m', 0, 200, label='pick radius'),
        'rigging_weight_t': Param('t', 0, 500, label='rigging weight'),
        'dynamic_factor': Param('factor', 1, 3, label='dynamic allowance'),
    },
    outputs={'effective_lift_weight_t': 't', 'utilization_pct': '%', 'is_safe': '-'},
)
def precast_beam_erection_check(
    beam_weight_t: float, *, crane_capacity_t: float,
    beam_length_m: Optional[float] = None, lift_radius_m: Optional[float] = None,
    rigging_weight_t: float = 0.5, dynamic_factor: float = 1.25,
) -> Dict[str, Any]:
    """Member weight plus rigging, times the dynamic allowance.

    The member length and the pick radius are not needed and change no
    figure: when given, the note says how each was taken.
    """
    if crane_capacity_t <= 0:
        raise ValueError("crane_capacity_t must be > 0")
    effective = (beam_weight_t + rigging_weight_t) * dynamic_factor
    util = effective / crane_capacity_t * 100
    at = f" of {written_in_full(lift_radius_m)} m" if lift_radius_m is not None else ""
    note = (f"The allowable pick weight of {written_in_full(crane_capacity_t)} t is taken as the one "
            f"at the pick radius{at}; it is not worked out here.")
    if beam_length_m is not None:
        note += f" The member length of {written_in_full(beam_length_m)} m does not enter the check."
    return {
        "effective_lift_weight_t": round(effective, 2),
        "utilization_pct": round(util, 1),
        "is_safe": util <= 100,
        "note": note,
    }
