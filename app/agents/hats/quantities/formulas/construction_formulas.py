"""Formulas from app.lib.construction_formulas owned by the quantities hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A). Held to the
owner's standing decision policy (12 Dec 2026): no commercial or planning
figure is assumed, every percent is a percent (15 for 15 percent), and the
margin is the margin on selling price.
"""
from __future__ import annotations
from app.lib.formula_registry import Constant, Constants
from app.lib.formula_registry import Param, formula, written_in_full, percent_from_fraction
from typing import Any, Dict, Optional


def _percent_refusal(field: str, value: Any, *, margin: bool = False) -> Optional[str]:
    """Why a percent input cannot be read, or None. A figure strictly between
    0 and 1 is a fraction written into a percent field: refused, never
    multiplied by 100. A margin of 100 percent or more has no selling price."""
    v = float(value)
    if 0 < v < 1:
        return (f"{field} {written_in_full(v)} reads as a fraction, and {field} is in percent: "
                f"write {percent_from_fraction(v)} for {percent_from_fraction(v)} percent.")
    if margin and v >= 100:
        return ("margin must be less than 100 percent: margin_percent is the margin on "
                "selling price, so 100 or more leaves no selling price.")
    return None


def _positive_refusal(field: str, value: Any, why: str) -> Optional[str]:
    """Why an input that divides or scales the build-up cannot be 0 or less, or None."""
    return None if float(value) > 0 else f"{field} must be more than 0 (given {written_in_full(value)}): {why}."


def _negative_refusal(field: str, value: Any) -> Optional[str]:
    """Why a quantity below 0 cannot be priced, or None. A quantity of 0 is
    priced: the rate stands and the total is 0."""
    return None if float(value) >= 0 else f"{field} must be 0 or more (given {written_in_full(value)})."


def _first_refusal(*checks: Optional[str]) -> Optional[Dict[str, Any]]:
    named = [c for c in checks if c]
    return {"error": " ".join(named)} if named else None


#: Wrong-convention input names the cost build-ups refuse, each with the form
#: they take.
_PERCENT_REFUSES = {
    "markup_pct": ("markup_pct is not taken: give margin_percent, the margin on selling price "
                   "in percent (15 for 15 percent); selling = direct x (1 + indirect_percent/100) "
                   "/ (1 - margin_percent/100)."),
    "indirect_pct": ("indirect_pct is not taken: give indirect_percent, the indirect share on "
                     "direct cost in percent (18 for 18 percent)."),
}
_WASTE_PCT_REFUSES = {
    "waste_pct": "waste_pct is not taken: give waste_percent in percent (3 for 3 percent).",
    "waste_factor": "waste_factor is not taken: waste is a percent, give waste_percent (3 for 3 percent).",
}


@formula(
    owner='quantities',
    display_name='Crane hire cost',
    description='Crane cost over a hire period: dry hire, the crew the caller includes, and the quoted mobilisation and demobilisation.',
    inputs={
        'num_cranes': Param('count', 1, 100, label='number of cranes'),
        'duration_months': Param('month', 1, 240, label='duration'),
        'dry_hire_rate_per_month': Param('currency/month', 0, 1e9, label='dry hire rate per crane per month'),
        'include_operator': Param('-', label='include operator'),
        'include_riggers': Param('-', label='include riggers'),
        'mobilization_per_crane': Param('currency', 0, 1e9, label='mobilisation cost per crane'),
        'demobilization_per_crane': Param('currency', 0, 1e9, label='demobilisation cost per crane'),
        'operator_rate_per_month': Param('currency/month', 0, 1e9, label='operator cost per crane per month'),
        'riggers_rate_per_month': Param('currency/month', 0, 1e9, label='rigging crew cost per crane per month'),
        'remote_area_factor': Param('factor', 1, 3, label='remote area factor'),
        'crane_capacity_tons': Param('t', 0, 10000, above_lo=True, label='crane capacity (recorded, not priced)'),
        'currency': Param('-', label='currency of the rates'),
    },
    outputs={'num_cranes': '-', 'crane_capacity_tons': '-', 'duration_months': '-', 'dry_hire_per_month': 'currency/month', 'operator_per_month': 'currency/month', 'riggers_per_month': 'currency/month', 'remote_area_factor': '-', 'per_crane_monthly': 'currency/month', 'total_project_cost': 'currency', 'mobilization': 'currency', 'demobilization': 'currency', 'grand_total': 'currency', 'currency': '-'},
)
def crane_cost_estimate(
    num_cranes: int,
    duration_months: int,
    dry_hire_rate_per_month: float,
    include_operator: bool,
    include_riggers: bool,
    mobilization_per_crane: float,
    demobilization_per_crane: float,
    operator_rate_per_month: Optional[float] = None,
    riggers_rate_per_month: Optional[float] = None,
    remote_area_factor: Optional[float] = None,
    crane_capacity_tons: Optional[float] = None,
    currency: str = "",
) -> Dict[str, Any]:
    """
    Crane hire cost over a period. Every rate and lump sum is the PROJECT's,
    supplied by the caller (priced BOQ / quotation / a cited, dated rate
    item) -- no rate, ratio or currency is built in. Whether the operator and
    the rigging crew are included is the caller's statement, never assumed;
    an included crew needs its rate.

    per_crane_monthly = (dry hire + operator + riggers) x remote_area_factor;
    total = per_crane_monthly x cranes x months; mobilisation and
    demobilisation = the quoted lump sum per crane x cranes. The remote area
    factor is the caller's (1 for no uplift); it is a commercial choice, so
    it is required and never assumed. The crane capacity is recorded with
    the estimate; it does not enter the cost.
    """
    if remote_area_factor in (None, ""):
        return {"error": "remote_area_factor not given: give 1 for no remote-area uplift",
                "needs_input": ["remote_area_factor"]}
    remote_area_factor = float(remote_area_factor)
    missing = []
    if include_operator and operator_rate_per_month in (None, ""):
        missing.append("operator_rate_per_month")
    if include_riggers and riggers_rate_per_month in (None, ""):
        missing.append("riggers_rate_per_month")
    if missing:
        return {"error": "crew included but its rate was not given", "needs_input": missing}
    dry_hire_monthly = float(dry_hire_rate_per_month)
    operator_monthly = float(operator_rate_per_month) if include_operator else 0.0
    riggers_monthly = float(riggers_rate_per_month) if include_riggers else 0.0

    per_crane_monthly = (dry_hire_monthly + operator_monthly + riggers_monthly) * remote_area_factor
    total_project_cost = per_crane_monthly * num_cranes * duration_months
    mobilization = num_cranes * float(mobilization_per_crane)
    demobilization = num_cranes * float(demobilization_per_crane)

    return {
        "num_cranes": num_cranes,
        "crane_capacity_tons": crane_capacity_tons,
        "duration_months": duration_months,
        "dry_hire_per_month": dry_hire_monthly,
        "operator_per_month": operator_monthly,
        "riggers_per_month": riggers_monthly,
        "remote_area_factor": remote_area_factor,
        "per_crane_monthly": round(per_crane_monthly, 0),
        "total_project_cost": round(total_project_cost, 0),
        "mobilization": round(mobilization, 0),
        "demobilization": round(demobilization, 0),
        "grand_total": round(total_project_cost + mobilization + demobilization, 0),
        "currency": currency,
    }

#: Declared constants of cost_buildup_concrete (policy P2): the batch masses
#: of a normal-weight mix the material line is priced on.
_CONCRETE_K = Constants(
    aggregate_kg_m3=Constant(1839.0, "kg/m3", "combined aggregate in one cubic metre of concrete",
                             source="physical constant (batch mass of a normal-weight mix)"),
    water_l_m3=Constant(160.0, "L/m3", "mixing water in one cubic metre of concrete",
                        source="physical constant (batch water of a normal-weight mix)"),
)


#: The batch contents a real concrete mix can take, per cubic metre, each
#: in the unit its input is named for, with the unit a figure a thousand
#: times smaller is written in (owner's policy 12 Dec, P4). Cement: 50 kg
#: (lean or roller-compacted mass concrete) to 1000 kg (ultra-high
#: performance binder). Combined aggregate: 300 kg (lightweight) to 4000 kg
#: (heavyweight, barite or magnetite). Mixing water: 50 litres (roller-
#: compacted) to 400 litres.
_MIX_CONTENT_BOUNDS = {
    "cement_kg_m3": (50.0, 1000.0, "kg", "t", "cement content"),
    "aggregate_kg_m3": (300.0, 4000.0, "kg", "t", "combined aggregate"),
    "water_l_m3": (50.0, 400.0, "litres", "m3", "mixing water"),
}


def _mix_content_refusal(field: str, value: Any) -> Optional[str]:
    """Why a batch content per m3 is not one a real mix takes, or None. A
    figure a thousand times too small is a tonne or cubic-metre figure in a
    kg or litre field, and the refusal names the figure it would be."""
    lo, hi, unit, other, what = _MIX_CONTENT_BOUNDS[field]
    v = float(value)
    if lo <= v <= hi:
        return None
    text = (f"{field} {written_in_full(v)} is outside what a real mix takes: {what} is in {unit} "
            f"per m3 of concrete, {written_in_full(lo)} to {written_in_full(hi)}.")
    if lo <= v * 1000 <= hi:
        text += (f" If that figure is in {other} per m3, it is {written_in_full(v * 1000)} "
                 f"{unit} per m3.")
    return text


@formula(
    owner='quantities',
    display_name='Concrete cost build-up',
    description='Cost build-up of concrete per cubic metre from materials, labour, plant and overheads.',
    inputs={
        'quantity_m3': Param('m3', 0, 1e7, label='quantity'),
        'cement_kg_m3': Param('kg/m3', 50, 1000, label='cement content'),
        'cement_price_per_t': Param('currency/t', 0, 1e6, label='cement price'),
        'aggregate_price_per_t': Param('currency/t', 0, 1e6, label='aggregate price'),
        'water_price_per_m3': Param('currency/m3', 0, 100000, label='water price'),
        'microsilica_kg_m3': Param('kg/m3', 0, 200, label='microsilica content (0 when none)'),
        'microsilica_price_per_kg': Param('currency/kg', 0, 100000, label='microsilica price'),
        'plasticizer_lit_m3': Param('l/m3', 0, 100, label='plasticizer dose per m3 (0 when none)'),
        'plasticizer_price_per_lit': Param('currency/l', 0, 100000, label='plasticizer price'),
        'plant_cost_per_m3': Param('currency/m3', 0, 100000, label='plant cost'),
        'labour_cost_per_m3': Param('currency/m3', 0, 100000, label='labour cost'),
        'erection_per_m3': Param('currency/m3', 0, 100000, label='erection cost'),
        'power_per_m3': Param('currency/m3', 0, 100000, label='power cost'),
        'indirect_per_m3': Param('currency/m3', 0, 100000, label='indirect cost'),
        'indirect_percent': Param('%', 0, 100, label='indirect share on direct cost, percent'),
        'margin_percent': Param('%', 0, 100, label='margin on selling price, percent'),
        'waste_percent': Param('%', 0, 100, label='material waste, percent'),
        'aggregate_kg_m3': Param('kg/m3', 300, 4000, label='combined aggregate per m3 (physical constant 1839)'),
        'water_l_m3': Param('L/m3', 50, 400, label='mixing water per m3 (physical constant 160)'),
        'currency': Param('-', label='currency of the rates'),
    },
    outputs={'material_cost_per_m3': 'currency/m3', 'direct_cost_per_m3': 'currency/m3', 'selling_price_per_m3': 'currency/m3', 'total_project_value': 'currency'},
    main_output='selling_price_per_m3',
    refuses={**_PERCENT_REFUSES, **_WASTE_PCT_REFUSES},
)
def cost_buildup_concrete(
    quantity_m3: float,
    *,
    cement_kg_m3: float,
    cement_price_per_t: float,
    aggregate_price_per_t: float,
    water_price_per_m3: float,
    microsilica_kg_m3: float,
    microsilica_price_per_kg: float,
    plasticizer_lit_m3: float,
    plasticizer_price_per_lit: float,
    plant_cost_per_m3: float,
    labour_cost_per_m3: float,
    erection_per_m3: float,
    power_per_m3: float,
    indirect_per_m3: float,
    indirect_percent: float,
    margin_percent: float,
    waste_percent: float,
    aggregate_kg_m3: float = _CONCRETE_K.aggregate_kg_m3,
    water_l_m3: float = _CONCRETE_K.water_l_m3,
    currency: str = "",
) -> Dict[str, Any]:
    """Full concrete cost build-up per m3, from the project's own rates,
    contents and percentages (no built-in price, content or percentage).

    Waste is a material allowance in percent (3 for 3 percent): plant,
    labour, erection, power and the indirect per-m3 line are not wasted.
    The indirect percent is applied once, on that direct cost. The margin is
    the margin on selling price, in percent:

        selling = direct × (1 + indirect_percent/100) / (1 − margin_percent/100)

    so a margin of 100 percent or more is refused. Physical constants,
    used when not given and then listed with the result: combined
    aggregate 1839 kg/m3 (aggregate_kg_m3) and mixing water 160 L/m3
    (water_l_m3) of a normal-weight mix. A batch content outside what a
    real mix takes is refused naming its unit and range (cement 50 to 1000
    kg, aggregate 300 to 4000 kg, water 50 to 400 litres per m3), and a
    figure a thousand times smaller, written in t or m3, is named in kg or
    litres.
    """
    refused = _first_refusal(
        _negative_refusal("quantity_m3", quantity_m3),
        _mix_content_refusal("cement_kg_m3", cement_kg_m3),
        _mix_content_refusal("aggregate_kg_m3", aggregate_kg_m3),
        _mix_content_refusal("water_l_m3", water_l_m3),
        _percent_refusal("waste_percent", waste_percent),
        _percent_refusal("indirect_percent", indirect_percent),
        _percent_refusal("margin_percent", margin_percent, margin=True),
    )
    if refused:
        return refused
    waste = float(waste_percent) / 100.0
    indirect = float(indirect_percent) / 100.0
    margin = float(margin_percent) / 100.0
    cement_cost = (cement_kg_m3 / 1000) * cement_price_per_t
    aggregate_cost = (float(aggregate_kg_m3) / 1000) * aggregate_price_per_t
    water_cost = (float(water_l_m3) / 1000) * water_price_per_m3
    material_cost = (
        cement_cost
        + aggregate_cost
        + water_cost
        + (microsilica_kg_m3 * microsilica_price_per_kg)
        + (plasticizer_lit_m3 * plasticizer_price_per_lit)
    )
    wasted_material = material_cost * (1 + waste)
    direct = (
        wasted_material
        + plant_cost_per_m3
        + labour_cost_per_m3
        + erection_per_m3
        + power_per_m3
        + indirect_per_m3
    )
    selling = direct * (1 + indirect) / (1 - margin)
    selling_r = round(selling, 2)
    total_r = round(selling_r * quantity_m3, 0)
    _cu = f" {currency}" if currency else ""
    return {
        "material_cost_per_m3": round(material_cost, 2),
        "direct_cost_per_m3": round(direct, 2),
        "selling_price_per_m3": selling_r,
        "total_project_value": total_r,
        "note": (
            f"Material {material_cost:.2f}{_cu}/m3 × (1+{waste_percent:g}% waste) "
            f"= {wasted_material:.2f}; direct {direct:.2f}{_cu}/m3 "
            f"(plant, labour, erection, power and the indirect line are "
            f"not wasted); selling {selling_r:.2f}{_cu}/m3 "
            f"= direct × (1+{indirect_percent:g}%) / (1-{margin_percent:g}% margin on selling price); "
            f"total {total_r:.0f}{_cu} for {quantity_m3:g} m3."
        ),
        "currency": currency,
    }

@formula(
    owner='quantities',
    display_name='Reinforcement cost build-up',
    description='Cost build-up of reinforcement per tonne from material, fabrication, fixing and overheads.',
    inputs={
        'quantity_kg': Param('kg', 0, 1e8, above_lo=True, label='quantity'),
        'material_price_per_t': Param('currency/t', 0, 1e6, label='material price'),
        'labour_mhr_t': Param('man-hour/t', 0, 10000, label='labour hours per tonne'),
        'labour_rate_per_hr': Param('currency/h', 0, 100000, label='labour rate'),
        'crane_hr_t': Param('h/t', 0, 1000, label='crane hours per tonne'),
        'crane_rate_per_hr': Param('currency/h', 0, 1e6, label='crane rate'),
        'waste_percent': Param('%', 0, 100, label='material waste, percent'),
        'indirect_percent': Param('%', 0, 100, label='indirect share on direct cost, percent'),
        'margin_percent': Param('%', 0, 100, label='margin on selling price, percent'),
        'currency': Param('-', label='currency of the rates'),
    },
    outputs={'material_per_t': 'currency/t', 'labour_per_t': 'currency/t', 'equipment_per_t': 'currency/t', 'selling_price_per_t': 'currency/t', 'total_project_value': 'currency'},
    main_output='selling_price_per_t',
    refuses={**_PERCENT_REFUSES, **_WASTE_PCT_REFUSES},
)
def cost_buildup_rebar(
    quantity_kg: float,
    *,
    material_price_per_t: float,
    labour_mhr_t: float,
    labour_rate_per_hr: float,
    crane_hr_t: float,
    crane_rate_per_hr: float,
    waste_percent: float,
    indirect_percent: float,
    margin_percent: float,
    currency: str = "",
) -> Dict[str, float]:
    """Rebar cost build-up per tonne, from the project's own rates, labour
    and crane hours per tonne and percentages (none built in).

    material = t × price × (1 + waste_percent/100); labour = t × man-hours
    per tonne × rate; equipment = t × crane hours per tonne × rate;
    selling = direct × (1 + indirect_percent/100) / (1 − margin_percent/100),
    the margin being the margin on selling price (under 100 percent).
    """
    if float(quantity_kg) <= 0:
        return {"error": "quantity_kg must be more than 0: there is no price per tonne of nothing."}
    refused = _first_refusal(
        _percent_refusal("waste_percent", waste_percent),
        _percent_refusal("indirect_percent", indirect_percent),
        _percent_refusal("margin_percent", margin_percent, margin=True),
    )
    if refused:
        return refused
    qty_t = quantity_kg / 1000
    material = qty_t * material_price_per_t * (1 + float(waste_percent) / 100.0)
    labour = qty_t * labour_mhr_t * labour_rate_per_hr
    equipment = qty_t * crane_hr_t * crane_rate_per_hr
    direct = material + labour + equipment
    with_markup = direct * (1 + float(indirect_percent) / 100.0) / (1 - float(margin_percent) / 100.0)
    sell_t = round(with_markup / qty_t, 0)
    return {
        "material_per_t": round(material / qty_t, 0),
        "labour_per_t": round(labour / qty_t, 0),
        "equipment_per_t": round(equipment / qty_t, 0),
        "selling_price_per_t": sell_t,
        "total_project_value": round(sell_t * qty_t, 0),
        "currency": currency,
    }


@formula(
    owner='quantities',
    display_name='Formwork cost build-up',
    description='Cost build-up of formwork per square metre from materials, reuses, labour and overheads.',
    inputs={
        'area_m2': Param('m2', 0, 1e8, label='area'),
        'shuttering_supply_per_m2': Param('currency/m2', 0, 100000, label='shuttering supply cost'),
        'shuttering_uses': Param('count', 1, 1000, label='uses of one shuttering set before it is written off'),
        'scaffolding_per_m2_day': Param('currency/m2/day', 0, 10000, label='scaffolding cost'),
        'cycle_days': Param('days', 1, 365, label='formwork cycle'),
        'labour_mhr_m2': Param('man-hour/m2', 0, 1000, label='labour hours per m2'),
        'labour_rate_per_hr': Param('currency/h', 0, 100000, label='labour rate'),
        'crane_rate_per_hr': Param('currency/h', 0, 1e6, label='crane rate'),
        'crane_output_m2_hr': Param('m2/h', 0, 100000, above_lo=True, label='crane output'),
        'indirect_percent': Param('%', 0, 100, label='indirect share on direct cost, percent'),
        'margin_percent': Param('%', 0, 100, label='margin on selling price, percent'),
        'currency': Param('-', label='currency of the rates'),
    },
    outputs={'shuttering_per_m2': 'currency/m2', 'scaffolding_per_m2': 'currency/m2', 'material_per_m2': 'currency/m2', 'labour_per_m2': 'currency/m2', 'selling_price_per_m2': 'currency/m2', 'total_for_area': 'currency'},
    main_output='selling_price_per_m2',
    refuses=dict(_PERCENT_REFUSES),
)
def cost_buildup_formwork(
    area_m2: float,
    *,
    shuttering_supply_per_m2: float,
    shuttering_uses: int,
    scaffolding_per_m2_day: float,
    cycle_days: int,
    labour_mhr_m2: float,
    labour_rate_per_hr: float,
    crane_rate_per_hr: float,
    crane_output_m2_hr: float,
    indirect_percent: float,
    margin_percent: float,
    currency: str = "",
) -> Dict[str, float]:
    """Formwork cost build-up per m2, from the project's own rates, reuses,
    cycle, labour hours and crane output (none built in).

    shuttering = supply / uses; scaffolding = rate per m2-day × cycle days;
    labour = man-hours per m2 × rate; equipment = crane rate / crane output;
    selling = direct × (1 + indirect_percent/100) / (1 − margin_percent/100),
    the margin being the margin on selling price (under 100 percent).
    """
    refused = _first_refusal(
        _negative_refusal("area_m2", area_m2),
        _positive_refusal("shuttering_uses", shuttering_uses, "the supply is spread over the uses"),
        _positive_refusal("crane_output_m2_hr", crane_output_m2_hr, "the crane rate is spread over its output"),
        _percent_refusal("indirect_percent", indirect_percent),
        _percent_refusal("margin_percent", margin_percent, margin=True),
    )
    if refused:
        return refused
    shuttering = shuttering_supply_per_m2 / shuttering_uses
    scaffolding = scaffolding_per_m2_day * cycle_days
    material = shuttering + scaffolding
    labour = labour_mhr_m2 * labour_rate_per_hr
    equipment = crane_rate_per_hr / crane_output_m2_hr
    direct = material + labour + equipment
    with_markup = direct * (1 + float(indirect_percent) / 100.0) / (1 - float(margin_percent) / 100.0)
    return {
        "shuttering_per_m2": round(shuttering, 2),
        "scaffolding_per_m2": round(scaffolding, 2),
        "material_per_m2": round(material, 2),
        "labour_per_m2": round(labour, 2),
        "selling_price_per_m2": round(with_markup, 2),
        "total_for_area": round(with_markup * area_m2, 0),
        "currency": currency,
    }

@formula(
    owner='quantities',
    display_name='Mobilisation cost',
    description='Mobilisation cost for site set-up from its component items, at the project\'s own rates.',
    inputs={
        'num_personnel': Param('count', 1, 100000, label='number of personnel'),
        'duration_months': Param('month', 1, 240, label='duration'),
        'camp_type': Param('-', label='camp type'),
        'include_offices': Param('-', label='include offices'),
        'include_camp': Param('-', label='include camp'),
        'include_transport': Param('-', label='include transport'),
        'include_safety_medical': Param('-', label='include safety and medical'),
        'include_it': Param('-', label='include IT'),
        'include_warehouse_equipment': Param('-', label='include warehouse equipment'),
        'include_demobilization': Param('-', label='include demobilisation'),
        'remote_area_factor': Param('factor', 1, 3, label='remote area factor'),
        'office_rate_per_person_month': Param('currency/month', 0, 1e7, label='office cost per person per month'),
        'camp_rate_per_person_month': Param('currency/month', 0, 1e7, label='camp cost per person per month'),
        'transport_rate_per_person_month': Param('currency/month', 0, 1e7, label='transport cost per person per month'),
        'safety_medical_rate_per_person_month': Param('currency/month', 0, 1e7, label='safety and medical cost per person per month'),
        'it_rate_per_person_month': Param('currency/month', 0, 1e7, label='IT cost per person per month'),
        'office_setup_cost': Param('currency', 0, 1e10, label='office set-up cost'),
        'camp_setup_cost': Param('currency', 0, 1e10, label='camp set-up cost'),
        'safety_setup_cost': Param('currency', 0, 1e10, label='safety set-up cost'),
        'warehouse_equipment_cost': Param('currency', 0, 1e10, label='warehouse equipment cost'),
        'demobilization_cost': Param('currency', 0, 1e10, label='demobilisation cost'),
        'currency': Param('-', label='currency of the rates'),
    },
    outputs={'num_personnel': '-', 'duration_months': '-', 'camp_type': '-', 'remote_area_factor': '-', 'breakdown': '-', 'recurring_monthly': 'currency', 'total_recurring': 'currency', 'total_fixed': 'currency', 'grand_total': 'currency', 'currency': '-'},
    main_output='grand_total',
)
def mobilization_cost_estimate(
    num_personnel: int,
    duration_months: int,
    camp_type: str = "",
    include_offices: bool = True,
    include_camp: bool = True,
    include_transport: bool = True,
    include_safety_medical: bool = True,
    include_it: bool = True,
    include_warehouse_equipment: bool = True,
    include_demobilization: bool = True,
    remote_area_factor: Optional[float] = None,
    office_rate_per_person_month: Optional[float] = None,
    camp_rate_per_person_month: Optional[float] = None,
    transport_rate_per_person_month: Optional[float] = None,
    safety_medical_rate_per_person_month: Optional[float] = None,
    it_rate_per_person_month: Optional[float] = None,
    office_setup_cost: Optional[float] = None,
    camp_setup_cost: Optional[float] = None,
    safety_setup_cost: Optional[float] = None,
    warehouse_equipment_cost: Optional[float] = None,
    demobilization_cost: Optional[float] = None,
    currency: str = "",
) -> Dict[str, Any]:
    """
    Mobilisation cost for site set-up: offices, camp, transport,
    safety/medical, IT, warehouse equipment, demobilisation.

    The headcount and the duration are required: neither is ever filled
    in. Every rate and lump sum is the PROJECT's (priced BOQ / quotation),
    a required input for each item that is included; every item is
    included unless the caller switches it off, and an item switched off
    asks for nothing. ``camp_type`` is a label only. ``remote_area_factor``
    multiplies all lines; it is a commercial choice, so it is required and
    never assumed (1 for no uplift).
    """
    def _v(x):
        return float(x)

    if remote_area_factor in (None, ""):
        return {"error": "remote_area_factor not given: give 1 for no remote-area uplift",
                "needs_input": ["remote_area_factor"]}
    remote_area_factor = float(remote_area_factor)

    need = {
        "office_rate_per_person_month": include_offices,
        "office_setup_cost": include_offices,
        "camp_rate_per_person_month": include_camp,
        "camp_setup_cost": include_camp,
        "transport_rate_per_person_month": include_transport,
        "safety_medical_rate_per_person_month": include_safety_medical,
        "safety_setup_cost": include_safety_medical,
        "it_rate_per_person_month": include_it,
        "warehouse_equipment_cost": include_warehouse_equipment,
        "demobilization_cost": include_demobilization,
    }
    given = dict(locals())
    missing = [k for k, on in need.items() if on and given.get(k) in (None, "")]
    if missing:
        return {"error": "project rates not given", "needs_input": missing}

    office_pp = _v(office_rate_per_person_month) if include_offices else 0.0
    camp_pp = _v(camp_rate_per_person_month) if include_camp else 0.0
    transport_pp = _v(transport_rate_per_person_month) if include_transport else 0.0
    safety_pp = _v(safety_medical_rate_per_person_month) if include_safety_medical else 0.0

    total_monthly = (office_pp + camp_pp + transport_pp + safety_pp) * num_personnel * remote_area_factor

    office_setup = _v(office_setup_cost) if include_offices else 0.0
    camp_setup = _v(camp_setup_cost) if include_camp else 0.0
    safety_setup = _v(safety_setup_cost) if include_safety_medical else 0.0
    demobilization = _v(demobilization_cost) if include_demobilization else 0.0
    it_costs = (num_personnel * _v(it_rate_per_person_month) * duration_months) if include_it else 0.0
    warehouse_equip = _v(warehouse_equipment_cost) if include_warehouse_equipment else 0.0

    recurring = total_monthly * duration_months
    fixed = (office_setup + camp_setup + demobilization + safety_setup +
             it_costs + warehouse_equip) * remote_area_factor
    f = remote_area_factor
    return {
        "num_personnel": num_personnel,
        "duration_months": duration_months,
        "camp_type": camp_type,
        "remote_area_factor": remote_area_factor,
        "breakdown": {
            "offices": round((office_setup + office_pp * num_personnel * duration_months) * f, 0),
            "camp": round((camp_setup + camp_pp * num_personnel * duration_months) * f, 0),
            "transport": round(transport_pp * num_personnel * duration_months * f, 0),
            "safety_medical": round((safety_setup + safety_pp * num_personnel * duration_months) * f, 0),
            "it": round(it_costs * f, 0),
            "warehouse_equipment": round(warehouse_equip * f, 0),
            "demobilization": round(demobilization * f, 0),
        },
        "recurring_monthly": round(total_monthly, 0),
        "total_recurring": round(recurring, 0),
        "total_fixed": round(fixed, 0),
        "grand_total": round(recurring + fixed, 0),
        "currency": currency,
    }
