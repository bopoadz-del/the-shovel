"""Formulas from app.lib.construction_formulas_quantities owned by the quantities hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula
import math


_STEEL_DENSITY = 7850.0  # kg/m^3

_WEIGHT_TO_LENGTH_MODES = {
    "weight_to_length",
    "weight2length",
    "to_length",
    "metres_run",
    "meters_run",
    "metre_run",
    "meter_run",
}

def _given(value) -> bool:
    return value not in (None, "")


@formula(
    owner='quantities',
    display_name='Reinforcement weight',
    description='Mass of reinforcing bars from diameter and length, or the length from a mass.',
    inputs={
        'bar_diameter_mm': Param('mm', 4, 60, label='bar diameter'),
        'total_length_m': Param('m', 0, 1e8, above_lo=True, label='total length of all the bars'),
        'length_per_bar_m': Param('m', 0, 1e5, above_lo=True, label='length of one bar'),
        'quantity': Param('count', 1, 1e7, label='number of bars'),
        'density_kg_m3': Param('kg/m3', 1000, 20000, label='steel density'),
        'total_weight_kg': Param('kg', 0, 1e8, above_lo=True, label='total weight'),
        'total_mass_kg': Param('kg', 0, 1e8, above_lo=True, label='total mass'),
        'total_mass_t': Param('t', 0, 100000, above_lo=True, label='total mass in tonnes'),
        'mode': Param('-', label='calculation mode'),
    },
    outputs={'unit_mass_kg_m': 'kg/m', 'total_mass_kg': 'kg', 'total_mass_t': 't', 'total_length_m': 'm', 'length_per_bar_m': 'm', 'quantity': '-', 'metres_run': '-', 'mode': '-'},
)
def rebar_weight(
    bar_diameter_mm: float,
    total_length_m: float | None = None,
    length_per_bar_m: float | None = None,
    quantity: int | None = None,
    density_kg_m3: float = _STEEL_DENSITY,
    total_weight_kg: float | None = None,
    total_mass_kg: float | None = None,
    total_mass_t: float | None = None,
    mode: str = "",
) -> dict:
    """Mass of reinforcement bars from a length, or the metres run in a mass.

    Unit mass = (pi/4)*d^2 * density (kg/m), reproducing the standard
    bar-mass table (d=16 -> 1.578 kg/m). The steel density 7850 kg/m3 is a
    physical constant applied when the caller gives none, and the result
    lists it under the defaults used.

    Length to mass: ``total_length_m`` is the whole run of bar; for a
    number of bars give ``length_per_bar_m`` with ``quantity`` (total =
    length of one bar × number of bars). A total length with a number of
    bars is refused as two readings of one figure.

    Mass to length (``mode=weight_to_length``, or a mass with no length):
    the total metres run = mass / unit mass, and with ``quantity`` the
    length of one bar = total / number of bars. A length and a mass given
    together are refused: one is computed from the other.
    """
    d = float(bar_diameter_mm)
    area_m2 = math.pi / 4.0 * (d / 1000.0) ** 2
    unit_mass = area_m2 * density_kg_m3  # kg/m
    masses = [(k, v, scale) for k, v, scale in (("total_weight_kg", total_weight_kg, 1.0),
                                                ("total_mass_kg", total_mass_kg, 1.0),
                                                ("total_mass_t", total_mass_t, 1000.0)) if _given(v)]
    lengths = [k for k, v in (("total_length_m", total_length_m),
                              ("length_per_bar_m", length_per_bar_m)) if _given(v)]
    if len(masses) > 1:
        return {"error": (f"give one mass, not {len(masses)}: "
                          f"{', '.join(k for k, _v, _s in masses)} were all given.")}
    if len(lengths) > 1:
        return {"error": ("give total_length_m (the whole run) or length_per_bar_m with quantity, "
                          "not both.")}
    if masses and lengths:
        return {"error": (f"give a length or a mass, not both: {lengths[0]} and {masses[0][0]} were "
                          f"both given, and one is computed from the other.")}
    qty = int(quantity) if _given(quantity) else None
    want_length = str(mode or "").strip().lower() in _WEIGHT_TO_LENGTH_MODES or (masses and not lengths)

    if want_length:
        if not masses:
            return {
                "error": (
                    "rebar_weight needs bar_diameter_mm (mm) and either "
                    "total_length_m (m), length_per_bar_m with quantity, or "
                    "total_weight_kg (kg) with mode=weight_to_length."
                ),
                "needs_input": ["total_weight_kg"],
            }
        mass_kg = float(masses[0][1]) * masses[0][2]
        metres = mass_kg / unit_mass
        out = {
            "unit_mass_kg_m": round(unit_mass, 4),
            "total_mass_kg": round(mass_kg, 2),
            "total_mass_t": round(mass_kg / 1000.0, 4),
            "total_length_m": round(metres, 2),
            "metres_run": round(metres, 2),
            "mode": "weight_to_length",
            "standard": "BS 8666 / bar-mass relation",
            "note": (
                f"Unit mass = (pi/4)*({d}/1000)^2*{density_kg_m3:.0f} = "
                f"{unit_mass:.4f} kg/m; {mass_kg:g} kg / {unit_mass:.4f} "
                f"kg/m = {metres:.2f} m run."
            ),
        }
        if qty is not None:
            out["quantity"] = qty
            out["length_per_bar_m"] = round(metres / qty, 2)
            out["note"] += f" Over {qty} bars: {metres:.2f} / {qty} = {metres / qty:.2f} m each."
        return out

    if not lengths:
        return {
            "error": (
                "rebar_weight needs bar_diameter_mm (mm) and either "
                "total_length_m (m), length_per_bar_m with quantity, or "
                "total_weight_kg (kg) with mode=weight_to_length."
            ),
            "needs_input": ["total_length_m"],
        }
    if lengths[0] == "total_length_m":
        if qty is not None and qty != 1:
            return {"error": (f"total_length_m is the whole run of bar, so a number of bars ({qty}) "
                              f"cannot multiply it: give length_per_bar_m with quantity instead.")}
        run = float(total_length_m)
        working = f"x {run:g} m run"
    else:
        if qty is None:
            return {"error": "length_per_bar_m needs quantity, the number of bars.",
                    "needs_input": ["quantity"]}
        run = float(length_per_bar_m) * qty
        working = f"x {float(length_per_bar_m):g} m x {qty} bars"
    total = unit_mass * run
    out = {
        "unit_mass_kg_m": round(unit_mass, 4),
        "total_mass_kg": round(total, 2),
        "total_mass_t": round(total / 1000.0, 4),
        "total_length_m": round(run, 4),
        "standard": "BS 8666 / bar-mass relation",
        "note": (f"Unit mass = (pi/4)*({d}/1000)^2*{density_kg_m3:.0f} = "
                 f"{unit_mass:.4f} kg/m; {working} = {total:.2f} kg."),
    }
    if lengths[0] == "length_per_bar_m":
        out["quantity"] = qty
        out["length_per_bar_m"] = round(float(length_per_bar_m), 4)
    return out

@formula(
    owner='quantities',
    display_name='Reinforcement mass by area',
    description='Reinforcement mass for a slab or wall area from bar diameter and spacing.',
    inputs={
        'area_m2': Param('m2', 0, 1e8, label='area'),
        'spacing_mm': Param('mm', 10, 2000, label='bar spacing'),
        'bar_diameter_mm': Param('mm', 4, 60, label='bar diameter'),
        'both_ways': Param('-', label='both ways'),
        'density_kg_m3': Param('kg/m3', 1000, 20000, label='steel density'),
    },
    outputs={'bars_per_m': 'm', 'total_bar_length_m': 'm', 'total_mass_kg': 'kg', 'both_ways': '-'},
)
def rebar_by_area(
    area_m2: float,
    spacing_mm: float,
    bar_diameter_mm: float,
    both_ways: bool,
    density_kg_m3: float = _STEEL_DENSITY,
) -> dict:
    """Reinforcement mass for one layer of bars over a slab/wall area from a
    bar spacing. Bars per metre = 1000/spacing; length per m2 = bars/m (one
    way) x area; ``both_ways`` (required: one way or both is the caller's
    statement, never assumed) doubles it; bar mass per metre = pi/4 x d^2 x
    density. The steel density 7850 kg/m3 is a physical constant applied
    when the caller gives none, and the result lists it under the defaults
    used. The mass is of straight bars only: no laps, hooks, chairs or
    cover deductions are added or taken off."""
    d = float(bar_diameter_mm)
    unit_mass = math.pi / 4.0 * (d / 1000.0) ** 2 * density_kg_m3  # kg/m
    bars_per_m = 1000.0 / float(spacing_mm)
    length_per_m2 = bars_per_m  # 1 m run of bar per bar-line across a 1 m width
    ways = 2 if both_ways else 1
    total_length = length_per_m2 * float(area_m2) * ways
    total_mass = total_length * unit_mass
    return {
        "bars_per_m": round(bars_per_m, 3),
        "total_bar_length_m": round(total_length, 2),
        "total_mass_kg": round(total_mass, 2),
        "both_ways": both_ways,
        "standard": "geometry / bar-mass relation",
        "note": (f"bars per metre 1000/{spacing_mm} = {bars_per_m:.3f} (rounded); "
                 f"length = {area_m2} m2 x 1000/{spacing_mm} x {ways} way(s) = "
                 f"{total_length:.2f} m; unit mass = "
                 f"(pi/4)*({d}/1000)^2*{density_kg_m3:.15g} = {unit_mass:.4f} kg/m; "
                 f"mass = {area_m2} m2 x 1000/{spacing_mm} x {ways} way(s) x "
                 f"(pi/4)*({d}/1000)^2*{density_kg_m3:.15g} = {total_mass:.2f} kg; "
                 f"straight bars only, no laps, hooks or cover deductions."),
    }

def _floored(difference: float, reported: float) -> str:
    """The working for a quantity floored at zero: it states the floor it
    applied, so the printed line never reads ``a - b = 0`` for a negative."""
    if difference < 0:
        return f"{difference:.2f}, below zero: {reported:.2f}"
    return f"{reported:.2f}"

@formula(
    owner='quantities',
    display_name='Interior finishes take-off',
    description='Interior finish quantities (wall, ceiling, skirting) from a room take-off and the floor-to-ceiling height.',
    inputs={
        'floor_area_m2': Param('m2', 0, 1e8, label='floor area'),
        'perimeter_m': Param('m', 0, 100000, label='perimeter'),
        'room_count': Param('count', 1, 100000, label='number of rooms'),
        'floor_to_ceiling_m': Param('m', 0, 20, label='floor-to-ceiling height'),
        'door_width_m': Param('m', 0, 10, above_lo=True, label='door width'),
        'door_height_m': Param('m', 0, 10, above_lo=True, label='door height'),
        'doors_per_room': Param('count', 0, 50, label='doors per room (0 when none)'),
        'shared_wall_fraction': Param('fraction', 0, 1, label='shared-wall fraction'),
        'window_deduction_m2': Param('m2', 0, 1e7, label='window deduction (0 when none)'),
    },
    outputs={'floor_screed_m2': 'm2', 'floor_tiling_m2': 'm2', 'ceiling_finish_m2': 'm2', 'skirting_m': 'm', 'wall_paint_m2': 'm2', 'blockwork_m2': 'm2', 'gross_wall_face_m2': 'm2', 'door_deduction_m2': 'm2'},
)
def interior_finishes_takeoff(
    floor_area_m2: float,
    perimeter_m: float,
    room_count: int,
    floor_to_ceiling_m: float,
    doors_per_room: float,
    shared_wall_fraction: float,
    window_deduction_m2: float,
    door_width_m: float | None = None,
    door_height_m: float | None = None,
) -> dict:
    """Interior finishes quantities from a room take-off -- PROCESS, not facts.

    Every project-specific value is a PARAMETER: the floor-to-ceiling height,
    door schedule, and window deductions change per project and per floor, so
    none of them has a baked-in value here. ``floor_to_ceiling_m``, the doors
    per room and the window deduction are required (0 is stated, never
    assumed) -- calling without them is a refusal, not a guess; with doors,
    their width and height are required too. ``shared_wall_fraction``
    models internal walls being shared between two rooms (each wall face is
    counted once per room in the summed perimeters, so the wall ELEMENT area
    is that fraction of the summed face area, 0.5 when every wall is shared
    by two rooms); it is a required modelling input, stated in the basis.

    Outputs: screed/tiling/ceiling areas (= floor area), skirting length
    (perimeter minus door widths), wall paint area (perimeter x height minus
    door and window deductions), and blockwork element area (shared-wall
    fraction of the net wall face area). The ``basis`` echoes every input so
    the take-off is auditable line by line.
    """
    if floor_to_ceiling_m <= 0:
        return {
            "status": "error",
            "error": "floor_to_ceiling_m is required (> 0): the height varies "
                     "per project and per floor and is never assumed here. "
                     "Take it from the section drawing or project facts.",
        }
    if float(doors_per_room) > 0:
        missing = [k for k, v in (("door_width_m", door_width_m), ("door_height_m", door_height_m))
                   if v in (None, "")]
        if missing:
            return {"error": "doors per room were given without their size", "needs_input": missing}
    else:
        door_width_m = door_width_m if door_width_m not in (None, "") else 0.0
        door_height_m = door_height_m if door_height_m not in (None, "") else 0.0
    fa = float(floor_area_m2)
    pm = float(perimeter_m)
    rooms = int(room_count)
    h = float(floor_to_ceiling_m)
    doors_total = rooms * float(doors_per_room)
    door_area = float(door_width_m) * float(door_height_m)
    door_area_total = doors_total * door_area
    door_width_total = doors_total * float(door_width_m)

    gross_wall_face = pm * h
    paint_difference = gross_wall_face - door_area_total - float(window_deduction_m2)
    net_wall_paint = max(paint_difference, 0.0)
    blockwork = net_wall_paint * float(shared_wall_fraction)
    skirting_difference = pm - door_width_total
    skirting = max(skirting_difference, 0.0)

    return {
        "floor_screed_m2": round(fa, 2),
        "floor_tiling_m2": round(fa, 2),
        "ceiling_finish_m2": round(fa, 2),
        "skirting_m": round(skirting, 2),
        "wall_paint_m2": round(net_wall_paint, 2),
        "blockwork_m2": round(blockwork, 2),
        "gross_wall_face_m2": round(gross_wall_face, 2),
        "door_deduction_m2": round(door_area_total, 2),
        "standard": "geometry (parameterised process)",
        "basis": [
            f"floor area {fa} m2; perimeter {pm} m; rooms {rooms}",
            f"floor-to-ceiling {h} m (project input, not a default)",
            f"doors: {doors_per_room} per room x {rooms} rooms x "
            f"{door_width_m} x {door_height_m} m = {door_area_total:.2f} m2 deducted",
            f"window deduction {window_deduction_m2} m2 (project input)",
            f"shared wall fraction {shared_wall_fraction} (modelling parameter)",
            "wall paint = perimeter x height - doors - windows; "
            "blockwork = wall face x shared fraction; "
            "skirting = perimeter - door widths",
            f"wall paint = {pm} x {h} - {doors_per_room} x {rooms} x "
            f"{door_width_m} x {door_height_m} - {window_deduction_m2} = "
            f"{_floored(paint_difference, net_wall_paint)} m2",
            f"blockwork = ({pm} x {h} - {doors_per_room} x {rooms} x "
            f"{door_width_m} x {door_height_m} - {window_deduction_m2}) x "
            f"{shared_wall_fraction} = "
            f"{_floored(paint_difference * float(shared_wall_fraction), blockwork)} m2",
            f"skirting = {pm} - {doors_per_room} x {rooms} x {door_width_m} = "
            f"{_floored(skirting_difference, skirting)} m",
        ],
    }

@formula(
    owner='quantities',
    display_name='Estimate line cost split',
    description='Material, labour and plant split of one estimate line.',
    inputs={
        'quantity': Param('count', 0, 1e12, label='quantity'),
        'daily_output': Param('count/d', 0, 1e9, label='daily output'),
        'day_rate': Param('currency/d', 0, 1e9, label='day rate'),
        'material_rate_per_unit': Param('currency/count', 0, 1e9, label='material rate per unit'),
        'plant_fraction_of_labour': Param('ratio', 0, 10, label='plant cost as a fraction of labour (0 when none)'),
    },
    outputs={'quantity': '-', 'crew_days': 'days', 'labour_cost': 'currency', 'plant_cost': 'currency', 'material_cost': 'currency', 'total_cost': 'currency', 'total_is_partial': '-'},
)
def resource_line_cost(
    quantity: float,
    daily_output: float,
    day_rate: float,
    plant_fraction_of_labour: float,
    material_rate_per_unit: float | None = None,
) -> dict:
    """Material / labour / plant split for one estimate line -- PROCESS only.

    The productivity (daily output per tradesman) and the day rate vary per
    market, project, and even floor: both are required inputs, never
    defaults. Labour = quantity / daily_output x day_rate. Material rate is
    optional; when absent the material cell is reported as
    NO SOURCED RATE rather than a number, mirroring the estimating rule that
    a missing rate is a refusal, not an invention, and the total is flagged
    partial. Plant is modelled as a declared fraction of labour (small plant
    and scaffold allowance): a required input, 0 only when the caller says
    the line has no plant. Crew-days are reported as computed, not rounded.
    """
    if daily_output <= 0 or day_rate <= 0:
        return {
            "status": "error",
            "error": "daily_output and day_rate are required (> 0): "
                     "productivity and rates vary per project and are never "
                     "assumed here. Supply them from project facts, the "
                     "knowledge base, or the operator.",
        }
    q = float(quantity)
    crew_days = q / float(daily_output)
    labour = crew_days * float(day_rate)
    plant = labour * float(plant_fraction_of_labour)
    has_material = material_rate_per_unit is not None and float(material_rate_per_unit) >= 0
    material = q * float(material_rate_per_unit) if has_material else None
    total = labour + plant + (material or 0.0)
    return {
        "quantity": q,
        "crew_days": round(crew_days, 2),
        "labour_cost": round(labour, 2),
        "plant_cost": round(plant, 2),
        "material_cost": round(material, 2) if has_material else "NO SOURCED RATE",
        "total_cost": round(total, 2),
        "total_is_partial": not has_material,
        "standard": "resource build-up (parameterised process)",
        "note": (f"labour = {q}/{daily_output} x {day_rate} = {labour:.2f}; "
                 f"plant = {plant_fraction_of_labour} x labour = {plant:.2f}; "
                 + (f"material = {q} x {material_rate_per_unit} = {material:.2f}."
                    if has_material else "material: NO SOURCED RATE (no rate supplied).")),
    }
