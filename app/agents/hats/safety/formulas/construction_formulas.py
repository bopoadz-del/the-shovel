"""Formulas from app.lib.construction_formulas owned by the safety hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.agents.hats.safety.defaults import disclose_defaults
from app.lib.formula_registry import Param, formula, written_in_full
from typing import Dict, Optional


@formula(
    owner='safety',
    display_name='Wind load on formwork',
    description='Wind force and overturning moment on climbing formwork from wind speed and exposed area.',
    inputs={
        'wind_velocity_m_s': Param('m/s', 0, 120, label='wind speed'),
        'formwork_area_m2': Param('m2', 0, 1e6, label='formwork area'),
        'formwork_height_m': Param('m', 0, 200, label='formwork height'),
        'formwork_width_m': Param('m', 0, 1000, label='formwork width'),
        'shape_factor': Param('ratio', 0, 3, label='shape factor'),
    },
    outputs={'wind_pressure_kpa': 'kPa', 'wind_force_kn': 'kN', 'overturning_moment_kn_m': 'kN.m', 'bending_stress_n_m2': 'N/m2'},
)
@disclose_defaults
def wind_load_on_formwork(
    wind_velocity_m_s: float,
    formwork_area_m2: Optional[float] = None,
    formwork_height_m: Optional[float] = None,
    formwork_width_m: Optional[float] = None,
    shape_factor: float = 1.0,
) -> Dict[str, float]:
    """Wind on climbing formwork: q = 0.613 x V^2, F = q x A, M = F x h/2,
    section modulus z = b x h^2/6, bending stress = M/z.

    When the area is not given, it is the product of the width and the height:
    the area, or the two sides, is what the call gives, and the other is None,
    not given. All three given must agree: the force is worked from the area and
    the moment from the height, so figures of two different faces are refused.
    """
    width = float(formwork_width_m or 0)
    height = float(formwork_height_m or 0)
    area = formwork_area_m2
    if area is None or float(area) <= 0:
        if width > 0 and height > 0:
            area = width * height
        else:
            return {
                "error": (
                    "The wind load check needs the formwork area, or both "
                    "the width and the height."
                ),
            }
    elif width > 0 and height > 0 and abs(float(area) - width * height) > 1e-6 * max(1.0, float(area)):
        return {
            "error": (
                f"The formwork area given, {written_in_full(area)} m2, is not the width {written_in_full(width)} m x "
                f"the height {written_in_full(height)} m = {written_in_full(round(width * height, 9))} m2. Give the area, "
                "or the two "
                "sides, of one face."
            ),
        }
    q = 0.613 * wind_velocity_m_s**2
    force_n = q * float(area) * shape_factor
    moment_n_m = force_n * (height / 2)
    z = width * height**2 / 6
    return {
        "wind_pressure_kpa": round(q / 1000, 3),
        "wind_force_kn": round(force_n / 1000, 3),
        "overturning_moment_kn_m": round(moment_n_m / 1000, 3),
        "bending_stress_n_m2": round(moment_n_m / z, 2) if z > 0 else 0,
    }
