"""Formulas from app.lib.construction_formulas_general owned by the base package (every hat).

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula


@formula(
    owner="base",
    display_name='Tolerance check',
    description=("Checks a measured value against a specified value and tolerance: whether it is "
                 "within tolerance, its deviation, and the margin left. The specified value and "
                 "the tolerance come from the user or the project documents. A value may be "
                 "written with its unit; a value in another unit of the same kind is put into "
                 "the first one's; another kind is refused."),
    inputs={
        'measured': Param('ratio', -1e9, 1e9, label='measured value', unit_from='unit'),
        'specified': Param('ratio', -1e9, 1e9, label='specified value', unit_from='unit'),
        'tolerance_plus': Param('ratio', 0, 1e9, label='plus tolerance', unit_from='unit'),
        'tolerance_minus': Param('ratio', 0, 1e9, label='minus tolerance', unit_from='unit'),
        'unit': Param('-', label='unit the four values are in'),
    },
    outputs={"within_tolerance": "-", "deviation": "same unit as specified",
             "lower_limit": "same unit as specified", "upper_limit": "same unit as specified",
             "margin": "same unit as specified"},
)
def tolerance_check(measured: float, specified: float, tolerance_plus: float,
                    tolerance_minus: float | None = None, unit: str = "-") -> dict:
    """Measured vs specified with a +/- tolerance (minus defaults to the plus value)."""
    plus = abs(float(tolerance_plus))
    minus = abs(float(tolerance_minus)) if tolerance_minus is not None else plus
    m, s = float(measured), float(specified)
    low, high = s - minus, s + plus
    within = low <= m <= high
    stated = str(unit or "").strip()
    units = ({f"{name}_unit": stated
              for name in ("deviation", "lower_limit", "upper_limit", "margin")}
             if stated not in ("", "-") else {})
    return {
        **units,
        "within_tolerance": within,
        "deviation": round(m - s, 6),
        "lower_limit": round(low, 6),
        "upper_limit": round(high, 6),
        "margin": round(min(m - low, high - m), 6),
        "note": (f"measured {m} vs specified {s} (+{plus} / -{minus}): "
                 + ("within tolerance" if within else "outside tolerance") + "."),
    }
