"""Formulas from app.lib.construction_formulas_earthwork owned by the quantities hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula


@formula(
    owner='quantities',
    display_name='Cut and fill balance',
    description='Site earthwork balance: surplus to export or deficit to import, from cut and fill volumes.',
    inputs={
        'cut_volume_m3': Param('m3', 0, 1e8, label='cut volume'),
        'fill_volume_m3': Param('m3', 0, 1e8, label='fill volume'),
        'bulking_factor': Param('factor', 1, 2, label='bulking factor (1.25 for +25 percent)'),
    },
    outputs={'balance_bank_m3': 'm3', 'haul_loose_m3': 'm3'},
    refuses={
        'bulking_percent': ('bulking_percent is not taken: bulking is a factor, give bulking_factor '
                            '(1.25 for +25 percent).'),
    },
)
def cut_fill_balance(
    cut_volume_m3: float,
    fill_volume_m3: float,
    bulking_factor: float,
) -> dict:
    """Site earthwork balance in bank m3. balance = cut - fill; positive = surplus
    to export, negative = deficit to import. Loose volume to haul =
    |balance| × bulking_factor, the bulking factor being the multiplier
    (1.25 for +25 percent) of the soil being hauled; it is required, never
    assumed, and a figure below 1 is refused."""
    if float(cut_volume_m3) < 0 or float(fill_volume_m3) < 0:
        return {"error": "cut_volume_m3 and fill_volume_m3 must be >= 0."}
    factor = float(bulking_factor)
    if factor < 1:
        return {"error": (f"bulking_factor {factor:g} is below 1: bulking_factor is the multiplier "
                          f"(1.25 for +25 percent), so a soil that bulks 25 percent is 1.25.")}
    cut = float(cut_volume_m3)
    fill = float(fill_volume_m3)
    balance = cut - fill
    status = "export_surplus" if balance > 0 else ("import_deficit" if balance < 0 else "balanced")
    loose = abs(balance) * factor
    return {
        "balance_bank_m3": round(balance, 3),
        "status": status,
        "haul_loose_m3": round(loose, 3),
        "standard": "earthwork mass balance",
        "note": (f"Balance = cut - fill = {cut} - {fill} = {balance:.1f} m3 "
                 f"({status}); loose to haul = |bal| x {factor:g} = {loose:.1f} m3."),
    }
