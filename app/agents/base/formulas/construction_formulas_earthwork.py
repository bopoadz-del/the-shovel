"""Formulas from app.lib.construction_formulas_earthwork owned by the base package (every hat).

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from typing import Optional

from app.lib.formula_registry import Param, formula, written_in_full


@formula(
    owner='base',
    display_name='Excavation volume',
    description='Bank (in-situ) excavation volume of a rectangular pit or trench, and the loose volume after bulking.',
    inputs={
        'length_m': Param('m', 0, 10000, label='length'),
        'width_m': Param('m', 0, 10000, label='width'),
        'depth_m': Param('m', 0, 500, label='depth'),
        'bulking_factor': Param('factor', 1, 2, label='bulking factor (1.25 for +25 percent)'),
    },
    outputs={'bank_volume_m3': 'm3', 'loose_volume_m3': 'm3', 'bulked_volume_m3': 'm3', 'bulking_factor': '-', 'loose_volume_not_given': '-'},
    refuses={
        'bulking_percent': ('bulking_percent is not taken: bulking is a factor, give bulking_factor '
                            '(1.25 for +25 percent).'),
    },
)
def excavation_volume(
    length_m: float,
    width_m: float,
    depth_m: float,
    bulking_factor: Optional[float] = None,
) -> dict:
    """Bank (in-situ) excavation volume L*W*D, and the loose (bulked) volume for
    haulage = bank x bulking_factor. The bulking factor is the multiplier of
    the soil dug (1.25 for +25 percent, owner's policy 12 Dec, C3). It is
    never assumed: without it the bank volume is given and the loose volume
    is not, and the result says the factor is needed for it. A figure below
    1 is refused. Length, width and depth are required; one of 0 is
    refused by name, never computed as 0 m3."""
    if min(float(length_m), float(width_m), float(depth_m)) < 0:
        return {"error": "excavation length_m, width_m and depth_m must be >= 0."}
    zero = [key for key, value in (("length_m", length_m), ("width_m", width_m), ("depth_m", depth_m))
            if float(value) == 0]
    if zero:
        # A dimension of 0 is refused by name, never computed as 0 m3
        # (owner's policy 12 Dec, P6 and P7).
        names = zero[0] if len(zero) == 1 else ", ".join(zero[:-1]) + " and " + zero[-1]
        return {"error": (f"{names} {'is' if len(zero) == 1 else 'are'} 0: an excavation needs "
                          "length_m, width_m and depth_m, each more than 0.")}
    bank = float(length_m) * float(width_m) * float(depth_m)
    if bulking_factor in (None, ""):
        return {
            "bank_volume_m3": round(bank, 3),
            "loose_volume_not_given": "bulking_factor not given: give it (1.25 for +25 percent) for the loose volume",
            "standard": "geometry",
            "note": (f"Bank = {length_m}*{width_m}*{depth_m} = {bank:.3f} m3; the loose volume for "
                     f"haulage needs the bulking factor, which was not given and is not assumed."),
        }
    factor = float(bulking_factor)
    if factor < 1:
        return {"error": (f"bulking_factor {written_in_full(factor)} is below 1: bulking_factor is the "
                          f"multiplier (1.25 for +25 percent), so a soil that bulks 25 percent is 1.25.")}
    loose = bank * factor
    bank_r = round(bank, 3)
    loose_r = round(loose, 3)
    return {
        "bank_volume_m3": bank_r,
        "loose_volume_m3": loose_r,
        "bulked_volume_m3": loose_r,
        "bulking_factor": factor,
        "standard": "geometry / soil bulking",
        "note": (f"Bank = {length_m}*{width_m}*{depth_m} = {bank:.3f} m3; "
                 f"loose = bank x {written_in_full(factor)} = {loose:.3f} m3 (haulage)."),
    }

@formula(
    owner='base',
    display_name='Backfill volume',
    description='Backfill needed around a structure: the void left after the structure, and the loose volume to import allowing for swell.',
    inputs={
        'excavation_bank_m3': Param('m3', 0, 1e8, label='excavated bank volume'),
        'structure_volume_m3': Param('m3', 0, 1e8, label='structure volume'),
        'swell_factor': Param('factor', 1, 2, label='swell factor (1.15 for +15 percent)'),
    },
    outputs={'void_volume_m3': 'm3', 'loose_backfill_needed_m3': 'm3', 'swell_factor': '-', 'loose_backfill_not_given': '-'},
    refuses={
        'swell_percent': ('swell_percent is not taken: swell is a factor, give swell_factor '
                          '(1.15 for +15 percent).'),
    },
)
def backfill_volume(
    excavation_bank_m3: float,
    structure_volume_m3: float,
    swell_factor: Optional[float] = None,
) -> dict:
    """Backfill needed to fill the void around a structure. Void (compacted) =
    excavation - structure; loose material to import = void x swell_factor.
    The swell factor is the multiplier of the fill brought in (1.15 for +15
    percent, as bulking is under the owner's policy of 12 Dec, C3). It is
    never assumed: without it the void is given and the loose volume to
    import is not, and the result says the factor is needed for it. A
    figure below 1 is refused. Both volumes are required; an excavated
    bank volume of 0 is refused by name, and a structure volume of 0 means
    the whole excavation is refilled. A structure volume larger than the
    excavation is refused by name, naming both volumes; equal volumes leave
    a void of 0."""
    if float(excavation_bank_m3) < 0 or float(structure_volume_m3) < 0:
        return {"error": "excavation_bank_m3 and structure_volume_m3 must be >= 0."}
    if float(excavation_bank_m3) == 0:
        # An excavation of 0 is refused by name, never a void of 0 m3
        # (owner's policy 12 Dec, P6 and P7). A structure volume of 0 is a
        # value: nothing is built in the excavation, so all of it is refilled.
        return {"error": ("excavation_bank_m3 is 0: backfill needs the excavated bank volume, "
                          "more than 0, and the structure volume.")}
    void = float(excavation_bank_m3) - float(structure_volume_m3)
    if void < 0:
        # A structure larger than the hole it stands in is an inconsistent
        # input, refused by name, never a void clamped to 0 m3 (owner's
        # policy 12 Dec, P6 and P7).
        return {"error": (f"structure_volume_m3 {written_in_full(float(structure_volume_m3))} is larger than "
                          f"excavation_bank_m3 {written_in_full(float(excavation_bank_m3))}: the structure "
                          f"cannot be larger than the excavation it stands in. Check both volumes.")}
    void_working = f"{void:.3f} m3"
    if swell_factor in (None, ""):
        return {
            "void_volume_m3": round(void, 3),
            "loose_backfill_not_given": "swell_factor not given: give it (1.15 for +15 percent) for the loose volume to import",
            "standard": "geometry",
            "note": (f"Void = {excavation_bank_m3} - {structure_volume_m3} = {void_working}; the loose "
                     f"volume to import needs the swell factor, which was not given and is not assumed."),
        }
    if float(swell_factor) < 1:
        return {"error": (f"swell_factor {written_in_full(swell_factor)} is below 1: swell_factor is the "
                          f"multiplier (1.15 for +15 percent).")}
    swell_factor = float(swell_factor)
    loose_needed = void * swell_factor
    return {
        "void_volume_m3": round(void, 3),
        "loose_backfill_needed_m3": round(loose_needed, 3),
        "swell_factor": swell_factor,
        "standard": "geometry / soil swell",
        "note": (f"Void = {excavation_bank_m3} - {structure_volume_m3} = "
                 f"{void_working}; loose to import = void x {written_in_full(swell_factor)} = "
                 f"{loose_needed:.3f} m3."),
    }
