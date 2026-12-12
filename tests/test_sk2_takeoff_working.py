"""S-K2 item 5: take-off formulas print working that reproduces their figures.

The audit's S-K2 entry asks for "takeoff formulas with printed working (areas,
opening deductions, volumes, rebar by cited density)". The figures were already
right; these tests hold the WORKING to the same standard: every figure a
take-off reports appears in its own working at the precision it is reported,
a rate the working states is the rate the arithmetic used, and a quantity
floored at zero says so instead of printing ``a - b = 0``.

Every input is built here from a seeded generator; nothing is read from a
document and no expected value is a literal copied from the product.
"""
from __future__ import annotations

import math
import random
import re

import pytest

from app.agents.base.formulas.construction_formulas_earthwork import (
    backfill_volume,
    excavation_volume,
)
from app.agents.base.formulas.construction_formulas_quantities import concrete_volume
from app.lib.construction_formulas_quantities import format_concrete_volume_line
from app.agents.hats.quantities.formulas.construction_formulas_quantities import (
    interior_finishes_takeoff,
    rebar_by_area,
)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_SEEDS = (3, 17)


def _working(result: dict) -> str:
    """The printed working: the note, or the basis lines joined."""
    if "note" in result:
        return str(result["note"])
    return " ".join(str(line) for line in result.get("basis", ()))


def _numbers(text: str) -> list[float]:
    return [float(m) for m in _NUMBER.findall(text)]


def _shown(value: float, text: str, places: int) -> bool:
    """True when ``value`` is printed in ``text`` to within its reported rounding."""
    tol = 0.5 * 10 ** (-places) + 1e-9
    return any(abs(n - value) <= tol for n in _numbers(text))


def _waste_rates(rng: random.Random, n: int) -> list[float]:
    # Half-percent steps, in percent (waste_percent: 5 for 5 percent, owner's
    # policy 12 Dec, C3): the rates a whole-percent format misprints. A figure
    # between 0 and 1 is refused as a fraction, so the steps start at 1.
    return [rng.randrange(2, 40) / 2.0 for _ in range(n)]


@pytest.mark.parametrize("seed", _SEEDS)
def test_concrete_working_states_the_waste_rate_it_applied(seed):
    rng = random.Random(seed)
    for waste in _waste_rates(rng, 12):
        r = concrete_volume(
            length_m=round(rng.uniform(1, 40), 2),
            width_m=round(rng.uniform(1, 30), 2),
            thickness_m=round(rng.uniform(0.1, 2), 2),
            waste_percent=waste,
        )
        text = _working(r)
        assert _shown(waste, text, 6), (waste, text)
        assert _shown(r["net_volume_m3"], text, 3), text
        assert _shown(r["volume_with_waste_m3"], text, 3), text


@pytest.mark.parametrize("seed", _SEEDS)
def test_concrete_chat_line_states_the_waste_rate_the_note_states(seed):
    """The chat answer line and the working carry the same waste rate."""
    rng = random.Random(seed)
    for waste in _waste_rates(rng, 12):
        r = concrete_volume(
            length_m=round(rng.uniform(1, 40), 2),
            width_m=round(rng.uniform(1, 30), 2),
            thickness_m=round(rng.uniform(0.1, 2), 2),
            waste_percent=waste,
        )
        line = format_concrete_volume_line(r)
        rate = re.search(r"(-?\d+(?:\.\d+)?)% waste", line)
        assert rate, line
        assert abs(float(rate.group(1)) - waste) <= 0.5e-6, (waste, line)
        assert _shown(waste, _working(r), 6), r["note"]


@pytest.mark.parametrize("waste", [0.5, 0.05])
def test_concrete_waste_between_0_and_1_is_refused_as_a_fraction(waste):
    """A half-percent written as 0.5 under waste_percent reads as a fraction
    and is refused with the percent form named, never shrunk or scaled."""
    r = concrete_volume(length_m=10.0, width_m=5.0, thickness_m=0.2, waste_percent=waste)
    assert "error" in r, r
    assert "fraction" in r["error"] and "waste_percent" in r["error"]
    assert not any(k.endswith("_m3") for k in r), r


@pytest.mark.parametrize("seed", _SEEDS)
def test_excavation_working_reproduces_bank_and_loose(seed):
    rng = random.Random(seed)
    for _ in range(12):
        r = excavation_volume(
            length_m=round(rng.uniform(0.5, 60), 3),
            width_m=round(rng.uniform(0.5, 20), 3),
            depth_m=round(rng.uniform(0.2, 6), 3),
            # the multiplier (1.25 for +25 percent, policy C3)
            bulking_factor=1 + rng.randrange(5, 40) / 100.0,
        )
        text = _working(r)
        assert _shown(r["bank_volume_m3"], text, 3), text
        assert _shown(r["loose_volume_m3"], text, 3), text


@pytest.mark.parametrize("seed", _SEEDS)
def test_backfill_working_reproduces_void_and_import(seed):
    rng = random.Random(seed)
    for _ in range(12):
        bank = round(rng.uniform(50, 2000), 2)
        r = backfill_volume(
            excavation_bank_m3=bank,
            structure_volume_m3=round(bank * rng.uniform(0.05, 0.95), 2),
            # the multiplier (1.15 for +15 percent)
            swell_factor=1 + rng.randrange(5, 30) / 100.0,
        )
        text = _working(r)
        assert "below zero" not in text
        assert _shown(r["void_volume_m3"], text, 3), text
        assert _shown(r["loose_backfill_needed_m3"], text, 3), text


@pytest.mark.parametrize("bank, structure", [(120.0, 150.0), (40.5, 41.0)])
def test_backfill_refuses_a_structure_larger_than_the_excavation(bank, structure):
    # A structure larger than its excavation is an inconsistent input: it is
    # refused naming both volumes, never a void floored at 0 (owner's policy
    # 12 Dec, P6 and P7; tester round 3, D23).
    r = backfill_volume(excavation_bank_m3=bank, structure_volume_m3=structure)
    assert "void_volume_m3" not in r
    assert "structure_volume_m3" in r["error"] and "excavation_bank_m3" in r["error"]
    assert _shown(bank, r["error"], 1) and _shown(structure, r["error"], 1), r["error"]


@pytest.mark.parametrize("seed", _SEEDS)
def test_rebar_by_area_working_cites_the_density(seed):
    rng = random.Random(seed)
    for _ in range(12):
        density = float(rng.choice((7850, 7800, 7860, 7900)))
        r = rebar_by_area(
            area_m2=round(rng.uniform(5, 500), 1),
            spacing_mm=float(rng.choice((100, 125, 150, 200, 250))),
            bar_diameter_mm=float(rng.choice((8, 10, 12, 16, 20, 25))),
            both_ways=rng.random() < 0.5,
            density_kg_m3=density,
        )
        text = _working(r)
        assert _shown(density, text, 0), text
        assert _shown(r["bars_per_m"], text, 3), text
        assert _shown(r["total_bar_length_m"], text, 2), text
        assert _shown(r["total_mass_kg"], text, 2), text


def _finishes(rng: random.Random, window: float) -> dict:
    return interior_finishes_takeoff(
        floor_area_m2=round(rng.uniform(20, 400), 1),
        perimeter_m=round(rng.uniform(15, 120), 1),
        room_count=rng.randrange(1, 8),
        floor_to_ceiling_m=round(rng.uniform(2.4, 4.2), 2),
        door_width_m=0.9,
        door_height_m=2.1,
        doors_per_room=1,
        shared_wall_fraction=0.5,
        window_deduction_m2=window,
    )


@pytest.mark.parametrize("seed", _SEEDS)
def test_finishes_working_reproduces_each_opening_deducted_area(seed):
    rng = random.Random(seed)
    for _ in range(12):
        r = _finishes(rng, round(rng.uniform(0, 10), 1))
        text = _working(r)
        for key in ("wall_paint_m2", "blockwork_m2", "skirting_m", "door_deduction_m2"):
            assert _shown(r[key], text, 2), (key, text)


@pytest.mark.parametrize("excess", [50.0, 900.0])
def test_finishes_working_names_the_floor_it_applied(excess):
    rng = random.Random(int(excess))
    probe = _finishes(random.Random(int(excess)), 0.0)
    gross = probe["gross_wall_face_m2"]
    r = _finishes(rng, gross + excess)
    text = _working(r)
    assert r["wall_paint_m2"] == 0
    assert "below zero" in text
    assert _shown(-(excess + r["door_deduction_m2"]), text, 2), text
    assert not math.isnan(r["blockwork_m2"])


# A negative dimension is refused, never turned into a figure with working.
# Two inputs per take-off: the guard is the first rule of each.
@pytest.mark.parametrize("fn, kwargs", [
    (excavation_volume, dict(length_m=-4.0, width_m=3.0, depth_m=1.5)),
    (excavation_volume, dict(length_m=10.0, width_m=6.0, depth_m=-0.2)),
    (backfill_volume, dict(excavation_bank_m3=-80.0, structure_volume_m3=20.0)),
    (backfill_volume, dict(excavation_bank_m3=150.0, structure_volume_m3=-5.0)),
    (concrete_volume, dict(length_m=-8.0, width_m=4.0, thickness_m=0.25)),
    (concrete_volume, dict(shape="cylinder", diameter_m=0.6, height_m=-3.0)),
])
def test_a_negative_dimension_is_refused_never_computed(fn, kwargs):
    r = fn(**kwargs)
    assert "error" in r, r
    assert ">= 0" in r["error"]
    assert not any(k.endswith(("_m3", "_m2")) for k in r), r


# A calculator reply that is not a result mapping (a refusal string, a list,
# nothing) yields no chat line, rather than a crash or an invented figure.
# Two inputs: the type guard is the line's first rule.
@pytest.mark.parametrize("reply", [None, ["volume_m3", 945.0]])
def test_concrete_chat_line_is_empty_for_a_reply_that_is_not_a_result(reply):
    assert format_concrete_volume_line(reply) == ""


# Every printed equation multiplies out: recompute the left side from the
# figures it prints and format the result at the precision the right side
# printed. A rounded in-between figure used as a factor fails this (a line
# that multiplies 6.667 bars/m prints the product of 6.6666...).
_UNIT_WORD = re.compile(r"\b(?!pi\b)[A-Za-z][A-Za-z0-9]*(?:\(s\))?(?:/[A-Za-z][A-Za-z0-9]*)*:?")
_RESULT = re.compile(r"\s*(-?\d+(?:\.(\d+))?)")


def _equations(result: dict) -> list[tuple[str, str]]:
    """(left side, printed result) for each segment that states ``... = figure``."""
    if "note" in result:
        segments = str(result["note"]).split(";")
    else:
        segments = [str(line) for line in result.get("basis", ())]
    out = []
    for seg in segments:
        parts = seg.split("=")
        if len(parts) < 2:
            continue
        m = _RESULT.match(parts[-1])
        if not m:
            continue
        out.append((parts[-2], m.group(1)))
    return out


def _recompute(left: str) -> float:
    expr = re.sub(r"\bx\b", "*", left)
    expr = _UNIT_WORD.sub(" ", expr).replace("^", "**")
    assert re.fullmatch(r"[\d\s.()*/+\-pi]+", expr), (left, expr)
    return eval(expr, {"__builtins__": {}}, {"pi": math.pi})  # noqa: S307 - digits and operators only


def _assert_working_multiplies_out(result: dict, at_least: int) -> None:
    eqs = _equations(result)
    assert len(eqs) >= at_least, eqs
    for left, printed in eqs:
        places = len(printed.split(".")[1]) if "." in printed else 0
        got = f"{_recompute(left):.{places}f}"
        assert got == printed, (left, printed, got)


@pytest.mark.parametrize("kwargs", [
    dict(area_m2=100, spacing_mm=150, bar_diameter_mm=12, both_ways=True),
    dict(area_m2=37.5, spacing_mm=200, bar_diameter_mm=16, both_ways=False),
    dict(area_m2=4825.5, spacing_mm=175, bar_diameter_mm=10, both_ways=True,
         density_kg_m3=7850.125),
])
def test_rebar_by_area_working_multiplies_out(kwargs):
    _assert_working_multiplies_out(rebar_by_area(**kwargs), at_least=4)


@pytest.mark.parametrize("seed", _SEEDS)
def test_rebar_by_area_working_multiplies_out_seeded(seed):
    rng = random.Random(seed)
    for _ in range(12):
        r = rebar_by_area(
            area_m2=round(rng.uniform(5, 500), 1),
            spacing_mm=float(rng.choice((100, 125, 150, 175, 200, 250, 300))),
            bar_diameter_mm=float(rng.choice((8, 10, 12, 16, 20, 25))),
            both_ways=rng.random() < 0.5,
        )
        _assert_working_multiplies_out(r, at_least=4)


@pytest.mark.parametrize("seed", _SEEDS)
def test_finishes_working_multiplies_out(seed):
    rng = random.Random(seed)
    for _ in range(12):
        r = interior_finishes_takeoff(
            floor_area_m2=round(rng.uniform(20, 400), 1),
            perimeter_m=round(rng.uniform(15, 120), 3),
            room_count=rng.randrange(1, 8),
            floor_to_ceiling_m=round(rng.uniform(2.4, 4.2), 3),
            door_width_m=round(rng.uniform(0.7, 1.2), 3),
            door_height_m=round(rng.uniform(2.0, 2.4), 3),
            doors_per_room=rng.randrange(0, 3),
            shared_wall_fraction=round(rng.uniform(0.3, 0.7), 3),
            window_deduction_m2=round(rng.uniform(0, 10), 3),
        )
        _assert_working_multiplies_out(r, at_least=4)


@pytest.mark.parametrize("window", [400.0, 2500.0])
def test_finishes_floored_working_still_multiplies_out(window):
    """Past the floor each line still prints its own difference, then the floor."""
    r = interior_finishes_takeoff(
        floor_area_m2=80.0, perimeter_m=36.4, room_count=3,
        floor_to_ceiling_m=2.85, door_width_m=0.85, door_height_m=2.1,
        doors_per_room=1, shared_wall_fraction=0.45, window_deduction_m2=window,
    )
    assert r["wall_paint_m2"] == 0 and r["blockwork_m2"] == 0
    assert sum("below zero" in line for line in r["basis"]) >= 2, r["basis"]
    _assert_working_multiplies_out(r, at_least=4)


@pytest.mark.parametrize("height", [0.0, -2.7])
def test_finishes_without_a_height_is_refused_with_no_working(height):
    r = interior_finishes_takeoff(
        floor_area_m2=80.0, perimeter_m=36.4, room_count=3,
        floor_to_ceiling_m=height, doors_per_room=0,
        shared_wall_fraction=0.5, window_deduction_m2=0,
    )
    assert r.get("status") == "error" and "floor_to_ceiling_m" in r["error"], r
    assert "basis" not in r and "wall_paint_m2" not in r, r
