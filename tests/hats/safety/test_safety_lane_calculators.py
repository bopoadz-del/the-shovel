"""Every registered safety calculator: units, quantity labels, defaults named.

Generated from the hat's registry. Values are synthetic mid-range figures.
"""
from __future__ import annotations

import pytest

from app.agents.hats.safety.defaults import (
    applied_defaults,
    encodes_hour_age_on_stress,
    install_default_disclosure,
    is_dimensional,
)
from app.lib.construction_formulas import run_calculation
from app.lib.formula_registry import NUMERIC_KINDS, all_specs, parameters

LANE = "safety"
install_default_disclosure(LANE)


def _lane_specs():
    return [spec for spec in all_specs() if spec.owner == LANE]


def _spread(lo: float, hi: float, index: int, n: int) -> float:
    """Distinct figures inside lo..hi, largest first so a capacity stays above a take-off."""
    if hi <= lo:
        return hi if hi > 0 else 1.0
    frac = 1.0 - (index + 1) / (n + 1)
    value = lo + frac * (hi - lo)
    if value <= 0 and hi > 0:
        value = hi * max(frac, 0.1)
    return value


def _fill(spec, names) -> dict:
    rows = [(name, p) for name, p in parameters(spec).items() if name in names]
    numeric = [row for row in rows if row[1].kind in NUMERIC_KINDS]
    n = max(len(numeric), 1)
    values = {}
    seen = 0
    for name, p in rows:
        if p.kind == "series":
            lo = 0.0 if p.lo is None else float(p.lo)
            hi = 10.0 if p.hi is None else float(p.hi)
            mid = _spread(lo, hi, seen, n)
            seen += 1
            values[name] = [mid, mid]
        elif p.kind == "integer":
            if p.lo is not None and p.hi is not None:
                values[name] = int(_spread(float(p.lo), float(p.hi), seen, n))
            else:
                values[name] = 1
            seen += 1
        elif p.kind in NUMERIC_KINDS:
            if p.lo is not None and p.hi is not None:
                values[name] = _spread(float(p.lo), float(p.hi), seen, n)
            else:
                values[name] = float(n - seen)
            seen += 1
        elif p.kind == "flag":
            values[name] = False
        else:
            values[name] = p.default if p.default not in (None, "") else "x"
    return values


def _synthetic_required(spec) -> dict:
    return _fill(spec, {name for name, p in parameters(spec).items() if p.required})


def _unusable_optional(spec) -> dict:
    names = []
    for name, p in parameters(spec).items():
        if p.required:
            continue
        default = p.default
        if default in (None, "") or (
            isinstance(default, (int, float)) and not isinstance(default, bool)
            and float(default) == 0.0
        ):
            names.append(name)
    return _fill(spec, names)


def _assert_defaults_named(spec, given, env):
    used = applied_defaults(spec.fn, given)
    if not used:
        return
    result = env.get("result") or {}
    rows = result.get("defaults_used") or []
    named = {row.get("parameter") for row in rows if isinstance(row, dict)}
    blob = " ".join(str(part) for part in (result, env)).lower()
    for key, value in used.items():
        assert key in named or key in result, (
            f"{spec.name} applied default {key}={value} but did not name it"
        )
        assert "default" in blob, f"{spec.name} did not disclose that defaults were used"


LANE_SPECS = _lane_specs()
LANE_PARAMS = [
    (spec, name, p)
    for spec in LANE_SPECS
    for name, p in parameters(spec).items()
]


def _param_ids(rows):
    return [f"{spec.name}.{name}" for spec, name, _p in rows]


def _spec_ids(specs):
    return [spec.name for spec in specs]


@pytest.mark.parametrize("spec,name,p", LANE_PARAMS, ids=_param_ids(LANE_PARAMS))
def test_every_dimensional_param_declares_a_unit(spec, name, p):
    if not is_dimensional(p.unit, p.kind):
        return
    assert p.unit and p.unit.strip() not in ("", "-"), (
        f"{spec.name}.{name} is dimensional but declares no unit"
    )
    assert not encodes_hour_age_on_stress(name, p.unit, p.label or ""), (
        f"{spec.name}.{name} label names a stress by a fixed hour-age"
    )


@pytest.mark.parametrize("spec", LANE_SPECS, ids=_spec_ids(LANE_SPECS))
def test_every_lane_calculator_names_the_defaults_it_applied(spec):
    """Defaults that Python applied are named on the result.

    Leftover unit figures binding only to required inputs is CORE.
    """
    given = _synthetic_required(spec)
    env = run_calculation(spec.name, given)
    if env["status"] != "success":
        optional = _unusable_optional(spec)
        # One optional input can be the product of others (an area and its two
        # sides): figures drawn apart then disagree, so one of them is left out.
        for left_out in (None, *optional):
            tried = {**given, **{k: v for k, v in optional.items() if k != left_out}}
            env = run_calculation(spec.name, tried)
            if env["status"] == "success":
                break
        given = tried
    assert env["status"] == "success", (
        f"{spec.name} refused synthetic inputs {given}: {env}"
    )
    _assert_defaults_named(spec, given, env)
