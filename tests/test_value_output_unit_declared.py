"""A formula's ``value`` output is declared in the unit of the figure it repeats.

Several formulas return the same number twice: once under its own name
(``volume_m3``) and once as ``value``. The working sheet records a step's
unit from the declared output when the result carries no ``<output>_unit``,
so a wrong declaration on ``value`` labels a volume or a stress as money.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

from app.agents.driver import sheet as sheet_mod
from app.lib import formula_registry as fr


def _smoke_inputs() -> dict:
    path = pathlib.Path(__file__).with_name("test_construction_formulas.py")
    spec = importlib.util.spec_from_file_location("_tcf_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._SMOKE_INPUTS


def _mirrored_units(spec, out: dict) -> set:
    """Declared units of the other numeric outputs that hold the same number as ``value``."""
    v = out.get("value")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return set()
    return {spec.outputs[k] for k, x in out.items()
            if k != "value" and k in spec.outputs and not isinstance(x, bool)
            and isinstance(x, (int, float)) and x == v}


def _scaled(inputs: dict) -> dict:
    """The same input with every number moved: floats x1.1, ints +1; text and flags kept."""
    def move(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return v
        return v + 1 if isinstance(v, int) else v * 1.1
    return {k: ([move(x) for x in v] if isinstance(v, list) else move(v)) for k, v in inputs.items()}


@pytest.mark.parametrize("scaled", [False, True])
def test_every_declared_value_matches_the_output_it_repeats(scaled):
    smoke = _smoke_inputs()
    wrong = []
    checked = 0
    for spec in fr.all_specs():
        if "value" not in spec.outputs or spec.name not in smoke:
            continue
        given = _scaled(smoke[spec.name]) if scaled else smoke[spec.name]
        try:
            out = spec.fn(**given)
        except (ValueError, TypeError):
            continue  # a moved figure the formula refuses says nothing about its declaration
        if not isinstance(out, dict) or out.get("status") == "error":
            continue
        units = _mirrored_units(spec, out)
        if not units:
            continue
        checked += 1
        if spec.outputs["value"] not in units:
            wrong.append((spec.name, spec.outputs["value"], sorted(units)))
    assert checked >= 2
    assert wrong == []


@pytest.mark.parametrize("big, small, units", [
    ("volume_m3", "count", ("m3", "nr")),
    ("stress_n_mm2", "bars", ("N/mm2", "ea")),
])
def test_mirror_reader_sees_a_mismatch_and_a_match(big, small, units):
    class _Spec:
        outputs = {"value": "currency", big: units[0], small: units[1]}

    assert _mirrored_units(_Spec, {"value": 7.5, big: 7.5, small: 2}) == {units[0]}
    assert _mirrored_units(_Spec, {"value": 2, big: 7.5, small: 2}) == {units[1]}
    assert _mirrored_units(_Spec, {"value": 9.0, big: 7.5, small: 2}) == set()
    assert _mirrored_units(_Spec, {"value": "n/a", big: 7.5}) == set()
    assert _mirrored_units(_Spec, {"value": True, big: 1, small: True}) == set()


def _run_value_step(name: str, givens: list, inputs: dict) -> dict:
    sh = {"question": "q", "givens": givens,
          "plan": [{"id": "s1", "entry": f"formula:{name}", "inputs": inputs, "output": "value"}],
          "steps": []}
    return sheet_mod.run_step(sh, "s1")["steps"][0]


@pytest.mark.parametrize("dims, expected", [
    ((5.0, 2.5, 0.6), 7.875),
    ((3.0, 2.0, 0.5), 3.15),
])
def test_sheet_records_concrete_value_in_cubic_metres(dims, expected):
    givens = [{"id": f"g{i}", "what": w, "value": v, "unit": "m", "source": "user"}
              for i, (w, v) in enumerate(zip(("L", "W", "T"), dims), start=1)]
    # 12 Dec policy: no waste is assumed, so the 5 % is given as waste_percent.
    givens.append({"id": "g4", "what": "waste", "value": 5, "unit": "%", "source": "user"})
    step = _run_value_step("concrete_volume", givens,
                           {"length_m": "g1", "width_m": "g2", "thickness_m": "g3",
                            "waste_percent": "g4"})
    assert step["status"] == "done"
    assert step["result"]["value"] == pytest.approx(expected)
    assert step["result"]["unit"] == "m3"


@pytest.mark.parametrize("fck, expected", [(30, 4.157), (45, 5.091)])
def test_sheet_records_modulus_of_rupture_value_as_a_stress(fck, expected):
    givens = [{"id": "g1", "what": "fck", "value": fck, "unit": "N/mm2", "source": "user"}]
    step = _run_value_step("modulus_of_rupture", givens, {"fck_n_mm2": "g1"})
    assert step["status"] == "done"
    assert step["result"]["value"] == pytest.approx(expected)
    assert step["result"]["unit"] == "N/mm2"
