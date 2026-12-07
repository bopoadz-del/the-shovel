"""A calculator that returns one bare figure: the door keys it under ``value``
AND under the output the formula declares it leads with, so a sheet step that
asks for the formula's own output (the default step) finds the figure.

Every formula here is invented by the test; no product formula is named.
"""
from __future__ import annotations

import pytest

from app.lib import formula_registry


def _times_three(a: float) -> float:
    """Invented: three times a."""
    return 3.0 * a


def _plus_one(a: float) -> float:
    """Invented: a plus one."""
    return a + 1.0


def _scaled(a: float, k: float = 2.0) -> float:
    """Invented: a times k, k defaulted."""
    return a * k


def _dict_with_both(a: float) -> dict:
    """Invented: returns its own lead and an undeclared ``value``."""
    return {"zz_own": a * 10.0, "value": a}


def _refuses(a: float) -> dict:
    """Invented: refuses by returning an error with a figure."""
    return {"error": "invented refusal", "value": a}


def _value_only(a: float) -> dict:
    """Invented: returns only its declared ``value`` output."""
    return {"value": a * 4.0}


def _other_only(a: float) -> dict:
    """Invented: returns a figure under a name it did not declare."""
    return {"zz_other": a * 5.0}


#: name -> (fn, declared outputs, main_output)
_INVENTED = {
    "zz_scalar_one_output": (_times_three, {"zz_reach": "mm"}, ""),
    "zz_scalar_one_output_and_unit": (_plus_one, {"zz_span": "m", "zz_span_unit": "-"}, ""),
    "zz_scalar_main_of_two": (_times_three, {"zz_first": "m", "zz_second": "m"}, "zz_second"),
    "zz_scalar_two_no_main": (_plus_one, {"zz_left": "m", "zz_right": "m"}, ""),
    "zz_scalar_declares_value": (_times_three, {"value": "m"}, ""),
    "zz_dict_own_lead": (_dict_with_both, {"zz_own": "m"}, ""),
    "zz_dict_refuses": (_refuses, {"zz_never": "m"}, ""),
    "zz_dict_declares_value_too": (_value_only, {"zz_rate": "m", "value": "m"}, "zz_rate"),
    "zz_dict_neither": (_other_only, {"zz_lead": "m"}, ""),
}


@pytest.fixture
def invented(monkeypatch):
    from app.lib import construction_formulas as cf

    from app.agents.hats.qaqc.defaults import disclose_defaults

    wrapped = disclose_defaults(_scaled)
    formula_registry.formula(
        owner=formula_registry.BASE,
        description="Invented calculator for the scalar-result door test.",
        display_name="zz scalar defaulted",
        inputs={"a": formula_registry.Param("m", 0, 1000, label="length a"),
                "k": formula_registry.Param("ratio", 0, 10, label="factor k")},
        outputs={"zz_scaled": "m"}, name="zz_scalar_defaulted",
    )(wrapped)
    monkeypatch.setitem(cf.CALCULATORS, "zz_scalar_defaulted", wrapped)
    for name, (fn, outputs, main) in _INVENTED.items():
        formula_registry.formula(
            owner=formula_registry.BASE,
            description="Invented calculator for the scalar-result door test.",
            display_name=name.replace("_", " "),
            inputs={"a": formula_registry.Param("m", 0, 1000, label="length a")},
            outputs=outputs, name=name, main_output=main,
        )(fn)
        monkeypatch.setitem(cf.CALCULATORS, name, fn)
    yield
    formula_registry._REGISTRY.pop("zz_scalar_defaulted", None)
    for name in _INVENTED:
        formula_registry._REGISTRY.pop(name, None)


def _door(name, a):
    from app.lib.construction_formulas import run_calculation

    env = run_calculation(name, {"a": a})
    assert env["status"] == "success", env
    return env["result"]


@pytest.mark.parametrize(("name", "a", "key", "figure"), [
    ("zz_scalar_one_output", 4.0, "zz_reach", 12.0),
    ("zz_scalar_one_output", 7.5, "zz_reach", 22.5),
    ("zz_scalar_one_output_and_unit", 4.0, "zz_span", 5.0),
    ("zz_scalar_one_output_and_unit", 9.0, "zz_span", 10.0),
    ("zz_scalar_main_of_two", 2.0, "zz_second", 6.0),
    ("zz_scalar_main_of_two", 11.0, "zz_second", 33.0),
])
def test_bare_figure_is_keyed_by_the_declared_lead_output(invented, name, a, key, figure):
    result = _door(name, a)
    assert result[key] == pytest.approx(figure)
    # ``value`` still carries the same figure for every caller that reads it.
    assert result["value"] == pytest.approx(figure)


@pytest.mark.parametrize(("a", "figure"), [(4.0, 5.0), (9.0, 10.0)])
def test_unit_companion_is_never_the_lead(invented, a, figure):
    result = _door("zz_scalar_one_output_and_unit", a)
    assert "zz_span_unit" not in result
    assert result["zz_span"] == pytest.approx(figure)


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_two_outputs_and_no_main_declared_name_none(invented, a):
    """Must NOT fire: with two figures declared and no main_output there is no
    one lead, so the bare figure is not guessed onto either name."""
    result = _door("zz_scalar_two_no_main", a)
    assert result["value"] == pytest.approx(a + 1.0)
    figures = {k for k in result if k not in ("defaults_used", "constants_used")}
    assert figures == {"value"}


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_main_output_wins_over_the_other_declared(invented, a):
    result = _door("zz_scalar_main_of_two", a)
    assert "zz_first" not in result


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_declared_value_is_not_written_twice(invented, a):
    """Degenerate: the declared output IS ``value``; the result keeps one key."""
    result = _door("zz_scalar_declares_value", a)
    figures = {k for k in result if k not in ("defaults_used", "constants_used")}
    assert figures == {"value"}
    assert result["value"] == pytest.approx(3.0 * a)


@pytest.mark.parametrize(("a", "figure"), [(4.0, 8.0), (9.5, 19.0)])
def test_bare_figure_wrapped_with_its_defaults_is_named_too(invented, a, figure):
    """The same bare figure, wrapped by the defaults wrapper before the door
    sees it (``{"value": x, "defaults_used": [...]}``), is named too."""
    result = _door("zz_scalar_defaulted", a)
    assert result["defaults_used"], result
    assert result["zz_scaled"] == pytest.approx(figure)
    assert result["value"] == pytest.approx(figure)


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_a_result_that_carries_its_lead_keeps_it(invented, a):
    """Must NOT fire: the formula returned its lead itself; ``value`` is not
    copied over it."""
    result = _door("zz_dict_own_lead", a)
    assert result["zz_own"] == pytest.approx(a * 10.0)
    assert result["value"] == pytest.approx(a)


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_a_refusal_is_not_named_as_a_figure(invented, a):
    """Must NOT fire: a refused result is not a figure of the formula."""
    from app.lib.construction_formulas import run_calculation

    env = run_calculation("zz_dict_refuses", {"a": a})
    assert env["status"] != "success"
    assert "zz_never" not in str(env)


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_a_declared_value_is_never_copied_to_the_lead(invented, a):
    """Must NOT fire: ``value`` is one of the formula's own declared outputs,
    so it is that output, not a bare figure; the lead it did not return stays
    absent."""
    result = _door("zz_dict_declares_value_too", a)
    assert result["value"] == pytest.approx(a * 4.0)
    assert "zz_rate" not in result


@pytest.mark.parametrize("a", [4.0, 9.0])
def test_a_result_with_neither_value_nor_lead_is_left_alone(invented, a):
    """Degenerate: no ``value`` and no lead; the result passes unchanged."""
    result = _door("zz_dict_neither", a)
    assert result["zz_other"] == pytest.approx(a * 5.0)
    assert "zz_lead" not in result and "value" not in result


@pytest.mark.parametrize(("text", "figure"), [('{"a": 4}', 12.0), ('{"a": 7.5}', 22.5)])
def test_params_given_as_text_reach_the_door_and_name_the_lead(invented, text, figure):
    """Run_calculation's params arrive as JSON text (a model's tool args):
    they are read as the object, and the bare figure is named the same way."""
    from app.lib.construction_formulas import run_calculation

    env = run_calculation("zz_scalar_one_output", text)
    assert env["status"] == "success", env
    assert env["result"]["zz_reach"] == pytest.approx(figure)


@pytest.mark.parametrize("fraction", [0.3, 0.6])
def test_every_registered_bare_figure_carries_its_lead_output(fraction):
    """Registry drift: every registered formula that returns a bare figure on
    in-range inputs carries the output a default sheet step asks for (its
    main_output or its one declared figure). Inputs are built from each
    formula's own declared ranges; nothing is named."""
    from app.lib.construction_formulas import run_calculation

    def pick(p):
        if p.lo is not None and p.hi is not None:
            return p.lo + (p.hi - p.lo) * fraction
        if p.lo is not None:
            return max(p.lo, 0) + 10.0 * fraction
        if p.hi is not None:
            return p.hi - 10.0 * fraction
        return 10.0 * fraction

    checked, missing = 0, []
    for spec in formula_registry.all_specs():
        params, skip = {}, False
        for n, p in formula_registry.parameters(spec).items():
            if n.endswith("_unit") or not p.required:
                continue
            if p.kind and p.kind not in ("number", "float", "int", "integer", "quantity"):
                skip = True
                break
            v = round(pick(p), 4)
            params[n] = (int(round(v)) or 1) if p.kind in ("int", "integer") else v
        if skip:
            continue
        figures = [k for k in spec.outputs if not k.endswith("_unit")]
        lead = spec.main_output or (figures[0] if len(figures) == 1 else "")
        if not lead:
            continue
        env = run_calculation(spec.name, params)
        result = env.get("result") if env.get("status") == "success" else None
        if not isinstance(result, dict) or "value" not in result:
            continue
        checked += 1
        if lead not in result:
            missing.append((spec.name, lead))
    assert checked > 0
    assert not missing, missing
