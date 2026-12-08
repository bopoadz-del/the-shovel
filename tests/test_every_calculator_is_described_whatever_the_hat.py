"""What a calculator does reaches the model whichever hat is worn, or none.

A hat is the focus of the reply, never content (owner's rule). The calculator
tool used to describe only the worn hat's formulas (and the base ones): with
no hat, 100 of 111 calculators were listed with their inputs but without what
they do, under "Other calculators (in another hat ...)". The model cannot
choose a calculator it is not told the purpose of.

Now every calculator carries the same line under every hat: name, display
name, what it does, labelled inputs. Only the order differs: the worn hat's
come first.
"""
from __future__ import annotations

import pytest

from app.agents import catalog
from app.agents.driver import tools as driver_tools
from app.lib import formula_registry


def _hats():
    return [None] + sorted(h.discipline.value for h in catalog.list_hats())


def _lines(hat):
    return driver_tools.calculator_catalogue(hat)[1]


def test_there_are_calculators_owned_by_more_than_one_kernel():
    owners = {s.owner for s in formula_registry.all_specs()}
    assert len(owners) >= 2


@pytest.mark.parametrize("hat", _hats())
def test_every_calculator_is_listed_with_what_it_does(hat):
    lines = _lines(hat)
    specs = formula_registry.all_specs()
    assert len(lines) == len(specs)
    for spec in specs:
        assert spec.description.strip(), spec.name
        expected = f"- {spec.name}: {spec.display_name}. {spec.description} Inputs: "
        assert any(line.startswith(expected) for line in lines), (hat, spec.name)


@pytest.mark.parametrize("hat", _hats())
def test_the_set_of_lines_is_the_same_under_every_hat(hat):
    assert sorted(_lines(hat)) == sorted(_lines(None))


@pytest.mark.parametrize("hat", _hats())
def test_no_line_says_a_calculator_belongs_to_another_hat(hat):
    text = "\n".join(_lines(hat))
    assert "in another hat" not in text
    assert "Other calculators" not in text


@pytest.mark.parametrize("hat", [h for h in _hats() if h])
def test_the_worn_hats_calculators_come_first(hat):
    own = [s.name for s in formula_registry.specs_for(hat)[:driver_tools._MAX_CALCULATIONS]]
    listed = [s.name for s in driver_tools.calculator_catalogue(hat)[0]]
    assert listed[:len(own)] == own


@pytest.mark.parametrize("hat", _hats())
def test_every_calculator_stays_callable_under_every_hat(hat):
    schema = driver_tools.calculator_schema(hat)
    names = schema["function"]["parameters"]["properties"]["calculation"]["enum"]
    assert sorted(names) == sorted(s.name for s in formula_registry.all_specs())


def test_every_line_names_the_results_a_step_can_keep():
    """A working-sheet step keeps one result by name. The line the model reads
    names the formula's own results after ``Gives:`` (the declared outputs,
    less the inputs it hands back and the unit fields), so a plan need not
    guess a name: a guessed one is refused only after the formula has run."""
    lines = {line.split(":", 1)[0][2:]: line for line in _lines(None)}
    seen = 0
    for spec in formula_registry.all_specs():
        params = formula_registry.parameters(spec)
        own = [k for k in spec.outputs if not k.endswith("_unit") and k not in params]
        line = lines[spec.name]
        if not own:
            assert " Gives: " not in line, spec.name
            continue
        seen += 1
        assert line.endswith(f" Gives: {', '.join(own)}."), spec.name
        given = line.rsplit(" Gives: ", 1)[1].rstrip(".").split(", ")
        assert not set(given) & set(params), spec.name
    assert seen >= 2
