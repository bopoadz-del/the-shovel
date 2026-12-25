"""Money is in the currency its quantities name. Every figure below is invented
for the test."""
import pytest

from app.agents.driver import sheet as ws


def _run(givens, plan):
    """The sheet with ``givens`` ((value, unit), ...) as g1, g2, ... and
    ``plan`` ((entry, inputs[, output]), ...) as s1, s2, ..., every step run."""
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "givens": [{"id": f"g{i}", "value": v, "unit": u} for i, (v, u) in enumerate(givens, 1)],
        "plan": [{"id": f"s{i}", "entry": f"formula:{name}", "inputs": inputs,
                  **({"output": output[0]} if output else {})}
                 for i, (name, inputs, *output) in enumerate(plan, 1)]})
    assert problems == []
    for step in list(s["plan"]):
        s = ws.run_step(s, step["id"], "c")
    return s


def _step(s, sid):
    return next(st for st in s["steps"] if st["id"] == sid)


# -- money is in the one currency its quantities name --------------------------

@pytest.mark.parametrize("code", ["SAR", "EUR"])
def test_money_is_written_in_the_currency_every_quantity_names(code):
    s = _run([(300, code), (68, code), (0.5, "%")], [
        ("delay_damages_daily", {"rate_percent": "g3", "contract_amount": "g1", "days": 4}, "total_amount"),
        ("monte_carlo_cost_percentiles", {"low": "s1", "most_likely": "g2", "high": "g1"}, "p80")])
    assert [_step(s, i)["result"]["unit"] for i in ("s1", "s2")] == [code, code]


@pytest.mark.parametrize("units", [("SAR", "USD"), ("currency", "currency"), ("SAR", "currency"), ("SAR", "-")])
def test_money_keeps_the_generic_word_when_no_one_currency_is_named(units):
    s = _run([(300, units[0]), (68, units[1])],
             [("monte_carlo_cost_percentiles", {"low": "g2", "most_likely": "g2", "high": "g1"}, "p80")])
    assert _step(s, "s1")["result"]["unit"] == "currency"


@pytest.mark.parametrize("unit,code,expected", [
    ("currency/m3", "SAR", "SAR/m3"), ("currency", "USD", "USD"), ("currency/m3", "", "currency/m3"),
    ("m3", "SAR", "m3"), ("-", "SAR", "-"),
])
def test_only_the_generic_word_is_replaced(unit, code, expected):
    assert ws._in_currency(unit, code) == expected


@pytest.mark.parametrize("unit,named", [
    ("SAR/t", {"SAR"}), ("Currency", {"currency"}), ("m3/week", set()), ("-", set()), ("", set()),
])
def test_the_currencies_a_unit_names_are_read_by_the_unit_table(unit, named):
    assert ws._currencies(unit) == named
