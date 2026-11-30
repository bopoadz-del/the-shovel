"""A price from a cost and percentage additions, in chains: a quantity times
a rate into the cost, the cost into the price on the tender's basis, the
price into a comparison.

``cost_plus_additions`` adds each percentage to the cost (``on_cost``) or to
the running total in the order given (``compounding``), each addition to the
cent. Every test here is a chain (owner rule: no test of one formula alone)
run through ``run_calculation`` (the entry ``construction_calc`` uses); the
named output of one step is typed into the next.

Every expected value is a hand calculation written beside its row; none was
copied from the product's output. All inputs are invented numbers; no
project, tender or document is named. Each decision has one input each way.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, localcontext

import pytest

from app.agents.hats.commercial.formulas import construction_formulas_commercial as commercial_formulas
from app.lib.construction_formulas import run_calculation

_PRICE = "cost_plus_additions"


def _ok(name: str, params: dict) -> dict:
    env = run_calculation(name, params)
    assert env.get("status") == "success", (name, env)
    return env["result"]


def _refused(params: dict, status: str = "error") -> str:
    env = run_calculation(_PRICE, params)
    assert env.get("status") == status, env
    assert "result" not in env or not env.get("result"), env
    return env["error"]


def _cost(quantity: float, rate: float) -> float:
    return _ok("unit_cost_total", {"quantity": quantity, "unit_rate": rate})["total_cost"]


# --------------------- quantity x rate -> cost -> price on both bases -> gap
@pytest.mark.parametrize("quantity, rate, additions, cost, on_cost, compounding", [
    # 1,250 x 640 = 800,000
    # on cost: 10% x 800,000 = 80,000; 5% x 800,000 = 40,000 -> 920,000
    # compounding: 80,000 -> 880,000; 5% x 880,000 = 44,000 -> 924,000
    (1250, 640, [10, 5], 800_000.0, 920_000.0, 924_000.0),
    # 312.5 x 96.8 = 30,250
    # on cost: 12% = 3,630; 3.5% = 1,058.75; 2% = 605 -> 35,543.75
    # compounding: 3,630 -> 33,880; 3.5% x 33,880 = 1,185.80 -> 35,065.80;
    # 2% x 35,065.80 = 701.316 -> 701.32 -> 35,767.12
    (312.5, 96.8, [12, 3.5, 2], 30_250.0, 35_543.75, 35_767.12),
])
def test_quantity_rate_cost_into_both_bases_and_their_gap(
        quantity, rate, additions, cost, on_cost, compounding):
    assert _cost(quantity, rate) == pytest.approx(cost)
    a = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": "on_cost"})
    b = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": "compounding"})
    assert (a["basis"], b["basis"]) == ("on_cost", "compounding")
    assert a["price"] == pytest.approx(on_cost, abs=0.001)
    assert b["price"] == pytest.approx(compounding, abs=0.001)
    # each answer states the other basis's price
    assert a["price_other_basis"] == pytest.approx(compounding, abs=0.001)
    assert b["price_other_basis"] == pytest.approx(on_cost, abs=0.001)
    gap = _ok("arithmetic_step", {"operator": "subtract", "a": b["price"], "b": a["price"]})
    assert gap["result"] == pytest.approx(compounding - on_cost, abs=0.001)
    assert gap["result"] > 0


# ------------- price -> markup on cost (roi) and margin on price (division)
@pytest.mark.parametrize("cost, additions, basis, markup, on_cost_pct, margin_pct", [
    # 800,000 on cost 10% + 5% -> 920,000; markup 120,000
    # on cost 120,000 / 800,000 = 15%; margin 120,000 / 920,000 = 13.0435%
    (800_000, [10, 5], "on_cost", 120_000.0, 15.0, 13.0435),
    # 1,000,000 compounding 10% then 5% -> 1,155,000; markup 155,000
    # on cost 15.5%; margin 155,000 / 1,155,000 = 13.4199%
    (1_000_000, [10, 5], "compounding", 155_000.0, 15.5, 13.4199),
])
def test_price_into_markup_on_cost_and_margin_on_price(
        cost, additions, basis, markup, on_cost_pct, margin_pct):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": basis})
    assert r["markup_amount"] == pytest.approx(markup)
    roi = _ok("roi_calculator", {"gain": r["price"], "cost": cost})
    assert roi["roi_percent"] == pytest.approx(on_cost_pct)
    share = _ok("arithmetic_step", {"operator": "divide", "a": r["markup_amount"], "b": r["price"]})
    assert share["result"] * 100 == pytest.approx(margin_pct, abs=0.0001)
    assert r["margin_on_price_percent"] == pytest.approx(margin_pct)
    # the margin on price is never the markup on cost
    assert r["margin_on_price_percent"] < on_cost_pct


# ------------------------- every printed working line is the figure used next
_LINE = re.compile(r"^([\d.,]+)% of ([\d,]+\.\d\d) \((the cost|the running total)\) = "
                   r"([\d,]+\.\d\d); total ([\d,]+\.\d\d)$")


def _d(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


@pytest.mark.parametrize("basis", ["on_cost", "compounding"])
@pytest.mark.parametrize("cost", [333.33, 1_234.57, 98_765.43])
@pytest.mark.parametrize("additions", [[12.5, 7.5], [3.3, 6.7, 11.1], [0.5]])
def test_working_reconciles_line_by_line(basis, cost, additions):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": basis})
    lines = [_LINE.match(w) for w in r["working"][:len(additions)]]
    assert all(lines), r["working"]
    start = Decimal(str(cost)).quantize(Decimal("0.01"))
    running = start
    for m, rate in zip(lines, additions):
        on, add, total = _d(m.group(2)), _d(m.group(4)), _d(m.group(5))
        assert on == (start if basis == "on_cost" else running)
        assert add == (on * Decimal(str(rate)) / 100).quantize(Decimal("0.01"), ROUND_HALF_UP)
        assert total == running + add
        running = total
    assert Decimal(str(r["price"])) == running
    assert Decimal(str(r["markup_amount"])) == running - start
    added = r["working"][len(additions)]
    assert added.endswith(f"= {running:,.2f}."), added


# ---------------------------------------------- the basis is the tender's
@pytest.mark.parametrize("written, read", [("On-Cost", "on_cost"), ("  compounding ", "compounding")])
def test_basis_spelling_of_the_two_values_is_read(written, read):
    assert _ok(_PRICE, {"cost": 1_000, "rates_percent": [10, 10], "basis": written})["basis"] == read


@pytest.mark.parametrize("basis", ["cascade", "on top", ""])
def test_basis_neither_value_is_refused_naming_both(basis):
    env = run_calculation(_PRICE, {"cost": 1_000, "rates_percent": [10], "basis": basis})
    assert env["status"] in ("error", "needs_input"), env
    if env["status"] == "error":
        assert "on_cost" in env["error"] and "compounding" in env["error"]


@pytest.mark.parametrize("params", [
    {"cost": 1_000, "rates_percent": [10]},
    {"cost": 50_000, "rates_percent": [4, 6]},
])
def test_no_basis_is_asked_for_never_assumed(params):
    assert "basis" in _refused(params, "needs_input")


# ------------------------------------------------- cost and rate boundaries
@pytest.mark.parametrize("cost", [0, 0.001])
def test_cost_of_nothing_is_refused(cost):
    assert "more than 0" in _refused({"cost": cost, "rates_percent": [10], "basis": "on_cost"})


@pytest.mark.parametrize("cost, want", [(0.01, 0.01), (0.1, 0.11)])
def test_smallest_cost_is_priced(cost, want):
    # 10% of 0.01 = 0.001 -> 0.00; 10% of 0.10 = 0.01 -> 0.11
    assert _ok(_PRICE, {"cost": cost, "rates_percent": [10], "basis": "on_cost"})["price"] == want


@pytest.mark.parametrize("additions", [[1001], [5, -1]])
def test_rate_outside_0_to_1000_is_refused_by_position(additions):
    env = run_calculation(_PRICE, {"cost": 100, "rates_percent": additions, "basis": "on_cost"})
    assert env["status"] in ("error", "needs_input"), env
    assert "result" not in env or not env.get("result")


@pytest.mark.parametrize("additions, price", [([0], 100.0), ([1000], 1_100.0)])
def test_rate_at_each_bound_is_accepted(additions, price):
    # 0% -> 100; 1,000% of 100 = 1,000 -> 1,100
    assert _ok(_PRICE, {"cost": 100, "rates_percent": additions, "basis": "compounding"})["price"] == price


@pytest.mark.parametrize("additions", [[], None])
def test_no_rates_is_refused(additions):
    env = run_calculation(_PRICE, {"cost": 100, "rates_percent": additions, "basis": "on_cost"})
    assert env["status"] in ("error", "needs_input"), env


@pytest.mark.parametrize("additions, given", [
    ([1001], "1,001%"),
    ([5, 2000], "2,000%"),
    ([10, -1], "-1%"),
])
def test_rate_refusal_quotes_the_rate_and_the_declared_range(additions, given):
    error = _refused({"cost": 100, "rates_percent": additions, "basis": "on_cost"})
    assert given in error and "0% to 1,000%" in error, error


@pytest.mark.parametrize("additions, price", [
    (["12%", 5], 1170.0),
    (["3.5 %", "2%"], 1055.0),
])
def test_rates_written_with_a_percent_sign_are_read_as_written(additions, price):
    assert _ok(_PRICE, {"cost": 1000, "rates_percent": additions, "basis": "on_cost"})["price"] == price


# ------------------- the chat entry runs the commercial hat's own kernel
@pytest.mark.parametrize("cost, additions, basis", [
    (800_000, [10, 5], "on_cost"),
    (30_250, [12, 3.5, 2], "compounding"),
])
def test_entry_answer_equals_the_commercial_kernel(cost, additions, basis):
    direct = commercial_formulas.cost_plus_additions(cost, additions, basis)
    assert _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": basis}) == direct


@pytest.mark.parametrize("additions", [[], {"overheads": 10}])
def test_kernel_called_directly_refuses_rates_that_are_not_a_list(additions):
    # the entry asks for an empty list before the kernel runs; the kernel,
    # called directly (the manifest names it), refuses on its own
    out = commercial_formulas.cost_plus_additions(1_000, additions, "on_cost")
    assert set(out) == {"error"} and "as a list" in out["error"], out


@pytest.mark.parametrize("cost, first", [
    (0.125, "Cost 0.125, taken to the cent: 0.13."),
    (1_234.5678, "Cost 1,234.5678, taken to the cent: 1,234.57."),
])
def test_cost_with_more_than_cents_is_shown_as_given_then_to_the_cent(cost, first):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": [10], "basis": "on_cost"})
    assert r["working"][0] == first


@pytest.mark.parametrize("cost", [1_000, 12.5])
def test_cost_in_cents_gets_no_rounding_line(cost):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": [10], "basis": "on_cost"})
    assert not r["working"][0].startswith("Cost "), r["working"]


@pytest.mark.parametrize("count, price", [
    # 1 x 11^7 = 19,487,171; margin 19,487,170 / 19,487,171 = 99.999995%
    (7, 19_487_171.0),
    # 1 x 11^8 = 214,358,881; margin 99.9999995%
    (8, 214_358_881.0),
])
def test_margin_just_under_the_whole_price_is_not_shown_as_100(count, price):
    r = _ok(_PRICE, {"cost": 1, "rates_percent": [1000] * count, "basis": "compounding"})
    assert r["price"] == price
    assert r["margin_on_price_percent"] == 99.9999
    assert "= 99.9999%." in r["working"][-2]


@pytest.mark.parametrize("count, margin", [
    # 11^6 = 1,771,561; 1,771,560 / 1,771,561 = 99.99994355% -> 99.9999
    (6, 99.9999),
    # 11^2 = 121; 120 / 121 = 99.17355% -> 99.1736
    (2, 99.1736),
])
def test_margin_below_the_edge_is_rounded_as_usual(count, margin):
    r = _ok(_PRICE, {"cost": 1, "rates_percent": [1000] * count, "basis": "compounding"})
    assert r["margin_on_price_percent"] == margin


# ------------- exact to the cent, and nothing past what the answer carries

_NOT_CARRIED = "more than this answer can state to the cent"


@pytest.mark.parametrize("cost, rate, addition", [
    # cost digits + rate digits past the default 28: the product must not
    # be rounded before its own cent is taken
    (9_999_999_999_999.99, 50.000000000001, 5_000_000_000_000.09),
    (9_999_999_999_999.97, 16.666666666667, 1_666_666_666_666.69),
    (9_876_543_210_987.61, 31.779928777159, 3_138_758_398_097.19),
])
def test_large_cost_times_long_rate_is_exact_to_the_cent(cost, rate, addition):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": [rate], "basis": "on_cost"})
    with localcontext() as whole:
        whole.prec = 60
        exact = (Decimal(repr(cost)) * Decimal(repr(rate)) / 100).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)
    assert Decimal(repr(r["markup_amount"])) == exact == Decimal(repr(addition))
    assert f"= {addition:,.2f}; total" in r["working"][0], r["working"]


@pytest.mark.parametrize("additions, price, stops_at", [
    ([50] * 400, 201_000.0, "at addition 62 of 400"),
    ([100] * 100, 101_000.0, "36,028,797,018,963,968,000.00 at addition 55 of 100"),
])
def test_long_chain_on_cost_is_priced_and_the_other_basis_said_in_words(
        additions, price, stops_at):
    r = _ok(_PRICE, {"cost": 1_000, "rates_percent": additions, "basis": "on_cost"})
    assert r["price"] == price and r["price_other_basis"] is None
    assert _NOT_CARRIED in r["working"][-1] and stops_at in r["working"][-1], r["working"][-1]
    assert r["working"][-1].startswith("On the compounding basis the total reaches ")


@pytest.mark.parametrize("cost, additions, words", [
    (1_000, [1000] * 25, "at addition 16 of 25"),
    (9_999_999_999_999.99, [1000, 1000], "1,209,999,999,999,998.79 at addition 2 of 2"),
])
def test_chosen_basis_past_what_the_answer_carries_is_refused_in_words(cost, additions, words):
    error = _refused({"cost": cost, "rates_percent": additions, "basis": "compounding"})
    assert _NOT_CARRIED in error and words in error, error


@pytest.mark.parametrize("cost, additions", [
    (1_000, [1000] * 13),
    (5_000, [10] * 30),
])
def test_both_bases_carried_states_the_other_price(cost, additions):
    # must NOT fire: every total reads back exactly, so both prices are given
    r = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": "on_cost"})
    assert r["price_other_basis"] is not None
    assert r["working"][-1] == (f"On the other basis (compounding) the price would be "
                                f"{r['price_other_basis']:,.2f}.")


@pytest.mark.parametrize("rate, markup", [
    (955.5311626649609, "95,553,116,266,495.99"),
    (955.5311626649614, "95,553,116,266,496.04"),
])
def test_markup_the_answer_cannot_carry_is_refused_in_words(rate, markup):
    error = _refused({"cost": 9_999_999_999_999.99, "rates_percent": [rate],
                      "basis": "on_cost"})
    assert f"The markup on this price, {markup}, " in error and _NOT_CARRIED in error, error


@pytest.mark.parametrize("cost, additions, addition, price", [
    (10, [0.15], "0.02", 10.02),
    (1_000, [0.35], "3.50", 1_003.5),
])
def test_small_rate_is_read_as_written_not_as_its_binary_float(cost, additions, addition, price):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": "on_cost"})
    assert r["price"] == price
    assert r["working"][0] == (f"{additions[0]}% of {cost:,.2f} (the cost) = {addition}; "
                               f"total {price:,.2f}")


@pytest.mark.parametrize("cost, additions, markup", [
    (0.125, [10, 5], 0.02),
    (2.675, [10, 5], 0.42),
])
def test_markup_is_on_the_cost_taken_to_the_cent(cost, additions, markup):
    r = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": "compounding"})
    assert r["markup_amount"] == markup


@pytest.mark.parametrize("cost, additions, basis, price_line, other_line", [
    (1_000, [10, 5], "compounding", "Price = 1,000.00 + 100.00 + 55.00 = 1,155.00.",
     "On the other basis (on_cost) the price would be 1,150.00."),
    (800_000, [10, 5], "on_cost", "Price = 800,000.00 + 80,000.00 + 40,000.00 = 920,000.00.",
     "On the other basis (compounding) the price would be 924,000.00."),
])
def test_price_line_and_other_basis_line_are_written_exactly(
        cost, additions, basis, price_line, other_line):
    working = _ok(_PRICE, {"cost": cost, "rates_percent": additions, "basis": basis})["working"]
    assert price_line in working and working[-1] == other_line, working


@pytest.mark.parametrize("additions, shown", [
    ([True], "addition 1 (True)"),
    ([float("nan")], "addition 1 (nan)"),
    ([float("inf")], "addition 1 (inf)"),
    ([5, float("-inf")], "addition 2 (-inf)"),
])
def test_kernel_called_directly_refuses_a_rate_that_is_not_a_finite_number(additions, shown):
    out = commercial_formulas.cost_plus_additions(1_000, additions, "on_cost")
    assert set(out) == {"error"} and shown in out["error"], out
