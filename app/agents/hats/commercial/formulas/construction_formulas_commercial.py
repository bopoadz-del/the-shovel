"""Formulas from app.lib.construction_formulas_commercial owned by the commercial hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from app.agents.hats.commercial.formulas.construction_formulas_additions import (
    _amount,
    _as_written,
    _figure,
    _to_cent,
)
from app.lib.formula_registry import Param, formula


@formula(
    owner='commercial',
    display_name='Return on investment',
    description='Return on investment as a percentage of cost.',
    inputs={
        'gain': Param('currency', -1e13, 1e13, label='amount gained'),
        'cost': Param('currency', 0, 1e13, label='investment cost'),
    },
    outputs={'net_profit': '-', 'roi_percent': '%'},
)
def roi_calculator(gain: float, cost: float) -> dict:
    """Return on investment: ROI% = (gain - cost) / cost * 100."""
    g, c = float(gain), float(cost)
    if c == 0:
        return {"error": "cost must be non-zero to compute ROI"}
    net = g - c
    roi = net / c * 100.0
    return {
        "net_profit": round(net, 2),
        "roi_percent": round(roi, 2),
        "standard": "arithmetic",
        "note": f"ROI = (gain - cost)/cost*100 = ({g} - {c})/{c}*100 = {roi:.2f}%.",
    }


#: The two ways a tender applies its percentage additions to a cost.
#: ``on_cost``: each rate is a share of the cost, so the additions sum.
#: ``compounding``: each rate is a share of the running total, in the order
#: given, so each addition also earns the rates applied before it.
_ADDITION_BASES = ("on_cost", "compounding")


def _addition_rates(rates_percent: Any) -> tuple[list, str]:
    """The rates as Decimals, or [] and the reason in words."""
    if not isinstance(rates_percent, (list, tuple)) or not rates_percent:
        return [], ("Give the percentage additions as a list, in the order "
                    "the tender applies them; none is assumed.")
    rates, bad = [], []
    for position, raw in enumerate(rates_percent, start=1):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
                or not math.isfinite(raw) or not 0 <= raw <= 1000:
            bad.append(f"addition {position} ({raw})")
            continue
        rates.append(_as_written(raw))
    if bad:
        return [], ("Each percentage addition must be a number from 0 to "
                    "1000; not " + ", ".join(bad) + ".")
    return rates, ""


def _apply_additions(cost: Decimal, rates: list, basis: str) -> list:
    """Each addition to the cent, with the total it is added to and the
    total after it; every figure is the one the next line uses."""
    steps, running = [], cost
    for rate in rates:
        on = cost if basis == "on_cost" else running
        add = _to_cent(on * rate / 100)
        steps.append((rate, on, add, running + add))
        running += add
    return steps


@formula(
    owner='commercial',
    display_name='Price from cost and percentage additions',
    description=('Selling price from a cost and the percentage additions a '
                 'tender states (overheads, profit, risk), on the basis it '
                 'states: each rate on the cost, so the additions sum, or '
                 'compounding, each rate on the running total in the order '
                 'given. The rates and the basis are supplied; none is assumed. '
                 'States the price on the other basis and the margin on the '
                 'selling price.'),
    inputs={
        'cost': Param('currency', 0, 1e13, label='cost before additions'),
        'rates_percent': Param('%', 0, 1000, label='percentage additions, in order'),
        'basis': Param(label='basis of the additions (on_cost or compounding)'),
    },
    outputs={'price': 'currency', 'markup_amount': 'currency',
             'margin_on_price_percent': '%', 'price_other_basis': 'currency'},
    main_output='price',
)
def cost_plus_additions(cost: float, rates_percent: list, basis: str) -> dict:
    """Price = cost + the additions, each to the cent.

    On cost every addition is rate x cost; compounding every addition is
    rate x the running total. Refused in words: a basis that is not one of
    the two, no rates, a rate that is not a number from 0 to 1000, a cost of
    0. The answer also states the price on the other basis, so a reader sees
    what applying the wrong one changes, and the margin on the selling
    price, which a markup on cost is often taken for.
    """
    chosen = "_".join(str(basis or "").strip().lower().replace("-", " ").split())
    if chosen not in _ADDITION_BASES:
        return {"error": ("The basis must be on_cost (each rate on the cost, "
                          "the additions summed) or compounding (each rate on "
                          f"the running total, in order); not {basis!r}.")}
    rates, reason = _addition_rates(rates_percent)
    if not rates:
        return {"error": reason}
    c = _to_cent(cost)
    if c <= 0:
        return {"error": "The cost must be more than 0 for additions to apply to it."}
    other = _ADDITION_BASES[1 - _ADDITION_BASES.index(chosen)]
    steps = _apply_additions(c, rates, chosen)
    price = steps[-1][3]
    price_other = _apply_additions(c, rates, other)[-1][3]
    markup = price - c
    margin = (markup / price * 100).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    if margin >= 100 and markup < price:
        # a margin just under the whole price is not shown as all of it
        margin = Decimal("99.9999")
    of = "the cost" if chosen == "on_cost" else "the running total"
    working = []
    if c != _as_written(cost):
        working.append(f"Cost {_figure(cost)}, taken to the cent: {_amount(c)}.")
    working += [f"{_figure(r)}% of {_amount(on)} ({of}) = {_amount(add)}; "
                f"total {_amount(after)}" for r, on, add, after in steps]
    working.append(f"Price = {_amount(c)} + {' + '.join(_amount(s[2]) for s in steps)}"
                   f" = {_amount(price)}.")
    working.append(f"Margin on the selling price = {_amount(markup)} / {_amount(price)}"
                   f" = {_figure(margin)}%.")
    working.append(f"On the other basis ({other}) the price would be {_amount(price_other)}.")
    return {
        "basis": chosen,
        "price": float(price),
        "markup_amount": float(markup),
        "margin_on_price_percent": float(margin),
        "price_other_basis": float(price_other),
        "working": working,
    }
