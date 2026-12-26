"""A category's total is the sum of the prices its rows gave; a category with
no price says so, it is never written as zero. Every figure is invented."""
import asyncio

import pytest

from tests.conftest import requires_construction_kit


@requires_construction_kit
@pytest.mark.parametrize("prices, total", [((None, None), "not priced"), ((12.5, None), 25.0), ((12.5, 3), 34.0)])
def test_a_category_total_is_the_sum_of_its_given_prices(prices, total):
    from app.containers.construction import ConstructionContainer

    rows = [{"description": f"Larch board {i}", "category": "Timber", "unit": "m3", "quantity": 2 + i,
             **({"unit_cost": p} if p is not None else {})} for i, p in enumerate(prices)]
    out = asyncio.run(ConstructionContainer().procurement_list_generator({}, {"line_items": rows}))
    assert out["by_category"]["Timber"] == {"items": [i["item"] for i in out["procurement_list"]], "total": total}
