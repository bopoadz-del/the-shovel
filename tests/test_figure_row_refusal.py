"""A figure row too big for a page is a typed refusal, never a partial
figure. Display lines keep the announced cut. Figures are made up."""

from __future__ import annotations

import pytest

from app.core import bill_aggregate as agg
from app.core import row_ids


def _rows(count, description_length):
    return [agg.SheetRow(
        path=("Section",), ref=f"R{index}", description="x" * description_length,
        unit="m", quantity=str(index + 1), rate="2", amount=str(2 * (index + 1)),
        pages=[index + 1], sheet=0,
    ) for index in range(count)]


@pytest.mark.parametrize("count,description_length", [(3, 50000), (2, 60000)])
def test_an_oversized_figure_row_is_a_typed_refusal_in_a_section(count, description_length):
    body = agg.read_bill(_rows(count, description_length), section=1)
    assert body["status"] == "error"
    assert body["reason"] == row_ids.ROW_TOO_LARGE
    assert body["row"] == 1
    assert "rows" not in body
    assert "x" * 200 not in body["error"]


@pytest.mark.parametrize("needle,description_length", [("target", 50000), ("findme", 60000)])
def test_an_oversized_figure_row_is_a_typed_refusal_in_a_find(needle, description_length):
    rows = _rows(3, 0)
    rows[0] = agg.SheetRow(
        path=("Section",), ref="R0", description=needle + " " + "x" * description_length,
        unit="m", quantity="1", rate="2", amount="2", pages=[1], sheet=0,
    )
    body = agg.read_bill(rows, text=needle)
    assert body["status"] == "error"
    assert body["reason"] == row_ids.ROW_TOO_LARGE
    assert "rows" not in body
    assert "x" * 200 not in body["error"]


@pytest.mark.parametrize("count", [3, 2])
def test_display_lines_still_truncate_with_the_announced_marker(count):
    lines = ["short row"] * count + ["x" * 50000]
    shown, page, pages = row_ids.page_of(lines, 1)
    assert len(shown) == count + 1
    assert "[cut: this line is " in shown[-1]
    assert shown[-1].startswith("x")


@pytest.mark.parametrize("number", [1, 3])
def test_row_too_large_keeps_the_line_number(number):
    """RowTooLarge.__init__ keeps the 1-based line number it was raised
    with and says it in the message: the refusal body names that row."""
    exc = row_ids.RowTooLarge(number)
    assert isinstance(exc, Exception)
    assert exc.number == number
    assert str(number) in str(exc)
