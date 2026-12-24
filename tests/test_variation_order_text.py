"""The words of a variation order, on any profile: a blank is nothing given, a
list of names is printed on one line, and the net is the one worked out from
the lines, else the priced total. Every name and figure here is invented."""
from __future__ import annotations

import pytest

from app.agents.runtime import _format_variation_order
from app.containers.construction.boq import _given, _in_words


@pytest.mark.parametrize("value,given", [
    ("  Qx Board ", "Qx Board"), ("   ", None), ("", None), (None, None),
    ([" Qx Engineer ", "", None, "Qx Employer"], ["Qx Engineer", "Qx Employer"]), ([" ", None], None),
    (0, 0), (21, 21),
])
def test_a_blank_is_nothing_given_and_a_zero_is_a_value(value, given):
    assert _given(value) == given


@pytest.mark.parametrize("value,printed", [
    (["Qx Engineer", "Qx Employer"], "Qx Engineer, Qx Employer"), (("Qx Board",), "Qx Board"),
    ("Qx Board", "Qx Board"), (21, "21"), (0, "0"),
])
def test_a_list_of_names_is_printed_on_one_line(value, printed):
    assert _in_words(value) == printed


@pytest.mark.parametrize("payload,net", [
    ({"net": 7500.0, "pricing": {"total_value": 9000.0}}, "7500.0"),
    ({"pricing": {"total_value": 9000.0}}, "9000.0"),
    ({"net": 0.0, "pricing": {"total_value": 9000.0}}, "0.0"),
])
def test_the_net_is_the_one_from_the_lines_else_the_priced_total(payload, net):
    text = _format_variation_order({"vo_number": "QX/VAR/044", "description": "duct swap", **payload})
    assert text.startswith("**Variation Order QX/VAR/044**\n**Description:** duct swap")
    assert text.endswith(f"**Net:** {net}")
