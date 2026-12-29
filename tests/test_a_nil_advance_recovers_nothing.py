"""A nil advance leaves nothing to recover, wherever it is given.

The certificate called directly, which needs no kit: the advance in the
envelope or the parameters. (The workflow and tool doors are in
test_a_recovery_percentage_given_is_used.py.) Every figure is invented.
"""
from __future__ import annotations

import asyncio

import pytest

from app.containers.construction.boq import _first_figure, ipc_args_from_ask

ADVANCE_NOT_GIVEN = "the advance paid (advance_percent with contract_value, or advance_payment)"


def _direct(envelope, params):
    from app.containers.construction import ConstructionContainer

    out = asyncio.run(ConstructionContainer().payment_certificate(envelope, params))
    assert out["status"] == "success", out
    return out["deductions"]["advance_recovery"], out["payment"]["net_due_this_period"], out["certificate_summary"]


_SAID = "The advance is given as nil"


@pytest.mark.parametrize("message", ["", "IPC with no advance paid, advance recovery 15%"])
@pytest.mark.parametrize("nil", [{"advance_payment": 0}, {"advance_percent": "0%"}, {"advance_payment": "SAR 0"}])
@pytest.mark.parametrize("place", ["envelope", "params"])
def test_an_advance_given_as_nil_leaves_nothing_to_recover(place, nil, message):
    figures = {"gross_valuation": 800000, "retention_percent": 5, "previous_certified": 100000,
               "advance_recovery_percent": 15}
    envelope, params = {"message": message}, dict(figures)
    (envelope if place == "envelope" else params).update(nil)
    recovery, net, summary = _direct(envelope, params)
    assert (recovery, net) == (0.0, 660000.0)
    assert _SAID in summary and ADVANCE_NOT_GIVEN not in summary


@pytest.mark.parametrize("said,given,recovery,nil", [
    ("advance payment 60,000", {}, 60000.0, False),                          # not in the inputs: read from the message
    ("advance payment 60,000", {"advance_payment": "", "advance_percent": None}, 60000.0, False),
    ("advance payment 90,000", {"advance_payment": 30000}, 30000.0, False),
    ("the advance is nil, amortisation 15%", {"advance_payment": 0}, 0.0, True),
    ("advance payment 60,000", {"advance_payment": 0}, 0.0, True),           # a nil in the inputs is final
    ("advance payment 60,000", {"advance_percent": "0"}, 0.0, True),
    ("vat: 0%\nadvance payment: as per contract", {}, 120000.0, False),      # the 0% is the line above's
    ("vat: 0%\nadvance payment: none was paid", {"advance_payment": 0}, 0.0, True),
    ("0% advance, advance payment 60,000", {}, 60000.0, False),
    ("contract value 1,000,000, 4% advance as agreed when the works began", {}, 40000.0, False),
    ("contract value 1,000,000, advance payment 60,000", {"advance_payment": "0", "advance_percent": 4}, 40000.0, False),
    ("contract value 1,000,000, advance payment 60,000", {"advance_payment": "0", "advance_percent": "5%"}, 50000.0, False),
    ("no advance paid, retention 5%, amortisation 15%", {"advance_percent": 0}, 0.0, True),
])
def test_the_message_is_read_for_the_advance_only_when_the_inputs_do_not_give_it(said, given, recovery, nil):
    figures = {"gross_valuation": 800000, "retention_percent": 5, "previous_certified": 100000,
               "advance_recovery_percent": 15, **given}
    for params in (figures, ipc_args_from_ask(said, figures)):
        got, net, summary = _direct({"message": said}, params)
        assert (got, net, _SAID in summary) == (recovery, 660000.0 - recovery, nil)


@pytest.mark.parametrize("given,filled", [
    ({"advance_payment": 0}, None), ({"advance_percent": "0%"}, None), ({}, 60000.0),
    ({"advance_payment": "to be agreed"}, None), ({"advance_payment": 0, "advance_percent": 10}, 60000.0),
])
def test_the_inputs_are_filled_from_the_message_only_where_they_give_no_nil_advance(given, filled):
    ask = "gross valuation 800,000, advance payment 60,000"
    out = ipc_args_from_ask(ask, given)
    assert (out["gross_valuation"], out["message"], out["text"]) == (800000.0, ask, ask)
    assert out.get("advance_payment") == (filled if filled else given.get("advance_payment"))


@pytest.mark.parametrize("percent", [4, 12])
def test_an_input_that_cannot_be_read_is_not_a_nil(percent):
    out = ipc_args_from_ask(f"{percent}% advance", {"advance_payment": "to be agreed"})
    assert (out["advance_payment"], out["advance_percent"]) == ("to be agreed", float(percent))


@pytest.mark.parametrize("envelope,params,recovery", [
    ({}, {"advance_paid": 60000}, 120000.0),                               # not an input the params carry: not given
    ({"advance_payment": 30000}, {"advance_payment": "0"}, 30000.0),       # a nil hides no figure given elsewhere
    ({"advance_paid": "0", "advance_payment": 60000}, {}, 60000.0),
    ({}, {"advance_payment": False}, 120000.0), ({"advance_payment": None}, {"advance_payment": ""}, 120000.0),
])
def test_only_a_nil_given_everywhere_it_is_given_is_nil(envelope, params, recovery):
    figures = {"gross_valuation": 800000, "retention_percent": 5, "previous_certified": 100000,
               "advance_recovery_percent": 15}
    got, net, summary = _direct(envelope, {**figures, **params})
    assert (got, net) == (recovery, 660000.0 - recovery) and _SAID not in summary


@pytest.mark.parametrize("values,expected", [
    ((0, "0%", 30000), (30000.0, True)), (("SAR 45,000", 7), (45000.0, True)), ((None, "", 0), (0.0, True)),
    (("0.00",), (0.0, True)), ((False, None), (0.0, False)), ((), (0.0, False)), ((-5, 9), (-5.0, True)),
])
def test_the_first_figure_that_is_not_nil_and_whether_any_was_given(values, expected):
    assert _first_figure("advance_payment", values) == expected


@pytest.mark.parametrize("envelope,recovery", [({"advance_paid": 60000}, 60000.0), ({"advance_paid": "45,000"}, 45000.0)])
def test_an_advance_paid_in_the_envelope_caps_the_recovery(envelope, recovery):
    got, net, _summary = _direct(envelope, {"gross_valuation": 800000, "retention_percent": 5,
                                            "previous_certified": 100000, "advance_recovery_percent": 15})
    assert (got, net) == (recovery, 660000.0 - recovery)
