"""A nil advance leaves nothing to recover, wherever it is given.

The certificate called directly, which needs no kit: the advance in the
envelope, the parameters or the message. (The workflow and tool doors are in
test_a_recovery_percentage_given_is_used.py.) Every figure is invented.
"""
from __future__ import annotations

import asyncio

import pytest

from app.containers.construction.boq import _advance_figures, _first_figure

ADVANCE_NOT_GIVEN = "the advance paid (advance_percent with contract_value, or advance_payment)"


def _direct(envelope, params):
    from app.containers.construction import ConstructionContainer

    out = asyncio.run(ConstructionContainer().payment_certificate(envelope, params))
    assert out["status"] == "success", out
    return out["deductions"]["advance_recovery"], out["payment"]["net_due_this_period"], out["certificate_summary"]


_SAID = "The advance is given as nil"


@pytest.mark.parametrize("said", [
    "advance payment 0, advance recovery 15%", "advance payment: SAR 0, advance recovery 15%",
    "advance payment 0%, advance recovery 15%", "0% advance payment, amortisation 15%",
    "advance payment 0.00, amortisation 15%", "advance recovery 15%, advance 0%",
])
@pytest.mark.parametrize("door", ["envelope", "text"])
def test_a_nil_advance_written_in_the_message_is_a_nil_advance(door, said):
    ask = f"IPC: gross valuation 800,000, retention 5%, previously certified 100,000, {said}"
    recovery, net, summary = _direct({"message": ask} if door == "envelope" else ask, {})
    assert (recovery, net) == (0.0, 660000.0)
    assert _SAID in summary and ADVANCE_NOT_GIVEN not in summary


@pytest.mark.parametrize("said,recovery", [
    ("advance recovery 15%", 120000.0), ("advance recovery 0, advance payment 50,000, amortisation 15%", 50000.0),
    ("advance payment 60,000, advance recovery 15%", 60000.0)])
def test_a_message_that_gives_no_nil_advance_is_read_as_before(said, recovery):
    ask = f"IPC: gross valuation 800,000, retention 5%, previously certified 100,000, {said}"
    got, net, summary = _direct({"message": ask}, {})
    assert (got, net) == (recovery, 660000.0 - recovery) and _SAID not in summary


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


@pytest.mark.parametrize("size,percent,recovery", [(2, 15, 20000.0), (20, 5, 40000.0)])
def test_an_amortisation_rate_is_not_read_as_the_advances_own_size(size, percent, recovery):
    ask = (f"IPC: contract value 1,000,000, gross valuation 800,000, retention 5%, previously certified 100,000, "
           f"{size}% advance payment, amortisation {percent}%")
    got, net, _summary = _direct({"message": ask}, {})
    assert (got, net) == (recovery, 660000.0 - recovery)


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


# -- which figure in a message is the advance's own: (amounts, percentages, recovery rates) --

@pytest.mark.parametrize("said,expected", [
    ("0% advance payment, 15% amortisation", ([], [0.0], [])),
    ("0% advance with amortisation at 15%", ([], [0.0], [])),
    ("20% advance payment, amortisation 5%", ([], [20.0], [])),
    ("20% advance payment 5% recovery", ([], [20.0], [])),
    ("advance recovery 15%, 0% advance payment, retention 5%", ([], [0.0], [15.0])),
    ("15% advance amortisation, 10% advance", ([], [10.0], [15.0])),
    ("recovery of the advance payment 10%", ([], [], [10.0])),
    ("advance payment: 10% recovery", ([], [], [10.0])),
    ("15% amortisation with advance payment sar 0", ([0.0], [], [])),
    ("advance payment this period 0, total advance payment 300,000", ([0.0, 300000.0], [], [])),
    ("advance payment guarantee 0, advance payment 60,000", ([60000.0], [], [])),
    ("advance payment previously deducted 0", ([], [], [])),
    ("advance recovery 5% of an advance payment of 9,000", ([9000.0], [], [5.0])),
    ("5% advance payment 60,000", ([60000.0], [5.0], [])),
    ("advance payment nil, retention 5%", ([], [], [])),
])
def test_a_figure_belongs_to_the_words_beside_it(said, expected):
    assert _advance_figures(said) == expected


@pytest.mark.parametrize("said,recovery,nil", [
    ("0% advance payment, 15% amortisation", 0.0, True), ("0% advance, 15% advance recovery", 0.0, True),
    ("20% advance payment, 2% advance recovery", 16000.0, False), ("15% advance amortisation", 120000.0, False),
    ("advance payment this period 0, total advance payment 90,000, advance recovery 15%", 90000.0, False),
    ("advance repaid to date 0, amortisation 10%", 80000.0, False),
    ("advance payment, sar 60,000, amortisation 15%", 60000.0, False),
])
def test_the_certificate_takes_back_what_the_message_says(said, recovery, nil):
    ask = f"IPC: contract value 1,000,000, gross valuation 800,000, previously certified 100,000, retention 5%, {said}"
    got, net, summary = _direct({"message": ask}, {})
    assert (got, net, _SAID in summary) == (recovery, 660000.0 - recovery, nil)
