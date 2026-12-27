"""A recovery percentage that is given is used.

payment_certificate applies a stated advance recovery percentage to the
valuation. The advance caps it only when the advance is known; when it is
not, the certificate's "Not given" line says so. The 20% default applies only
when an advance is known and no percentage is given. Every figure is
invented; each run goes through the workflow door the model calls.
"""
from __future__ import annotations

import asyncio
import re

import pytest

from app.agents.driver import routes
from tests.conftest import construction_kit_markers

# The workflow door offers payment_certificate under the construction kit.
pytestmark = construction_kit_markers

ADVANCE_NOT_GIVEN = "the advance paid (advance_percent with contract_value, or advance_payment)"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))


def _certificate(**params):
    out = asyncio.run(routes.run({"workflow": "payment_certificate", "params": params},
                                 "issue the payment certificate", None, None, "ws-p1-1"))
    assert out["ok"] is True, out
    answer = out["answer"]

    def figure(name):
        found = re.search(rf"'{name}': ([0-9.]+)", answer)
        assert found, name
        return float(found.group(1))

    summary = re.search(r"\*\*certificate_summary:\*\* (.*)", answer).group(1)
    defaults = re.search(r"\*\*defaults_used:\*\* (.*)", answer).group(1)
    return {"recovery": figure("advance_recovery"), "net": figure("net_due_this_period"),
            "not_given": summary.partition("Not given:")[2], "defaults": defaults}


@pytest.mark.parametrize("percent,gross", [(10, 4037050), (15, 2000000)])
def test_a_stated_percentage_with_no_advance_is_that_share_of_the_valuation(percent, gross):
    cert = _certificate(gross_valuation=gross, retention_percent=10, previous_certified=0,
                        advance_recovery_percent=percent)
    assert cert["recovery"] == pytest.approx(gross * percent / 100)
    assert cert["net"] == pytest.approx(gross - gross * 0.10 - gross * percent / 100)
    assert ADVANCE_NOT_GIVEN in cert["not_given"]
    assert "not capped by what is left of the advance" in cert["not_given"]


@pytest.mark.parametrize("percent,gross,advance", [(10, 4037050, 100000), (15, 2000000, 50000)])
def test_a_stated_percentage_is_capped_by_a_known_advance(percent, gross, advance):
    cert = _certificate(gross_valuation=gross, retention_percent=10, previous_certified=0,
                        advance_recovery_percent=percent, advance_payment=advance)
    assert cert["recovery"] == pytest.approx(advance)
    assert ADVANCE_NOT_GIVEN not in cert["not_given"]


@pytest.mark.parametrize("gross,advance", [(4037050, 5000000), (2000000, 1000000)])
def test_no_percentage_with_a_known_advance_takes_the_default_and_names_it(gross, advance):
    cert = _certificate(gross_valuation=gross, retention_percent=10, previous_certified=0,
                        advance_payment=advance)
    assert cert["recovery"] == pytest.approx(gross * 0.20)
    assert "'parameter': 'advance_recovery_percent'" in cert["defaults"] and "'value': 20" in cert["defaults"]
    assert ADVANCE_NOT_GIVEN not in cert["not_given"]


@pytest.mark.parametrize("gross", [4037050, 2000000])
def test_no_percentage_and_no_advance_recovers_nothing_and_adds_nothing(gross):
    cert = _certificate(gross_valuation=gross, retention_percent=10, previous_certified=0)
    assert cert["recovery"] == 0.0
    assert cert["net"] == pytest.approx(gross * 0.90)
    assert "advance_recovery_percent" not in cert["defaults"]
    assert ADVANCE_NOT_GIVEN not in cert["not_given"]


@pytest.mark.parametrize("extra", [{}, {"advance_percent": 10, "contract_value": 40370500}])
def test_both_reproductions_give_the_same_net(extra):
    cert = _certificate(gross_valuation=4037050, retention_percent=10, previous_certified=2083200,
                        advance_recovery_percent=10, **extra)
    assert cert["recovery"] == pytest.approx(403705)
    assert cert["net"] == pytest.approx(1146440)
    assert (ADVANCE_NOT_GIVEN in cert["not_given"]) is not bool(extra)
