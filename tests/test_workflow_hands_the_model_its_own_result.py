"""A workflow run by the model hands it the workflow's own result, with every
input the model gave; no second model words it on the way. Every name and
figure here is invented."""
from __future__ import annotations

import asyncio

import pytest

from tests.conftest import is_construction_kit_enabled

pytestmark = pytest.mark.skipif(not is_construction_kit_enabled(), reason="requires the construction kit")


def _run(workflow, params):
    from app.agents.driver import routes

    return asyncio.run(routes.run({"workflow": workflow, "deliverable": True, "params": params},
                                  "qx", None, None, "own-result-" + workflow))


@pytest.fixture(autouse=True)
def no_second_model(monkeypatch):
    from app.core import llm_client

    async def refuse(*_a, **_k):
        raise AssertionError("a second model was asked to word the result")

    monkeypatch.setattr(llm_client, "complete", refuse)


@pytest.mark.parametrize("amount,contract,percent", [(84000, 1754504456.25, "0.0047876"), (45000, 1000000, "4.5")])
def test_the_workflows_own_figure_reaches_the_model(monkeypatch, amount, contract, percent):
    from app.core import predefined_reasoning as pr

    async def refuse(*_a, **_k):
        raise AssertionError("the result was worded by a second model")

    monkeypatch.setattr(pr, "_synthesize_answer", refuse)
    out = _run("variation_order_manager", {"description": "qx item", "amount": amount, "contract_value": contract})
    assert out["ok"] is True
    assert percent in out["answer"]


@pytest.mark.parametrize("workflow,params,given", [
    ("risk_register_auto_populate", {"risks": [{"description": "qx risk"}], "default_owner": "Qx Owner"}, "Qx Owner"),
    ("rfi_generator", {"issues": [{"description": "qx issue"}], "contractor_name": "Qx Builder", "engineer_name": "Qx Eng"}, "Qx Builder"),
    ("om_manual_generator", {"equipment_list": [{"tag": "Q-1", "description": "qx"}], "contractor": "Qx Builder"}, "Qx Builder"),
])
def test_an_input_the_card_declares_is_used(workflow, params, given):
    out = _run(workflow, params)
    assert out["ok"] is True
    assert given in out["answer"]
