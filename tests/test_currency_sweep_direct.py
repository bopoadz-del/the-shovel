"""Direct, kit-free tests for the one-currency sweep's remaining changed
functions, so the mutation gate (which runs with no construction kit) credits
each with a killing test. Each test names its module and its function; none
needs the construction kit.
"""
from __future__ import annotations

import pytest


# ── app/agents/runtime.py :: _collect_numerics ──────────────────────────────
@pytest.mark.parametrize("result", [
    {"cost_impacts": [{"cost_impact": 4200, "material_type": "concrete"}]},
    {"total_cost": 9000, "currency": "SAR"},
])
def test_collect_numerics_tags_cost_not_cost_usd(result):
    from app.agents.runtime import _collect_numerics

    nums = _collect_numerics(result)
    assert nums, "a cost numeric must be collected"
    assert any(n["context"].get("metric") == "cost" for n in nums)
    assert not any("usd" in str(n["context"].get("metric", "")) for n in nums)


# ── app/containers/construction/__init__.py :: _extract_financial_terms ──────
@pytest.mark.parametrize("text,code", [
    ("all amounts in SAR on this contract", "SAR"),
    ("currency TWD for this job", "TWD"),  # TWD was not in the old hardcoded list
])
def test_extract_financial_terms_reads_currency_from_the_one_table(text, code):
    from app.containers.construction import ConstructionContainer

    terms = ConstructionContainer()._extract_financial_terms(text)
    assert terms.get("currency") == code


def test_extract_financial_terms_names_no_currency_when_absent():
    from app.containers.construction import ConstructionContainer

    terms = ConstructionContainer()._extract_financial_terms("contract value total 1,000,000")
    assert "currency" not in terms


# ── app/containers/construction/__init__.py :: _consolidate_results ──────────
@pytest.mark.parametrize("impacts,total", [([100, 250], 350), ([0, 42], 42)])
def test_consolidate_results_sums_cost_impact_under_the_new_key(impacts, total):
    from app.containers.construction import ConstructionContainer

    results = [{"status": "success", "key_findings": {"cost_impact": v}} for v in impacts]
    out = ConstructionContainer()._consolidate_results(results)
    assert out["total_cost_impact"] == total
    assert "total_cost_impact_usd" not in out


# ── app/containers/construction/documents.py :: _process_office_document ──────
@pytest.mark.parametrize("currency", ["SAR", "TWD"])
async def test_process_office_document_carries_the_boq_currency(monkeypatch, currency):
    from app.blocks import BLOCK_REGISTRY
    from app.containers.construction import ConstructionContainer

    class _FakeBoq:
        async def execute(self, input_data, params):
            return {
                "status": "success",
                "line_items": [{"description": "concrete", "quantity": 10, "unit": "m3"}],
                "item_count": 1,
                "total_cost": 9000,
                "currency": currency,
                "sections": [],
            }

    monkeypatch.setitem(BLOCK_REGISTRY, "boq_processor", _FakeBoq)
    out = await ConstructionContainer()._process_office_document("project_boq.xlsx", "xlsx")
    assert out["status"] == "success"
    assert out["boq_summary"]["currency"] == currency  # carries the BOQ's own currency
    assert out["doc_type"] == "bom"  # dispatched to boq_processor and classified from its items
    assert out["boq_items"]
