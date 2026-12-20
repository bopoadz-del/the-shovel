"""Direct, kit-free tests for the one-currency sweep's remaining changed
functions, so the mutation gate (which runs with no construction kit) credits
each with a KILLING test.

Each test references its function's module (so the gate selects it) and names
the function, and exercises the first ``if`` / dispatch the gate mutates
(``constant_return`` -> return None, ``drop_rule`` -> first-if branch removed,
``bypass_dispatcher`` -> first ``execute`` call skipped). None needs the kit.
"""
from __future__ import annotations

import pytest

import app.agents.runtime as runtime
import app.containers.construction.documents  # noqa: F401  (names the module for the gate)
from app.agents.runtime import _collect_numerics
from app.containers.construction import ConstructionContainer


# ── app/agents/runtime.py :: _collect_numerics ──────────────────────────────
@pytest.mark.parametrize("result", [
    {"cost_impacts": [{"cost_impact": 4200, "material_type": "concrete"}]},
    {"total_cost": 9000, "currency": "SAR"},
])
def test_collect_numerics_tags_cost_not_cost_usd(result):
    nums = _collect_numerics(result)
    assert nums, "a cost numeric must be collected"
    assert any(n["context"].get("metric") == "cost" for n in nums)
    assert not any("usd" in str(n["context"].get("metric", "")) for n in nums)


@pytest.mark.parametrize("not_a_dict", ["just a string", 123])
def test_collect_numerics_guards_non_dict_input(not_a_dict):
    # The first `if not isinstance(result, dict): return []` guard: drop it and
    # the body does result.get(...) on a non-dict and raises.
    assert _collect_numerics(not_a_dict) == []


# ── app/containers/construction/__init__.py :: _extract_financial_terms ──────
@pytest.mark.parametrize("text,code", [
    ("all amounts in SAR on this contract", "SAR"),
    ("currency TWD for this job", "TWD"),  # TWD was not in the old hardcoded list
])
def test_extract_financial_terms_reads_currency_from_the_one_table(text, code):
    terms = ConstructionContainer()._extract_financial_terms(text)
    assert terms.get("currency") == code


@pytest.mark.parametrize("text,value", [
    ("contract value 1,000,000 total", "1,000,000"),
    ("total: 2500", "2500"),
])
def test_extract_financial_terms_reads_the_contract_value(text, value, tmp_path):
    # The first `if value_match:` branch sets contract_value; drop it and it is gone.
    container = ConstructionContainer()
    terms = container._extract_financial_terms(text)
    assert terms.get("contract_value") == value

    # The same reader through process_contract on a PDF: every clause and duty is
    # the whole sentence with its page (a sentence the layout wraps is one), the
    # form of contract arrives in input_data, and no score or advice comes back.
    import asyncio

    import fitz

    pages = [f"{text}.\nRetention of 5% shall be held until the release on\ntaking over.",
             "The Engineer shall hold the amount retained.\nDelay damages apply at the rate of 300 per day."]
    pdf = fitz.open()
    for page_text in pages:
        pdf.new_page().insert_text((50, 72), page_text, fontsize=9)
    path = tmp_path / "contract.pdf"
    pdf.save(str(path))
    pdf.close()
    sentences = container._page_sentences(pages)
    retention = "Retention of 5% shall be held until the release on taking over."
    assert (1, retention) in sentences
    duty = {"text": "The Engineer shall hold the amount retained.", "page": 2}
    assert container._sentences_matching(sentences, r"\bengineer\b") == [duty]
    assert container._extract_obligations(sentences) == [{"type": "consultant_obligation", **duty}]

    run = asyncio.new_event_loop().run_until_complete
    assert run(container.process_contract({}, {}))["status"] == "error"
    out = run(container.process_contract({"file_path": str(path), "contract_type": "lump sum"}, {}))
    assert (out["status"], out["contract_type"], out["pages"]) == ("success", "lump sum", 2)
    assert out["financial_terms"]["contract_value"] == value
    assert out["extracted_clauses"]["retention"]["quotes"] == [{"text": retention, "page": 1}]
    assert out["extracted_clauses"]["liquidated_damages"]["quotes"] == [
        {"text": "Delay damages apply at the rate of 300 per day.", "page": 2}]
    assert out["key_obligations"] == [{"type": "consultant_obligation", **duty}]
    assert not {"risk_assessment", "summary"} & set(out)


# ── app/containers/construction/__init__.py :: _consolidate_results ──────────
@pytest.mark.parametrize("impacts,total", [([100, 250], 350), ([0, 42], 42)])
def test_consolidate_results_sums_cost_impact_under_the_new_key(impacts, total):
    results = [{"status": "success", "key_findings": {"cost_impact": v}} for v in impacts]
    out = ConstructionContainer()._consolidate_results(results)
    assert out["total_cost_impact"] == total
    assert "total_cost_impact_usd" not in out


@pytest.mark.parametrize("step,expected", [("risk_analysis", 2), ("cost_review", 0)])
def test_consolidate_results_counts_risks_only_from_risk_steps(step, expected):
    # The first `if "risk" in r.get("step", ""):` branch gathers risks; drop it
    # and every step's risks are counted (a cost step would wrongly contribute).
    results = [{
        "status": "success", "step": step,
        "result": {"risks": [{"id": 1}, {"id": 2}]},
        "key_findings": {"cost_impact": 10},
    }]
    out = ConstructionContainer()._consolidate_results(results)
    assert out["risks_identified"] == expected


# ── app/containers/construction/documents.py :: _process_office_document ──────
@pytest.mark.parametrize("currency", ["SAR", "TWD"])
async def test_process_office_document_dispatches_and_carries_the_boq_currency(monkeypatch, currency):
    from app.blocks import BLOCK_REGISTRY

    class _FakeEngine:
        async def execute(self, input_data, params):
            return {"risks": [{"description": "a flagged clause", "likelihood": "high", "impact": "high"}],
                    "requirements": [], "equipment_specs": []}

    class _FakeBoq:
        async def execute(self, input_data, params):
            return {"status": "success",
                    "line_items": [{"description": "concrete", "quantity": 10, "unit": "m3"}],
                    "item_count": 1, "total_cost": 9000, "currency": currency, "sections": []}

    monkeypatch.setitem(BLOCK_REGISTRY, "document_engine", _FakeEngine)
    monkeypatch.setitem(BLOCK_REGISTRY, "boq_processor", _FakeBoq)
    out = await ConstructionContainer()._process_office_document("project_boq.xlsx", "xlsx")
    assert out["status"] == "success"              # not None (constant_return)
    assert out["risks"], "the document_engine dispatch must run"  # drop_rule / bypass_dispatcher
    assert out["boq_summary"]["currency"] == currency
    assert out["doc_type"] == "bom"
    assert out["boq_items"]


# app.lib.source_labels: the currency a supplied-input answer may show.

@pytest.mark.parametrize("asked,allowed", [
    ("Price the slab in sar please", {"SAR"}),
    ("price it in TWD, all floors, from the top", {"TWD"}),
    ("All rates are in CAD", {"CAD"}),
    ("price all floors from the cad drawing", set()),
    ("the rate is £40 per m3", {"£"}),
])
def test_allowed_currencies_reads_the_code_as_the_user_wrote_it(asked, allowed):
    from app.lib.source_labels import _allowed_currencies

    assert _allowed_currencies(asked, "", {}, "", {}) == allowed


@pytest.mark.parametrize("text,allowed,units,known,expected", [
    ("The total is SAR 500.", {"SAR"}, set(), set(), "The total is SAR 500."),
    ("The total is SAR 500.", {"TWD"}, set(), set(), "The total is 500."),
    ("The total is 750 EUR.", {"EUR"}, set(), set(), "The total is 750 EUR."),
    ("The total is 750 EUR.", {"SAR"}, set(), set(), "The total is 750."),
])
def test_strip_ungrounded_qualifiers_keeps_only_the_currency_that_was_given(
        text, allowed, units, known, expected):
    from app.lib.source_labels import _strip_ungrounded_qualifiers

    assert _strip_ungrounded_qualifiers(text, allowed, units, known) == expected
