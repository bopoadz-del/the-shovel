"""The risk register and the change-order cost use the figures they are given."""
import asyncio

import pytest

from tests.test_construction_boq_actions import container  # noqa: F401


def _register(container, risks):  # noqa: F811
    out = asyncio.run(container.risk_register_auto_populate({}, {"risks": risks}))
    assert out["status"] == "success"
    return {r["description"]: r for r in out["risk_register"]}, [r["description"] for r in out["risk_register"]]


@pytest.mark.parametrize("a, b, first", [((4, 5), (3, 5), "a"), ((2, 3), (5, 4), "b")])
def test_a_given_likelihood_and_impact_score_the_risk_on_the_callers_own_scale(container, a, b, first):  # noqa: F811
    # The severity word says the opposite of the figures: the figures win.
    rows, order = _register(container, [
        {"description": "a", "likelihood": a[0], "impact": a[1], "severity": "low", "owner": "Site engineer"},
        {"description": "b", "likelihood": b[0], "impact": b[1], "severity": "low"},
        {"description": "no figures", "severity": "high"},
    ])
    assert (rows["a"]["risk_score"], rows["b"]["risk_score"]) == (a[0] * a[1], b[0] * b[1])
    assert order == [first, "b" if first == "a" else "a", "no figures"]
    assert rows["a"]["owner"] == "Site engineer" and rows["b"]["owner"] is None
    # A risk with no figures among risks that have them is not given a score.
    assert rows["no figures"]["risk_score"] is None and "not scored" in rows["no figures"]["score_basis"]


@pytest.mark.parametrize("risk", [{"likelihood": 4, "impact": 5}, {}])
def test_the_register_names_no_severity_and_no_owner_nobody_gave(container, risk):  # noqa: F811
    rows, _ = _register(container, [{"description": "a", **risk}])
    assert rows["a"]["severity"] is None and rows["a"]["owner"] is None
    assert rows["a"]["risk_score"] == (20 if risk else None)


@pytest.mark.parametrize("severity, score", [("high", 56.0), ("low", 6.0)])
def test_a_register_with_no_figures_says_its_scores_are_the_platforms(container, severity, score):  # noqa: F811
    rows, _ = _register(container, [{"description": "a", "severity": severity}])
    assert rows["a"]["risk_score"] == score and "platform" in rows["a"]["score_basis"]


@pytest.mark.parametrize("direct, overhead, profit, risk, total", [
    (100_000, 10, 8, 0, 118_000), (50_000, 0, 5, 2, 53_500),
])
def test_given_percentages_price_the_change_and_a_stated_zero_stays_zero(  # noqa: F811
        container, direct, overhead, profit, risk, total):
    params = {"change_type": "additional work", "direct_cost": direct, "overhead_percent": overhead,
              "profit_percent": profit, "risk_percent": risk}
    cost = asyncio.run(container.change_order_impact({}, params))["cost_impact"]
    assert cost["total"] == pytest.approx(total) and set(cost["rates_basis"].values()) == {"given"}
    del params["overhead_percent"]
    cost = asyncio.run(container.change_order_impact({}, params))["cost_impact"]
    assert "platform" in cost["rates_basis"]["overhead_percent"] and cost["rates_basis"]["profit_percent"] == "given"


@pytest.mark.parametrize("name, fraction", [("overhead_percent", 0.12), ("risk_percent", 0.05)])
def test_a_percent_written_as_a_fraction_is_refused_by_name(container, name, fraction):  # noqa: F811
    out = asyncio.run(container.change_order_impact({}, {"change_type": "x", "direct_cost": 10_000, name: fraction}))
    assert out["status"] == "error" and name in out["error"] and "10 for 10 percent" in out["error"]


@pytest.mark.parametrize("told", ["3 weeks late", "blocks the road"])
def test_an_impact_told_in_words_does_not_stop_the_severity_ranking(container, told):  # noqa: F811
    risks = [{"description": "dewatering", "severity": "low"},
             {"description": "late steel", "severity": "high", "impact": told}]
    rows, order = _register(container, risks)
    assert order == ["late steel", "dewatering"] and rows["late steel"]["risk_score"] == 56.0
    assert rows["late steel"]["impact"] == told  # kept as the caller wrote it
    out = asyncio.run(container.risk_register_auto_populate({}, {"risks": risks}))
    assert out["recommendations"][0].startswith("Top risk: late steel")


def test_figures_written_as_text_score_the_risk_and_an_unscored_one_is_counted(container):  # noqa: F811
    risks = [{"description": "a", "likelihood": "4", "impact": "5"}, {"description": "b", "severity": "high"}]
    rows, _ = _register(container, risks)
    assert rows["a"]["risk_score"] == 20 and rows["b"]["risk_score"] is None
    out = asyncio.run(container.risk_register_auto_populate({}, {"risks": risks}))
    assert "Top risk: a" in out["recommendations"][0] and "1 of 2 risks are not scored" in out["recommendations"][0]
    none = asyncio.run(container.risk_register_auto_populate({}, {"risks": [{"description": "b"}]}))
    assert "Top risk" not in none["recommendations"][0]


@pytest.mark.parametrize("overhead, profit, risk, total", [
    ("15", "8%", "0", 123_000), ("10%", 5, "0.5%", 115_500),
])
def test_percentages_written_as_text_are_used(container, overhead, profit, risk, total):  # noqa: F811
    cost = asyncio.run(container.change_order_impact({}, {
        "change_type": "additional work", "direct_cost": 100_000, "overhead_percent": overhead,
        "profit_percent": profit, "risk_percent": risk}))["cost_impact"]
    assert cost["total"] == pytest.approx(total) and set(cost["rates_basis"].values()) == {"given"}


@pytest.mark.parametrize("written", ["about ten", "8,5"])
def test_a_percentage_that_is_not_a_number_is_asked_for_and_never_replaced(container, written):  # noqa: F811
    out = asyncio.run(container.change_order_impact({}, {
        "change_type": "x", "direct_cost": 10_000, "overhead_percent": written}))
    assert out["status"] == "error" and "overhead_percent" in out["error"]


_PROCEDURE = ("Design review. The word 'APPROVED' is prohibited on design documents. The word 'CLEARED' is "
              "prohibited on design documents. The review statuses are FOR COMMENT, ACCEPTANCE and BUY-OFF.")


@pytest.mark.parametrize("status, valid", [("HELD", False), ("ACCEPTANCE", True), ("APPROVED", False),
                                           ("CLEARED", False)])
def test_naming_the_forbidden_word_keeps_the_rest_of_the_procedure(status, valid):
    from app.lib.construction_formulas import run_calculation

    asked = {"design_status": status, "procedure_text": _PROCEDURE}
    plain = run_calculation("validate_design_status", asked)["result"]
    named = run_calculation("validate_design_status", {**asked, "forbidden_statuses": "APPROVED"})["result"]
    assert plain["valid"] is valid and named["valid"] is valid, named


def test_a_rule_that_refused_to_compute_is_not_credited():
    from app.agents.driver.sources import evaluation_refused

    assert evaluation_refused({"ok": True, "result": {"evaluation_error": "X not given"}}) is True
    assert evaluation_refused({"ok": True, "result": {"evaluation": {"result": 4}}}) is False
    assert evaluation_refused({"ok": False, "error": "no"}) is False


def test_a_search_kept_to_one_document_reads_its_passages_in_a_crowded_project(monkeypatch):
    """The project's pool holds other files only: the document's own passages
    are still found, asked of the store for that document and its owner."""
    from types import SimpleNamespace as NS

    from app.core import doc_index, document_ref
    from app.core.rag import vector_store

    asked = []

    def bm25_search(project, query, k, doc_ids=None):
        asked.append((project, list(doc_ids or [])))
        return [NS(chunk_id="c1", doc_id="d-one", score=0.4, text="crane pad 12 m by 9 m", page=7, layer="own")]

    monkeypatch.setattr(document_ref, "locate", lambda project, doc: ({"id": doc}, "p-owner", "own"))
    monkeypatch.setattr(vector_store, "get_store", lambda: NS(bm25_search=bm25_search))
    found = doc_index._passages_of_document("p-asking", "d-one", "crane pad", 5)
    assert [c.chunk_id for c in found] == ["c1"] and asked == [("p-owner", ["d-one"])]
