"""Unit-level kill tests for the workflow input-fidelity change.

Each construction submodule is imported by name so the mutation gate selects
this file for the functions changed in it, and every changed function (or its
enclosing handler, for a nested helper) is named and exercised with input that
makes a dropped rule or a constant return change the result. Every value
assertion is parametrised with >= 2 distinct inputs — one that moves when a
rule is dropped and one when a return goes constant — which both kills those
mutants and satisfies the two-input lint.
"""
import json

import pytest

# Import each submodule by name so the gate's module-reference check matches
# app.containers.construction{,.boq,.schedule,.helpers,.documents}.
from app.containers.construction import ConstructionContainer, boq, schedule, helpers, documents  # noqa: F401
from app.containers.construction.boq import _variation_has_draft_facts, _vo_line_amount
from app.containers.construction.helpers import as_rows

# NOT gated on the construction kit: the CI-M mutation gate runs under the
# virgin profile, and a test it skips kills no mutant. These exercise the
# container's pure handlers directly, which need no kit loaded.


@pytest.fixture()
def c():
    return ConstructionContainer()


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    # A few container methods here (e.g. daily_site_report's narrative) call the
    # model for prose; in CI there is no provider key, so that call failed and
    # the method fell back to its deterministic output — which is what these
    # input-fidelity tests assert on. The permanent net guard (tests/conftest.py)
    # refuses and RECORDS a model/provider call even when it is swallowed,
    # failing the test at teardown. Stand in for "no provider": raise before any
    # socket opens, so the deterministic output stands and nothing leaves.
    # (The guard is scoped to the provider egress, so daily_site_report's live
    # weather lookup — a general third-party call — is left untouched here.)
    from app.core import llm_client

    def _no_provider(*_a, **_k):
        raise RuntimeError("model disabled in tests (no provider configured)")

    monkeypatch.setattr(llm_client, "complete", _no_provider)


# ── helpers.as_rows ────────────────────────────────────────────────────────
@pytest.mark.parametrize("value,expected", [
    ("beam", [{"description": "beam"}]),
    ([], []),
    (None, []),
    ({"item": "x"}, [{"item": "x"}]),
    (["a", {"d": 1}, "", None], [{"description": "a"}, {"d": 1}]),
])
def test_as_rows_normalises(value, expected):
    assert as_rows(value) == expected


@pytest.mark.parametrize("value,expected", [
    ("ahu", [{"name": "ahu"}]),
    (["a"], [{"name": "a"}]),
])
def test_as_rows_text_key(value, expected):
    assert as_rows(value, text_key="name") == expected


# ── boq.esg_sustainability_report: figures printed, never scored ───────────
@pytest.mark.parametrize("governance,named", [
    ({}, 4),
    ({"anti_corruption": True}, 3),
    ({"anti_corruption": True, "ethics_training": 95}, 2),
])
@pytest.mark.asyncio
async def test_esg_names_each_governance_figure_not_given(c, governance, named):
    out = await c.esg_sustainability_report({"project_data": governance}, {})
    assert sum(x.startswith("governance: ") for x in out["not_given"]) == named


@pytest.mark.parametrize("rating", ["LEED Gold, certificate 12", "Mostadam two stars"])
@pytest.mark.asyncio
async def test_esg_prints_a_given_rating_and_writes_no_other(c, rating):
    out = await c.esg_sustainability_report({"project_data": {"esg_ratings": rating, "carbon": 5}}, {})
    assert out["ratings_and_certificates"] == rating
    assert not {"recommendations", "sdg_alignment", "certification_eligibility"} & set(out)


@pytest.mark.parametrize("records,count", [([], "not given"), ([{"type": "cut"}, {"type": "trip"}], 2)])
@pytest.mark.asyncio
async def test_esg_no_records_is_not_zero_incidents(c, records, count):
    out = await c.esg_sustainability_report({"safety_records": records}, {})
    assert out["social"]["safety_incidents"] == count


# ── boq._boq_line_cost ─────────────────────────────────────────────────────
@pytest.mark.parametrize("item,expected", [
    ({"total_cost": 5}, 5.0),
    ({"amount": 7}, 7.0),
    ({"quantity": 2, "rate": 3}, 6.0),
    ({"quantity": 2, "unit_price": 4}, 8.0),
    ({}, 0.0),
    ("notadict", 0.0),
])
def test_boq_line_cost(item, expected):
    assert ConstructionContainer._boq_line_cost(item) == expected


# ── boq._variation_has_draft_facts ─────────────────────────────────────────
@pytest.mark.parametrize("vo,text,expected", [
    ({"lines": [{"amount": 100}]}, "", True),
    ({"direct_cost": 500, "description": "extra works"}, "", True),
    ({}, "", False),
])
def test_variation_has_draft_facts(vo, text, expected):
    assert _variation_has_draft_facts(vo, text) is expected


# ── boq._calculate_variation_price (and nested _rate) ──────────────────────
@pytest.mark.parametrize("vo,basis", [
    ({"direct_cost": 10000}, "knowledge"),
    ({"direct_cost": 10000, "overhead_percent": 0.2}, "caller"),
])
def test_variation_price_rates_basis(c, vo, basis):
    assert c._calculate_variation_price(vo, "addition")["rates_basis"]["overhead"] == basis


@pytest.mark.parametrize("vo_type,indirect", [
    ("addition", 1500.0),    # 10000 * 0.15 prelim
    ("omission", 0.0),       # no prelim on an omission
])
def test_variation_price_indirect(c, vo_type, indirect):
    assert c._calculate_variation_price({"direct_cost": 10000, "quantity": 1}, vo_type)["indirect"] == indirect


# ── boq.tender_bid_analysis: weighted only on what every bid was given ─────
@pytest.mark.parametrize("beta_quality,first", [(90, "Beta"), (70, "Alpha"), (None, None)])
@pytest.mark.asyncio
async def test_tender_ranks_first_only_when_every_bid_is_scored(c, beta_quality, first):
    bids = [{"contractor_name": "Alpha", "total_price": 100, "quality_score": 80},
            {"contractor_name": "Beta", "total_price": 100, "quality_score": beta_quality}]
    out = await c.tender_bid_analysis({"bids": bids}, {"weights": {"price": 1, "quality": 1}})
    assert out["recommendation"]["ranked_first"] == first
    if first is None:
        assert "Beta" in out["recommendation"]["nobody_ranked_first_because"]


# ── boq._find_value_engineering_alternatives ───────────────────────────────
@pytest.mark.parametrize("item,has_alts", [
    ({"material_type": "concrete", "total_cost": 1000}, True),
    ({"description": "widget"}, False),   # unknown material → no invented options
])
def test_ve_alternatives_only_for_known_material(c, item, has_alts):
    assert bool(c._find_value_engineering_alternatives(item)) is has_alts


# ── boq.risk_register_auto_populate: the row's own facts ───────────────────
@pytest.mark.parametrize("given", [
    {"category": "Ground", "mitigation": "Dewater first", "status": "closed", "clause": "4.12"},
    {"category": "Design", "mitigation": "Freeze layout", "status": "open", "trigger_date": "2026-05-01"},
])
@pytest.mark.asyncio
async def test_a_risk_keeps_every_fact_it_was_given(c, given):
    out = await c.risk_register_auto_populate({"risks": [{"description": "r", **given}]}, {})
    assert given.items() <= out["risk_register"][0].items()


@pytest.mark.parametrize("severity,score", [("severe", None), ("High", 56.0)])
@pytest.mark.asyncio
async def test_an_unknown_severity_word_is_not_scored(c, severity, score):
    out = await c.risk_register_auto_populate({"risks": [{"description": "r", "severity": severity}]}, {})
    assert out["risk_register"][0]["risk_score"] == score


# ── boq.generate_carbon_report (and nested _normalise) ─────────────────────
@pytest.mark.parametrize("quantities,total", [
    ({"concrete_m3": 100}, 25000.0),
    ({"steel_kg": 1000}, 2300.0),
    ({"rebar_t": 0.9}, 1710.0),          # tonnes normalise to the per-kg factor
])
@pytest.mark.asyncio
async def test_carbon_total(c, quantities, total):
    out = await c.generate_carbon_report({"quantities": quantities}, {})
    assert out["total_embodied_carbon_kg"] == total


@pytest.mark.parametrize("payload,status", [
    ({"quantities": {}}, "error"),                  # nothing supplied
    ({"message": "900 t of rebar on site"}, "error"),    # the masses are inputs, not read out of prose
    ({"quantities": {"rebar": "900 t"}, "message": "rebar on site"}, "success"),
])
@pytest.mark.asyncio
async def test_carbon_status(c, payload, status):
    assert (await c.generate_carbon_report(payload, {}))["status"] == status


# ── boq._estimate_carbon ───────────────────────────────────────────────────
@pytest.mark.parametrize("q,expected", [
    ({"concrete_volume_m3": 10}, 2500.0),   # 10 * 250
    ({"steel_weight_kg": 100}, 230.0),      # 100 * 2.3
])
def test_estimate_carbon(c, q, expected):
    assert c._estimate_carbon(q)["total_embodied_carbon_kg"] == expected


# ── boq.tender_bid_analysis: price scored against the lowest ───────────────
@pytest.mark.parametrize("second,expected", [(200, 50.0), (125, 80.0), (100, 100.0)])
@pytest.mark.asyncio
async def test_tender_price_score_is_in_proportion_to_the_lowest(c, second, expected):
    bids = [{"contractor_name": "A", "total_price": 100}, {"contractor_name": "B", "total_price": second}]
    out = await c.tender_bid_analysis({"bids": bids}, {"weights": {"price": 100}})
    assert out["bid_comparison_matrix"][1]["scores"]["price"] == expected


@pytest.mark.parametrize("extra", [{"validity_days": 90}, {"exclusions": "provisional sums"}])
@pytest.mark.asyncio
async def test_tender_prints_every_fact_of_a_bid(c, extra):
    bids = [{"contractor_name": "A", "total_price": 100, **extra}, {"contractor_name": "B", "total_price": 90}]
    out = await c.tender_bid_analysis({"bids": bids}, {})
    assert extra.items() <= out["bid_comparison_matrix"][0].items()


@pytest.mark.parametrize("material,able", [("concrete", ["One", "Two"]), ("steel", ["Two"])])
@pytest.mark.asyncio
async def test_procurement_plan_names_who_can_supply_and_chooses_only_on_scores(c, material, able):
    out = await c.procurement_optimizer({"boq": [{"material": material}], "suppliers": [
        {"name": "One", "lead_time": 3, "capabilities": ["concrete"]},
        {"name": "Two", "lead_time": 5, "capabilities": ["concrete", "steel"]}]}, {})
    row = out["procurement_plan"][0]
    assert row["suppliers_who_can_supply_it"] == able
    assert row["first_on_the_scores_given"] == ("Two" if len(able) == 1 else "no scores given to choose by")
    assert out["single_source_items"] == (["steel"] if len(able) == 1 else [])


# ── boq.value_engineering (and nested _as_read) ────────────────────────────
@pytest.mark.parametrize("target,shown", [
    # A written percent is read as that percent, not dropped.
    ("15%", "15%"),
    # A bare number is shown as read with the unit the card states.
    (0.15, "0.15 (as a fraction of project cost)"),
    (12, "12 (as a fraction of project cost)"),
    # Absent → not specified; unreadable text → named as given-but-unreadable.
    (None, "not specified"),
    ("soon", "given but could not be read: 'soon'"),
])
@pytest.mark.asyncio
async def test_value_engineering_target_display(c, target, shown):
    params = {"boq": [{"material_type": "concrete", "amount": 100}]}
    if target is not None:
        params["target_reduction"] = target
    out = await c.value_engineering(params, {})
    assert out["target_reduction"] == shown


@pytest.mark.parametrize("params,status", [
    ({}, "error"),
    ({"boq": [{"material_type": "concrete", "amount": 100}]}, "success"),
])
@pytest.mark.asyncio
async def test_value_engineering_status(c, params, status):
    assert (await c.value_engineering(params, {}))["status"] == status


# ── boq.esg_sustainability_report (and nested _first) ──────────────────────
@pytest.mark.parametrize("data,carbon", [
    ({"project_data": {"carbon_tonnes": 120}}, 120.0),
    ({"project_data": {}}, "not given"),
])
@pytest.mark.asyncio
async def test_esg_reads_direct_carbon(c, data, carbon):
    out = await c.esg_sustainability_report(data, {"period": "May"})
    assert out["environmental"]["carbon_emissions_tons"] == carbon


@pytest.mark.parametrize("pd,has_note", [
    ({}, True),                                    # no benchmarks → a note, not 65/85
    ({"esg_benchmarks": {"industry_average": 60}}, False),
])
@pytest.mark.asyncio
async def test_esg_benchmarks_are_callers_or_named(c, pd, has_note):
    out = await c.esg_sustainability_report({"project_data": pd}, {"period": "May"})
    assert (out["benchmarks"] == "not given") is has_note


# ── boq._calculate_cumulative_variations / approval_workflow ───────────────
@pytest.mark.parametrize("contract_value,is_error", [
    (0, True),            # no contract value → refused, not a divide
    (1_000_000, False),   # given → a cumulative figure
])
def test_cumulative_variations_needs_contract_value(c, contract_value, is_error):
    out = c._calculate_cumulative_variations([], 50_000, contract_value)
    assert (out.get("status") == "error") is is_error
    if not is_error:
        assert out["percent_of_contract"] == 5.0


@pytest.mark.parametrize("value", [5_000, 60_000, 400_000])
@pytest.mark.asyncio
async def test_approval_workflow_does_not_follow_the_amount(c, value):
    # Who approves and in how many days is the contract's: no amount decides it.
    out = await c.variation_order_manager({"description": "extra manhole", "amount": value}, {})
    assert out["approval_workflow"] == {
        "required_approvers": "not given; the contract sets who approves",
        "estimated_approval_days": "not given; the contract sets the approval time",
    }


# ── boq.cash_flow_forecast (payment terms) ─────────────────────────────────
@pytest.mark.parametrize("terms,net,named", [
    ({}, 500_000.0, "retention: none is taken off"),
    ({"retention": 0.05}, 475_000.0, "advance payment: none is shown"),
    ({"retention": 10}, 450_000.0, "advance payment: none is shown"),
])
@pytest.mark.asyncio
async def test_cash_flow_applies_only_the_terms_given(c, terms, net, named):
    out = await c.cash_flow_forecast(
        {"contract_value": 1_000_000, "monthly_values": [500_000, 500_000], "payment_terms": terms}, {})
    assert out["s_curve_data"][0]["net_cash_in"] == net and named in out["not_given"]


# ── boq.submittal_log_generator ────────────────────────────────────────────
@pytest.mark.parametrize("params,expected_rd", [
    ({"spec_sections": ["03 30 00 Concrete"]}, "not given"),
    ({"spec_sections": ["03 30 00 Concrete"], "review_days": 21}, 21),
])
@pytest.mark.asyncio
async def test_submittal_review_days(c, params, expected_rd):
    out = await c.submittal_log_generator(params, {})
    assert out["submittal_register"][0]["review_days"] == expected_rd


@pytest.mark.parametrize("params,status", [
    ({"spec_sections": ["03 30 00 Concrete"]}, "success"),
    ({}, "error"),
])
@pytest.mark.asyncio
async def test_submittal_status(c, params, status):
    assert (await c.submittal_log_generator(params, {}))["status"] == status


@pytest.mark.parametrize("row,due", [
    ({"description": "Mix design", "due_date": "2026-02-01"}, "2026-02-01"),
    ({"description": "Mix design"}, "not given"),   # a start date alone sets no due date
])
@pytest.mark.asyncio
async def test_submittal_due_date_is_the_rows_own(c, row, due):
    out = await c.submittal_log_generator({"spec_sections": [row], "contract_start_date": "2026-01-04"}, {})
    assert out["submittal_register"][0]["due_date"] == due


# ── boq.tender: no invented award, missing price stays None ────────────────
@pytest.mark.parametrize("bids,award,missing", [
    # All priced → an award is possible, nothing missing.
    ([{"contractor_name": "Alpha", "total_price": 100}, {"contractor_name": "Beta", "total_price": 120}],
     True, set()),
    # One bid has no price → no award, that bidder named as missing-price.
    ([{"contractor_name": "Alpha", "total_price": 100}, {"contractor_name": "Beta"}],
     False, {"Beta"}),
    # Bare names (no price): the field still shows, no award, both named.
    (["Zeta Co", "Theta Co"], False, {"Zeta Co", "Theta Co"}),
])
@pytest.mark.asyncio
async def test_tender_award_only_when_all_priced(c, bids, award, missing):
    out = await c.tender_bid_analysis({"bids": bids}, {})
    assert out["status"] == "success"
    assert (out["recommendation"]["ranked_first"] is not None) is award
    assert set(out["price_analysis"]["bids_missing_price"]) == missing
    # A missing price is named, never 0.
    assert all(b["bid_amount"] != "not given" for b in out["bid_comparison_matrix"]) is (not missing)


@pytest.mark.parametrize("bids", [
    # Wrong key names (contractor/price) are unreadable to the declared fields.
    [{"contractor": "Zeta Co", "price": 900000}, {"contractor_name": "Beta", "total_price": 100}],
    [{"note": "tbd"}, {"contractor_name": "Beta", "total_price": 100}],
])
@pytest.mark.asyncio
async def test_tender_refuses_bid_with_no_name_or_price(c, bids):
    out = await c.tender_bid_analysis({"bids": bids}, {})
    assert out["status"] == "error"
    assert "contractor_name" in out["error"] and "total_price" in out["error"]


# ── boq._procurement_item ──────────────────────────────────────────────────
@pytest.mark.parametrize("src,expected_cat", [
    ({"category": "Precast"}, "Precast"),
    ({}, None),
    ("not-a-dict", None),   # guarded: a plain name is read as the item, never a crash
])
def test_procurement_item_fields(src, expected_cat):
    row = ConstructionContainer()._procurement_item(as_rows(src or [{}])[0], None)
    assert row["category"] == (expected_cat or "not given")
    assert row["item"] == ("not-a-dict" if src == "not-a-dict" else "not given")


@pytest.mark.parametrize("lead,order_by", [
    (16, "2026-02-09"),
    (2, "2026-05-18"),
    (None, "not given"),
])
def test_procurement_order_date_follows_the_given_lead_time(c, lead, order_by):
    row = c._procurement_item({"description": "x", "lead_time_weeks": lead}, "2026-06-01")
    assert row["order_by"] == order_by and row["unit_cost"] == "not priced"


@pytest.mark.parametrize("boq_item,expected_cat", [
    ({"description": "Precast panels", "quantity": 10, "unit": "nr", "category": "Precast"}, "Precast"),
    # "panel" in the name must NOT make it Electrical — no category given → "not given".
    ({"description": "Precast panels", "quantity": 10, "unit": "nr"}, "not given"),
])
@pytest.mark.asyncio
async def test_procurement_category_is_not_keyword_guessed(c, boq_item, expected_cat):
    out = await c.procurement_list_generator({"boq": [boq_item]}, {})
    assert out["procurement_list"][0]["category"] == expected_cat


@pytest.mark.parametrize("scores,scored", [
    ({"price_score": 80, "delivery_score": 80, "quality_score": 80, "financial_score": 80,
      "esg_score": 80, "support_score": 80}, True),   # scored on the data given
    ({}, False),                                       # unscored, not invented
])
@pytest.mark.asyncio
async def test_procurement_optimizer_scores_and_lead_time(c, scores, scored):
    out = await c.procurement_optimizer({
        "boq": [{"material_type": "concrete", "quantity": 1}],
        "suppliers": [{"name": "Given", "lead_time": 6, "capabilities": [], **scores}],
    }, {})
    s = out["suppliers"][0]
    assert s["lead_time_weeks"] == 6          # the supplier's own lead time
    assert s["total_score"] == (80.0 if scored else "not given")


@pytest.mark.parametrize("names", [["Bare"], ["Bare", "Other"]])
@pytest.mark.asyncio
async def test_procurement_optimizer_names_each_offer_without_a_lead_time(c, names):
    out = await c.procurement_optimizer({
        "boq": [{"material_type": "concrete", "quantity": 1}],
        "suppliers": [{"name": "Given", "lead_time": 6, "capabilities": []}]
                     + [{"name": n, "capabilities": []} for n in names],
    }, {})
    assert out["status"] == "error"
    assert out["error"] == ("each supplier offer needs its lead time in weeks (lead_time); "
                            "not given for: " + ", ".join(names))


# ── boq.variation markup not given on the priced-net path ──────────────────
@pytest.mark.parametrize("field", ["overhead", "profit"])
@pytest.mark.asyncio
async def test_variation_priced_net_marks_markup_not_given(c, field):
    out = await c.variation_order_manager({"description": "extra manhole", "amount": 45000}, {})
    pr = out["pricing"]
    assert pr[field] is None
    assert "not given" in pr["markup_basis"]


@pytest.mark.parametrize("payload,status", [
    ({"description": "extra manhole", "amount": 45000}, "success"),
    ({}, "error"),
    # A non-dict variation_data is coerced, not left to crash downstream .get().
    ({"variation_data": "free text", "description": "extra works", "amount": 100}, "success"),
])
@pytest.mark.asyncio
async def test_variation_status_paths(c, payload, status):
    out = await c.variation_order_manager(payload, {})
    assert out["status"] == status
    if status == "error" and not payload:
        assert "Provide vo_data" in out["error"]


# ── boq._vo_line_amount: a line's cost is amount, else quantity x rate ──────
@pytest.mark.parametrize("line,expected", [
    ({"kind": "ADD", "amount": 1000}, 1000.0),                    # amount given directly
    ({"kind": "ADD", "quantity": 12, "unit": "t", "rate": 3500}, 42000.0),  # qty x rate
    ({"kind": "OMIT", "quantity": 2, "rate": 1000}, -2000.0),     # OMIT is negative
    ({"kind": "OMIT", "amount": -500}, -500.0),                   # signed amount kept
    ({"kind": "ADD", "description": "no cost"}, None),            # neither amount nor qty x rate
    ({"kind": "ADD", "quantity": 5}, None),                       # rate missing → not priced
    ("free text", None),                                          # non-dict line → None, no crash
    (None, None),                                                 # non-dict line → None, no crash
])
def test_vo_line_amount(line, expected):
    assert _vo_line_amount(line) == expected


# ── boq.variation_order_manager: top-level schedule_impact_days ─────────────
@pytest.mark.parametrize("days", [5, 12])
@pytest.mark.asyncio
async def test_variation_schedule_impact_top_level(c, days):
    # The card offers schedule_impact_days at the top level; it must reach the
    # result like description/amount, not be read only inside variation_data.
    out = await c.variation_order_manager(
        {"description": "fire doors", "amount": 42000, "schedule_impact_days": days}, {})
    assert out["schedule_impact"]["days"] == float(days)


@pytest.mark.parametrize("channel", ["input_data", "params"])
@pytest.mark.asyncio
async def test_variation_schedule_impact_either_channel(c, channel):
    payload = {"description": "fire doors", "amount": 42000, "schedule_impact_days": 7}
    out = (await c.variation_order_manager(payload, {})) if channel == "input_data" \
        else (await c.variation_order_manager({}, payload))
    assert out["schedule_impact"]["days"] == 7.0


@pytest.mark.parametrize("payload", [
    {"description": "fire doors", "amount": 42000},
    {"variation_data": {"description": "extra rebar", "lines": [
        {"kind": "ADD", "description": "rebar", "quantity": 4, "unit": "t", "rate": 2500}]}},
])
@pytest.mark.asyncio
async def test_variation_schedule_impact_not_given(c, payload):
    # Not given is reported as "not given", never a fabricated 0.
    out = await c.variation_order_manager(payload, {})
    assert out["status"] == "success"
    assert out["schedule_impact"]["days"] == "not given"


# ── boq.variation_order_manager: a qty x rate line is priced, not refused ───
@pytest.mark.parametrize("qty,rate,net", [
    (12, 3500, 42000.0),
    (4, 2500, 10000.0),
])
@pytest.mark.asyncio
async def test_variation_line_qty_rate_priced(c, qty, rate, net):
    out = await c.variation_order_manager(
        {"variation_data": {"description": "extra rebar", "lines": [
            {"kind": "ADD", "description": "rebar", "quantity": qty, "unit": "t", "rate": rate}]}}, {})
    assert out["status"] == "success"
    assert out["net"] == net


# ── schedule.warranty_maintenance_schedule ─────────────────────────────────
@pytest.mark.parametrize("sys_type,months", [
    ("mechanical", 24),     # held knowledge value
    ("greywater", "not given"),    # unheld type → named missing, not a silent 12
])
@pytest.mark.asyncio
async def test_warranty_basis(c, sys_type, months):
    out = await c.warranty_maintenance_schedule({
        "systems": [{"name": "S", "type": sys_type}],
        "handover_date": "2026-06-01", "defects_liability_months": 18,
    }, {})
    reg = out["warranty_register"][0]
    assert reg["warranty_months"] == months
    assert out["defects_liability_period_months"] == 18


@pytest.mark.parametrize("payload,status", [
    ({"systems": [{"name": "S", "type": "mechanical"}]}, "success"),
    ({}, "error"),
])
@pytest.mark.asyncio
async def test_warranty_status(c, payload, status):
    assert (await c.warranty_maintenance_schedule(payload, {}))["status"] == status


# ── schedule.daily_site_report ─────────────────────────────────────────────
@pytest.mark.parametrize("date", ["2026-06-01", "2026-07-15"])
@pytest.mark.asyncio
async def test_daily_site_report_uses_given_date(c, date):
    out = await c.daily_site_report({"date": date, "location": "Zone 2"}, {})
    # The report is dated the day it covers not today.
    assert out["report_metadata"]["date"] == date
    # With no voice notes, the voice-fed sections are named incomplete.
    assert "manpower" in out["sections_incomplete"]


@pytest.mark.parametrize("channel", ["input_data", "params"])
@pytest.mark.asyncio
async def test_daily_site_report_reads_either_channel(c, channel):
    payload = {"date": "2026-08-09", "supervisor": "sup-token-42", "location": "Z"}
    out = (await c.daily_site_report(payload, {})) if channel == "input_data" \
        else (await c.daily_site_report({}, payload))
    assert out["report_metadata"]["date"] == "2026-08-09"
    assert "sup-token-42" in json.dumps(out)


@pytest.mark.parametrize("channel", ["input_data", "params"])
@pytest.mark.asyncio
async def test_daily_voice_files_read_either_channel(c, channel):
    # A voice file on either channel is processed; with no voice block it is
    # recorded as "voice block unavailable" (not crashed, not dropped).
    payload = {"voice_files": ["/tmp/none.wav"], "date": "2026-08-09"}
    out = (await c.daily_site_report(payload, {})) if channel == "input_data" \
        else (await c.daily_site_report({}, payload))
    assert out["voice_notes"][0]["error"] == "voice block unavailable"


@pytest.mark.asyncio
async def test_daily_site_report_transcribes_via_voice_block(c, monkeypatch):
    class _FakeVoice:
        async def execute(self, data, params):
            return {"result": {"status": "success", "text": "POURED SLAB L3", "segments": []}}

    monkeypatch.setattr(c, "get_dep", lambda name: _FakeVoice() if name == "voice" else None)
    out = await c.daily_site_report({"voice_files": ["/tmp/x.wav"], "date": "2026-09-01"}, {})
    assert "POURED SLAB L3" in [t.get("text") for t in out["voice_notes"]]
    assert "manpower" in out["sections_incomplete"] and "word for word" in out["how_to_complete_them"]


# ── documents.rfp_draft ────────────────────────────────────────────────────
@pytest.mark.parametrize("payload,ok", [
    ({"message": "Draft an RFP for dewatering works at the pump station"}, True),
    ({}, False),
])
@pytest.mark.asyncio
async def test_rfp_draft_from_scope_not_a_template(c, payload, ok):
    out = await c.rfp_draft(payload, {})
    assert (out["status"] == "success") is ok
    if ok:
        blob = json.dumps(out).lower()
        assert "dewater" in blob
        assert "manhole" not in blob and "stormwater" not in blob   # old template gone


# ── schedule.commissioning_checklist ───────────────────────────────────────
@pytest.mark.parametrize("systems,status", [
    (["reservoir"], "success"),
    ("reservoir", "success"),       # bare string wrapped, not iterated char by char
    (["chilled water"], "error"),   # unheld type named, not mapped to a neighbour
    (None, "error"),                # no system → refused, no invented default pack
])
@pytest.mark.asyncio
async def test_commissioning_held_vs_unheld(c, systems, status):
    params = {} if systems is None else {"systems": systems}
    out = await c.commissioning_checklist({}, params)
    assert out["status"] == status
    if status == "success":
        assert {t["system"] for t in out["tests"]} == {"reservoir"}


# ── documents.as_built_deviation_report: judges by the given tolerance_mm ───
@pytest.mark.parametrize("tol,has_deviation", [(5, True), (10, False)])
@pytest.mark.parametrize("channel", ["input_data", "params"])
@pytest.mark.asyncio
async def test_as_built_judges_by_given_tolerance(c, tol, has_deviation, channel):
    # A 7 mm deviation is outside a 5 mm tolerance and inside a 10 mm one; the
    # given tolerance reaches the comparison from either channel.
    payload = {"measurements": [{"point": "P1", "value": 107}],
               "design_measurements": [{"point": "P1", "value": 100}],
               "tolerance_mm": tol}
    out = (await c.as_built_deviation_report(payload, {})) if channel == "input_data" \
        else (await c.as_built_deviation_report({}, payload))
    assert out["status"] == "success"
    assert out["tolerance_mm"] == float(tol)
    assert out["tolerance_basis"] == "given"
    assert (out["deviation_summary"]["total_deviations"] > 0) is has_deviation


@pytest.mark.parametrize("meas,design", [
    ([{"point": "P1", "value": 107}], [{"point": "P1", "value": 100}]),
    ([{"point": "A", "value": 212}], [{"point": "A", "value": 210}]),
])
@pytest.mark.asyncio
async def test_as_built_names_assumed_tolerance_when_none_given(c, meas, design):
    # With no tolerance given, the result says which value was used (10 mm) and
    # that it was assumed — never a silent default — whatever the measurements.
    out = await c.as_built_deviation_report(
        {"measurements": meas, "design_measurements": design}, {})
    assert out["status"] == "success"
    assert out["tolerance_mm"] == 10.0
    assert "assumed" in out["tolerance_basis"].lower()


# ── documents._as_built_volume_facts_from_text: the figures the caller gave ──
@pytest.mark.parametrize("text,planned,poured,shortfall,pct,severity", [
    ("blinding layer planned 820 m3, poured 790 m3 on 3 March 2025",
     820.0, 790.0, 30.0, 3.66, "minor"),
    ("mass concrete 50 m3 versus 44 m3",
     50.0, 44.0, 6.0, 12.0, "major"),
])
def test_as_built_volume_note_reads_given_figures_not_a_canned_job(
    text, planned, poured, shortfall, pct, severity):
    # Two unrelated volume asks give two different notes: the planned/poured
    # figures, the shortfall, the percentage and the severity are computed from
    # what the caller wrote. No location is invented (the station-code pattern
    # is gone) and no figure that was not given appears.
    out = documents._as_built_volume_facts_from_text(text)
    assert out is not None
    assert out["planned_m3"] == planned
    assert out["poured_m3"] == poured
    assert out["shortfall_m3"] == shortfall
    assert out["shortfall_percent"] == pct
    assert out["deviations"][0]["severity"] == severity
    assert out["location"] == "not stated"
    blob = json.dumps(out).lower()
    assert "pwps" not in blob
    # The note states only the figures given, not a canned pair.
    assert f"{planned:g}" in out["note"] and f"{poured:g}" in out["note"]


def test_as_built_volume_note_is_none_without_two_figures():
    # One figure, or none, is not a planned-vs-poured pair → no note, so the
    # handler falls through to its honest no-comparison gate.
    assert documents._as_built_volume_facts_from_text("poured 310 m3 today") is None
    assert documents._as_built_volume_facts_from_text("no volumes here") is None


# ── documents.ConstructionContainer._wir_facts_from_text: facts as given, no
#    invented location ──────────────────────────────────────────────────────
@pytest.mark.parametrize("text,expected", [
    ("Work Inspection Request for the blinding concrete pour, Week 12, "
     "C-25 OPC, 15 m3",
     {"week": "12", "mix": "C-25OPC", "volume_m3": "15",
      "activity": "blinding concrete pour"}),
    ("Inspection request for the manhole collar pour, 6 manholes "
     "MH-7 to MH-12, C-40 SRC, 22 m3, supplier Acme",
     {"manhole_count": 6, "manhole_range": "MH-7 to MH-12", "mix": "C-40 SRC",
      "volume_m3": "22", "supplier": "Acme",
      "activity": "manhole collar pour"}),
])
def test_wir_facts_read_as_given_with_no_invented_location(c, text, expected):
    # Two unrelated WIR briefs give two different fact sets, each read from what
    # the caller wrote (week, concrete class, volume, manhole count/numbering,
    # supplier, activity). No location is invented — the one-project Boulevard /
    # Zone / station-code vocabulary is gone, so "location" is absent unless the
    # caller supplies it as a field.
    facts = c._wir_facts_from_text(text)
    for key, value in expected.items():
        assert facts.get(key) == value
    assert "location" not in facts
    # The activity is a verbatim phrase of the brief — every word of it was in
    # the brief; no sentence was invented.
    assert all(w in text.lower() for w in facts["activity"].lower().split())
    blob = json.dumps(facts).lower()
    for canned in ("boulevard", "zone ", "pwps"):
        assert canned not in blob


# ── documents._wir_facts_from_text: activity is the caller's words, never a
#    fixed sentence chosen by a keyword ────────────────────────────────────
@pytest.mark.parametrize("text,activity", [
    # Both briefs contain "collar"; the first is a pipe collar — not a manhole
    # and not stormwater — so a keyword map that said "Stormwater manhole collar
    # concrete pour" would invent three words it never used.
    ("Raise an inspection request for the pipe collar weld, C-30, 4 m3",
     "pipe collar weld"),
    ("Raise an inspection request for the manhole collar pour, 6 manholes "
     "MH-7 to MH-12, C-40 SRC",
     "manhole collar pour"),
])
def test_wir_activity_is_the_callers_words_not_a_keyword_sentence(c, text, activity):
    facts = c._wir_facts_from_text(text)
    assert facts.get("activity") == activity
    # made only of words the brief used
    assert all(w in text.lower() for w in activity.lower().split())
    # the removed keyword map's invented words never appear unless the brief did
    if "stormwater" not in text.lower():
        assert "stormwater" not in (facts.get("activity") or "").lower()
    if "manhole" not in text.lower():
        assert "manhole" not in (facts.get("activity") or "").lower()


def test_wir_activity_absent_when_brief_names_none(c):
    # A brief that names no work gives no activity (the form then reads "not
    # stated"); nothing is guessed from a keyword.
    facts = c._wir_facts_from_text("Work inspection request. Week 9, C-25, 10 m3.")
    assert "activity" not in facts


# ── documents.job_requisition: uses the given title and scope, nothing canned ─
@pytest.mark.parametrize("title,scope", [
    ("Site Engineer", "Requisition for formwork carpenters for the tower core"),
    ("Steel Fixer", "Supply and fix rebar to the raft foundation"),
])
@pytest.mark.asyncio
async def test_job_requisition_uses_given_title_and_scope(c, title, scope):
    out = await c.job_requisition({"message": scope, "procedure_title": title}, {})
    assert out["status"] == "success"
    assert title in out["title"]           # the given title, not a canned one
    assert scope in out["scope"]           # the given scope, verbatim
    # The street-lighting scope and its keywords are gone from the code.
    blob = json.dumps(out).lower()
    assert "street-light" not in blob and "solar" not in blob
    # A NOC not supplied is named, never invented.
    assert out["noc"] == "not given" == out["prequalification"]


@pytest.mark.parametrize("payload", [{}, {"noc": "pending"}])
@pytest.mark.asyncio
async def test_job_requisition_refuses_without_scope(c, payload):
    # Nothing to work from (no scope), through either empty shape → refused.
    out = await c.job_requisition(payload, {})
    assert out["status"] == "error"


# ── documents.safety_briefing: drafts from the given works, nothing canned ──
@pytest.mark.parametrize("scope", [
    "Deep excavation next to a live carriageway on night shift",
    "Working at height on the facade with a mast climber",
])
@pytest.mark.asyncio
async def test_safety_briefing_uses_given_scope_not_a_canned_site(c, scope):
    out = await c.safety_briefing({"message": scope}, {})
    assert out["status"] == "success"
    assert scope in out["briefing"]            # drafted from the given works
    blob = json.dumps(out).lower()
    # the former hardwired single-project briefing is gone from the code
    assert "green village" not in blob
    assert "safety-signage drawing" not in blob
    assert "access and haul road" not in blob


@pytest.mark.parametrize("payload", [{}, {"message": ""}])
@pytest.mark.asyncio
async def test_safety_briefing_refuses_without_facts(c, payload):
    # No works described (absent or empty) → refused, never a canned briefing.
    out = await c.safety_briefing(payload, {})
    assert out["status"] == "error"


# ── documents._om_outline_from_text: the asset the caller describes, nothing canned ─
_OM_A = ("Operations and maintenance manual outline for the rooftop solar "
         "array and its string inverters")
_OM_B = ("O&M manual for the district cooling pipework and its isolation valves")


@pytest.mark.parametrize("brief,other", [
    (_OM_A, _OM_B),
    (_OM_B, _OM_A),
])
def test_om_outline_reflects_given_brief_not_a_canned_asset(brief, other):
    # Two unrelated O&M briefs give two different outlines: section 1 is the
    # brief as given, every other section reads "not stated", and no pump
    # station / reservoir / wet-test / spec-volume / live-road-permit / pour-
    # record content from the old fixed outline survives. The title is the
    # neutral deliverable name for both — it carries no asset or location.
    out = documents._om_outline_from_text(brief)
    assert out is not None
    sections = out["sections"]
    assert len(sections) == 10
    assert out["title"] == "Operations and Maintenance manual outline"
    assert out["location"] == "not stated"
    # Section 1 echoes THIS job's brief, not the other job's.
    assert sections[0]["content"] == brief
    assert sections[0]["content"] != other
    other_out = documents._om_outline_from_text(other)
    assert sections[0]["content"] != other_out["sections"][0]["content"]
    # Every section past the brief carries no supplied content.
    assert all(s["content"].startswith("not stated") for s in sections[1:])
    blob = json.dumps(out).lower()
    for canned in ("pwps", "reservoir", "wet test", "pump station",
                   "specification vol", "live-road", "pour record"):
        assert canned not in blob


def test_om_outline_ignores_text_without_an_om_cue():
    # No O&M cue in the text → None, so om_manual_generator refuses honestly
    # rather than emitting a generic outline for an unrelated request.
    assert documents._om_outline_from_text("Prepare a traffic diversion plan") is None
    assert documents._om_outline_from_text("") is None
