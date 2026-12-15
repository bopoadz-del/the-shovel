"""Unit-level kill tests for the workflow input-fidelity change.

Each construction submodule is imported by name so the mutation gate selects
this file for the functions changed in it, and every changed function (or its
enclosing handler, for a nested helper) is named and exercised with input that
makes a dropped rule or a constant return change the result. Value assertions
are parametrised with >= 2 distinct inputs, which both satisfies the two-input
lint and kills the ``constant_return`` mutant.
"""
import pytest

# Import each submodule by name so the gate's module-reference check matches
# app.containers.construction{,.boq,.schedule,.helpers}.
from app.containers.construction import ConstructionContainer, boq, schedule, helpers, documents  # noqa: F401
from app.containers.construction.boq import _variation_has_draft_facts
from app.containers.construction.helpers import as_rows

# NOT gated on the construction kit: the CI-M mutation gate runs under the
# virgin profile, and a test it skips kills no mutant. These exercise the
# container's pure handlers directly, which need no kit loaded.


@pytest.fixture()
def c():
    return ConstructionContainer()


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


# ── __init__._score_governance ─────────────────────────────────────────────
@pytest.mark.parametrize("metrics,expected", [
    ({"anti_corruption": None, "ethics_training": None, "supplier_audits": None, "transparency": None}, None),
    ({"anti_corruption": True, "ethics_training": None, "supplier_audits": None, "transparency": None}, 65),
    ({"anti_corruption": True, "ethics_training": 95, "supplier_audits": None, "transparency": None}, 75),
])
def test_score_governance(c, metrics, expected):
    assert c._score_governance(metrics) == expected


# ── __init__._generate_esg_recommendations ─────────────────────────────────
@pytest.mark.parametrize("scores,social,n", [
    ({"environmental": 90}, {}, 0),
    ({"environmental": 50}, {}, 1),
    ({"environmental": 90}, {"ltifr": 5}, 1),
    ({"environmental": 50}, {"ltifr": 5}, 2),
])
def test_generate_esg_recommendations(c, scores, social, n):
    assert len(c._generate_esg_recommendations(scores, {}, social)) == n


# ── __init__._generate_stakeholder_narrative ───────────────────────────────
def test_stakeholder_narrative_no_data(c):
    assert "cannot be stated" in c._generate_stakeholder_narrative({"overall": None}, {}, {})


def test_stakeholder_narrative_scored(c):
    assert "strong" in c._generate_stakeholder_narrative({"overall": 80}, {}, {})
    assert "moderate" in c._generate_stakeholder_narrative({"overall": 60}, {}, {})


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


def test_variation_price_omission_is_negative(c):
    out = c._calculate_variation_price({"direct_cost": 10000, "quantity": 1}, "omission")
    assert out["overhead"] < 0 and out["indirect"] == 0.0


# ── boq._assess_bidder_risk ────────────────────────────────────────────────
def test_assess_bidder_risk_flags_only_given_scores(c):
    assert "Financial stability concerns" in c._assess_bidder_risk({}, {"financial": 50})["factors"]
    assert "Financial stability concerns" not in c._assess_bidder_risk({}, {"financial": 90})["factors"]
    # A criterion the bid did not state raises no flag (no invented default).
    assert c._assess_bidder_risk({}, {"price": 100})["factors"] == []


# ── boq._find_value_engineering_alternatives ───────────────────────────────
def test_ve_alternatives_only_for_known_material(c):
    assert len(c._find_value_engineering_alternatives({"material_type": "concrete", "total_cost": 1000}, False)) > 0
    # An item with no recognised material yields no invented alternatives.
    assert c._find_value_engineering_alternatives({"description": "widget"}, False) == []


# ── boq._check_certification_eligibility ───────────────────────────────────
def test_certification_eligibility(c):
    certs = c._check_certification_eligibility(
        {"environmental": 80, "overall": 75}, {"carbon_per_value": 0.1})
    assert any(x["certification"] == "LEED Gold" for x in certs)
    # Nothing qualifies with no score and unknown carbon intensity.
    assert c._check_certification_eligibility(
        {"environmental": 0, "overall": 0}, {"carbon_per_value": None}) == []


# ── boq._map_to_sdgs ───────────────────────────────────────────────────────
def test_map_to_sdgs(c):
    assert len(c._map_to_sdgs({"carbon_per_value": 0.1}, {})) > 0
    assert c._map_to_sdgs({"carbon_per_value": None}, {}) == []


# ── boq.generate_carbon_report (and nested _normalise) ─────────────────────
@pytest.mark.asyncio
@pytest.mark.parametrize("quantities,total", [
    ({"concrete_m3": 100}, 25000.0),
    ({"rebar_t": 0.9}, 1710.0),          # tonnes normalise to the per-kg factor
])
async def test_carbon_total(c, quantities, total):
    out = await c.generate_carbon_report({"quantities": quantities}, {})
    assert out["total_embodied_carbon_kg"] == total


@pytest.mark.asyncio
async def test_carbon_without_quantities_is_error(c):
    assert (await c.generate_carbon_report({"quantities": {}}, {}))["status"] == "error"


@pytest.mark.asyncio
async def test_carbon_reads_quantities_from_message(c):
    # Quantities named only in the message are parsed and priced; dropping that
    # fallback would make this an error.
    out = await c.generate_carbon_report({"message": "900 t of rebar on site"}, {})
    assert out["status"] == "success" and out["total_embodied_carbon_kg"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("q,expected", [
    ({"concrete_volume_m3": 10}, 2500.0),   # 10 * 250
    ({"steel_weight_kg": 100}, 230.0),      # 100 * 2.3
])
async def test_estimate_carbon(c, q, expected):
    out = c._estimate_carbon(q)
    assert out["total_embodied_carbon_kg"] == expected


# ── boq._score_price ───────────────────────────────────────────────────────
@pytest.mark.parametrize("price,field,expected", [
    (100, [100, 200], 100),   # lowest of the field
    (0, [], 50),              # no field / non-positive → neutral
])
def test_score_price(c, price, field, expected):
    assert c._score_price(price, field) == expected


# ── boq._generate_negotiation_strategy ─────────────────────────────────────
def test_generate_negotiation_strategy(c):
    close = [{"contractor": "A", "weighted_score": 80, "risk_level": "low"},
             {"contractor": "B", "weighted_score": 75, "risk_level": "low"}]
    assert len(c._generate_negotiation_strategy(close)) > 0   # gap < 10 → a tactic
    assert c._generate_negotiation_strategy([{"contractor": "A", "weighted_score": 80, "risk_level": "low"}]) == []


# ── boq._generate_procurement_insights ─────────────────────────────────────
def test_generate_procurement_insights(c):
    with_long_lead = c._generate_procurement_insights(
        [{"order_lead_time": 10, "alternative_suppliers": ["x"], "supplier_score": 80}], [])
    assert any("long-lead" in i for i in with_long_lead)
    assert c._generate_procurement_insights([], []) == []


# ── boq.value_engineering (and nested _pct) ────────────────────────────────
@pytest.mark.asyncio
@pytest.mark.parametrize("params,shown", [
    ({"boq": [{"material_type": "concrete", "amount": 100}], "target_reduction": 12}, "12%"),
    ({"boq": [{"material_type": "concrete", "amount": 100}]}, "not specified"),
])
async def test_value_engineering_target_display(c, params, shown):
    out = await c.value_engineering(params, {})
    assert out["analysis_parameters"]["target_reduction"] == shown


@pytest.mark.asyncio
async def test_value_engineering_without_boq_is_error(c):
    assert (await c.value_engineering({}, {}))["status"] == "error"


# ── boq.esg_sustainability_report (and nested _first) ──────────────────────
@pytest.mark.asyncio
@pytest.mark.parametrize("data,carbon", [
    ({"project_data": {"carbon_tonnes": 120}}, 120.0),
    ({"project_data": {}}, None),
])
async def test_esg_reads_direct_carbon(c, data, carbon):
    out = await c.esg_sustainability_report(data, {"period": "May"})
    assert out["environmental"]["carbon_emissions_tons"] == carbon


@pytest.mark.asyncio
async def test_esg_benchmarks_are_callers_or_named(c):
    # No benchmarks supplied → the result says so (not invented 65/85).
    out = await c.esg_sustainability_report({"project_data": {}}, {"period": "May"})
    assert "note" in out["benchmarking"] and "industry_average" not in out["benchmarking"]
    # Supplied → carried, no note.
    out2 = await c.esg_sustainability_report(
        {"project_data": {"esg_benchmarks": {"industry_average": 60}}}, {"period": "May"})
    assert out2["benchmarking"]["industry_average"] == 60 and "note" not in out2["benchmarking"]


@pytest.mark.asyncio
async def test_esg_full_data_gives_letter_rating(c):
    out = await c.esg_sustainability_report({
        "project_data": {"carbon_tonnes": 1, "anti_corruption": True, "ethics_training": 95},
        "boq": [{"description": "x", "total_cost": 1_000_000}],
        "manpower": {"ltifr": 0, "local_percent": 85},
    }, {"period": "Q1"})
    assert out["esg_scores"]["rating"] in {"A", "B", "C", "D"}


# ── boq.submittal_log_generator ────────────────────────────────────────────
@pytest.mark.asyncio
async def test_submittal_uses_given_section_or_refuses(c):
    ok = await c.submittal_log_generator({"spec_sections": ["03 30 00 Concrete"]}, {})
    assert ok["status"] == "success" and ok["total_submittals"] > 0
    assert (await c.submittal_log_generator({}, {}))["status"] == "error"


# ── boq.cash_flow_forecast (payment-terms basis) ───────────────────────────
@pytest.mark.asyncio
async def test_cash_flow_payment_terms_basis(c):
    # A caller-supplied term is marked "caller"; an omitted one is the held
    # default marked changeable — the arithmetic is unchanged either way.
    out = await c.cash_flow_forecast(
        {"contract_value": 1_000_000, "payment_terms": {"advance_payment": 0.2}}, {})
    pp = out["project_parameters"]
    assert pp["payment_terms"]["advance_payment"] == 0.2
    assert pp["payment_terms_basis"]["advance_payment"] == "caller"
    assert pp["payment_terms_basis"]["retention"] == "held_default"
    assert pp["payment_terms"]["retention"] == 0.10  # held default, unchanged
    assert pp["payment_terms_source"]


@pytest.mark.asyncio
async def test_cash_flow_all_held_when_unsupplied(c):
    out = await c.cash_flow_forecast({"contract_value": 1_000_000}, {})
    basis = out["project_parameters"]["payment_terms_basis"]
    assert set(basis.values()) == {"held_default"}


# ── boq.submittal review_days ──────────────────────────────────────────────
@pytest.mark.asyncio
@pytest.mark.parametrize("params,expected_rd,basis", [
    ({"spec_sections": ["03 30 00 Concrete"]}, 14, "held_default"),
    ({"spec_sections": ["03 30 00 Concrete"], "review_days": 21}, 21, "caller"),
])
async def test_submittal_review_days(c, params, expected_rd, basis):
    out = await c.submittal_log_generator(params, {})
    assert out["review_days"] == expected_rd
    assert out["review_days_basis"] == basis
    assert out["submittal_register"][0]["review_days"] == expected_rd


# ── boq.variation_order_manager ────────────────────────────────────────────
@pytest.mark.asyncio
async def test_variation_order_manager_uses_amount_or_refuses(c):
    ok = await c.variation_order_manager({"description": "extra manhole", "amount": 45000}, {})
    assert ok["status"] == "success" and ok["net"] == 45000.0
    # Nothing at all → the first guard fires with its own message.
    empty = await c.variation_order_manager({}, {})
    assert empty["status"] == "error" and "Provide vo_data" in empty["error"]
    # A non-dict variation_data is coerced, not left to crash downstream .get().
    coerced = await c.variation_order_manager(
        {"variation_data": "free text", "description": "extra works", "amount": 100}, {})
    assert coerced["status"] == "success"


# ── boq.procurement_optimizer ──────────────────────────────────────────────
@pytest.mark.asyncio
async def test_procurement_optimizer_scores_and_lead_time(c):
    out = await c.procurement_optimizer({
        "boq": [{"material_type": "concrete", "quantity": 1}],
        "suppliers": [
            {"name": "Scored", "price_score": 80, "delivery_score": 80, "quality_score": 80,
             "financial_score": 80, "esg_score": 80, "support_score": 80, "lead_time": 6, "capabilities": []},
            {"name": "Bare", "capabilities": []},
        ],
    }, {})
    by_name = {s["name"]: s for s in out["top_suppliers"]}
    assert by_name["Scored"]["total_score"] is not None
    assert by_name["Scored"]["lead_time_weeks"] == 6         # the supplier's own figure
    assert by_name["Bare"]["total_score"] is None            # unscored, not an invented default
    assert by_name["Bare"]["lead_time_weeks"] is None        # not defaulted to 4


# ── boq.tender string bids (shared normaliser) ─────────────────────────────
@pytest.mark.asyncio
async def test_tender_accepts_bare_name_bids(c):
    # Bids given as plain contractor names must not crash the dict reads.
    out = await c.tender_bid_analysis({"bids": ["Zeta Co", "Theta Co"]}, {})
    assert out["status"] == "success"
    names = {b["contractor"] for b in out["bid_comparison_matrix"]}
    assert {"Zeta Co", "Theta Co"} <= names


# ── boq._procurement_item_fields / _build_procurement_item ─────────────────
@pytest.mark.parametrize("src,expected_cat", [
    ({"category": "Precast"}, "Precast"),
    ({}, None),
])
def test_procurement_item_fields(src, expected_cat):
    cat, lead, supplier = ConstructionContainer._procurement_item_fields(src)
    assert cat == expected_cat


def test_build_procurement_item_priority(c):
    # A stated lead drives priority; no lead → "not stated" (not assumed urgent).
    assert c._build_procurement_item("x", 1, "nr", 0, 0, "Precast", 16, "Sub", None)["priority"] == "critical"
    bare = c._build_procurement_item("x", 1, "nr", 0, 0, None, None, None, None)
    assert bare["priority"] == "not stated" and bare["lead_time_weeks"] is None
    assert bare["category"] == "not stated"


@pytest.mark.asyncio
async def test_procurement_category_is_not_keyword_guessed(c):
    # "Precast panels" is NOT classified Electrical from the word "panel";
    # category is the caller's, else "not stated".
    out = await c.procurement_list_generator(
        {"boq": [{"description": "Precast panels", "quantity": 10, "unit": "nr", "category": "Precast"}]}, {})
    items = {i["item"]: i for i in out["procurement_list"]}
    assert items["Precast panels"]["category"] == "Precast"
    out2 = await c.procurement_list_generator(
        {"boq": [{"description": "Precast panels", "quantity": 10, "unit": "nr"}]}, {})
    assert {i["category"] for i in out2["procurement_list"]} == {"not stated"}


# ── boq.variation markup not given on the priced-net path ──────────────────
@pytest.mark.asyncio
async def test_variation_priced_net_marks_markup_not_given(c):
    out = await c.variation_order_manager({"description": "extra manhole", "amount": 45000}, {})
    pr = out["pricing"]
    assert pr["overhead"] is None and pr["profit"] is None
    assert "markup_basis" in pr and "not given" in pr["markup_basis"]


# ── schedule.warranty_maintenance_schedule ─────────────────────────────────
@pytest.mark.asyncio
async def test_warranty_basis_and_dlp(c):
    out = await c.warranty_maintenance_schedule({
        "systems": [{"name": "AHU", "type": "mechanical"}, {"name": "X", "type": "greywater"}],
        "handover_date": "2026-06-01", "defects_liability_months": 18,
    }, {})
    reg = {w["type"]: w for w in out["warranty_register"]}
    assert reg["mechanical"]["warranty_basis"] == "knowledge" and reg["mechanical"]["warranty_months"] == 24
    assert reg["greywater"]["warranty_months"] is None       # unheld type -> named missing
    assert out["defects_liability_period_months"] == 18


@pytest.mark.asyncio
async def test_warranty_without_systems_is_error(c):
    assert (await c.warranty_maintenance_schedule({}, {}))["status"] == "error"


# ── schedule.daily_site_report ─────────────────────────────────────────────
@pytest.mark.asyncio
@pytest.mark.parametrize("date", ["2026-06-01", "2026-07-15"])
async def test_daily_site_report_uses_given_date(c, date):
    out = await c.daily_site_report({"date": date, "location": "Zone 2"}, {})
    # The report is dated the day it covers (carried in the narrative), not today.
    assert date in out["full_narrative"]
    # With no voice notes, the voice-fed sections are named incomplete (not
    # silently presented as a complete DSR).
    assert "manpower" in out["sections_incomplete"]


@pytest.mark.asyncio
async def test_daily_site_report_transcribes_via_voice_block(c, monkeypatch):
    # With a voice block present, the audio is transcribed through it and its
    # text reaches the report — a bypass of that dispatch would echo the input.
    class _FakeVoice:
        async def execute(self, data, params):
            return {"result": {"status": "success", "text": "POURED SLAB L3", "segments": []}}

    monkeypatch.setattr(c, "get_dep", lambda name: _FakeVoice() if name == "voice" else None)
    out = await c.daily_site_report({"voice_files": ["/tmp/x.wav"], "date": "2026-09-01"}, {})
    texts = [t.get("text") for t in out["transcriptions"]]
    assert "POURED SLAB L3" in texts


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["input_data", "params"])
async def test_daily_site_report_reads_either_channel(c, channel):
    # Date and supervisor given on EITHER channel reach the report — a read of
    # only one channel (bypass) would drop the other.
    payload = {"date": "2026-08-09", "supervisor": "sup-token-42", "location": "Z"}
    out = (await c.daily_site_report(payload, {})) if channel == "input_data" \
        else (await c.daily_site_report({}, payload))
    assert "2026-08-09" in out["full_narrative"]
    assert "sup-token-42" in __import__("json").dumps(out)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["input_data", "params"])
async def test_daily_voice_files_read_either_channel(c, channel):
    # A voice file given on either channel is processed; with no voice block it
    # is recorded as "voice block unavailable" (not crashed, not dropped).
    payload = {"voice_files": ["/tmp/none.wav"], "date": "2026-08-09"}
    out = (await c.daily_site_report(payload, {})) if channel == "input_data" \
        else (await c.daily_site_report({}, payload))
    assert out["transcriptions"]
    assert out["transcriptions"][0]["error"] == "voice block unavailable"


# ── documents.rfp_draft ────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_rfp_draft_from_scope_not_a_template(c):
    out = await c.rfp_draft({"message": "Draft an RFP for dewatering works at the pump station"}, {})
    assert out["status"] == "success"
    blob = __import__("json").dumps(out).lower()
    assert "dewater" in blob
    assert "manhole" not in blob and "stormwater" not in blob   # old template gone
    # No scope at all is refused, not filled with a template.
    assert (await c.rfp_draft({}, {}))["status"] == "error"


# ── schedule.commissioning_checklist ───────────────────────────────────────
@pytest.mark.asyncio
async def test_commissioning_held_vs_unheld(c):
    ok = await c.commissioning_checklist({}, {"systems": ["reservoir"]})
    assert ok["status"] == "success" and "reservoir" in ok["checklists_by_system"]
    unheld = await c.commissioning_checklist({}, {"systems": ["chilled water"]})
    assert unheld["status"] == "error"
    assert (await c.commissioning_checklist({}, {}))["status"] == "error"


@pytest.mark.asyncio
async def test_commissioning_accepts_a_bare_string_system(c):
    # A single system given as a bare string (not a list) is wrapped, not
    # iterated character by character into unheld names.
    out = await c.commissioning_checklist({}, {"systems": "reservoir"})
    assert out["status"] == "success" and "reservoir" in out["checklists_by_system"]
