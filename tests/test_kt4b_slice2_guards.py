"""K-T4-b: every new branch in the slice-2 rate changes has a test that fails
when that branch is mutated. Each test runs on two inputs."""
import re

import pytest

from app.agents.hats.planning.formulas.construction_formulas import (
    electrical_installation_sequence, supervision_ratio,
)
from app.agents.hats.quantities.formulas.construction_formulas import (
    cost_buildup_concrete, cost_buildup_formwork, cost_buildup_rebar, mobilization_cost_estimate,
)
from app.agents.hats.contracts.formulas.construction_formulas_commercial import (
    delay_damages_daily,
)
from app.agents.driver.render import _label_without_unit, _outputs, currency_unit, headline
from app.agents.runtime import _format_deterministic_cost_calc
from app.lib.construction_formulas import describe_calculation_params

RATIOS = dict(supervisors_per_hse_officer=4, supervisors_per_document_controller=10)


# --- supervision_ratio --------------------------------------------------
@pytest.mark.parametrize("blank", [None, ""])
def test_supervision_blank_quantity_ratio_is_asked_for(blank):
    out = supervision_ratio(concrete_m3=500, concrete_m3_per_supervisor=blank, **RATIOS)
    assert out["needs_input"] == ["concrete_m3_per_supervisor"]


@pytest.mark.parametrize("missing", ["supervisors_per_hse_officer", "supervisors_per_document_controller"])
@pytest.mark.parametrize("blank", [None, ""])
def test_supervision_staff_ratios_are_asked_for_once_supervisors_result(missing, blank):
    kw = dict(RATIOS, **{missing: blank})
    out = supervision_ratio(area_m2=1000, area_m2_per_supervisor=250, **kw)
    assert out["needs_input"] == [missing]


@pytest.mark.parametrize("q,ratio,sup,hse", [(1000, 300, 4, 1), (2000, 250, 8, 2)])
def test_supervision_counts_round_up_from_the_given_ratios(q, ratio, sup, hse):
    out = supervision_ratio(area_m2=q, area_m2_per_supervisor=ratio, **RATIOS)
    assert out["general_supervisors"] == sup
    assert out["hse_officers"] == hse


# --- electrical_installation_sequence -----------------------------------
@pytest.mark.parametrize("rates", [{}, None])
def test_electrical_without_stage_rates_asks(rates):
    out = electrical_installation_sequence(1000, 1, stage_output_rates=rates)
    assert out["needs_input"] == ["stage_output_rates"]


@pytest.mark.parametrize("rates", [[("rough_in", 100)], "rough_in=100"])
def test_electrical_non_mapping_rates_ask_instead_of_crashing(rates):
    out = electrical_installation_sequence(1000, 1, stage_output_rates=rates)
    assert out["needs_input"] == ["stage_output_rates"]


@pytest.mark.parametrize("area,days", [(1000, 10), (2050, 21)])
def test_electrical_zero_rate_stage_is_refused_by_name(area, days):
    # Policy 12 Dec (P6/P7): a stage given a rate of 0 is refused by name,
    # never dropped silently.
    out = electrical_installation_sequence(area, 1, stage_output_rates={"rough_in": 100, "testing": 0})
    assert "stages" not in out
    assert "testing" in out["error"] and "rough_in" not in out["error"]
    ok = electrical_installation_sequence(area, 1, stage_output_rates={"rough_in": 100})
    assert ok["stages"] == {"rough_in": days}
    assert ok["total_days"] == days


# --- render ---------------------------------------------------------------
@pytest.mark.parametrize("key", ["cost_per", "rate_per"])
def test_a_key_whose_own_words_end_in_per_keeps_it(key):
    assert _label_without_unit(key, "") == key.replace("_", " ")


@pytest.mark.parametrize("cur", ["EUR", "USD"])
def test_a_key_naming_two_currencies_ignores_the_given_one(cur):
    assert currency_unit("sar_to_aed_rate", "currency/m3", cur) == "currency/m3"


@pytest.mark.parametrize("cur,want", [("eur", "EUR/m3"), (" usd ", "USD/m3")])
def test_a_neutral_key_takes_the_given_currency(cur, want):
    assert currency_unit("selling_price_per_m3", "currency/m3", cur) == want


# --- delay_damages_daily --------------------------------------------------
# No currency given: the figure carries none -- no symbol is invented and the
# field is None (K-T5 ruling ii: currency is a label, not an operand).
@pytest.mark.parametrize("base,daily", [(1000, "1.00"), (5000, "5.00")])
def test_delay_damages_note_without_currency_carries_no_symbol(base, daily):
    out = delay_damages_daily(rate_percent=0.1, contract_amount=base)
    assert out["note"].startswith(f"0.1% of {base:,.2f} = {daily} per")
    assert out["currency"] is None
    assert "SAR" not in out["note"] and "  " not in out["note"]


# The live tool path (agent tool call -> construction_calc -> run_calculation)
# carries the currency the data gave -- never an invented default (K-T5).
def _live_delay_damages(params):
    import json

    from tests.test_construction_calc_tool import _agent, _run

    agent = _agent(["construction"])
    tc = {"id": "c1", "function": {"name": "construction_calc", "arguments": json.dumps(
        {"calculation": "delay_damages_daily", "params": params})}}
    return json.dumps(_run(agent._run_tool_call(tc)))


@pytest.mark.parametrize("given,want", [("EUR", "EUR"), (" usd ", "USD")])
def test_live_tool_path_keeps_the_given_delay_damages_currency(given, want):
    blob = _live_delay_damages(
        {"rate_percent": 0.1, "contract_amount": 50_000_000, "currency": given})
    assert f'"currency": "{want}"' in blob, blob
    assert f"0.1% of {want} 50,000,000.00 = {want} 50,000.00" in blob, blob


def test_live_tool_path_invents_no_currency_when_none_given():
    # No currency in the data -> the figure carries none; no SAR, no leading
    # space, no ask (currency is a label, not an operand -- K-T5 ruling ii).
    blob = _live_delay_damages({"rate_percent": 0.1, "contract_amount": 50_000_000})
    assert '"currency": null' in blob, blob
    assert "SAR" not in blob, blob
    assert "0.1% of 50,000,000.00 = 50,000.00" in blob, blob


@pytest.mark.parametrize("cur", [" usd ", "eur"])
def test_delay_damages_currency_is_normalised(cur):
    out = delay_damages_daily(rate_percent=0.1, contract_amount=1000, currency=cur)
    code = cur.strip().upper()
    assert out["currency"] == code
    assert out["note"].startswith(f"0.1% of {code} 1,000.00 = {code} 1.00")


# --- mobilization_cost_estimate -------------------------------------------
ALL = dict(office_rate_per_person_month=100, camp_rate_per_person_month=200,
           transport_rate_per_person_month=50, safety_medical_rate_per_person_month=30,
           it_rate_per_person_month=10, office_setup_cost=1000, camp_setup_cost=2000,
           safety_setup_cost=300, warehouse_equipment_cost=0, demobilization_cost=0,
           remote_area_factor=1)


@pytest.mark.parametrize("flag,line", [
    ("include_offices", "offices"), ("include_camp", "camp"),
    ("include_transport", "transport"), ("include_safety_medical", "safety_medical"),
])
@pytest.mark.parametrize("n", [5, 10])
def test_an_excluded_item_costs_nothing_even_with_its_rate_given(flag, line, n):
    out = mobilization_cost_estimate(num_personnel=n, duration_months=2, **{flag: False}, **ALL)
    assert out["breakdown"][line] == 0
    other = mobilization_cost_estimate(num_personnel=n, duration_months=2, **ALL)
    assert other["breakdown"][line] > 0
    assert out["recurring_monthly"] < other["recurring_monthly"]


# --- cost_buildup_concrete / rebar -----------------------------------------
# Policy 12 Dec (P1/P4): contents and percentages are required inputs, in
# percent; these are the figures the old built-in defaults used.
CONC = dict(cement_price_per_t=300, aggregate_price_per_t=50, water_price_per_m3=5,
            microsilica_price_per_kg=2, plasticizer_price_per_lit=3, plant_cost_per_m3=20,
            labour_cost_per_m3=30, erection_per_m3=10, power_per_m3=5, indirect_per_m3=5,
            cement_kg_m3=400, microsilica_kg_m3=12, plasticizer_lit_m3=5,
            indirect_percent=18, margin_percent=15, waste_percent=3)


@pytest.mark.parametrize("cur,pat", [("", r"total \d+ for "), ("USD", r"total \d+ USD for ")])
def test_concrete_note_names_currency_only_when_given(cur, pat):
    out = cost_buildup_concrete(quantity_m3=100, currency=cur, **CONC)
    assert re.search(pat, out["note"]), out["note"]


@pytest.mark.parametrize("kg", [500, 2000])
def test_rebar_total_is_rate_times_quantity(kg):
    out = cost_buildup_rebar(quantity_kg=kg, material_price_per_t=1000, labour_rate_per_hr=0,
                             crane_rate_per_hr=0, labour_mhr_t=90, crane_hr_t=2,
                             waste_percent=0, indirect_percent=0, margin_percent=0)
    assert out["material_per_t"] == 1000
    assert out["total_project_value"] == 1000 * kg / 1000


# --- runtime cost answer / param units --------------------------------------
@pytest.mark.parametrize("cur,want", [
    ("", "Selling price 100.00 per m3. Total 1,000."),
    ("USD", "Selling price 100.00 USD/m3. Total 1,000 USD."),
])
def test_cost_answer_uses_the_result_currency_only(cur, want):
    payload = {"calculation": "cost_buildup_concrete",
               "result": {"selling_price_per_m3": 100, "total_project_value": 1000, "currency": cur}}
    assert _format_deterministic_cost_calc(payload) == want


@pytest.mark.parametrize("name,fn,key,unit", [
    ("cost_buildup_rebar", cost_buildup_rebar, "material_price_per_t", "currency/t"),
    ("cost_buildup_concrete", cost_buildup_concrete, "cement_price_per_t", "currency/t"),
])
def test_declared_money_unit_wins_over_name_suffix(name, fn, key, unit):
    rows = {r["name"]: r["unit"] for r in describe_calculation_params(fn, name)}
    assert rows[key] == unit


# --- each changed function's own first guard ---------------------------------
REBAR = dict(material_price_per_t=1000, labour_rate_per_hr=10, crane_rate_per_hr=100,
             labour_mhr_t=90, crane_hr_t=2, waste_percent=10, indirect_percent=18, margin_percent=15)
FORM = dict(shuttering_supply_per_m2=40, scaffolding_per_m2_day=1, labour_rate_per_hr=10, crane_rate_per_hr=100,
            shuttering_uses=6, cycle_days=10, labour_mhr_m2=9, crane_output_m2_hr=30,
            indirect_percent=18, margin_percent=15)


def _refused(out):
    """A refusal is loud and named (policy 12 Dec P6/P7): an error, no figure."""
    assert isinstance(out, dict) and out.get("error"), out
    assert out.get("status") != "success", out
    return True


def _route(name, params):
    from app.lib.construction_formulas import run_calculation
    return run_calculation(name, params)


# The concrete and formwork quantities are held to their declared range on the
# public route (0 and up); rebar and electrical refuse in their own body.
@pytest.mark.parametrize("call", [
    lambda q: _route("cost_buildup_concrete", dict(CONC, quantity_m3=q)),
    lambda q: cost_buildup_rebar(quantity_kg=q, **REBAR),
    lambda q: _route("cost_buildup_formwork", dict(FORM, area_m2=q)),
    lambda q: electrical_installation_sequence(q, 1, stage_output_rates={"rough_in": 100}),
])
@pytest.mark.parametrize("q", [-5, -0.5])
def test_a_negative_quantity_is_refused(call, q):
    assert _refused(call(q))


@pytest.mark.parametrize("floors", [0, -1])
def test_electrical_needs_at_least_one_floor(floors):
    out = electrical_installation_sequence(100, floors, stage_output_rates={"rough_in": 100})
    assert _refused(out) and "num_floors" in out["error"]


@pytest.mark.parametrize("pct,base", [(-0.1, 1000), (0.1, -1000)])
def test_delay_damages_refuses_negative_operands(pct, base):
    out = delay_damages_daily(rate_percent=pct, contract_amount=base)
    assert out == {"error": "rate_percent and contract_amount must be >= 0."}


@pytest.mark.parametrize("key,unit,want", [("selling_price_sar", "SAR/m3", "selling price"),
                                           ("bid_value_usd", "USD", "bid value")])
def test_a_trailing_currency_word_is_dropped_from_the_label(key, unit, want):
    assert _label_without_unit(key, unit) == want


@pytest.mark.parametrize("unit", ["m3", "days"])
def test_a_non_money_unit_is_left_alone(unit):
    assert currency_unit("selling_sar", unit, "USD") == unit


def _rebar_env(cur):
    res = cost_buildup_rebar(quantity_kg=2000, currency=cur, **REBAR)
    return {"calculation": "cost_buildup_rebar", "result": res}, res


@pytest.mark.parametrize("cur", ["USD", "EUR"])
def test_headline_leads_with_the_declared_main_output_in_its_currency(cur):
    env, res = _rebar_env(cur)
    line = headline(env)
    assert "selling price" in line.lower()
    assert f"{cur}/t" in line
    assert f"{res['selling_price_per_t']:,.0f}".split(",")[0] in line


@pytest.mark.parametrize("cur", ["USD", "EUR"])
def test_outputs_carry_the_result_currency_and_drop_primary_mirrors(cur):
    env, _ = _rebar_env(cur)
    env["result"] = dict(env["result"], primary_result={"value": 1, "unit": "x", "label": "y"},
                         value=1, unit="x", label="y")
    outputs, labels, units = _outputs(env, {"quantity_kg": 2000})
    assert units["selling_price_per_t"] == f"{cur}/t"
    assert "quantity_kg" not in outputs
    assert not {"value", "unit", "label"} & set(outputs)


# --- G6 BOX survivors (a2900e2) ---------------------------------------------
# quantities :230 the total is the ROUNDED selling price x tonnes, not the raw build-up.
@pytest.mark.parametrize("kg,price,want", [(2500, 1000.4, 2500), (4000, 2000.3, 8000)])
def test_rebar_total_uses_the_rounded_selling_price(kg, price, want):
    out = cost_buildup_rebar(quantity_kg=kg, material_price_per_t=price, labour_rate_per_hr=0,
                             crane_rate_per_hr=0, labour_mhr_t=90, crane_hr_t=2,
                             waste_percent=0, indirect_percent=0, margin_percent=0)
    assert out["total_project_value"] == want


# quantities :359 a missing IT rate is asked for.
@pytest.mark.parametrize("blank", [None, ""])
def test_mobilisation_missing_it_rate_is_asked_for(blank):
    out = mobilization_cost_estimate(num_personnel=5, duration_months=2,
                                     **dict(ALL, it_rate_per_person_month=blank))
    assert out["needs_input"] == ["it_rate_per_person_month"]


# quantities :394 the transport line carries the remote-area factor.
@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_mobilisation_transport_line_scales_with_remote_area_factor(factor):
    out = mobilization_cost_estimate(num_personnel=10, duration_months=2,
                                     **dict(ALL, remote_area_factor=factor))
    assert out["breakdown"]["transport"] == round(50 * 10 * 2 * factor, 0)


# app/lib :1477 the rebar price per tonne is read from the ask.
@pytest.mark.parametrize("text,want", [("rebar 12 t at 2800 SAR/t", 2800.0), ("5 tonnes, 3150 /tonne", 3150.0)])
def test_rebar_price_per_tonne_is_read_from_the_ask(text, want):
    from app.lib.construction_formulas import _extract_rebar_cost_from_ask

    out = {}
    _extract_rebar_cost_from_ask(text, out)
    assert out["material_price_per_t"] == want


# quantities :364/:368/:369 transport rate, warehouse and demobilisation lump sums are required.
@pytest.mark.parametrize("key", ["transport_rate_per_person_month", "warehouse_equipment_cost",
                                 "demobilization_cost"])
@pytest.mark.parametrize("blank", [None, ""])
def test_mobilisation_missing_required_rate_is_asked_for(key, blank):
    out = mobilization_cost_estimate(num_personnel=5, duration_months=2, **dict(ALL, **{key: blank}))
    assert out["needs_input"] == [key]


# quantities :404 the IT line carries the remote-area factor.
@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_mobilisation_it_line_scales_with_remote_area_factor(factor):
    out = mobilization_cost_estimate(num_personnel=10, duration_months=2,
                                     **dict(ALL, remote_area_factor=factor))
    assert out["breakdown"]["it"] == round(10 * 10 * 2 * factor, 0)


# quantities :224 a zero rebar quantity is refused like a negative one.
@pytest.mark.parametrize("q", [0, 0.0])
def test_a_zero_rebar_quantity_is_refused(q):
    out = cost_buildup_rebar(quantity_kg=q, **REBAR)
    assert _refused(out) and "quantity_kg" in out["error"]


# render :75 with no declared main output, the headline's unit is the result's currency.
@pytest.mark.parametrize("cur", ["USD", "EUR"])
def test_fallback_headline_carries_the_result_currency(cur):
    res = delay_damages_daily(rate_percent=0.1, contract_amount=50_000_000, currency=cur)
    res.pop("primary_result", None)
    line = headline({"calculation": "delay_damages_daily", "result": res})
    assert line == f"Headline: Daily amount is 50,000 {cur}."


# planning :72 document controllers come from the staff-per-controller ratio, not the HSE one.
@pytest.mark.parametrize("q,ratio,hse_r,dc_r,docs", [(2000, 250, 4, 10, 1), (3000, 250, 4, 3, 4)])
def test_document_controllers_use_their_own_ratio(q, ratio, hse_r, dc_r, docs):
    out = supervision_ratio(area_m2=q, area_m2_per_supervisor=ratio,
                            supervisors_per_hse_officer=hse_r, supervisors_per_document_controller=dc_r)
    assert out["document_controllers"] == docs
    assert out["total_supervision_staff"] == out["total_supervisors"] + out["hse_officers"] + docs


# runtime _format_deterministic_cost_calc: no successful cost result -> no line.
@pytest.mark.parametrize("payload", [{"status": "error", "error": "x"}, "not a payload"])
def test_cost_line_is_empty_without_a_cost_result(payload):
    assert _format_deterministic_cost_calc(payload) == ""


# app/lib _extract_rebar_cost_from_ask: the quantity is read from the ask (kg or tonnes).
@pytest.mark.parametrize("text,want", [("rebar 12 t at 2800 SAR/t", 12000.0), ("rebar 800 kg, 3150 /tonne", 800.0)])
def test_rebar_quantity_is_read_from_the_ask(text, want):
    from app.lib.construction_formulas import _extract_rebar_cost_from_ask

    out = {}
    _extract_rebar_cost_from_ask(text, out)
    assert out["quantity_kg"] == want
