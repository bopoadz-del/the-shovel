"""Points to check: bill readers and prices.

Each test here states a reading rule for a whole class, on two or more sets of
figures or words, and goes red when the fix behind it is taken out.

Benchmark block (app/blocks/historical_benchmark.py): _normalize, _same_word,
_holds_words, _match_item, _held_units_per, _project_factor, _project_note and
HistoricalBenchmarkBlock.process; its caller generate_cost_estimate.
Units (app/lib/boq_units.py): plural_too, infer_unit, reconcile_unit, canon_unit,
_unit_table, unit_key, is_unit, split_unit_suffix, in_one_unit, plain_name.
Rate card pricing (app/lib/boq_pricing.py): norm_unit, _build_lookup,
_unit_class, _rate_factor, _lookup (and its _pool), _quantity, price_line_items; the
priced workbook's line in app/routers/exports.py price_boq.
Rate catalogue (app/lib/construction_catalog.py): UnifiedCatalog _build_index,
_says, _keyword_pattern, _score_groups, _words_named, lookup, estimate_cost, add_group; the
groups' unit and basis; to_knowledge_markdown.
Figures (app/lib/written_number.py): _groups_thousands, _bare, reads_two_ways,
point_use, _one_figure, lone_point_reading, read_number, _figure_among_words,
_scale, figure_in_words, unit_written, scale_reading; read through by _safe_float,
_parse_money_str and _stated_quantity (construction helpers), _to_float
(boq_processor, boq_validation), _num (boq_pricing), _coerce_boq_number and
_coerce_measure (procurement tools), _vo_line_read (variation lines).
Bill columns and rows (app/blocks/boq_processor.py): _numbers_its_rows,
_resolve_columns, _bill_columns, _header_unit, _item_number, _follows, _row_numbers,
_is_blank, _quantity_cell, _row_figures, _process_dataframe; PDF tables:
_reads_as_bill_row, _goes_on, _are_totals, _pages_and_rows, _parse_pdf_pages.
Dates (construction helpers): numeric_date_order, _safe_iso_date; read by
_value_by_month. Working and calendar days (app/agents/evidence_conflicts.py):
_day_basis, extract, same. Item references (app/lib/boq_ref_codes.py):
_ref_matches, is_ref_code, find_ref_codes, strip_ref_codes.
"""

from __future__ import annotations

import asyncio

import pytest

from app.agents import evidence_conflicts as conflicts
from app.agents.hats.procurement import tools as procurement
from app.agents.hats.procurement.formulas import construction_knowledge as tender_formulas
from app.blocks import boq_processor
from app.blocks import historical_benchmark as hb
from app.blocks.historical_benchmark import (
    HistoricalBenchmarkBlock,
    _BASE_RATES,
    _PROJECT_TYPE_FACTORS,
    _held_units_per,
    _holds_words,
    _match_item,
    _normalize,
    _project_factor,
    _project_note,
    _same_word,
)
from app.containers.construction import ConstructionContainer
from app.containers.construction import boq as construction_boq
from app.containers.construction import documents as construction_documents
from app.containers.construction import helpers
from app.core import boq_validation
from app.lib import boq_pricing, boq_ref_codes, boq_units, written_number
from app.lib import construction_catalog as catalogue
from app.routers import exports


def _lookup(**params):
    return asyncio.run(HistoricalBenchmarkBlock().process({}, {"action": "lookup", **params}))


def _estimate(quantities, **params):
    container = ConstructionContainer()
    container._get_historical_benchmark_block = lambda: HistoricalBenchmarkBlock()
    return asyncio.run(container.generate_cost_estimate({}, {"quantities": quantities, **params}))


# ---- project type factor: the name is read one way on both sides ----------

@pytest.mark.parametrize("held_name", sorted(_PROJECT_TYPE_FACTORS))
@pytest.mark.parametrize("joiner", ["_", " ", "-"])
def test_project_factor_reads_the_name_one_way(held_name, joiner):
    written = held_name.replace("_", joiner).upper()
    assert _project_factor(written) == (_PROJECT_TYPE_FACTORS[held_name], True)
    assert _normalize(written) == _normalize(held_name)


@pytest.mark.parametrize("item, project_type, factor", [
    ("concrete", "data_center", 1.15),
    ("tiles", "wind farm", 1.05),
    ("formwork", "Solar-Plant", 0.95),
    ("paint", "healthcare", 1.20),
])
def test_two_word_project_type_changes_the_rate(item, project_type, factor):
    out = _lookup(item=item, project_type=project_type)
    assert out["factors"]["project_type_factor"] == factor
    assert out["factors"]["project_type_matched"] is True
    assert out["rates"]["adjusted"] == round(_BASE_RATES[item]["base"] * factor, 2)
    assert "not a project type" not in out["source_note"]


@pytest.mark.parametrize("project_type", ["airport", "stadium", "data hall"])
def test_a_project_type_not_held_is_said_and_no_factor_applied(project_type):
    assert _project_factor(project_type) == (1.0, False)
    out = _lookup(item="concrete", project_type=project_type)
    assert out["factors"]["project_type_matched"] is False
    assert out["rates"]["adjusted"] == _BASE_RATES["concrete"]["base"]
    assert f"'{project_type}' is not a project type the benchmark holds" in out["source_note"]
    for held in _PROJECT_TYPE_FACTORS:
        assert held in out["source_note"]


@pytest.mark.parametrize("project_type, matched, noted", [
    ("healthcare", True, False),
    ("data_center", True, False),
    ("airport", False, True),
    ("", False, False),
    (None, False, False),
])
def test_project_note_is_written_only_for_a_named_type_not_held(project_type, matched, noted):
    assert bool(_project_note(project_type, matched)) == noted


# ---- item matching: whole words, the longest row, singular and plural ------

@pytest.mark.parametrize("name, rows", [
    ("structural steel beams", ["structural steel"]),
    ("fabricated structural-steel columns", ["structural steel"]),
    ("reinforcing steel bars", ["reinforcing steel"]),
    ("ready mix concrete to slabs", ["ready-mix concrete"]),
    ("Ready-Mix_Concrete", ["ready-mix concrete"]),
])
def test_item_takes_the_longest_row_its_words_name(name, rows):
    assert _match_item(name) == rows


@pytest.mark.parametrize("name", ["plasterboard partitions", "bar", "form", "paintbrush", "steelwork", ""])
def test_a_row_inside_a_longer_word_is_no_match(name):
    assert _match_item(name) == []
    assert _lookup(item=name)["status"] == "error"


@pytest.mark.parametrize("name, row", [
    ("tile", "tiles"),
    ("earthwork", "earthworks"),
    ("formworks", "formwork"),
    ("painting", "paint"),
    ("plastering to walls", "plaster"),
    ("backfilling", "backfill"),
])
def test_singular_plural_and_ing_forms_are_one_word(name, row):
    assert _match_item(name) == [row]


@pytest.mark.parametrize("a, b, same", [
    ("beam", "beams", True),
    ("boxes", "box", True),
    ("tile", "tiling", True),
    ("quarry", "quarries", True),
    ("paint", "painting", True),
    ("steel", "steelwork", False),
    ("bar", "rebar", False),
    ("a", "as", False),
])
def test_same_word(a, b, same):
    assert _same_word(a, b) is same


@pytest.mark.parametrize("name_words, key_words, held", [
    (["structural", "steel", "beams"], ["structural", "steel"], True),
    (["steel", "structural"], ["structural", "steel"], False),
    (["floor", "tiles"], ["tile"], True),
    (["steel"], ["structural", "steel"], False),
])
def test_holds_words_wants_the_whole_run_in_order(name_words, key_words, held):
    assert _holds_words(name_words, key_words) is held


@pytest.mark.parametrize("name, base", [
    ("steel rebar", 1.0),
    ("rebar reinforcing steel", 1.0),
    ("earthworks excavation", 15.0),
])
def test_rows_holding_one_rate_count_once(name, base):
    assert len(_match_item(name)) == 1
    assert _lookup(item=name)["rates"]["base"] == base


@pytest.mark.parametrize("name, unit, row, base", [
    ("asphalt and backfill", "m2", "asphalt", 40.0),
    ("asphalt and backfill", "m3", "backfill", 20.0),
    ("painting concrete walls", "m2", "paint", 12.0),
    ("painting concrete walls", "m3", "concrete", 150.0),
])
def test_two_rows_named_the_unit_asked_decides(name, unit, row, base):
    out = _lookup(item=name, unit=unit)
    assert out["status"] == "success"
    assert out["matched_key"] == row
    assert out["rates"]["base"] == base
    assert len(out["rows_named"]) == 2


@pytest.mark.parametrize("name, rows", [
    ("painting concrete walls", ["concrete", "paint"]),
    ("excavation and backfill", ["backfill", "excavation"]),
    ("asphalt and backfill", ["asphalt", "backfill"]),
])
def test_two_rows_named_and_no_unit_is_refused_with_both(name, rows):
    out = _lookup(item=name)
    assert out["status"] == "error"
    assert out["candidates"] == rows
    for row in rows:
        assert f"'{row}' per {_BASE_RATES[row]['unit']}" in out["error"]
    assert "rates" not in out


# ---- the rate comes back in the unit asked, or the lookup refuses ----------

@pytest.mark.parametrize("item, unit, base, converted", [
    ("rebar", "t", 1000.0, True),
    ("rebar", "tonne", 1000.0, True),
    ("structural steel", "t", 2500.0, True),
    ("rebar", "g", 0.001, True),
    ("blockwork", "ft2", 45.0 * 0.09290304, True),
    ("concrete", "m3", 150.0, False),
    ("tiles", "sqm", 60.0, False),
    ("concrete", "cum", 150.0, False),
])
def test_rate_comes_back_in_the_unit_asked(item, unit, base, converted):
    out = _lookup(item=item, unit=unit)
    assert out["status"] == "success"
    assert out["unit"] == unit
    assert out["rates"]["base"] == pytest.approx(base, rel=1e-9)
    assert out["held_unit"] == _BASE_RATES[item]["unit"]
    assert (out["unit_conversion"] is not None) is converted
    if converted:
        assert out["unit_conversion"]["held_rate"] == _BASE_RATES[item]["base"]
        assert out["unit_conversion"]["held_unit"] == _BASE_RATES[item]["unit"]


@pytest.mark.parametrize("item, unit, location, project_type, adjusted", [
    ("rebar", "t", "Germany", "industrial", 1000.0 * 1.30 * 1.10),
    ("structural steel", "t", "Dubai", "data_center", 2500.0 * 0.95 * 1.15),
    ("concrete", "m3", "Riyadh", "wind_farm", round(150.0 * 0.85 * 1.05, 2)),
])
def test_factors_apply_to_the_rate_in_the_unit_asked(item, unit, location, project_type, adjusted):
    out = _lookup(item=item, unit=unit, location=location, project_type=project_type)
    assert out["rates"]["adjusted"] == pytest.approx(adjusted, rel=1e-9)


@pytest.mark.parametrize("item, unit", [
    ("concrete", "m2"),
    ("tiles", "kg"),
    ("rebar", "m3"),
    ("excavation", "nr"),
    ("paint", "litre-ish"),
])
def test_a_unit_the_rate_cannot_be_turned_into_is_refused(item, unit):
    out = _lookup(item=item, unit=unit)
    assert out["status"] == "error"
    assert out["held_units"] == {item: _BASE_RATES[item]["unit"]}
    assert f"'{item}' per {_BASE_RATES[item]['unit']}" in out["error"]
    assert f"a rate per {unit} cannot be worked" in out["error"]
    assert "rates" not in out


@pytest.mark.parametrize("asked, held, per", [
    (None, "m3", 1.0),
    ("", "kg", 1.0),
    ("  ", "m2", 1.0),
    ("t", "kg", 1000.0),
    ("kg", "t", 0.001),
    ("sqm", "m2", 1.0),
    ("cum", "m3", 1.0),
    ("m2", "m3", None),
    ("nr", "kg", None),
])
def test_held_units_per(asked, held, per):
    assert _held_units_per(asked, held) == per


@pytest.mark.parametrize("item", ["concrete", "rebar", "tiles"])
def test_no_unit_asked_gives_the_rate_in_the_unit_held(item):
    out = _lookup(item=item)
    assert out["unit"] == _BASE_RATES[item]["unit"]
    assert out["rates"]["base"] == _BASE_RATES[item]["base"]
    assert out["unit_conversion"] is None


@pytest.mark.parametrize("sample", [{"item": "concrete", "rate": 140.0}, {"item": "tiles", "rate": 55.0}])
def test_record_action_is_not_read_as_a_lookup(sample):
    out = asyncio.run(HistoricalBenchmarkBlock().process({"action": "record", **sample}, {}))
    # Nothing is stored, so nothing is called recorded; and no rate is looked up instead.
    assert (out["status"], out["action"]) == ("error", "record")
    assert "rates" not in out


# ---- the estimate that reads the benchmark --------------------------------

@pytest.mark.parametrize("quantity, unit, total", [
    (12, "t", 12000.0),
    (3, "tonne", 3000.0),
    (5000, "kg", 5000.0),
])
def test_generate_cost_estimate_prices_in_the_unit_given(quantity, unit, total):
    out = _estimate({"rebar": {"quantity": quantity, "unit": unit}})
    line = out["line_items"][0]
    assert (line["unit"], line["total"]) == (unit, total)
    assert out["summary"]["subtotal"] == total


@pytest.mark.parametrize("quantities, held", [
    ({"concrete": 500}, "'concrete' per m3"),
    ({"tiles": {"quantity": 200}}, "'tiles' per m2"),
    ({"rebar": 5}, "'rebar' per kg"),
])
def test_an_estimate_prices_no_quantity_without_a_unit(quantities, held):
    out = _estimate({**quantities, "paint_m2": 10})
    line = out["line_items"][0]
    assert (line["unit"], line["total"], out["summary"]["subtotal"]) == ("", None, 120.0)
    assert f"no unit is stated; the benchmark holds {held}" in line["note"]
    assert (out["lines_with_no_unit"], out["unpriced_items"]) == (1, list(quantities))
    assert "1 of 2 lines are not priced" in out["note"]


@pytest.mark.parametrize("key, quantity, total", [
    ("steel_kg", 5000, 5000.0), ("rebar_tonnes", 5, 5000.0), ("rebar_metric_tonnes", 2, 2000.0),
    ("concrete_cum", 10, 1500.0), ("formwork_square_feet", 100, 325.16), ("structural_steel_kg", 4, 10.0)])
def test_a_quantity_key_gives_its_unit_and_its_name(key, quantity, total):
    assert _estimate({key: quantity})["summary"]["subtotal"] == total
    assert _lookup(item=key)["status"] == "success"


@pytest.mark.parametrize("key, unit, total, note", [
    ("rebar_kg", "t", 5000.0, None), ("rebar_t", "kg", 5.0, None), ("concrete_m3", "m2", 0, "'concrete' per m3")])
def test_a_unit_given_beside_the_quantity_is_the_unit_not_the_one_in_the_key(key, unit, total, note):
    out = _estimate({key: {"quantity": 5, "unit": unit}})
    assert out["summary"]["subtotal"] == total
    assert (note or "") in (out["line_items"][0].get("note") or "")


@pytest.mark.parametrize("key, unit, total", [
    ("blockwork_200_mm", "m2", 4500.0), ("concrete_slab_200_mm", "m3", 15000.0), ("plaster_2_coats_12_mm", "m2", 1800.0),
    ("tiles_600_mm", "m2", 6000.0), ("excavation_depth_2_m", "m3", 1500.0), ("concrete_wall_0.5_m", "m3", 15000.0)])
def test_a_size_that_closes_a_key_is_not_the_quantitys_unit(key, unit, total):
    assert _estimate({key: {"quantity": 100, "unit": unit}})["summary"]["subtotal"] == total
    assert _estimate({key: f"100 {unit}"})["summary"]["subtotal"] == total
    assert "no unit is stated" in _estimate({key: 100})["line_items"][0]["note"]


@pytest.mark.parametrize("key, name, unit", [
    ("blockwork_200_mm", "blockwork_200_mm", ""), ("wall_12.5_sq_m", "wall_12.5_sq_m", ""), ("wall_200mm_m2", "wall_200mm", "m2"),
    ("steel_kg", "steel", "kg"), ("rebar_metric_tonnes", "rebar", "metric tonnes"), ("site_concrete", "site_concrete", ""),
    ("kg", "kg", ""), ("_kg", "_kg", ""), ("wall_sq_m", "wall", "sq m")])
def test_split_unit_suffix(key, name, unit):
    assert boq_units.split_unit_suffix(key) == (name, unit)


@pytest.mark.parametrize("quantities, reason", [
    ({"concrete": {"quantity": 10, "unit": "m2"}}, "'concrete' per m3"),
    ({"asphalt and backfill": 50}, "more than one benchmark row"),
    ({"unobtainium": 4}, "No benchmark rate available"),
])
def test_generate_cost_estimate_line_not_priced_says_why(quantities, reason):
    out = _estimate(quantities)
    line = out["line_items"][0]
    assert out["unpriced_items"] == list(quantities)
    assert line["total"] is None
    assert reason in line["note"]
    assert out["summary"]["subtotal"] == 0


@pytest.mark.parametrize("params", [{"quantities": {}}, {}])
def test_generate_cost_estimate_with_no_quantities_is_refused(params):
    container = ConstructionContainer()
    container._get_historical_benchmark_block = lambda: HistoricalBenchmarkBlock()
    out = asyncio.run(container.generate_cost_estimate({}, params))
    assert out["status"] == "error"
    assert "No quantities supplied" in out["error"]


@pytest.mark.parametrize("line, unit", [
    ("Concrete in-situ kerb", "m"), ("In-situ concrete kerb", "m"), ("Concrete in situ channel", "m"),
    ("Concrete in-situ coping to parapet", "m"), ("Concrete of grade C35 kerb", "m"),
    ("Excavation, laying and backfilling of uPVC pipes", "m"), ("", None), (None, None)])
def test_infer_unit_is_the_note_of_the_base_commit(line, unit):
    assert boq_units.infer_unit(line) == unit
    kept, source, suspect, expected = boq_units.reconcile_unit("m", line)
    assert (kept, source, suspect, expected) == ("m", "parsed", False, None)
    assert boq_units.reconcile_unit(" ", line) == ("", "not stated", False, None)


@pytest.mark.parametrize("line, stated, expected", [("Bulk excavation", "m", "m3"), ("Emulsion paint", "nr", "m2")])
def test_a_suspect_unit_is_kept_and_named(line, stated, expected):
    assert boq_units.reconcile_unit(stated, line) == (stated, "parsed", True, expected)


@pytest.mark.parametrize("singular, plural", [("submersible pump", "submersible pumps"), ("palm tree", "palm trees")])
def test_a_plural_is_in_the_category_of_its_singular(singular, plural):
    assert boq_pricing.categorize(singular) == boq_pricing.categorize(plural) != "Other/Uncategorized"


@pytest.mark.parametrize("pattern, says, silent", [
    (r"\bpump\b", ["pump", "pumps"], ["pumped", "pumping"]),
    (r"\bbranch\b", ["branch", "branches"], ["branching"]),
    (r"\bgully", ["gully", "gullies"], ["gull"]),
    (r"tray\b|\bbin\b", ["trays", "bins", "bin"], ["binder"]),
    (r"\bc\d{2}\b", ["c30"], ["c30s"]),
])
def test_plural_too(pattern, says, silent):
    import re

    rx = re.compile(boq_units.plural_too(pattern))
    assert [w for w in says if not rx.fullmatch(w)] == []
    assert [w for w in silent if rx.fullmatch(w)] == []


@pytest.mark.parametrize("spellings, name", [
    (["no", "Nos", "nr", "EA", "each", "pcs", "pc"], "nr"),
    (["ls", "L.S", "Lump Sum", "sum", "item"], "sum"),
    (["m^2", "sqm", "mq", "m\u00b2"], "m2"),
    (["cu.m", "mc", "m3"], "m3"),
    (["lm", "ml", "lin.m", "m"], "m"),
    (["t", "tonne", "tonnes", "mt"], "t"),
])
def test_the_reader_and_the_pricing_name_a_unit_alike(spellings, name):
    assert {boq_units.canon_unit(s) for s in spellings} == {name}
    assert {boq_pricing.norm_unit(s) for s in spellings} == {name}


@pytest.mark.parametrize("cell", [None, "", "  ", "nan", float("nan"), "?"])
def test_a_blank_unit_cell_has_no_unit(cell):
    assert boq_pricing.norm_unit(cell) == "?"
    assert boq_pricing._unit_class(cell) is None


@pytest.mark.parametrize("line_unit, held_unit, factor", [
    ("t", "kg", 1000.0), ("kg", "mt", 0.001), ("nos", "ea", 1.0), ("ton", "kg", None), ("t", "tons", None),
])
def test_rate_factor_reads_any_spelling(line_unit, held_unit, factor):
    assert boq_pricing._rate_factor(line_unit, held_unit) == factor


# ---- rate card: a rate with no unit prices nothing --------------------------

def _card(monkeypatch, rows):
    cells = [dict(zip(("cat", "unit", "median", "n", "source"), r)) for r in rows]
    monkeypatch.setitem(boq_pricing._CARD["cards"], "Invented", {"SAR": cells})


def _price(items):
    return boq_pricing.price_line_items(items, "Invented", "SAR")


@pytest.mark.parametrize("no_unit", [None, float("nan"), ""])
@pytest.mark.parametrize("sized, line_unit", [(35.0, "%"), (90.0, "months")])
def test_a_rate_held_with_no_unit_is_in_no_pool(monkeypatch, no_unit, sized, line_unit):
    _card(monkeypatch, [("Demolition", no_unit, 160000.0, 2), ("Demolition", "m2", sized, 4)])
    exact, bycat, byasset = boq_pricing._build_lookup("Invented", "SAR")
    assert list(exact) == [("Demolition", "m2")]
    assert bycat == {"Demolition": [(sized, 4, "m2")]}
    assert byasset == [(sized, 4, "m2")]
    priced, summary = _price([{"description": "demolition of walls", "quantity": 3, "unit": line_unit}])
    assert (priced[0]["rate"], priced[0]["rate_source"]) == (0.0, "NO RATE")
    assert summary["no_rate"] == 1


@pytest.mark.parametrize("line_unit, rate", [("months", 20500.0), ("%", 12.0)])
def test_a_unit_of_no_class_pools_only_with_itself(monkeypatch, line_unit, rate):
    _card(monkeypatch, [("Concrete", "months", 20500.0, 2), ("Concrete", "%", 12.0, 1), ("Concrete", "ls", 9.0, 1)])
    priced, _ = _price([{"description": "demolition of walls", "quantity": 1, "unit": line_unit}])
    assert (priced[0]["rate"], priced[0]["rate_source"]) == (rate, "weak (asset median)")


@pytest.mark.parametrize("blank", ["", None, "nan"])
@pytest.mark.parametrize("description", [
    "Demolition of brick wall, blockwork", "Breaking out concrete", "Concrete in-situ kerb", "In-situ concrete kerb"])
def test_a_line_with_no_unit_is_kept_counted_and_not_priced(monkeypatch, description, blank):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2), ("Concrete", "m3", 300.0, 2), ("Roads/Paving", "m", 25.0, 1)])
    priced, summary = _price([{"description": description, "quantity": 2, "unit": blank, "unit_source": "inferred"},
                              {"description": "Demolition of walls", "quantity": 2, "unit": "m2"}])
    line = priced[0]
    assert (line["unit"], line["unit_source"], line["qty"], line["rate_source"]) == ("?", "not stated", 2.0, "NO RATE")
    assert (summary["no_unit"], summary["no_rate"], summary["grand_total"]) == (1, 1, 70.0)


@pytest.mark.parametrize("stated", ["m2", "sq.m"])
def test_a_stated_unit_is_kept_as_written(monkeypatch, stated):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2)])
    line = _price([{"description": "Demolition of walls", "quantity": 2, "unit": stated}])[0][0]
    assert (line["unit"], line["unit_source"], line["rate_source"]) == (stated, "parsed", "exact (cat+unit)")


@pytest.mark.parametrize("description", ["Bespoke item one", "Sundry thing"])
def test_a_line_whose_unit_nothing_says_is_no_rate(monkeypatch, description):
    _card(monkeypatch, [("Other/Uncategorized", "nr", 20618.0, 61), ("Other/Uncategorized", None, 32871.0, 32)])
    line = _price([{"description": description, "quantity": 2, "unit": None}])[0][0]
    assert (line["unit"], line["rate"], line["rate_source"]) == ("?", 0.0, "NO RATE")


@pytest.mark.parametrize("n_published, n_exact, n_pooled", [(1, 2, 1), (3, 1, 2)])
def test_summary_counts_a_published_reference_apart(monkeypatch, n_published, n_exact, n_pooled):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2), ("Formwork", "m2", 60.0, 0, "a price book")])
    items = ([{"description": "formwork to walls", "quantity": 1, "unit": "m2"}] * n_published
             + [{"description": "demolition of walls", "quantity": 1, "unit": "m2"}] * n_exact
             + [{"description": "cement plaster", "quantity": 1, "unit": "m2"}] * n_pooled)
    _, summary = _price(items)
    assert (summary["published"], summary["exact"], summary["fallback"]) == (n_published, n_exact, n_pooled)
    assert summary["total"] - summary["no_rate"] == n_published + n_exact + n_pooled


@pytest.mark.parametrize("asset, currency", [
    (a, c) for a, held in boq_pricing.available_assets().items() for c in held])
def test_no_deployed_pool_holds_a_rate_with_no_unit(asset, currency):
    exact, bycat, byasset = boq_pricing._build_lookup(asset, currency)
    assert exact and byasset
    units = {u for _, u in exact} | {u for v in bycat.values() for *_, u in v} | {u for *_, u in byasset}
    assert "?" not in units


@pytest.mark.parametrize("quantity, n_unread, total", [("as per drawing", 1, 0.0), (None, 1, 0.0), ("2,5", 0, 87.5)])
def test_a_priced_line_with_no_readable_quantity_is_counted(monkeypatch, quantity, n_unread, total):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2)])
    priced, summary = _price([{"description": "demolition of walls", "quantity": quantity, "unit": "m2"}])
    assert (summary["no_quantity"], summary["grand_total"]) == (n_unread, total)
    assert priced[0]["rate"] == 35.0


# ---- rate catalogue: words shared by two groups, whole words, hire basis ----

_CAT = catalogue.UnifiedCatalog()


def _shared_words():
    """Every keyword that two groups hold: read from the table, not listed."""
    held = {}
    for g in catalogue.DEFAULT_MATERIALS + catalogue.DEFAULT_EQUIPMENT:
        for kw in g.keywords:
            held.setdefault(kw.strip().lower(), set()).add(g.name)
    return sorted((kw, sorted(names)) for kw, names in held.items() if len(names) > 1)


@pytest.mark.parametrize("word, groups", _shared_words())
def test_a_word_two_groups_hold_prices_neither(word, groups):
    found = _CAT.lookup(word)
    assert set(groups) <= {found.matched_group, *found.also_named}
    assert found.confidence == "low"
    out = _CAT.estimate_cost(word, 10)
    assert (out["rate"], out["total"]) == (None, None)
    assert set(groups) <= set(out["candidates"])
    assert all(g in out["note"] for g in groups)


@pytest.mark.parametrize("text, group, rate", [
    ("bitumen road car park", "asphalt_paving", 220),
    ("sprinkler and smoke detector", "fire_detection_alarm", 450),
])
def test_a_fuller_name_chooses_the_group(text, group, rate):
    out = _CAT.estimate_cost(text, 3)
    assert (out["group"], out["rate"], out["total"]) == (group, rate, rate * 3)
    assert _CAT.lookup(text).also_named == ()


@pytest.mark.parametrize("text, keyword, said", [
    ("waterproofing", "roofing", False),
    ("roofing works", "roofing", True),
    ("floor tiles", "tile", True),
    ("plastering to walls", "plaster", True),
    ("spipework", "pipe", False),
])
def test_catalogue_words_are_whole_words(text, keyword, said):
    assert _CAT._says(text, keyword) is said


@pytest.mark.parametrize("keyword, text", [(" Zed Clamp", "zed clamps"), ("Yoke ", "a yoke")])
def test_add_group_reads_its_keywords_like_the_built_in_ones(keyword, text):
    cat = catalogue.UnifiedCatalog(materials=[catalogue.MaterialGroup("own", [keyword], "nr", 1, 2, 3)])
    assert cat.lookup(text).matched_group == "own"
    fresh = catalogue.UnifiedCatalog()
    fresh.add_group(catalogue.MaterialGroup("added", [keyword], "nr", 1, 2, 3))
    assert fresh.lookup(text).matched_group == "added"
    scores, matched, _ = fresh._score_groups(text)
    assert scores["material:added"] >= 2
    assert fresh._words_named(matched["material:added"]) == {keyword.strip().lower()}


@pytest.mark.parametrize("text", ["transformer", "switchgear", "distribution board"])
def test_electrical_plant_is_not_priced_as_generator_hire(text):
    found = _CAT.lookup(text)
    assert found is None or found.matched_group != "generator"
    assert not _CAT.estimate_cost(text, 2)["total"]


@pytest.mark.parametrize("group", catalogue.DEFAULT_MATERIALS + catalogue.DEFAULT_LABOUR + catalogue.DEFAULT_EQUIPMENT,
                         ids=lambda g: g.name)
def test_every_keyword_is_written_in_one_script(group):
    assert [k for k in group.keywords if not all(ord(c) < 0x250 for c in k)] == []


@pytest.mark.parametrize("text, period, rate", [
    ("hydraulic excavator", "month", 12000), ("hydraulic excavator", "day", 800), ("dump truck", "week", 2500)])
def test_an_equipment_estimate_says_its_period_and_that_no_operator_is_in_it(text, period, rate):
    out = _CAT.estimate_cost(text, 2, period=period)
    assert (out["unit"], out["rate"], out["total"]) == (period, rate, rate * 2)
    assert "without an operator" in out["basis"]
    assert "%" not in (catalogue.EquipmentGroup.__doc__ or "")
    assert _CAT.lookup(text).unit == "day / week / month"


@pytest.mark.parametrize("text, wrong", [
    ("hydraulic excavator", {"period": "year"}), ("cement plaster", {"spec_level": "luxury"})])
def test_an_unknown_tier_is_refused(text, wrong):
    with pytest.raises(ValueError, match=str(next(iter(wrong.values())))):
        _CAT.estimate_cost(text, 2, **wrong)


@pytest.mark.parametrize("text, said", [
    ("scaffolding", "per m2 of scaffold"), ("chilled beam", "m2 of served area"),
    ("urinal", "m2 of built area"), ("dishwasher", "m2 of kitchen")])
def test_an_estimate_says_what_its_rate_is_measured_on(text, said):
    assert said in _CAT.estimate_cost(text, 5)["basis"]


@pytest.mark.parametrize("mark, said", [("m2_sa", "served area"), ("m2_ba", "built area")])
def test_a_unit_mark_means_what_the_rate_card_says_for_the_same_figures(mark, said):
    group = next(g for g in catalogue.DEFAULT_MATERIALS if g.unit == mark)
    cells = [r for held in boq_pricing._CARD["cards"].values() for rows in held.values() for r in rows
             if (r["p25"], r["median"], r["p75"]) == (group.rate_low, group.rate_mid, group.rate_high)]
    assert cells
    assert all(said in c["source"] for c in cells)
    assert said in group.basis


@pytest.mark.parametrize("not_a_group", ["excavator", 7])
def test_add_group_refuses_what_is_not_a_group(not_a_group):
    with pytest.raises(TypeError, match="Unknown group type"):
        catalogue.UnifiedCatalog().add_group(not_a_group)


@pytest.mark.parametrize("mark", sorted(
    {g.unit for g in catalogue.DEFAULT_MATERIALS if "_" in g.unit}))
def test_the_knowledge_note_explains_every_marked_unit(mark):
    note = catalogue.to_knowledge_markdown()
    assert f"- {mark}: " in note
    assert "- scaffolding system: " in note
    assert "without an operator" in note


@pytest.mark.parametrize("unit, kind", [
    ("lm", "linear"), ("sqm", "area"), ("mc", "volume"), ("tonne", "mass"), ("nos", "count"), ("item", "lump"),
    ("months", None)])
def test_unit_class_reads_any_spelling(unit, kind):
    assert boq_pricing._unit_class(unit) == kind


# ---- one reader for written figures -----------------------------------------

_WRITTEN = [
    ("1,234.50", 1234.5), ("1.250,00", 1250.0), ("2,5", 2.5), ("0,125", 0.125), ("8,5", 8.5), ("12,75", 12.75), ("48.300,25", 48300.25), ("48,300.25", 48300.25),
    ("12,34,567.00", 1234567.0), ("1000,000.50", 1000000.5), ("1.234.567", 1234567.0), ("1234.375", 1234.375),
    ("(1,200.00)", -1200.0), ("-3,5", -3.5), ("1 200", 1200.0), ("AED 1,200.00", 1200.0),
    ("1,200.00 SAR", 1200.0), ("$ 75.25", 75.25), ("1.5e3", 1500.0), (" 40 ", 40.0), (7, 7.0),
]
_UNREADABLE = ["Lot", "Provisional Sum", "1,2,3", "1.2.3", "1,234.5.6", "12-14", "nan", "inf", "", "1e999"]


@pytest.mark.parametrize("text, number", _WRITTEN)
def test_a_written_figure_is_one_number_in_every_reader(text, number):
    assert written_number.read_number(text) == number
    assert helpers._safe_float(text) == number
    assert boq_processor._to_float(text) == number
    assert boq_validation._to_float(text) == number
    assert boq_pricing._num(text) == number
    assert procurement._coerce_boq_number(text) == number


@pytest.mark.parametrize("text", _UNREADABLE)
def test_what_is_not_one_number_is_never_a_zero(text):
    assert written_number.read_number(text) is None
    assert helpers._safe_float(text, None) is None
    assert boq_validation._to_float(text) is None
    assert boq_pricing._num(text) is None
    assert procurement._coerce_boq_number(text) is None


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_no_finite_number_is_none(value):
    assert written_number.read_number(value) is None
    assert helpers._safe_float(value, 3.0) == 3.0
    assert helpers._parse_money_str(value) is None


@pytest.mark.parametrize("text, mark, grouped", [
    ("1,234", ",", True), ("12,34,567", ",", True), ("0,500", ",", False), ("1234,567", ",", False),
    ("1.234.567", ".", True), ("12,5", ",", False)])
def test_groups_thousands(text, mark, grouped):
    assert written_number._groups_thousands(text, mark) is grouped


@pytest.mark.parametrize("text, amount", [
    ("1,5", 1.5), ("1.200.500", 1200500.0), ("0.500", 0.5), ("1234.567", 1234.567), ("SAR 1.250,00 only", 1250.0),
    ("Rs.500.50", 500.5), (123.125, 123.125), (0.375, 0.375), ("1.234.567", 1234567.0)])
def test_a_money_string_keeps_its_size(text, amount):
    assert helpers._parse_money_str(text) == amount


@pytest.mark.parametrize("text, number", [("10%", 10.0), ("2,5 %", 2.5)])
def test_a_percentage_reads_as_its_figure(text, number):
    assert helpers._safe_float(text) == number


@pytest.mark.parametrize("text, number, unit", [
    ("2,5 m", 2.5, "m"), ("1,500.00 per m", 1500, "m"), ("1,500 per m", None, None), ("1.250,00 kg", 1250.0, "kg"), ("40", 40, None)])
def test_a_measure_keeps_its_number_and_unit(text, number, unit):
    assert procurement._coerce_measure(text) == (number, unit)


@pytest.mark.parametrize("cell, number", [("40 m2", 40.0), ("2,5 m3", 2.5), ("1,200.0 nos.", 1200.0), ("1,200 nos.", None)])
def test_a_unit_after_a_quantity_is_not_part_of_it(cell, number):
    assert boq_pricing._num(cell) == number


# ---- bill columns: each column answers one field ----------------------------

_BLOCK = boq_processor.BOQProcessorBlock()


@pytest.mark.parametrize("headers, fields", [
    (["Item No.", "Description", "U/M", "Qty", "Cost/Unit", "Amount"],
     {"description": "Description", "unit": "U/M", "quantity": "Qty", "rate": "Cost/Unit", "total": "Amount"}),
    (["Item No.", "Description", "Cost/Unit"], {"description": "Description", "rate": "Cost/Unit"}),
    (["Ref Number", "Description", "Unit Rate SAR", "Unit"],
     {"description": "Description", "rate": "Unit Rate SAR", "unit": "Unit"}),
    (["Description", "No.", "Rate per unit"], {"description": "Description", "quantity": "No.", "rate": "Rate per unit"}),
    (["Item Description Text", "No. of units", "Total value"],
     {"description": "Item Description Text", "quantity": "No. of units", "total": "Total value"}),
    (["Item No.", "Particulars", "Qty"], {"description": "Item No.", "quantity": "Qty"}),
])
def test_each_column_answers_one_field(headers, fields):
    assert _BLOCK._resolve_columns(headers) == fields


@pytest.mark.parametrize("token, numbers", [
    ("item_no", True), ("drawing_number", True), ("item_no_ref", True), ("total_no", False), ("no", False), ("no_of_units", False), ("item_count", False)])
def test_numbers_its_rows(token, numbers):
    assert _BLOCK._numbers_its_rows(token) is numbers


def _bill(rows, **params):
    import pandas as pd

    return _BLOCK._process_dataframe(pd.DataFrame(rows, columns=["Description", "U/M", "Qty", "Cost/Unit", "Amount"]),
                                     params)


@pytest.mark.parametrize("qty, rate, amount, line", [
    ("2,5", "1.250,00", "", (2.5, 1250.0, 3125.0)),
    ("(1,200.00)", "2", "(2,400.00)", (-1200.0, 2.0, -2400.0)),
    ("10", "SAR 1,200.50", None, (10.0, 1200.5, 12005.0)),
])
def test_a_bill_cell_is_read_as_written(qty, rate, amount, line):
    item = _bill([["Concrete to walls", "m3", qty, rate, amount]])["line_items"][0]
    assert (item["quantity"], item["unit_cost"], item["total_cost"], item["unit"]) == (*line, "m3")


@pytest.mark.parametrize("cell, column, at", [("as agreed", "rate", 3), ("to follow", "total", 4)])
def test_an_unreadable_rate_or_amount_is_reported(cell, column, at):
    row = ["Concrete to walls", "m3", "3", "10", "30"]
    row[at] = cell
    out = _bill([row, ["Formwork", "m2", "2", "5", "10"]])
    assert out["unread_cells"] == [{"description": "Concrete to walls", "column": column, "raw_value": cell}]
    assert "1 rate or amount cell could not be read" in out["warnings"][0]
    assert out["item_count"] == 2


@pytest.mark.parametrize("qty, amount, said", [("0", "500", "500.00"), ("", "1,250.50", "1,250.50"), ("-", "9", "9.00")])
def test_a_row_left_out_for_its_quantity_is_counted_with_its_amount(qty, amount, said):
    out = _bill([["EARTHWORKS", None, None, None, None], ["Site hoarding", "sum", qty, "", amount],
                 ["Formwork", "m2", "2", "5", "10"]])
    assert (out["item_count"], out["total_cost"]) == (1, 10.0)
    assert [r["description"] for r in out["rows_left_out"]] == ["Site hoarding"]
    assert "1 row with a blank or zero quantity" in out["warnings"][0]
    assert said in out["warnings"][0]
    kept = _bill([["Site hoarding", "sum", qty, "", amount]], include_zero_qty=True)
    assert kept["item_count"] == 1
    assert "rows_left_out" not in kept


@pytest.mark.parametrize("cell, blank", [
    (None, True), ("", True), ("nan", True), (" - ", True), ("0", False), ("Lot", False)])
def test_is_blank(cell, blank):
    assert boq_processor._is_blank(cell) is blank
    if blank:
        assert boq_processor._to_float(cell) == 0.0


@pytest.mark.parametrize("cell", ["Lot", "as agreed"])
def test_a_cell_with_no_number_raises(cell):
    with pytest.raises(ValueError, match=cell):
        boq_processor._to_float(cell)


# ---- dates in figures: one order for one list, and the answer says which ----

@pytest.mark.parametrize("dates, month_first, example", [
    (["03/04/2027", "20/05/2027"], False, "03/04/2027"),
    (["03/04/2027", "04/13/2027"], True, "03/04/2027"),
    (["04-13-2027"], True, None),
    (["13/04/2027", "04/13/2027", "05/06/2027"], False, "05/06/2027"),
    (["2027-04-03", None, "07/07/2027"], False, None),
])
def test_numeric_date_order(dates, month_first, example):
    assert helpers.numeric_date_order(dates) == (month_first, example)


@pytest.mark.parametrize("text, month_first, iso", [
    ("03/04/2027", False, "2027-04-03"), ("03/04/2027", True, "2027-03-04"),
    ("03-04-2027", True, "2027-03-04"), ("20/05/2027", True, "2027-05-20"), ("2027-05-06", True, "2027-05-06")])
def test_safe_iso_date_reads_the_order_given(text, month_first, iso):
    assert helpers._safe_iso_date(text, month_first).strftime("%Y-%m-%d") == iso


@pytest.mark.parametrize("value", ["", None, "soon"])
def test_safe_iso_date_of_no_date_is_none(value):
    assert helpers._safe_iso_date(value) is None


@pytest.mark.parametrize("start, finish, months, order", [
    ("01/02/2027", "28/02/2027", ["2027-02"], "day"),
    ("01/02/2027", "01/31/2027", ["2027-01"], "month"),
])
def test_the_cash_flow_says_how_it_read_its_dates(start, finish, months, order):
    keys, placed, basis = construction_boq._value_by_month([{"start": start, "finish": finish}], 280.0)
    assert keys == months
    assert sum(placed) == pytest.approx(280.0)
    assert f"dates written like 01/02/2027 are read {order} first" in basis


@pytest.mark.parametrize("start, finish", [("2027-02-01", "2027-02-28"), ("15/02/2027", "20/02/2027")])
def test_dates_read_one_way_only_need_no_note(start, finish):
    assert "are read" not in construction_boq._value_by_month([{"start": start, "finish": finish}], 100.0)[2]


# ---- working days are not calendar days --------------------------------------

@pytest.mark.parametrize("a, b, equal", [
    ("Reply within 10 working days.", "Reply within 10 calendar days.", False),
    ("Reply within 5 to 7 working days.", "Reply within 6 calendar days.", False),
    ("Reply within 10 working days.", "Reply within 10 days.", True),
    ("Reply within 21 calendar days.", "Reply within 3 weeks.", True),
    ("Reply within 14 working days.", "Reply within 14 working days.", True),
])
def test_same_keeps_working_days_from_calendar_days(a, b, equal):
    (va,), (vb,) = conflicts.extract(a), conflicts.extract(b)
    assert conflicts.same(va, vb) is equal


@pytest.mark.parametrize("unit, basis", [("working days", "working"), ("calendar  day", "calendar"), ("days", ""), ("mm", "")])
def test_day_basis(unit, basis):
    assert conflicts._day_basis(unit) == basis


@pytest.mark.parametrize("n", [10, 21])
def test_two_documents_counting_different_days_are_a_conflict(n):
    rows = [{"doc_name": "Conditions.pdf", "page_or_section": "p. 1", "snippet": f"Submittal review period {n} working days."},
            {"doc_name": "Specification.pdf", "page_or_section": "p. 2", "snippet": f"Submittal review period {n} calendar days."}]
    found = conflicts.detect(f"The submittal review period is {n} working days.", rows)
    assert [v["value"] for v in found[0]["values"]] == [f"{n} working days", f"{n} calendar days"]


# ---- a strength class with a half is a figure, an item number is not ---------

@pytest.mark.parametrize("text, codes", [
    ("Blinding grade M12.5, 75 mm thick", []),
    ("Bedding mortar M2.5 and B7.5 blocks", []),
    ("Item D529.2 with M12.5 mortar", ["D529.2"]),
    ("A1.4 doors, A1.5 windows", ["A1.4", "A1.5"]),
    ("A.1.2.3 and 1.2.3", ["A.1.2.3", "1.2.3"]),
])
def test_ref_matches_leaves_a_half_class_a_figure(text, codes):
    assert [m.group(0) for m in boq_ref_codes._ref_matches(text)] == codes
    assert boq_ref_codes.find_ref_codes(text) == codes
    # Only the older engine strips codes: every code goes, as it did before.
    stripped = boq_ref_codes.strip_ref_codes(text)
    assert [m for m in boq_ref_codes.BOQ_REF_CODE_RE.finditer(stripped)] == []


@pytest.mark.parametrize("token, is_ref", [("M12.5", True), ("B7.5", True), ("M12.4", True), ("D529.5", True), ("4.5", False)])
def test_is_ref_code(token, is_ref):
    assert boq_ref_codes.is_ref_code(token) is is_ref


@pytest.mark.parametrize("a, b, equal", [("grade M12.5", "grade M12", False), ("grade M7.5", "grade M7.5", True)])
def test_a_grade_keeps_its_half_when_documents_are_compared(a, b, equal):
    (va,), (vb,) = conflicts.extract(f"Mortar {a}"), conflicts.extract(f"Mortar {b}")
    assert conflicts.same(va, vb) is equal


# ---- the priced workbook counts every priced line ----------------------------

def _endpoint(monkeypatch, tmp_path, doc, **req):
    monkeypatch.setattr(exports, "_check_owner", lambda project_id, user_id: {"name": "Invented"})
    monkeypatch.setattr(exports, "_require_document_in_project", lambda project_id, document_id, user_id: doc)
    body = exports.PriceBoqRequest(document_id="d1", asset_type="Invented", ingest=False, **req)
    return asyncio.run(exports.price_boq("p1", body, None, {"user_id": 1}))


@pytest.mark.parametrize("published, observed, unpriced", [(2, 1, 1), (1, 0, 3)])
def test_price_boq_says_how_many_lines_were_priced(monkeypatch, tmp_path, published, observed, unpriced):
    import openpyxl

    _card(monkeypatch, [("Demolition", "m2", 35.0, 2), ("Formwork", "m2", 60.0, 0, "a price book")])
    bill = tmp_path / "bill.csv"
    bill.write_text("Description,Unit,Qty\n" + "formwork to walls,m2,1\n" * published
                    + "demolition of walls,m2,1\n" * observed + "bored piles,m,1\n" * unpriced, encoding="utf-8")
    out = _endpoint(monkeypatch, tmp_path, {"file_path": str(bill)})
    cells = [str(c.value) for row in openpyxl.load_workbook(out.path).worksheets[0].iter_rows() for c in row]
    total = published + observed + unpriced
    said = f"Priced {published + observed}/{total} lines ({unpriced} flagged NO RATE)"
    assert [c for c in cells if said in c]


@pytest.mark.parametrize("doc", [{}, {"file_path": ""}])
def test_price_boq_of_a_document_with_no_file_is_not_found(monkeypatch, tmp_path, doc):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2)])
    with pytest.raises(exports.HTTPException) as refused:
        _endpoint(monkeypatch, tmp_path, doc)
    assert refused.value.status_code == 404


@pytest.mark.parametrize("value", [True, False])
def test_a_yes_or_no_cell_is_not_a_figure(value):
    assert procurement._coerce_boq_number(value) is None


@pytest.mark.parametrize("a, b", [("Budget USD 10.50.", "Length 10.5 m."), ("Mass 7 t.", "Length 7 m.")])
def test_figures_of_two_kinds_are_never_the_same(a, b):
    (va,), (vb,) = conflicts.extract(a), conflicts.extract(b)
    assert not conflicts.same(va, vb)


@pytest.mark.parametrize("text, said", [("Finish: brushed steel", "brushed steel"), ("Colour: signal red", "signal red")])
def test_a_labelled_phrase_is_still_a_value(text, said):
    assert [v.raw for v in conflicts.extract(text)] == [said]


@pytest.mark.parametrize("value, read", [(None, (None, None)), (12, (12, None)), (2.5, (2.5, None))])
def test_a_measure_that_is_not_text_has_no_unit(value, read):
    assert procurement._coerce_measure(value) == read


@pytest.mark.parametrize("activities", [[{"start": "soon", "finish": "later"}], [{"name": "Piling"}]])
def test_activities_with_no_dates_place_no_value(activities):
    assert construction_boq._value_by_month(activities, 100.0) == ([], [], "")


@pytest.mark.parametrize("amounts", [["500", "250"], ["12,5", "1"]])
def test_a_bill_with_no_quantity_column_keeps_its_rows_and_says_so(amounts):
    import pandas as pd

    out = _BLOCK._process_dataframe(pd.DataFrame({"Description": ["Hoarding", "Signs"], "Amount": amounts}), {})
    assert out["item_count"] == 2
    assert "No quantity column detected" in out["warnings"][0]


@pytest.mark.parametrize("cell, logged", [("Lot", True), ("as agreed", True), ("", False), (None, False)])
def test_an_unreadable_bill_cell_is_logged_and_a_blank_one_is_not(caplog, cell, logged):
    with caplog.at_level("WARNING", logger="app.core.boq_validation"):
        assert boq_validation._to_float(cell) is None
    assert bool(caplog.records) is logged


@pytest.mark.parametrize("value, logged", [(None, False), ("", False), ("soon", True)])
def test_a_missing_date_is_not_logged_as_a_bad_one(caplog, value, logged):
    with caplog.at_level("WARNING", logger="app.containers.construction.helpers"):
        assert helpers._safe_iso_date(value) is None
    assert bool(caplog.records) is logged


@pytest.mark.parametrize("value", [123.125, 500.375])
def test_a_value_that_is_a_number_is_never_read_as_grouped_text(value):
    assert written_number.read_number(value, point_groups=True) == value
    assert written_number.read_number(str(value), point_groups=True) == value * 1000


@pytest.mark.parametrize("text, two, number", [
    ("1.250", True, None), ("SAR 500.000", True, None), ("(12.375)", True, None), ("1,250", True, None),
    ("SAR 48,300", True, None), ("0.250", False, 0.25), ("1,234,567", False, 1234567.0),
    ("1250.000", False, 1250.0), ("12.5", False, 12.5), ("1.250,00", False, 1250.0)])
def test_reads_two_ways(text, two, number):
    assert written_number.reads_two_ways(text) is two
    for read in (written_number.read_number, helpers._parse_money_str, boq_validation._to_float, boq_pricing._num,
                 lambda t: helpers._safe_float(t, None), procurement._coerce_boq_number, construction_boq._stated_number):
        assert read(text) == number
    if two:
        with pytest.raises(ValueError):
            boq_processor._to_float(text)
    else:
        assert boq_processor._to_float(text) == number


@pytest.mark.parametrize("text, figure", [
    ("1.250 m3", "1.250"), ("SAR (1,200.00)", "1,200.00"), ("approx 2,5 t", "2,5"), ("12-14 m", None), ("Lot", None), (12.5, None)])
def test_one_figure(text, figure):
    assert written_number._one_figure(text) == figure


@pytest.mark.parametrize("values, groups, said", [
    (["12.375", "3,500", None], False, "the decimal mark, as the other figures given show. Rebar 12.375"),
    (["1.250 m3", "2,5"], True, "groups thousands"), (["12.375", "2"], None, "not read, because nothing else given shows")])
def test_lone_point_reading_names_each_figure_and_the_reading(values, groups, said):
    cells = [(f"Rebar {v}", v) for v in values]
    found, note = written_number.lone_point_reading(cells, groups)
    assert [f["as_written"] for f in found] == [values[0]]
    assert found[0]["read_as"] == {True: 1250.0, False: 12.375, None: None}[groups]
    assert note.startswith("1 figure written with one point")
    assert said in note
    assert written_number.lone_point_reading([("a", "12.5"), ("b", 3.125)], groups) == ([], "")


@pytest.mark.parametrize("text, decimal, grouped", [("1.250", 1.25, 1250.0), ("-12.375", -12.375, -12375.0)])
def test_the_document_settles_a_figure_that_reads_two_ways(text, decimal, grouped):
    assert written_number.point_use([text, "31.50"]) is False
    assert written_number.point_use([text, "2,5"]) is True
    assert written_number.point_use([text]) is None
    assert written_number.point_use([text, "31.50", "2,5"]) is None
    assert written_number.read_number(text, point_groups=False) == decimal
    assert written_number.read_number(text, point_groups=True) == grouped


@pytest.mark.parametrize("text, bare, negative", [
    ("SAR (1,200.00)", "1,200.00", True), ("(8,450.50)", "8,450.50", True), ("1,200.00-", "1,200.00", True),
    ("-SAR 500", "500", True), ("AED 120", "120", False), ("+7", "7", False)])
def test_bare_takes_marks_and_sign_off(text, bare, negative):
    assert written_number._bare(text) == (bare, negative)
    assert (written_number.read_number(text) < 0) is negative
    assert (boq_processor._to_float(text) < 0) is negative


@pytest.mark.parametrize("text, number", [
    ("1,200 AED/m3", None), ("1,200.00 AED/m3", 1200.0), ("SAR 1,200.00 per m3", 1200.0), ("45.00/m2", 45.0), ("AED1,250.50/nr", 1250.5),
    ("(8,450.50)", -8450.5), ("(8,450.50) credit", -8450.5), ("less (1,200.00) AED/m2", -1200.0), ("1,200/-", None), ("1,200.00/-", 1200.0), ("Rs500", 500.0), ("Rs.500.50", 500.5), ("2.5 million", 2.5e6),
    ("USD 1.2M", 1.2), ("40 cu m", 40.0), ("40 sq m", 40.0), ("15 lin m", 15.0), ("3 lump sum", 3.0),
    ("approx 40", 40.0), ("Qty 40", 40.0), ("-500 AED/m3", -500.0), ("40 m2 (approx)", 40.0), (12.5, 12.5)])
def test_the_one_figure_in_words_is_read(text, number):
    assert helpers._parse_money_str(text) == number
    if not str(text).startswith("Rs"):
        assert written_number.figure_in_words(text) == number
        assert boq_pricing._num(text) == number


@pytest.mark.parametrize("text", ["12-14 m", "10 x 3", "40x60 mm", "3/4", "VO-001", "2 nos 40 mm valves", "as drawn", "USD 1.2K"])
def test_words_with_no_one_figure_are_unread(text):
    assert written_number.figure_in_words(text) is None
    assert boq_pricing._num(text) is None


@pytest.mark.parametrize("text, amount, rate", [
    ("USD 1.2M", 1.2e6, 1.2), ("SAR 45 M", 45e6, 45.0), ("AED 3K", 3000.0, None), ("2.5k", 2500.0, None), ("USD 2B", 2e9, None),
    ("USD 1.2m", None, 1.2), ("2.5 million", 2.5e6, 2.5e6), ("SAR 45/M", 45.0, 45.0)])
def test_a_letter_is_a_scale_for_an_amount_only(text, amount, rate):
    assert helpers._parse_money_str(text, amount=True) == amount
    assert helpers._parse_money_str(text) == rate


@pytest.mark.parametrize("rest, amount, scale", [("M", True, 1e6), ("M", False, 1.0), (" k", True, 1e3), (" K", False, None),
                                                 (" million", False, 1e6), (" m3", True, 1.0), ("", True, 1.0)])
def test_scale(rest, amount, scale):
    assert written_number._scale(rest, amount) == scale


@pytest.mark.parametrize("value, amount, said", [
    ("USD 1.2M", True, "is read as 1200000: with M as its scale"), ("SAR 45 M", False, "is read as 45: the M is the metre"),
    ("USD 45", True, ""), (45.0, True, ""), ("as agreed", True, "")])
def test_scale_reading(value, amount, said):
    out = written_number.scale_reading("amount", value, amount=amount)
    assert (said in out) if said else out == ""


@pytest.mark.parametrize("text, held", [("less (1,200.00) AED/m2", "1,200.00"), ("40 cu m", "40"), ("12-14 m", None)])
def test_figure_among_words(text, held):
    found = written_number._figure_among_words(text)
    assert (found and found[1].group(3)) == held


@pytest.mark.parametrize("given, read, unit", [
    ({"quantity": "2,5"}, 2.5, ""), ("40 cu m", 40.0, "cu m"), ("1.250", None, ""), ("1.25", 1.25, ""), (0, 0.0, ""), (None, None, ""),
    ({"unit": "m3"}, None, "m3"), ("as drawn", None, ""), ({"quantity": "5 t", "unit": "kg"}, 5000.0, "kg"),
    ({"quantity": "40 m2", "unit": "m3"}, None, "m3")])
def test_stated_quantity(given, read, unit):
    number, stated, why = helpers._stated_quantity(given)
    assert (number, stated) == (read, unit)
    assert bool(why) is (read is None)
    if not isinstance(given, dict) and read is not None and not unit:
        assert helpers._stated_quantity(given, None, "kg")[1] == "kg"
    if isinstance(given, str) and written_number.reads_two_ways(given):
        assert (helpers._stated_quantity(given, True)[0], helpers._stated_quantity(given, False)[0]) == (1250.0, 1.25)


@pytest.mark.parametrize("quantities, groups, names", [
    ({"rebar": "12.375", "paint": {"quantity": 5}}, None, ["rebar quantity"]),
    ({"rebar": {"quantity": "1.250"}, "paint": "2,5"}, True, ["rebar quantity"]), ({"rebar": 12.375}, None, [])])
def test_quantity_points(quantities, groups, names):
    point_groups, found, note = helpers._quantity_points(quantities)
    assert (point_groups, [f["cell"] for f in found], bool(note)) == (groups, names, bool(names))


@pytest.mark.parametrize("quantities, total, said", [
    ({"rebar_t": "12.375", "paint_m2": "1.0"}, 12387.0, "rebar_t quantity '12.375' is 12.375"),
    ({"rebar_kg": "1.250", "paint_m2": "2,5"}, 1280.0, "rebar_kg quantity '1.250' is 1250")])
def test_an_estimate_reads_a_lone_point_and_says_how(quantities, total, said):
    out = _estimate(quantities)
    assert out["summary"]["subtotal"] == total
    assert said in out["note"]
    assert len(out["lone_point_cells"]) == 1


@pytest.mark.parametrize("quantity, total", [("2,5", 375.0), ("40 cu m", 6000.0)])
@pytest.mark.parametrize("unread", ["12-14", "as drawn"])
def test_an_estimate_names_a_quantity_it_cannot_read(quantity, total, unread):
    out = _estimate({"concrete": {"quantity": quantity, "unit": "m3"}, "paint": {"quantity": unread, "unit": "m2"}})
    assert out["summary"]["subtotal"] == total
    assert out["unpriced_items"] == ["paint"]
    assert repr(unread) in out["line_items"][1]["note"]


def _container():
    container = ConstructionContainer()
    container._resolve_block = lambda name: boq_processor.BOQProcessorBlock()
    return container


@pytest.mark.parametrize("read, kg", [("2,5", 4.75), ("100", 190.0)])
@pytest.mark.parametrize("unread", ["12-14", "tbc"])
def test_carbon_names_a_quantity_it_cannot_read(read, kg, unread):
    out = asyncio.run(_container().carbon_footprint_calculator({"quantities": {"concrete_m3": unread, "rebar_kg": read}}, {}))
    assert (out["total_embodied_carbon_kg"], out["unread_quantities"], out["partial"]) == (kg, ["concrete_m3"], True)
    alone = asyncio.run(_container().carbon_footprint_calculator({"quantities": {"concrete_m3": unread}}, {}))
    assert alone["status"] == "error"
    assert repr(unread) in alone["error"]


@pytest.mark.parametrize("quantities, kg, said", [
    ({"rebar_t": "12.375", "steel_kg": "0.0"}, 23512.5, "rebar_t quantity '12.375' is 12.375"),
    ({"rebar_kg": "1.250", "steel_kg": "2.500,00"}, 8125.0, "rebar_kg quantity '1.250' is 1250")])
def test_carbon_says_how_it_read_a_lone_point(quantities, kg, said):
    out = asyncio.run(_container().carbon_footprint_calculator({"quantities": quantities}, {}))
    assert said in out["note"]
    assert out["total_embodied_carbon_kg"] == kg


@pytest.mark.parametrize("text", [
    "rebar 1200 kg and steel 2500 kg", "carbon of 1,200 kg of rebar and 2,500 kg structural steel", ""])
def test_carbon_reads_no_mass_out_of_the_prose(text):
    out = asyncio.run(_container().generate_carbon_report({"message": text}, {}))
    assert out["status"] == "error"
    assert "give the quantity of each material" in out["error"]


@pytest.mark.parametrize("quantities, kg, note", [
    ({"rebar_kg": "5 t"}, 9500.0, None), ({"rebar_kg": {"quantity": 5, "unit": "t"}}, 9500.0, None),
    ({"rebar": "5 t"}, 9500.0, None), ({"Rebar": {"quantity": 5000, "unit": "kg"}}, 9500.0, None),
    ({"rebar_ton": 5}, 9500.0, None), ({"concrete": "m3 12"}, 3000.0, None), ({"concrete_m3": "40 cu yd"}, 7645.55, None),
    ({"rebar": "5 t", "concrete_m3": "40 m2"}, 9500.0, "the quantity is in m2 and the unit stated is m3"),
    ({"rebar": "5 t", "concrete": 40}, 9500.0, "no unit is stated; the factor held is per m3"),
    ({"rebar": "5 t", "marble_m3": 4}, 9500.0, "no embodied-carbon factor held")])
def test_carbon_takes_each_quantity_in_the_unit_it_states(quantities, kg, note):
    out = asyncio.run(_container().generate_carbon_report({"quantities": quantities}, {}))
    assert out["total_embodied_carbon_kg"] == kg
    assert note is None or note in out["breakdown"][1]["note"]
    assert out["partial"] is (note is not None)


# ---- variation lines: a credit is taken off, an unread line is named ---------

def _variation(**data):
    return asyncio.run(_container().variation_order_manager(data, {}))


@pytest.mark.parametrize("amount, kind, net", [
    ("(8,450.50)", "OMIT", -8450.5), ("1,200.00-", "OMIT", -1200.0), ("-300", "OMIT", -300.0), ("SAR 1,200.00", "ADD", 1200.0)])
def test_a_credit_is_taken_off(amount, kind, net):
    out = _variation(description="Paving to area B", amount=amount)
    assert (out["lines"][0]["kind"], out["net"]) == (kind, net)


@pytest.mark.parametrize("quantity, rate, net", [("10", "1,200.00 AED/m3", 12000.0), ("2,5 m2", "45.00/m2", 112.5), ("10", "SAR 45 M", 450.0)])
def test_a_variation_rate_with_a_unit_keeps_its_size(quantity, rate, net):
    lines = [{"description": "Walls", "quantity": quantity, "rate": rate},
             {"description": "Kerbs", "quantity": "12-14", "rate": "3"}]
    out = _variation(variation_data={"description": "Extra works", "lines": lines})
    assert out["net"] == net
    assert ["Kerbs" in n["line"] for n in out["lines_not_priced"]] == [True]
    assert "1 line(s) are not in the net amount" in out["warning"]
    assert ("the M is the metre" in str(out.get("reading_notes"))) is rate.endswith("M")


@pytest.mark.parametrize("lines, net, said", [
    ([{"description": "Bars", "quantity": "12.375", "rate": "100.00"}], 1237.5, "Bars quantity '12.375' is 12.375"),
    ([{"description": "Bars", "quantity": "1.250", "rate": "2,5"}], 3125.0, "Bars quantity '1.250' is 1250"),
    ([{"description": "Lifts", "amount": "USD 1.2M"}], 1.2e6, "'USD 1.2M' is read as 1200000: with M as its scale")])
def test_a_variation_says_how_it_read_its_figures(lines, net, said):
    out = _variation(variation_data={"description": "Extra works", "lines": lines})
    assert out["net"] == net
    assert said in " ".join(out["reading_notes"])
    assert construction_boq._vo_reading_notes([("a quantity", "4"), ("a rate", 5)]) == {}


@pytest.mark.parametrize("amount, net, said", [("USD 2.5M", 2.5e6, "is read as 2500000"), ("USD 4.1M", 4.1e6, "is read as 4100000")])
def test_a_variation_amount_says_how_it_was_read(amount, net, said):
    out = _variation(description="Paving", amount=amount)
    assert out["net"] == net
    assert said in " ".join(out["reading_notes"])


@pytest.mark.parametrize("line, amount", [
    ({"amount": "1.2M"}, 1.2e6), ({"quantity": "2", "rate": "45 M"}, 90.0), ({"quantity": "2", "rate": "4 K"}, None),
    ("a note", None)])
def test_vo_line_amount(line, amount):
    assert construction_boq._vo_line_amount(line) == amount


@pytest.mark.parametrize("amount", ["USD 1.2m", "to follow"])
def test_an_unread_amount_is_asked_for(amount):
    out = _variation(description="Paving", amount=amount, variation_data="none")
    assert out["status"] == "error"
    assert repr(amount) in out["error"]


@pytest.mark.parametrize("rate, priced, left", [("1.2.3", 0, 1), ("180", 1, 0), ("12.37", 1, 0), ("12.375", 0, 1)])
def test_an_asked_line_that_cannot_be_read_is_kept_as_written(rate, priced, left):
    unread, cells = [], []
    lines = construction_boq._parse_vo_priced_lines(f"ADD: cable 20 m @ AED {rate}/m", unread, cells)
    assert (len(lines), len(unread)) == (priced, left)
    assert cells == ([("cable quantity", "20"), ("cable rate", rate)] if priced else [])
    assert construction_boq._parse_vo_priced_lines(None) == []


# ---- the bill: columns, rows, pages ------------------------------------------

@pytest.mark.parametrize("headers, fields", [
    (["Item", "Description", "Unit", "Total Qty", "Unit Price", "Total Price"],
     {"description": "Description", "unit": "Unit", "quantity": "Total Qty", "rate": "Unit Price", "total": "Total Price"}),
    (["Description", "Unit", "Bill Quantity", "Bill Rate", "Bill Amount"],
     {"description": "Description", "unit": "Unit", "quantity": "Bill Quantity", "rate": "Bill Rate", "total": "Bill Amount"}),
    (["Description", "Quantity No.", "Package Rate"],
     {"description": "Description", "quantity": "Quantity No.", "rate": "Package Rate"}),
    (["Description", "Total No.", "Price", "Price Total"],
     {"description": "Description", "quantity": "Total No.", "rate": "Price", "total": "Price Total"}),
    (["No.", "Description", "Unit", "Estimated Quantity", "Rate"],
     {"description": "Description", "unit": "Unit", "quantity": "Estimated Quantity", "rate": "Rate"}),
    (["Tender Qty", "No", "Description", "Cost per m2"],
     {"description": "Description", "quantity": "Tender Qty", "rate": "Cost per m2"}),
    (["Description", "Qty Unit", "Qty", "SAR/m3", "Cost Code"],
     {"description": "Description", "unit": "Qty Unit", "quantity": "Qty", "rate": "SAR/m3"}),
    (["Work Package", "Work Item", "Item Qty", "Item Total"],
     {"section": "Work Package", "description": "Work Item", "quantity": "Item Qty", "total": "Item Total"}),
])
def test_a_measured_field_keeps_its_column(headers, fields):
    assert _BLOCK._resolve_columns(headers) == fields
    assert {f: names[0] for f, names in _BLOCK._columns_by_field(headers).items()} == fields


@pytest.mark.parametrize("token, field", [
    ("total_qty", "quantity"), ("bill_rate", "rate"), ("total_price", "total"), ("bill_description", "description"),
    ("item_category", "section"), ("qty", "quantity"), ("remarks", None)])
def test_field_of(token, field):
    hit = _BLOCK._field_of(token)
    assert (hit and hit[0]) == field


@pytest.mark.parametrize("word, money", [("sar", True), ("$", True), ("cost", False), ("rate", False)])
def test_is_money(word, money):
    assert _BLOCK._is_money(word) is money


def _frame(headers, *rows):
    import pandas as pd

    return _BLOCK._process_dataframe(pd.DataFrame(rows, columns=headers), {})


@pytest.mark.parametrize("headers, rows, total, said", [
    (["Description", "Qty", "Material Rate", "Labour Rate"], [["a", "10", "500", "60"]], 5000.0,
     "'Material Rate' was read; not read: 'Labour Rate'"),
    (["Description", "Labour Rate", "Material Rate", "Qty"], [["a", "60", "500", "10"]], 600.0,
     "'Labour Rate' was read; not read: 'Material Rate'"),
    (["Description", "Original Qty", "Revised Qty", "Rate"], [["a", "10", "14", "500"]], 5000.0,
     "'Original Qty' was read; not read: 'Revised Qty'"),
])
def test_the_leftmost_of_two_equal_columns_is_read_and_the_other_named(headers, rows, total, said):
    out = _frame(headers, *rows)
    assert out["total_cost"] == total
    assert [w for w in out["warnings"] if said in w]


@pytest.mark.parametrize("headers, warned", [(["Description", "Qty"], True), (["Description", "Qty", "Bill Rate"], False)])
def test_a_bill_with_no_rate_column_says_so(headers, warned):
    out = _frame(headers, ["a", "4", "5"][:len(headers)])
    assert any("No rate column" in w for w in out.get("warnings", [])) is warned


@pytest.mark.parametrize("rows, quantities, total, said", [
    (["Rebar T12,t,12.375,3500.00", "Rebar T16,t,8.125,3500.00"], [12.375, 8.125], 71750.0,
     ["2 figures", "decimal mark", "Rebar T12 quantity '12.375' is 12.375", "Rebar T16 quantity '8.125' is 8.125"]),
    (["Walls,m3,1.250,31.50", "Slab,m3,3,2"], [1.25, 3.0], 45.38, ["1 figure", "Walls quantity '1.250' is 1.25"]),
    (["Rebar,t,12.375,\"3,500.00\""], [12.375], 43312.5, ["decimal mark"]),
    (["Walls,m3,1.250,\"2,5\""], [1250.0], 3125.0, ["groups thousands", "'1.250' is 1250"]),
    (["Walls,m3,1.250,\"1.250,00\""], [1250.0], 1562500.0, ["groups thousands"])])
def test_a_lone_point_in_a_bill_is_read_and_named_once(tmp_path, rows, quantities, total, said):
    bill = tmp_path / "bill.csv"
    bill.write_text("\n".join(["Description,Unit,Qty,Rate", *rows]) + "\n", encoding="utf-8")
    out = _BLOCK._parse_csv_sync(str(bill), {})
    assert ([i["quantity"] for i in out["line_items"]], out["total_cost"]) == (quantities, total)
    assert "skipped_items" not in out
    (note,) = [w for w in out["warnings"] if "one point" in w]
    assert [s for s in said if s not in note] == []
    assert len(out["lone_point_cells"]) == int(said[0].split()[0]) if said[0][0].isdigit() else True


@pytest.mark.parametrize("unit, left", [("m", 1), ("nr", 1), ("", 0)])
def test_an_unpriced_row_with_a_unit_and_no_quantity_is_no_heading(unit, left):
    out = _frame(["Description", "Unit", "Qty", "Rate"], ["Kerb", unit, "", ""], ["Walls", "m3", "2", "5"])
    assert len(out.get("rows_left_out", [])) == left


_PDF_HEADER = ["Item", "Description", "Unit", "Qty", "Rate", "Amount"]
_PDF_ROWS = [["1", "Excavation item", "m3", "120", "25", "3,000"], ["2", "Kerb", "m", "80", "30", "2,400"],
             ["3", "Paint", "m2", "10", "12", "120"]]


class _Pages:
    """A stand-in PDF: each page is a list of tables."""

    def __init__(self, pages):
        self.pages = [self._Page(tables) for tables in pages]

    class _Page:
        def __init__(self, tables):
            self.tables = tables

        def extract_tables(self):
            return self.tables

        def close(self):
            """Nothing to release."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _pdf(monkeypatch, *pages):
    pdfplumber = pytest.importorskip("pdfplumber")
    monkeypatch.setattr(pdfplumber, "open", lambda path: _Pages(pages))
    return _BLOCK._parse_pdf_pages("bill.pdf", {}, float("inf"))


@pytest.mark.parametrize("pages, count, total", [
    ([[[_PDF_HEADER, _PDF_ROWS[0]]], [[_PDF_ROWS[1], _PDF_ROWS[2]]]], 3, 5520.0),
    ([[[_PDF_HEADER, _PDF_ROWS[0]]], [[_PDF_ROWS[1]]]], 2, 5400.0),
    ([[[_PDF_HEADER, _PDF_ROWS[0]]], [[_PDF_HEADER, _PDF_ROWS[1]]]], 2, 5400.0),
    ([[[_PDF_HEADER, _PDF_ROWS[0]], [["Description", "Amount"], ["All", "3,000"]]], [[_PDF_ROWS[1]]]], 2, 5400.0),
])
def test_a_page_without_the_header_keeps_its_first_row(monkeypatch, pages, count, total):
    out = _pdf(monkeypatch, *pages)
    assert (out["item_count"], out["total_cost"]) == (count, total)


@pytest.mark.parametrize("later, rows", [
    ([["Bill No.", "Summary", "Pages", "Lines", "Weight %", "Amount"], ["1", "Substructure", "12", "56", "55", "3,000"],
      ["2", "External works", "8", "44", "45", "2,400"]], 3),
    ([["No", "Plant", "Make", "Year", "Hours", "Cost"], ["1", "Excavator", "X", "2019", "40", "800"]], 2),
    ([["1", "2", "3", "4", "5", "6"]], 1),
    ([["1", "Substructure", "12", "56", "", "3,000"]], 1),
    ([["9", "Walls", "m2", "2", "5", "99"], ["10", "Slab", "m2", "2", "5", "10"]], 2)])
def test_a_later_table_that_is_not_the_bill_is_named_with_its_page_and_rows(monkeypatch, later, rows):
    out = _pdf(monkeypatch, [[_PDF_HEADER, *_PDF_ROWS[:2]]], [[_PDF_ROWS[2]]], [later])
    assert (out["item_count"], out["total_cost"]) == (3, 5520.0)
    assert [(t["page"], t["rows"]) for t in out["tables_not_read"]] == [(3, rows)]
    assert f"1 table in this PDF not read as lines of the bill: page 3, {rows} row" in out["warnings"][-1]


@pytest.mark.parametrize("row, reads", [
    (["4", "Kerb", "m", "2", "5", "10"], True), (["4", "Kerb", "", "2", "", ""], True), (["4", "Kerb", "", "", "", ""], False),
    (["4", "Kerb", "8", "2", "5", "10"], False), (["4", "Kerb", "m", "two", "5", "10"], False),
    (["4", "Kerb", "m", "2", "5", "11"], False), (["4", "5", "m", "2", "5", "10"], False),
    (["4", "Rebar", "metric tonne", "12.375", "3,500", "43,312.50"], True)])
def test_reads_as_bill_row(row, reads):
    assert _BLOCK._reads_as_bill_row(_PDF_HEADER, _PDF_ROWS[:2], row) is reads


@pytest.mark.parametrize("figures, counts", [
    ([1.0, 2.0, 3.0], True), ([1.0, None, 2.0, 1.0, 2.0], True), ([1.0], True), ([1.0, 1.0], False), ([120.0, 80.0], False),
    ([2.0, 3.0], False), ([], False)])
def test_numbers_rows_reads_figures(figures, counts):
    assert bool(boq_processor._row_numbers([f for f in figures if f is not None])) is counts


@pytest.mark.parametrize("cells, numbers", [
    (["A", "1", "2", "Bill B", "1"], [(1,), (2,), (1,)]), (["1.1", "1.2", "2.1"], [(1, 1), (1, 2), (2, 1)]), (["1", "2 m"], []),
    (["12", "7", "9"], []), (["as drawn"], [])])
def test_row_numbers(cells, numbers):
    assert boq_processor._row_numbers(cells) == numbers


_TWO = [("120", "25"), ("80", "30")]


@pytest.mark.parametrize("headers, row, total, said", [
    (["No.", "Description", "Nos", "Rate"], lambda n, q, r: [n, "a", q, r], 5400.0, "'Nos' as the quantity"),
    (["No", "Description", "Unit", "Area", "Rate"], lambda n, q, r: [n, "a", "m2", q, r], 5400.0, "'Area' as the quantity"),
    (["Description", "Volume (m3)", "Rate", "No."], lambda n, q, r: ["a", q, r, n], 5400.0, "'Volume (m3)' as the quantity"),
    (["No.", "Drawing No", "Cost Code", "Description", "Nos", "Rate"], lambda n, q, r: [n, "77", "501", "a", q, r], 5400.0,
     "'Nos' as the quantity"),
    (["No.", "Description", "Length", "Width", "Rate"], lambda n, q, r: [n, "a", q, "7", r], 0.0,
     "any of 'Length', 'Width' may hold the quantity"),
    (["No.", "Description", "Remarks", "Rate"], lambda n, q, r: [n, "a", "as drawn", r], 0.0, "no other column holds quantities"),
])
def test_a_bare_no_column_is_the_item_number_when_another_holds_the_quantity(headers, row, total, said):
    out = _frame(headers, *[row(str(n), q, r) for n, (q, r) in enumerate(_TWO, 1)])
    assert out["total_cost"] == total
    assert [w for w in out["warnings"] if said in w]
    assert ("quantity" in out["columns_detected"]) is bool(total)


@pytest.mark.parametrize("numbers, rates, amounts, total", [
    (["4", "6"], ["25", "30"], None, 280.0), (["1", "2"], ["25", "30"], ["25", "60"], 85.0)])
def test_a_bare_no_column_that_counts_things_is_the_quantity(numbers, rates, amounts, total):
    rows = list(zip(["doors", "windows"], numbers, rates, amounts or ["", ""]))
    out = _frame(["Description", "No.", "Rate", "Amount"], *rows)
    assert (out["total_cost"], out["columns_detected"]["quantity"]) == (total, "No.")
    fields, said = _BLOCK._bill_columns(["Description", "No.", "Rate", "Amount"], [list(r) for r in rows])
    assert (fields["quantity"], said) == (["No."], "")


@pytest.mark.parametrize("header", ["Total Cost per m2", "Total per m2", "Amount per m"])
def test_money_per_a_unit_is_a_rate(header):
    out = _frame(["Description", "Unit", "Qty", header], ["a", "m2", "120", "25"], ["b", "m2", "80", "30"])
    assert (out["total_cost"], out["columns_detected"]["rate"]) == (5400.0, header)


@pytest.mark.parametrize("rows, said, total", [
    ([{"description": "Bars", "qty": "12.375", "unit": "t", "rate": "100.00"}], "Bars qty '12.375' is 12.375", 1237.5),
    ([{"description": "Bars", "qty": "1.250", "unit": "kg", "rate": "2,5"}], "Bars qty '1.250' is 1250", 3125.0)])
def test_a_procurement_list_says_how_it_read_its_figures(rows, said, total):
    assert [name for name, _ in procurement._figure_cells(rows[0])] == ["Bars qty", "Bars rate"]
    payload = {"boq": list(rows)}
    assert said in procurement._normalise_boq_lists(payload)[0]
    assert procurement._normalise_boq_lists("none") == []
    out = asyncio.run(_container().procurement_list_generator({"boq": rows}, {}))
    assert out["total_procurement_cost"] == total
    assert said in out["reading_notes"][0]
    read, note = procurement.normalise_boq_rows([*rows, "a note"])
    assert (read[1], bool(note)) == ("a note", True)


@pytest.mark.parametrize("quantities, read", [({"bars": "12.375", "paint": "2.5"}, 12.375), ({"bars": "1.250", "paint": "2,5"}, 1250), ({"bars": "1,250"}, "not given")])
def test_a_procurement_list_from_quantities_says_how_it_read_them(quantities, read):
    out = asyncio.run(_container().procurement_list_generator({"quantities": quantities}, {}))
    assert [i["quantity"] for i in out["procurement_list"] if i["item"] == "bars"] == [read]
    assert "bars quantity" in out["reading_notes"][0]


@pytest.mark.parametrize("unit", ["", None])
def test_an_estimate_from_bill_lines_guesses_no_unit(unit):
    out = asyncio.run(_estimator().estimate_costs({"boq": [
        {"description": "Concrete", "quantity": 4, "unit": unit}, {"description": "Paint", "quantity": 10, "unit": "m2"}]}, {}))
    assert (out["unpriced_items"], out["summary"]["subtotal"]) == (["Concrete"], 120.0)
    assert "no unit is stated" in out["line_items"][0]["note"]


def _estimator():
    container = ConstructionContainer()
    container._get_historical_benchmark_block = lambda: HistoricalBenchmarkBlock()
    return container


@pytest.mark.parametrize("cells, header", [
    (_PDF_HEADER, True), (["Description", "Qty"], True), (_PDF_ROWS[0], False), (["Item name", "Unit", "3", "4"], False),
    (["Description", "Unit", "Qty", "1.15"], True)])
def test_is_header(cells, header):
    import pandas as pd

    assert _BLOCK._is_header(cells) is header
    title = ["Bill of works"] + [""] * (len(cells) - 1)
    assert _BLOCK._detect_header_row(pd.DataFrame([title, cells])) == (1 if header else 0)


@pytest.mark.parametrize("amount, shown", [("4500", 4500.0), ("1,250.50", 1250.5)])
def test_pricing_a_bill_file_says_what_the_reader_left_out(tmp_path, amount, shown):
    bill = tmp_path / "bill.csv"
    bill.write_text(f'Description,Unit,Qty,Rate,Amount\nExcavation,m3,120,,\nKerb,m,,,"{amount}"\nWalls,m3,Lot,,\n'
                    "Backfill,m3,2,as quoted,\n", encoding="utf-8")
    out = asyncio.run(_container().benchmark_lookup({}, {"file_path": str(bill), "asset_type": "Buildings/Towers",
                                                         "currency": "AED"}))
    assert out["summary"]["total"] == 2
    assert [(r["description"], r["amount"]) for r in out["rows_left_out"]] == [("Kerb", shown)]
    assert [r["description"] for r in out["skipped_items"]] == ["Walls"]
    assert [r["raw_value"] for r in out["unread_cells"]] == ["as quoted"]
    assert len(out["warnings"]) == 3


@pytest.mark.parametrize("quantities, unread, total", [(["40 cu m", "12-14"], 1, 1240.0), (["as drawn", "tbc", "2"], 2, 62.0)])
def test_pricing_bill_lines_names_each_unread_quantity(quantities, unread, total):
    lines = [{"description": "Excavation", "unit": "m3", "quantity": q} for q in quantities]
    out = asyncio.run(_container().benchmark_lookup({}, {"line_items": [*lines, "a loose note"],
                                                         "asset_type": "Buildings/Towers", "currency": "AED"}))
    assert (out["summary"]["no_quantity"], out["summary"]["grand_total"]) == (unread, total)
    assert [p["qty"] for p in out["priced_items"] if "quantity_as_written" in p] == [None] * unread
    assert "a loose note" in out["warnings"][0]
    assert f"{unread} line(s) hold no quantity" in out["warnings"][1]


@pytest.mark.parametrize("quantity, unit, total, said", [
    ("12.38", "m3", 383.78, None), ("12.375", "m3", 0.0, "quantity '12.375' is 12.375 or 12375"), (40, "", 0.0, "1 line(s) state no unit and are not priced")])
def test_pricing_bill_lines_says_what_it_read_and_what_it_left(quantity, unit, total, said):
    out = asyncio.run(_container().benchmark_lookup({}, {
        "line_items": [{"description": "Excavation", "unit": unit, "quantity": quantity}],
        "asset_type": "Buildings/Towers", "currency": "AED"}))
    assert out["summary"]["grand_total"] == total
    assert said is None or [w for w in out["warnings"] if said in w]


@pytest.mark.parametrize("parsed, no_quantity, no_unit, said", [
    ({"warnings": ["1 row left out"]}, 2, 0, ["1 row left out", "2 lines hold no readable quantity"]),
    ({}, 0, 3, ["3 lines state no unit and are not priced"]), ({}, 0, 0, [])])
def test_bill_reading_notes(parsed, no_quantity, no_unit, said):
    notes = exports._bill_reading_notes(parsed, {"no_quantity": no_quantity, "no_unit": no_unit})
    assert [n.startswith(s) for n, s in zip(notes, said)] == [True] * len(said)
    assert len(notes) == len(said)


@pytest.mark.parametrize("name, cell", [("quantity", "Lot"), ("rate", "as quoted"), ("amount", "12-14")])
def test_the_bill_check_flags_a_cell_it_cannot_read(name, cell):
    row = {"description": "Walls", "quantity": "2", "rate": "5", "amount": "10", name: cell}
    report = boq_validation.validate_boq([row, "not a row"])
    said = [f.description for f in report.flags if f.kind == "input_unparseable"]
    assert said == [f"Row 1 (Walls): the {name} {cell!r} could not be read as one number", "Row 2: not a dict (str)"]


@pytest.mark.parametrize("quantity, rate, amount", [("12.375", "3500", "43,312.50"), ("1.250", "2,5", "3.125,00")])
def test_the_bill_check_reads_a_lone_point_and_says_so(quantity, rate, amount):
    report = boq_validation.validate_boq([{"description": "Rebar", "quantity": quantity, "rate": rate, "amount": amount}])
    assert [(f.kind, f.severity) for f in report.flags] == [("lone_point", "info")]
    assert report.summary["lone_point_cells"][0]["cell"] == "Row 1 quantity"


@pytest.mark.parametrize("line", [
    "Concrete in-situ kerb", "Excavation in trenches for ducts", "Backfill around chambers", "In-situ concrete kerb",
    "Excavation, laying and backfilling of uPVC pipes"])
def test_a_bill_line_with_no_unit_keeps_it_as_not_stated(line):
    out = _frame(["Description", "Unit", "Qty", "Rate"], [line, "", "40", "5"], [line, "m", "2", "5"])
    first, second = out["line_items"]
    assert (first["unit"], first["unit_source"], first["quantity"], first["total_cost"]) == ("", "not stated", 40.0, 200.0)
    assert (second["unit"], second["unit_source"]) == ("m", "parsed")
    assert out["lines_with_no_unit"] == 1
    assert [w for w in out["warnings"] if w.startswith("1 line with no unit stated")]


@pytest.mark.parametrize("description", ["Concrete in-situ kerb", "Excavation in trenches for ducts"])
def test_a_bill_file_with_a_blank_unit_is_not_priced_at_a_rate_with_one(tmp_path, description):
    bill = tmp_path / "bill.csv"
    bill.write_text(f"Description,Unit,Qty\n{description},,40\nExcavation,m3,2\n", encoding="utf-8")
    out = asyncio.run(_container().benchmark_lookup({}, {"file_path": str(bill), "asset_type": "Buildings/Towers",
                                                         "currency": "AED"}))
    assert [(p["unit"], p["rate_source"][:7]) for p in out["priced_items"]] == [("?", "NO RATE"), ("m3", "exact (")]
    assert (out["summary"]["no_unit"], out["summary"]["grand_total"]) == (1, 62.0)
    assert "1 line(s) state no unit and are not priced" in out["warnings"][-1]


@pytest.mark.parametrize("written, name", [
    ("cubic metre", "m3"), ("Cubic Meters", "m3"), ("square metres", "m2"), ("sq. m", "m2"), ("linear metre", "m"),
    ("running meters", "m"), ("month", "months"), ("kilograms", "kg"), ("kilometre", "km"), ("mm", "mm"),
    ("metric tonne", "t"), ("Metric Ton", "t"), ("cubic yard", "yd3"), ("square feet", "ft2"), ("pounds", "lb"),
    ("per m3", "m3"), ("/m3", "m3"), ("Per Sq. M.", "m2"), ("per cent", "%")])
def test_a_unit_written_out_is_the_same_unit(written, name):
    assert boq_units.canon_unit(written) == name
    assert boq_units.canon_unit(name) == name
    assert boq_units.is_unit(written)
    assert boq_pricing.norm_unit(written) == name


@pytest.mark.parametrize("not_a_unit", ["12", "8", "Lines", "", None, "100 kg"])
def test_what_the_table_does_not_hold_is_no_unit(not_a_unit):
    assert not boq_units.is_unit(not_a_unit)


@pytest.mark.parametrize("written, key", [("Per Sq. M", "sqm"), ("/ m\u00b2", "m2"), ("percent", "percent"), (None, "")])
def test_unit_key(written, key):
    assert boq_units.unit_key(written) == key
    assert boq_units._unit_table()["cubicyards"] == "yd3"


@pytest.mark.parametrize("item, unit, base", [
    ("rebar", "metric tonne", 1000.0), ("rebar", "metric ton", 1000.0), ("concrete", "cubic yard", 150 * 0.764554857984),
    ("formwork", "square feet", 35 * 0.09290304), ("rebar", "pounds", 0.45359237), ("excavation", "/m3", 15.0),
    ("excavation", "per m3", 15.0)])
def test_a_spelled_unit_prices_like_its_mark(item, unit, base):
    assert _lookup(item=item, unit=unit)["rates"]["base"] == pytest.approx(base, rel=1e-8)


@pytest.mark.parametrize("unit", ["ton", "Tons", "per ton"])
def test_a_bare_ton_is_never_converted(unit):
    assert boq_pricing.norm_unit(unit) == "ton"
    assert "per ton" in _lookup(item="rebar", unit=unit)["error"].lower()


@pytest.mark.parametrize("text, plain", [
    ("Concrete, C30/37", "concrete c30 37"), ("Ready-Mix_(Concrete);", "ready mix concrete"), (None, "")])
def test_plain_name(text, plain):
    assert boq_units.plain_name(text) == plain == _normalize(text)


@pytest.mark.parametrize("name, unit, base", [
    ("Concrete, C30/37", "m3", 150.0), ("Concrete; grade 30: in foundations", "m3", 150.0), ("Excavation, bulk", "m3", 15.0),
    ("Rebar, B500B", "kg", 1.0), ("Tiles: ceramic", "m2", 60.0), ("Formwork; plywood", "m2", 35.0),
    ("(Structural) steel, sections", "kg", 2.5), ("Steel (kg)", "kg", 1.0)])
def test_punctuation_is_no_part_of_a_name(name, unit, base):
    assert _lookup(item=name, unit=unit)["rates"]["base"] == base
    assert _estimate({name: {"quantity": 100, "unit": unit}})["summary"]["subtotal"] == base * 100


@pytest.mark.parametrize("text, group", [
    ("Plaster; internal", "screed_plaster"), ("Tiles: ceramic", "tiles_ceramic"), ("excavator, hydraulic", "excavator"),
    ("Ready-Mix, concrete", "concrete_cast_in_situ")])
def test_punctuation_is_no_part_of_a_catalogue_word(text, group):
    assert _CAT.estimate_cost(text, 1)["group"] == group


@pytest.mark.parametrize("name, row", [("repainting", "paint"), ("concretework", "concrete"), ("replastering", "plaster")])
def test_a_row_inside_a_longer_word_is_offered_not_priced(name, row):
    out = _lookup(item=name)
    assert out["status"] == "error"
    assert row in out["near_rows"]
    assert f"'{row}' per" in out["error"]


# ---- benchmark: word forms, the work named, names that say two rows ----------

@pytest.mark.parametrize("project_type, factor", [
    ("Data Centre", 1.15), ("datacentre", 1.15), ("data centres", 1.15), ("health care", 1.20), ("Solar Plants", 0.95)])
def test_a_project_type_is_read_in_either_spelling(project_type, factor):
    assert _project_factor(project_type) == (factor, True)
    out = _estimate({"concrete_m3": 100}, project_type=project_type)
    assert out["summary"]["subtotal"] == pytest.approx(15000 * factor)
    assert "no project-type factor" not in out["note"]


@pytest.mark.parametrize("project_type", ["airport", "stadium"])
def test_an_estimate_says_no_project_factor_was_applied(project_type):
    out = _estimate({"concrete_m3": 100, "paint_m2": 10}, project_type=project_type)
    assert out["line_items"][0]["project_type_factor"] == 1.0
    assert out["note"].count(f"'{project_type}' is not a project type the benchmark holds") == 1


@pytest.mark.parametrize("a, b", [("centre", "center"), ("excavate", "excavation"), ("tiled", "tiles"), ("painted", "paint"),
                                  ("structure", "structural"), ("reinforcement", "reinforcing"), ("quarries", "quarry")])
def test_stem_is_one_for_every_form_of_a_word(a, b):
    assert hb._stem(a) == hb._stem(b)


@pytest.mark.parametrize("words, read", [
    (["plasterwork"], ["plaster"]), (["cement", "paintworks"], ["cement", "paint"]), (["steelwork"], ["steelwork"]),
    (["structural", "steelwork"], ["structural", "steel"]), (["blockwork"], ["blockwork"])])
def test_trade_words(words, read):
    assert hb._trade_words(words) == read


@pytest.mark.parametrize("words, key, at", [(["steel", "door", "steel"], ["steel"], [0, 2]), (["paint"], ["steel"], [])])
def test_runs(words, key, at):
    assert hb._runs(words, key) == at


@pytest.mark.parametrize("name, unit, base", [
    ("concrete block wall", None, 45.0), ("block walls", "m2", 45.0), ("steel formwork", None, 35.0),
    ("concrete tiles", None, 60.0), ("formwork to concrete slab", None, 35.0), ("painting to concrete walls", None, 12.0),
    ("supply of concrete", None, 150.0), ("plasterwork", "m2", 18.0), ("cement plasterwork to walls", "m2", 18.0),
    ("paintwork", "m2", 12.0), ("plastered wall", "m2", 18.0), ("emulsion painted walls", "m2", 12.0),
    ("structural steelwork", "t", 2500.0), ("steel purlins", "t", 2500.0), ("steel structure", "t", 2500.0),
    ("steel bars", "t", 1000.0), ("steel reinforcement", "kg", 1.0), ("steel", "t", 1000.0),
    ("concrete", "cubic metre", 150.0), ("formwork", "square metres", 35.0), ("rebar", "MT", 1000.0), ("rebar", "mt", 1000.0)])
def test_a_common_bill_name_finds_its_row(name, unit, base):
    out = _lookup(item=name, unit=unit)
    assert out["status"] == "success", out.get("error")
    assert out["rates"]["base"] == base


@pytest.mark.parametrize("name, unit, said", [
    ("steel beams", "t", "'structural steel' per kg"), ("universal steel columns", "t", "'structural steel' per kg"),
    ("formwork to concrete slab", "m3", "a rate per m3 cannot be worked"),
    ("rebar", "ton", "a rate per ton cannot be worked"), ("structural steel", "Tons", "a rate per Tons cannot be worked"),
    ("concrete kerb", "m", "a rate per m cannot be worked"), ("concrete blocks", "m2", "a rate per m2 cannot be worked"),
    ("mild steel", "kg", "'reinforcing steel' per kg")])
def test_a_name_that_does_not_say_the_row_is_asked_about(name, unit, said):
    out = _lookup(item=name, unit=unit)
    assert out["status"] == "error"
    assert said in out["error"]


@pytest.mark.parametrize("row, words, rows", [
    ("steel", ["steel"], ["steel"]), ("steel", ["steel", "bars"], ["steel"]), ("steel", ["steel", "purlins"], ["structural steel"]),
    ("steel", ["steel", "beams"], ["reinforcing steel", "structural steel"]), ("paint", ["oil", "paint"], ["paint"])])
def test_named_apart(row, words, rows):
    assert hb._named_apart(row, words) == rows


# ---- working time, and labels beside strengths --------------------------------

@pytest.mark.parametrize("a, b, equal", [
    ("within 14 working days", "within 2 weeks", False), ("30 working days", "1 month", False),
    ("21 business days", "21 calendar days", False), ("14 work days", "14 working days", True),
    ("10 Working Days", "10 Calendar Days", False), ("14 (fourteen) working days", "14 calendar days", False),
    ("fourteen (14) working days", "14 (fourteen) days", True), ("3 Weeks", "21 calendar days", True),
    ("1 year", "12 months", True)])
def test_working_time_is_not_calendar_time(a, b, equal):
    (va,), (vb,) = conflicts.extract(a), conflicts.extract(b)
    assert (va.kind, vb.kind) == ("time", "time")
    assert ")" not in va.raw.replace("(fourteen)", "")
    assert conflicts.same(va, vb) is equal


@pytest.mark.parametrize("text, codes", [
    ("mortar M12.5 for item M1.2", ["M1.2"]), ("item B2.5 excavation 40 m3", ["B2.5"]), ("E10.5 kerb", ["E10.5"]),
    ("A2.5, A3.5 and A4.5", ["A2.5", "A3.5", "A4.5"]), ("items B2.5 and B3.5 concrete", ["B2.5", "B3.5"]),
    ("M12.5 mortar bedding", ["M12.5"]), ("Bed in M12.5 mortar", []), ("Set in M7.5 and M12.5 mortars", []),
    ("B2.5 Concrete in foundations 40 m3", ["B2.5"]), ("E10.5 Concrete kerb", ["E10.5"]), ("D3.5 Plaster to walls", ["D3.5"]),
    ("C4.5, C5.5 Blockwork 200 mm", ["C4.5", "C5.5"]), ("Concrete kerb E10.5", ["E10.5"]),
    ("A1.5 Excavation 20 m3\nA2.5 Concrete 30 m3", ["A1.5", "A2.5"]), ("1 | B2.5 Concrete | 40", ["B2.5"]),
    ("B2.5\tConcrete", ["B2.5"]), ("grades M7.5, M12.5 and M17.5", []),
    ("Concrete to footings M22.5, 10 m3", []), ("75 mm M12.5 blinding", []),
    ("B2.5 | Concrete | m3\nB3.5 | Kerb", ["B2.5", "B3.5"]), ("See E10.5; concrete by others", ["E10.5"])])
def test_the_words_beside_a_code_say_label_or_strength(text, codes):
    assert boq_ref_codes.find_ref_codes(text) == codes
    for m in boq_ref_codes.BOQ_REF_CODE_RE.finditer(text):
        if boq_ref_codes._HALF_CLASS_RE.fullmatch(m.group(0)):
            assert boq_ref_codes._is_strength(text, m, set()) is (m.group(0) not in codes)


# ---- rate catalogue: a near match is shown, never priced ----------------------

@pytest.mark.parametrize("text, rate", [("plastered walls", 85), ("painted walls", 65), ("tiled floor", 250)])
def test_the_ed_form_of_a_catalogue_word_is_that_word(text, rate):
    assert _CAT.estimate_cost(text, 1)["rate"] == rate


@pytest.mark.parametrize("text, group", [("glazed", "glazing_windows"), ("masonry", "bricklayer")])
def test_one_near_group_shows_its_rates_unconfirmed(text, group):
    out = _CAT.estimate_cost(text, 2)
    assert (out["rate"], out["total"], out["near_match"]["group"]) == (None, None, group)
    assert out["near_match"]["low"] <= out["near_match"]["mid"] <= out["near_match"]["high"]
    assert "not confirmed" in out["note"]
    assert _CAT.estimate_cost("zzz qqq", 2)["group"] == "UNKNOWN"


# ---- the same comma in a score, a measurement and a quantity in a text --------

@pytest.mark.parametrize("cell, read", [("82,5", 82.5), ("7,25", 7.25), ("1,200", None), ("1,200.0", 1200.0), ("90", 90.0), (True, None),
                                        (None, None), ("good", None)])
def test_a_score_keeps_its_decimal_comma(cell, read):
    assert tender_formulas._score_number(cell) == read


@pytest.mark.parametrize("cell, mm", [("2,5", 2.5), ("1,200.0", 1200.0), ({"value": "0,75", "unit": "m"}, 750.0)])
def test_a_measurement_keeps_its_decimal_comma(cell, mm):
    assert [m["mm"] for m in construction_documents._measurements(cell)] == [mm]
    assert construction_documents._measurements(["as shown", {"value": "3", "unit": "furlong"}]) == []


@pytest.mark.parametrize("text, hint, quantities", [
    ("Concrete works 2,5 m3", "auto", {"concrete_m3": {"quantity": 2.5, "unit": "m3"}}),
    ("Formwork 1,200.50 m2", "report", {"formwork_m2": {"quantity": 1200.5, "unit": "m2"}})])
def test_a_quantity_in_a_text_keeps_its_decimal_comma(text, hint, quantities):
    out = asyncio.run(_container()._analyse_text_only(text, hint))
    assert (out["quantities"], out["doc_type"]) == (quantities, "report")


@pytest.mark.parametrize("row, said", [
    ("Kerb,m,,4500", "their own printed amounts add up to 4,500.00"), ("Kerb,m,Lot,", "could not be read as one number")])
def test_the_priced_workbook_says_what_the_reader_left_out(monkeypatch, tmp_path, row, said):
    import openpyxl

    _card(monkeypatch, [("Demolition", "m2", 35.0, 2)])
    bill = tmp_path / "bill.csv"
    bill.write_text(f"Description,Unit,Qty,Amount\ndemolition of walls,m2,2,\n{row}\n", encoding="utf-8")
    out = _endpoint(monkeypatch, tmp_path, {"file_path": str(bill)})
    cells = [str(c.value) for line in openpyxl.load_workbook(out.path).worksheets[0].iter_rows() for c in line]
    assert [c for c in cells if said in c and "Priced 1/1 lines" in c]


@pytest.mark.parametrize("lines, quantities", [
    ([("Concrete kerb", "", 40.0), ("Tiles", "m2", 12.0)], {"concrete_kerb": (40.0, ""), "tiles": (12.0, "m2")}),
    ([("Rebar T12", "t", 12.375), ("Paint", None, 3.0)], {"rebar_t12": (12.375, "t"), "paint": (3.0, "")})])
def test_a_document_read_as_a_bill_keeps_a_blank_unit_blank(monkeypatch, lines, quantities):
    from app.blocks import BLOCK_REGISTRY

    class _Reader:
        async def execute(self, input_data, params):
            return {"status": "success", "item_count": len(lines),
                    "line_items": [{"description": d, "unit": u, "quantity": q} for d, u, q in lines]}

    monkeypatch.setitem(BLOCK_REGISTRY, "boq_processor", _Reader)
    out = asyncio.run(ConstructionContainer()._process_office_document("bill.xlsx", "xlsx"))
    assert (out["doc_type"], out["boq_summary"]["item_count"]) == ("bom", 2)
    assert {k: (q["quantity"], q["unit"]) for k, q in out["quantities"].items()} == quantities


@pytest.mark.parametrize("name, unit, base", [("Allow for concrete", "m3", 150.0), ("Works to tiles", "m2", 60.0)])
def test_a_row_named_only_after_the_object_word_is_found(name, unit, base):
    assert _match_item(name)
    assert _lookup(item=name, unit=unit)["rates"]["base"] == base


@pytest.mark.parametrize("value, read", [(True, None), (None, None), ("8%", 8), ("8,5%", 8.5), ("1,200.00", 1200), ("1,200", None)])
def test_stated_number(value, read):
    number = construction_boq._stated_number(value)
    assert (number, type(number)) == (read, type(read))


@pytest.mark.parametrize("volume, total", [(10, 1500.0), (4, 600.0)])
def test_an_estimate_from_measurements_keeps_its_units(volume, total):
    out = asyncio.run(_estimator().estimate_costs({"measurements": {"concrete_slab": {"value": volume, "unit": "m3"}}}, {}))
    lines = {line["item"]: line for line in out["line_items"]}
    assert (lines["Concrete Works"]["unit"], lines["Concrete Works"]["total"]) == ("m3", total)


@pytest.mark.parametrize("row, quantity, unit", [
    ({"item": "Kerb", "qty": "40 m"}, 40, "m"), ({"item": "Bars", "qty": "12.37 t", "unit": ""}, 12.37, "t"),
    ({"item": "Kerb", "qty": "40 m", "unit": "nr"}, None, "nr"), ({"item": "Kerb", "qty": "40"}, 40, None),
    ({"item": "Panels", "qty": "40 panels", "unit": "nr"}, 40, "nr"), ({"item": "Slab", "qty": "40 cu m"}, 40, "cu m"),
    ({"item": "Bars", "qty": "5 t", "unit": "kg"}, 5000, "kg"), ({"item": "Bars", "qty": "5 t", "rate": "3.5 per kg"}, 5000, "kg"),
    ({"item": "Bars", "qty": 5000, "unit": "kg", "rate": "3,500.00 per t"}, 5, "t")])
def test_a_unit_written_with_the_quantity_is_the_unit_of_a_blank_one(row, quantity, unit):
    (read,), _ = procurement.normalise_boq_rows([row])
    assert (read["quantity"], read.get("unit") or None) == (quantity, unit)
    assert ("the quantity is in m and the unit stated is nr" in read.get("quantity_note", "")) is (quantity is None)
    out = asyncio.run(_container().procurement_list_generator({"boq": [{"unit_price": 2, **row}]}, {}))
    assert isinstance(out["total_procurement_cost"], (int, float)) is (quantity is not None)


@pytest.mark.parametrize("pages", [[[[_PDF_HEADER, _PDF_ROWS[0]]]], [[], [[_PDF_HEADER, _PDF_ROWS[1]]]]])
def test_a_pdf_read_past_its_time_stops(monkeypatch, pages):
    monkeypatch.setattr(pytest.importorskip("pdfplumber"), "open", lambda path: _Pages(pages))
    with pytest.raises(boq_processor._ParseBudgetExceeded, match="stopped at page 1"):
        _BLOCK._parse_pdf_pages("bill.pdf", {}, float("-inf"))
    assert _BLOCK._parse_pdf_pages("bill.pdf", {}, float("inf"))["item_count"] == 1


# ---- a bare "No.": the count, or the number of the row ------------------------

_COUNTED = [("12", "1200"), ("7", "900"), ("9", "1500")]


@pytest.mark.parametrize("headers, row, unread", [
    (["S.No", "Description", "Unit", "No.", "Width mm", "Rate"], lambda i, n, x: [str(i), "Aluminium windows", "nr", n, x, ""], "Width mm"),
    (["S.No", "Description", "Unit", "No.", "Drawing", "Rate"], lambda i, n, x: [str(i), "Aluminium windows", "nr", n, "101", ""], "Drawing"),
    (["S.No", "Description", "Unit", "No.", "Floor", "Rate"], lambda i, n, x: [str(i), "Aluminium windows", "nr", n, str(i + 2), ""], "Floor"),
    (["Ref", "Description", "No.", "Weight (kg)", "Unit"], lambda i, n, x: [f"D{i}", "Aluminium windows", n, x, "nr"], "Weight (kg)"),
    (["Description", "Page", "No.", "Unit"], lambda i, n, x: ["Aluminium windows", "4", n, "nr"], "Page")])
def test_a_no_column_that_does_not_number_the_rows_is_the_count(headers, row, unread, tmp_path):
    bill = tmp_path / "windows.csv"
    rows = [row(i, n, x) for i, (n, x) in enumerate(_COUNTED, 1)]
    bill.write_text("\n".join(",".join(r) for r in [headers, *rows]) + "\n", encoding="utf-8")
    out = asyncio.run(_container().benchmark_lookup({}, {"file_path": str(bill), "asset_type": "Buildings/Towers",
                                                         "currency": "AED"}))
    assert ([p["qty"] for p in out["priced_items"]], out["summary"]["grand_total"]) == ([12.0, 7.0, 9.0], 84000.0)
    # Nothing else numbers the rows of the last one: what was not read is said.
    assert bool([w for w in out.get("warnings", []) if f"Not read as one: '{unread}'" in w]) is (headers[0] == "Description")


@pytest.mark.parametrize("item, counts, total", [(["1", "2", "3"], ["10", "5", "4"], 12700.0),
                                                 (["1.1", "1.2", "2.1"], ["1", "2", "3"], 4700.0)])
def test_no_is_the_count_when_another_column_numbers_the_rows(item, counts, total):
    rows = [[i, "door", n, w, r] for i, n, w, r in zip(item, counts, ["35", "40", "45"], ["500", "900", "800"])]
    out = _frame(["Item", "Description", "No.", "Weight (kg)", "Rate"], *rows)
    assert (out["total_cost"], out["columns_detected"]["quantity"]) == (total, "No.")


@pytest.mark.parametrize("numbers, more, quantities, said", [
    (["1.1", "1.2", "2.1"], None, [0.0] * 3, "no other column holds quantities"),
    (["1", "2", "1"], None, [0.0] * 3, "no other column holds quantities"),
    (["1.1", "1.2", "2.1"], ("Tonnage", ["10", "20", "30"]), [10.0, 20.0, 30.0], "'Tonnage' as the quantity"),
    (["1", "2", "1"], ("Tonnage", ["10", "20", "30"]), [10.0, 20.0, 30.0], "'Tonnage' as the quantity"),
    (["A1", "A2", "A3"], ("Tonnage", ["10", "20", "30"]), [10.0, 20.0, 30.0], "'Tonnage' as the quantity"),
    (["A", "1", "2"], ("Tonnage", ["", "20", "30"]), [20.0, 30.0], "'Tonnage' as the quantity"),
    (["1", "2", "4"], ("Tonnage", ["10", "20", "30"]), [1.0, 2.0, 4.0], "Not read as one: 'Tonnage'"),
    (["1", "2", "3"], ("Width mm", ["1200", "900", "1500"]), [0.0] * 3, "no other column holds quantities")])
def test_a_no_column_that_alone_numbers_the_rows_is_the_item_number(numbers, more, quantities, said):
    name, cells = more or ("Remarks", ["as drawn"] * 3)
    out = _frame(["No.", "Description", "Unit", name, "Rate"],
                 *[[n, "work", "t", c, "100"] for n, c in zip(numbers, cells)])
    assert [i["quantity"] for i in out["line_items"]] == quantities
    assert [w for w in out["warnings"] if said in w]


@pytest.mark.parametrize("header, unit", [("Width mm", "mm"), ("Weight (kg)", "kg"), ("Area", ""), ("Nos", ""), ("Net sq m", "sq m")])
def test_header_unit(header, unit):
    assert boq_processor._header_unit(header) == unit


@pytest.mark.parametrize("cell, parts", [
    ("3", (3,)), (3.0, (3,)), ("1.2", (1, 2)), ("(4)", (4,)), ("4b", (4, 2)), ("2.", (2,)), ("12 m", ()), ("A1", ())])
def test_item_number(cell, parts):
    assert boq_processor._item_number(cell) == parts


@pytest.mark.parametrize("a, b, after", [
    ((2,), (3,), True), ((1, 4), (2, 1), True), ((2,), (2, 1), True), ((1, 2), (1, 3), True), ((3,), (1,), False),
    ((3,), (5,), False), ((), (1,), False), ((1, 2), (2,), True)])
def test_follows(a, b, after):
    assert boq_processor._follows(a, b) is after


# ---- a later PDF table with no header -------------------------------------------

_HELD = [["1", "Excavation", "m3", "10", "10", "100"], ["2", "Filling", "m3", "10", "20", "200"], ["", "ROOFS", "", "", "", ""],
         ["3", "Tiles", "m2", "10", "30", "300"], ["4", "Paint", "m2", "10", "45", "450"]]


@pytest.mark.parametrize("held, later", [
    (_HELD, [["1", "All works", "sum", "1", "1,050", "1,050"]]),
    (_HELD, [["1", "Ground", "sum", "1", "300", "300"], ["2", "Roofs", "sum", "1", "750", "750"], ["", "Total", "", "", "", "1,050"]]),
    (_HELD, [["1", "Ground", "sum", "1", "300", "300"], ["2", "Preliminaries", "sum", "1", "999", "999"]]),
    (_HELD, [["", "Ground", "sum", "1", "300", "300"], ["", "Roofs", "", "", "", "750"]]),
    ([_HELD[0], _HELD[1], _HELD[3], _HELD[4]], [["1", "To slab", "sum", "1", "600", "600"], ["2", "Finishes", "sum", "1", "450", "450"]]),
    (_HELD[:1], [["1", "Substructure", "sum", "1", "100", "100"]]),
    (_HELD, [["1", "Crane", "nr", "1", "", ""], ["2", "Mixer", "nr", "2", "", ""]])])
def test_a_later_table_of_totals_or_of_other_things_is_named_not_added(monkeypatch, held, later):
    out = _pdf(monkeypatch, [[_PDF_HEADER, *held]], [later])
    assert out["total_cost"] == sum(float(r[5] or 0) for r in held)
    assert [(t["page"], t["rows"]) for t in out["tables_not_read"]] == [(2, len(later))]
    assert "tables_read_without_header" not in out


@pytest.mark.parametrize("held, later, total", [
    (_HELD, [["5", "Doors", "nr", "10", "30", "300"]], 1350.0),
    (_HELD, [["1", "Kerb", "m", "10", "7", "70"], ["2", "Pipe", "m", "10", "8", "80"]], 1200.0),
    (_HELD, [["1", "Lorry", "trip", "40", "25", "1,000"], ["2", "Works", "wk", "2", "50", "100"]], 2150.0),
    (_HELD, [["5", "Bars", "kg", "5 t", "2", "10,000.00"]], 11050.0),
    ([["", *r[1:]] for r in _HELD], [["", "Excavation", "m3", "10", "10", "100"]], 1150.0),
    ([[*r[:4], "", ""] for r in _HELD], [["5", "Doors", "nr", "10", "", ""]], 0.0),
    ([["", *r[1:4], "", ""] for r in _HELD], [["", "Doors", "nr", "10", "", ""]], 0.0)])
def test_a_later_table_that_goes_on_is_added_and_its_page_said(monkeypatch, held, later, total):
    out = _pdf(monkeypatch, [[_PDF_HEADER, *held]], [later])
    assert (out["total_cost"], out["item_count"]) == (total, 4 + len(later))
    assert out["tables_read_without_header"] == [{"page": 2, "rows": len(later)}]
    assert [w for w in out["warnings"] if "no header of their own: page 2" in w]
    assert boq_processor._pages_and_rows([{"page": 2, "rows": 1}] * 21).endswith("page 2, 1 row; ...")


@pytest.mark.parametrize("more, total, named", [("403,312.50", 403312.5, True), ("500.00", 403812.5, False)])
def test_a_real_pdf_summary_without_a_header_is_not_added(tmp_path, more, total, named):
    fitz = pytest.importorskip("fitz")

    def page(doc, rows):
        sheet = doc.new_page(width=600, height=800)
        for y, row in enumerate(rows):
            for x, text in enumerate(row):
                box = fitz.Rect(20 + 92 * x, 40 + 24 * y, 112 + 92 * x, 64 + 24 * y)
                sheet.draw_rect(box)
                sheet.insert_text((box.x0 + 3, box.y1 - 8), text, fontsize=8)

    doc = fitz.open()
    page(doc, [_PDF_HEADER, ["1", "Bars", "t", "12.375", "3,500", "43,312.50"], ["2", "Slab", "m3", "120", "3,000", "360,000"]])
    page(doc, [["1", "Substructure", "sum", "1", more, more]])
    path = tmp_path / f"bill_{named}.pdf"
    doc.save(str(path))
    doc.close()
    out = _BLOCK._parse_pdf_pages(str(path), {}, float("inf"))
    assert (out["total_cost"], "tables_not_read" in out) == (total, named)


@pytest.mark.parametrize("amounts, sections, restarts, totals", [
    ([300.0], [[100.0, 200.0]], False, True), ([100.0], [[100.0]], False, False), ([100.0], [[100.0]], True, True),
    ([70.0], [[100.0, 200.0]], True, False), ([300.0, 5.0, 6.0], [[100.0, 200.0], [50.0, 60.0]], True, False),
    ([300.0, 110.0, 6.0], [[100.0, 200.0, 50.0, 60.0]], False, True), ([5.0], [[]], True, False)])
def test_are_totals(amounts, sections, restarts, totals):
    assert boq_processor._are_totals(amounts, sections, restarts) is totals


@pytest.mark.parametrize("later, goes_on", [([_PDF_ROWS[2]], True), ([["1", "All", "sum", "1", "5,400", "5,400"]], False)])
def test_goes_on(later, goes_on):
    assert _BLOCK._goes_on(_PDF_HEADER, _PDF_ROWS[:2], later) is goes_on


# ---- a unit written with the figure is stated ------------------------------------

@pytest.mark.parametrize("text, unit", [
    ("40 cu yd", "cu yd"), ("5t", "t"), ("12,000 kg", "kg"), ("m3 40", "m3"), ("40 m2 of wall", "m2"), ("(40 sq. m)", "sq. m"),
    ("40 in total", ""), ("40 in", "in"), ("40 kg per m3", ""), ("approx 40", ""), ("40", ""), ("12-14 m", ""), ("40 panels", ""), (40, "")])
def test_unit_written(text, unit):
    assert written_number.unit_written(text) == unit
    assert written_number.unit_written(text, rate=True) == ""


@pytest.mark.parametrize("text, unit", [("45 AED/m2", "m2"), ("SAR 1,200 per cu m", "cu m"), ("per t 3,500", "t"), ("45 m2", "")])
def test_the_unit_a_rate_is_per(text, unit):
    assert written_number.unit_written(text, rate=True) == unit


@pytest.mark.parametrize("quantity, written, stated, read", [
    (5, "t", "kg", (5000.0, "kg")), (12000.0, "kg", "MT", (12.0, "MT")), (5, "t", "", (5, "t")), (5, "", "kg", (5, "kg")),
    (5, "tonnes", "t", (5, "t")), (5, "ton", "kg", (None, "kg")), (40, "m2", "m3", (None, "m3")), (None, "t", "kg", (None, "kg"))])
def test_in_one_unit(quantity, written, stated, read):
    number, unit, why = boq_units.in_one_unit(quantity, written, stated)
    assert (number, unit) == read
    assert (written in why and stated in why and bool(why)) is (number is None and quantity is not None)


@pytest.mark.parametrize("quantities, total, note", [
    ({"rebar_kg": "5 t"}, 5000.0, None), ({"rebar": {"quantity": "5 t", "unit": "kg"}}, 5000.0, None), ({"rebar": "5 t"}, 5000.0, None),
    ({"concrete_m3": "40 cu yd"}, 4587.33, None), ({"concrete": "40 m3"}, 6000.0, None),
    ({"concrete": {"quantity": "40 in total", "unit": "m3"}}, 6000.0, None),
    ({"concrete_m3": "40 m2"}, 0, "the quantity is in m2 and the unit stated is m3"), ({"rebar_kg": "5 ton"}, 0, "in ton")])
def test_an_estimate_reads_the_unit_written_with_the_quantity(quantities, total, note):
    out = _estimate(quantities)
    assert out["summary"]["subtotal"] == total
    assert note is None or note in out["line_items"][0]["note"]


@pytest.mark.parametrize("description, quantity, unit, qty, total", [
    ("Rebar", "12,000.0 kg", "t", 12.0, 39888.0), ("Rebar", "5 t", "", 5.0, 16620.0), ("Excavation", "40 cu yd", "m3", 30.5821943194, 948.05),
    ("Excavation", "40 m2", "m3", None, 0.0)])
def test_the_rate_card_prices_a_quantity_in_the_lines_unit(description, quantity, unit, qty, total):
    out = asyncio.run(_container().benchmark_lookup({}, {
        "line_items": [{"description": description, "unit": unit, "quantity": quantity}],
        "asset_type": "Buildings/Towers", "currency": "AED"}))
    line = out["priced_items"][0]
    assert (line["qty"], out["summary"]["grand_total"]) == (qty, total)
    assert line["unit_source"] == ("parsed" if unit else "with the quantity")
    assert ("quantity_as_written" in line) is bool(unit)
    assert bool([w for w in out.get("warnings", []) if "the quantity is in m2 and the unit stated is m3" in w]) is (qty is None)
    assert boq_pricing._quantity({"quantity": quantity, "unit": unit}, None)[0] == qty


@pytest.mark.parametrize("item, why", [
    ({"quantity": "12-14", "unit": "m"}, "the quantity '12-14' does not read as one number"), ({"unit": "m"}, "no quantity is given"),
    ({"quantity": "", "unit": "m"}, "no quantity is given"), ({"quantity": "5 m", "unit": "m"}, "")])
def test_a_line_says_why_it_has_no_quantity(item, why):
    assert boq_pricing._quantity(item, None)[1:] == ("m", why)


@pytest.mark.parametrize("description, quantity", [("Rebar", "5 t"), ("Excavation", 40)])
def test_a_bill_priced_with_no_currency_is_asked_for_one(description, quantity):
    out = asyncio.run(_container().benchmark_lookup({}, {
        "line_items": [{"description": description, "quantity": quantity}], "asset_type": "Buildings/Towers"}))
    assert (out["missing"], out["currencies"]) == (["currency"], ["AED", "SAR"])


@pytest.mark.parametrize("cell, unit, quantity, stated", [
    ("12,000.0 kg", "t", 12.0, "t"), ("40 cu yd", "", 40.0, "cu yd"), ("5 t", "t", 5.0, "t"), ("40 nr", "m", None, "m")])
def test_a_bill_cell_reads_the_unit_written_with_the_quantity(cell, unit, quantity, stated):
    out = _frame(["Description", "Unit", "Qty", "Rate"], ["work", unit, cell, "10"], ["more", "m", "2", "5"])
    if quantity is None:
        assert "the quantity is in nr and the unit stated is m" in out["skipped_items"][0]["why"]
        assert out["total_cost"] == 10.0
    else:
        line = out["line_items"][0]
        assert (line["quantity"], line["unit"], line["total_cost"]) == (quantity, stated, quantity * 10)


@pytest.mark.parametrize("cell, read", [("5 t", (5.0, "t")), ("1,200.0", (1200.0, "")), ("", (0.0, ""))])
def test_quantity_cell(cell, read):
    assert boq_processor._quantity_cell(cell) == read


@pytest.mark.parametrize("row, read", [
    (["5 t", "kg", "2", "10,000.00"], {"quantity": 5000.0, "rate": 2.0, "total": 10000.0}),
    (["5 t", "kg", "2", "10,000"], {"quantity": 5000.0, "rate": 2.0, "total": None}), (["", "kg", "2"], {"rate": 2.0}),
    (["Lot", "", "", "7"], {"quantity": None, "total": 7.0}), (["5 t", "m", "", ""], {"quantity": None})])
def test_row_figures(row, read):
    assert boq_processor._row_figures(row, {"quantity": 0, "unit": 1, "rate": 2, "total": 3}) == read


@pytest.mark.parametrize("line, net, said", [
    ({"quantity": "5 t", "unit": "kg", "rate": 3.5}, 17500.0, None), ({"quantity": "5 t", "rate": "3.5/kg"}, 17500.0, None),
    ({"quantity": 10, "unit": "m3", "rate": "1,200.00 AED/m3"}, 12000.0, None), ({"quantity": "10", "unit": "nr", "rate": "SAR 45 M"}, 450.0, None),
    ({"quantity": "40 m2", "unit": "m3", "rate": 3.5}, None, "the quantity is in m2 and the unit stated is m3"),
    ({"quantity": 10, "unit": "m2", "rate": "1,200 per m3"}, None, "the quantity is in m2 and the unit stated is m3"),
    ({"quantity": "40", "rate": "1.2K"}, None, "its rate '1.2K' could not be read"), ({"amount": "2.5m"}, None, "its amount '2.5m' could not be read"),
    ({"quantity": "12-14", "rate": "3"}, None, "its quantity '12-14' could not be read"), ({}, None, "no scope and no cost")])
def test_a_variation_line_is_priced_in_its_unit_or_says_which_figure_it_wants(line, net, said):
    out = _variation(variation_data={"description": "Extra works", "lines": [{"description": "kerb", **line}]})
    assert out.get("net") == net
    assert (said is None) or said in out["error"]
    assert construction_boq._vo_line_read({"description": "kerb", **line})["amount"] == net


@pytest.mark.parametrize("text, net", [("ADD 5 t rebar @ AED 3.5/kg", 17500.0), ("OMIT 2,000 kg rebar @ 3,500.00/t", -7000.0),
                                       ("ADD drainage 45 m @ AED 180/m", 8100.0), ("ADD drainage 45 m @ AED 180/m2", None),
                                       ("ADD 12 fittings pipe @ AED 25/each", 300.0)])
def test_an_asked_line_is_priced_in_the_unit_its_rate_is_per(text, net):
    out = _variation(message=f"Draft a variation order. {text}")
    assert out.get("net") == net
    assert net is not None or "the quantity is in m and the unit stated is m2" in out["error"]


# ---- a lone comma, the unit table, row numbers before a code, the catalogue --------

@pytest.mark.parametrize("cells, quantity, said", [
    (("12,375", "3.500,00", "43.312,50"), 12.375, "the comma is read as the decimal mark"),
    (("1,250", "2,5", "3,125"), 1.25, "2 figures written with one comma"),
    (("12,375", "3.50", "43,312.50"), 12375.0, None), (("1,200", "1,234,567", ""), 1200.0, None)])
def test_a_lone_comma_is_read_as_the_other_figures_show(cells, quantity, said):
    out = _frame(["Description", "Unit", "Qty", "Rate", "Amount"], ["Bars", "t", *cells])
    assert out["line_items"][0]["quantity"] == quantity
    assert bool([w for w in out.get("warnings", []) if (said or "one comma") in w]) is (said is not None)


@pytest.mark.parametrize("quantities, total", [({"rebar_t": "12,375", "paint_m2": "2,5"}, 12405.0), ({"rebar_t": "12,375", "paint_m2": "2.5"}, 12375030.0)])
def test_an_estimate_reads_a_lone_comma_as_the_other_quantities_show(quantities, total):
    assert _estimate(quantities)["summary"]["subtotal"] == total


@pytest.mark.parametrize("values, said", [
    ([("a", "1.250"), ("b", "12,375")], "2 figures written with one point or comma"), ([("b", "12,375")], "1 figure written with one comma")])
def test_lone_point_reading_names_a_lone_comma(values, said):
    found, note = written_number.lone_point_reading(values, True)
    assert (len(found), note.startswith(said)) == (len(values), True)
    assert [f["read_as"] for f in found][-1] == 12.375


@pytest.mark.parametrize("written, name", [
    ("ha", "ha"), ("wk", "week"), ("mth", "months"), ("L/S", "sum"), ("RMT", "m"), ("m.run", "m"), ("bag", "bag"), ("jobs", "job"),
    ("points", "point"), ("trip", "trip"), ("visits", "visit"), ("man-day", "manday"), ("man-hours", "manhour"), ("Prov. Sum", "sum"),
    ("items", "sum"), ("acres", "acre")])
def test_bill_units_the_table_holds(written, name):
    assert boq_units.is_unit(written)
    assert boq_units.canon_unit(written) == name


@pytest.mark.parametrize("before", ["3 ", "2. ", "1) ", "(4) ", "[4] ", "Item 3: ", "1.2 ", "(a) ", "b) ", "- ", "3a. "])
@pytest.mark.parametrize("row, codes", [("B2.5 Concrete footing 12 m3", ["B2.5"]), ("C4.5, C5.5 Blockwork 200 mm", ["C4.5", "C5.5"])])
def test_a_code_after_the_rows_number_is_its_label(before, row, codes):
    assert boq_ref_codes.find_ref_codes(before + row) == codes
    assert boq_ref_codes.find_ref_codes(f"Walls\n{before}{row}") == codes


@pytest.mark.parametrize("text", ["75 mm M12.5 blinding", "200 mm of M7.5 mortar", "Bed 3 courses in M12.5 mortar"])
def test_a_strength_after_a_size_stays_a_figure(text):
    assert boq_ref_codes.find_ref_codes(text) == []


@pytest.mark.parametrize("keyword", ["pipe", "roof tile"])
def test_a_catalogue_word_is_compiled_once(keyword):
    assert catalogue._keyword_pattern(keyword) is catalogue._keyword_pattern(keyword)
    before = catalogue._keyword_pattern.cache_info().misses
    _CAT.lookup("pipes and roof tiles"), _CAT.lookup("painted walls")
    size = catalogue._keyword_pattern.cache_info().misses
    _CAT.classify_items(["doors", "windows", "kerbs"])
    assert size - before <= len(_CAT._keyword_index)
    assert catalogue._keyword_pattern.cache_info().misses == size


# ---- a short schedule whose rows a mark labels ------------------------------------

@pytest.mark.parametrize("label, marks, counts, more, quantities", [
    ("Mark", ["D01", "D02", "D03"], ["1", "2", "1"], ("Floor", ["3", "4", "12"]), [1.0, 2.0, 1.0]),
    ("Ref", ["L-01", "L-02", "L-03"], ["1", "2", "1"], ("Drawing", ["101", "101", "102"]), [1.0, 2.0, 1.0]),
    ("Mark", ["D01"], ["1"], ("Drawing", ["101"]), [1.0]), ("Tag", ["P1", "P2"], ["1", "2"], ("Floor", ["7", "8"]), [1.0, 2.0]),
    ("Mark", ["D01", "D02"], ["1", "2"], None, [1.0, 2.0]), ("Remarks", ["as drawn"], ["1"], None, [1.0])])
def test_no_is_the_count_when_a_mark_labels_every_row(label, marks, counts, more, quantities):
    name, cells = more or ("Finish", ["oak"] * len(marks))
    out = _frame([label, "Description", "Unit", "No.", name, "Rate"],
                 *[[m, "door", "nr", n, c, "3000"] for m, n, c in zip(marks, counts, cells)])
    assert [i["quantity"] for i in out["line_items"]] == quantities and out["total_cost"] == 3000 * sum(quantities)
    said = [w for w in out.get("warnings", []) if f"Not read as one: '{name}'" in w]
    assert bool(said) is bool(more)


@pytest.mark.parametrize("marks, more", [(["C01", "C02", "C03"], ("Volume", ["12", "9", "30"])),
                                         (["W1", "W2", "W3", "W4"], ("Area", ["2", "7", "5", "11"]))])
def test_a_run_from_one_beside_a_mark_and_other_figures_is_asked(marks, more):
    rows = [[m, "work", str(n), c, "50"] for n, (m, c) in enumerate(zip(marks, more[1]), 1)]
    out = _frame(["Mark", "Description", "No.", more[0], "Rate"], *rows)
    assert out["total_cost"] == 0 and "quantity" not in out["columns_detected"]
    assert [w for w in out["warnings"] if f"which holds the quantity: 'No.', '{more[0]}'" in w]


# ---- a summary page that lists other things too -----------------------------------

_BILL = [["1", "Raft", "m3", "100", "500", "50,000"], ["2", "Walls", "m3", "80", "1,000", "80,000"], ["3", "Slab", "m3", "40", "1,000", "40,000"]]


def _sums(*lines):
    return [[n, words, "sum", "1", money, money] for n, words, money in lines]


@pytest.mark.parametrize("later", [
    _sums(("", "Total", "170,000"), ("", "Contingency", "17,000"), ("", "VAT", "28,050"), ("", "Grand total", "215,050")),
    _sums(("1", "Bill 1", "170,000"), ("2", "Bill 2", "250,000"), ("3", "Bill 3", "80,000"), ("", "Total", "500,000")),
    _sums(("", "Total", "170,000"), ("", "Discount", "5,000"), ("", "Net", "165,000")),
    _sums(("4", "Total of this bill", "170,000"))])
def test_a_page_that_states_the_bills_own_total_is_a_summary(monkeypatch, later):
    out = _pdf(monkeypatch, [[_PDF_HEADER, *_BILL]], [later])
    assert out["total_cost"] == 170000.0 and [t["page"] for t in out["tables_not_read"]] == [2]


@pytest.mark.parametrize("later, total", [
    (_sums(("", "Ground", "300"), ("", "Roofs", "750"), ("", "Preliminaries", "90"), ("", "Overheads", "60"), ("", "VAT", "40")), 1050.0),
    (_sums(("", "Roofs", "750"), ("", "Preliminaries", "90"), ("", "Overheads", "60")), 1050.0),
    # a measured line that happens to cost what a section does is a line of the bill
    ([["5", "Kerb", "m", "15", "20", "300"], ["6", "Gate", "nr", "2", "100", "200"]], 1550.0)])
def test_a_section_total_written_as_one_sum_marks_a_summary(monkeypatch, later, total):
    out = _pdf(monkeypatch, [[_PDF_HEADER, *_HELD]], [later])
    assert out["total_cost"] == total and ("tables_not_read" in out) is (total == 1050.0)


@pytest.mark.parametrize("quantity, written, stated, read", [
    (10, "nr", "item", 10), (12.0, "items", "nr", 12.0), (2, "sets", "nr", 2), (1, "No.", "LS", 1), (4, "No's", "units", 4),
    (10, "nr", "LS", None), (3, "item", "m2", None), (2, "pairs", "nr", None)])
def test_whole_things_counted_under_two_names_stay_that_many(quantity, written, stated, read):
    number, unit, why = boq_units.in_one_unit(quantity, written, stated)
    assert (number, unit) == (read, stated) and bool(why) is (read is None)


@pytest.mark.parametrize("unit", ["unit", "units", "No's", "m/run", "roll", "sheets", "system", "P.S."])
def test_more_bill_units_the_table_holds(unit):
    assert boq_units.is_unit(unit)


@pytest.mark.parametrize("opening, found", [
    ("Item No. 3: ", True), ("iv) ", True), ("ii. ", True), ("S/N 3 ", True), ("Row 3: ", True), ("mix: ", False), ("75 mm ", False)])
def test_more_ways_a_row_opens_before_its_code(opening, found):
    assert bool(boq_ref_codes.find_ref_codes(opening + "M12.5 blinding")) is found


@pytest.mark.parametrize("text, figure, unit", [
    ("1.5k m2", None, ""), ("1.5M m2", None, ""), ("3 k m", None, ""), ("2 M m3", None, ""),
    ("40 m run", 40.0, "m run"), ("12 M", 12.0, "M"), ("1500 m2", 1500.0, "m2")])
def test_a_size_letter_before_a_unit_is_not_part_of_the_unit(text, figure, unit):
    assert (written_number.figure_in_words(text), written_number.unit_written(text)) == (figure, unit)


# ---- one rule for a comma (owner, 26 Dec) ------------------------------------

@pytest.mark.parametrize("text, number", [
    ("8,5", 8.5), ("12,75", 12.75),                 # one comma, one or two digits after it
    ("1.250,00", 1250.0), ("48.300,25", 48300.25),  # a point, then a comma
    ("1,250.00", 1250.0), ("48,300.25", 48300.25),  # a comma, then a point
    ("1,250", None), ("48,300", None)])             # three digits after one mark: not decided alone
def test_the_four_ways_a_comma_is_written(text, number):
    assert written_number.read_number(text) == number
    assert written_number.figure_in_words(f"{text} m3") == number
    assert construction_boq._stated_number(text) == number
    assert boq_validation._to_float(text) == number


@pytest.mark.parametrize("rows, quantities, said", [
    (["Slab,m3,\"1,250\",31.50", "Walls,m3,\"2,480\",28.25"], [1250.0, 2480.0], None),
    (["Slab,m3,\"1,250\",\"31,50\"", "Walls,m3,\"2,480\",\"28,25\""], [1.25, 2.48], "the comma is read as the decimal mark"),
    (["Slab,m3,\"1,250\",45", "Walls,m3,\"2,480\",30"], [], "'1,250' is 1.25 or 1250"),
    (["Slab,m3,1.250,45", "Walls,m3,2.480,30"], [], "'2.480' is 2.48 or 2480")])
def test_a_bill_reads_three_digits_after_a_mark_as_its_other_figures_show(tmp_path, rows, quantities, said):
    bill = tmp_path / "bill.csv"
    bill.write_text("\n".join(["Description,Unit,Qty,Rate", *rows, "Doors,nr,4,100"]) + "\n", encoding="utf-8")
    out = _BLOCK._parse_csv_sync(str(bill), {})
    assert [i["quantity"] for i in out["line_items"]] == [*quantities, 4.0]
    assert len(out.get("skipped_items", [])) == 2 - len(quantities)
    assert out["total_cost"] == round(sum(i["quantity"] * i["unit_cost"] for i in out["line_items"]), 2)
    notes = [w for w in out.get("warnings", []) if "three figures after it" in w]
    assert [said in n for n in notes] == ([True] if said else [])


@pytest.mark.parametrize("row, reading", [
    (("10", "125", "1,250"), False), (("8", "310", "2,480"), False), (("4", "1,500", "6"), True),
    (("2", "3,125", "6,250"), None), (("1,250", "45", "56,250"), None), (("5 t", "2", "10,000"), None), (("10", "2/kg", "20,000"), None),
    (("10", "125", "1,300"), None)])
def test_a_row_whose_own_sum_works_one_way_only_shows_the_mark(row, reading):
    assert written_number.point_use(row, [row]) is reading


@pytest.mark.parametrize("budget, other, left", [
    ("90,000", "31.50", 89685.0), ("4,500", "28.25", 4217.5), ("90,000", "31", None), ("4,500", "28", None)])
def test_a_figure_given_by_itself_is_read_as_the_calls_other_inputs_show(budget, other, left):
    out = asyncio.run(_container().route("procurement_list_generator", {
        "budget": budget, "line_items": [{"description": "Doors", "quantity": "10", "unit": "nr", "unit_price": other}]}, {}))
    assert out.get("budget_left_after_the_priced_items") == left
    assert bool([n for n in out.get("reading_notes", []) if f"budget '{budget}'" in n]) is (left is None)
    assert written_number.read_number(budget) is None  # nothing is carried past the call


@pytest.mark.parametrize("figure, scale, number", [(4.1, 1e6, 4100000.0), (8.2, 1e6, 8200000.0), (1.1, 1e9, 1100000000.0)])
def test_a_scale_gives_the_figure_as_written(figure, scale, number):
    assert written_number.scaled(figure, scale) == number


@pytest.mark.parametrize("text, values", [
    ("Slab area 1,250 m2 and concrete 310.5 m3", [1250.0, 310.5]), ("Slab area 1,250 m2 and concrete 310 m3", [None, 310.0]),
    ("Paving 2,480 sqm, fill 96.25 m3", [2480.0, 96.25]), ("Paving 2,480 sqm, fill 96 m3", [None, 96.0])])
def test_a_drawing_reads_three_digits_after_a_comma_as_its_other_figures_show(text, values):
    found = [m for m in _container()._extract_measurements_advanced(text, {}) if m.get("unit") in ("m²", "m³")]
    assert [m["value"] for m in found] == values
    assert [bool(m.get("note")) for m in found] == [v is None for v in values]


# -- amounts written in a message -------------------------------------------------

@pytest.mark.parametrize("ask, net, noted", [
    # 1,200,000 - 10% - 900,000; 640,000 - 2.5% - 100,000
    ("Certify gross valuation SAR 1,200,000, retention 10%, previously certified 900,000", 180_000.0, ""),
    ("Certify gross valuation SAR 1.200.000, retention 10%, previously certified 900.000", 180_000.0, "'900.000' is 900000"),
    ("Certify gross valuation SAR 640,000, retention 2.5%, previously certified 100,000", 524_000.0, ""),
    ("Certify gross valuation SAR 640.000, retention 2,5%, previously certified 100.000", 524_000.0, "'100.000' is 100000")])
async def test_an_amount_in_a_message_is_read_as_its_other_figures_show(ask, net, noted):
    from app.containers.construction import ConstructionContainer

    out = await ConstructionContainer().payment_certificate({"message": ask}, {})
    assert out["payment"]["net_due_this_period"] == net
    assert noted in str(out.get("reading_notes", "")) and ("reading_notes" in out) is bool(noted)


@pytest.mark.parametrize("ask, missing, question", [
    ("Certify gross valuation SAR 640000, retention 5%, previously certified 100,000", ["previous_certified"],
     "Is the amount certified before 100 or 100000?"),
    ("Certify gross valuation SAR 37,500 at 3% retention", ["gross_valuation"], "Is the gross valuation 37.5 or 37500?"),
    ("Milestones 3,4 under clause 14.2: gross valuation 80,000, retention 5%, advance payment 9.000, advance recovery 5%",
     ["gross_valuation", "advance_payment"], "Is the gross valuation 80 or 80000? Is the advance payment 9 or 9000?"),
    ("Contract value 900,000, 40% complete, retention 5%", ["contract_value"], "Is the contract value 900 or 900000?")])
async def test_an_amount_in_a_message_nothing_decides_is_asked_for_by_name(ask, missing, question):
    """Left out without a word it would be taken as not given: a payment made before would be paid again."""
    from app.containers.construction import ConstructionContainer

    out = await ConstructionContainer().payment_certificate({"message": ask}, {})
    assert out["status"] == "error" and out["needs_input"] is True and "payment" not in out
    assert out["missing"] == missing and out["question"] == question
    assert "not read, because nothing else given shows" in out["error"]


@pytest.mark.parametrize("amount, own, stale", [("900,000", 900_000, 500_000), ("75.000", 75_000, 60_000)])
async def test_a_figure_the_call_gives_settles_the_one_in_the_message(amount, own, stale):
    from app.containers.construction import ConstructionContainer

    certify = ConstructionContainer().payment_certificate
    ask = f"Contract value {amount}, 40% complete, retention 5%"
    out = await certify({"message": ask, "contract_value": own}, {})
    assert out["valuation"]["gross_valuation"] == own * 0.4
    kept = await certify({"message": ask}, {"contract_value": stale})
    assert kept["missing"] == ["contract_value"]
    before = await certify({"message": f"Certify gross valuation 640000, retention 5%, previously certified {amount}"},
                           {"previous_certified": 500_000})
    assert before["payment"]["net_due_this_period"] == 640_000 * 0.95 - 500_000


@pytest.mark.parametrize("amount, readings", [("60,000", "60 or 60000"), ("7.500", "7.5 or 7500")])
async def test_a_cash_flow_asks_for_a_contract_value_that_reads_two_ways(amount, readings):
    from app.containers.construction import ConstructionContainer

    flow = ConstructionContainer().cash_flow_forecast
    out = await flow({"message": f"Cash flow for SAR {amount} over 2 months", "monthly_values": [1, 2]}, {})
    assert out["missing"] == ["contract_value"] and out["question"] == f"Is the contract value {readings}?"
    given = await flow({"message": f"Cash flow for SAR {amount} over 2 months", "monthly_values": [1, 2], "contract_value": 3}, {})
    assert given["status"] == "success"


@pytest.mark.parametrize("text, use", [
    ("Items 3,4 and clause 14.2, 900,000", None), ("SAR 1,250,000 and 900,000", False), ("AED 12.50 a metre, 900,000", False),
    ("1.250.000 and 900.000", True), ("retention 2,5 percent of 900.000", True), ("EUR 12,50 and AED 12.50", None), ("", None)])
def test_a_sentence_shows_its_marks_in_amounts_and_percents_only(text, use):
    from app.lib.written_number import point_use_in_a_sentence

    assert point_use_in_a_sentence(text) is use
