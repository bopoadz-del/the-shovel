"""Points to check: bill readers and prices.

Each test here states a reading rule for a whole class, on two or more sets of
figures or words, and goes red when the fix behind it is taken out.

Benchmark block (app/blocks/historical_benchmark.py): _normalize, _same_word,
_holds_words, _match_item, _held_units_per, _project_factor, _project_note and
HistoricalBenchmarkBlock.process; its caller generate_cost_estimate.
Units (app/lib/boq_units.py): plural_too, infer_unit, canon_unit.
Rate card pricing (app/lib/boq_pricing.py): norm_unit, _build_lookup,
_unit_class, _rate_factor, _lookup (and its _pool), price_line_items; the
priced workbook's line in app/routers/exports.py price_boq.
Rate catalogue (app/lib/construction_catalog.py): UnifiedCatalog _build_index,
_says, _score_groups, _words_named, lookup, estimate_cost, add_group; the
groups' unit and basis; to_knowledge_markdown.
Figures (app/lib/written_number.py): _groups_thousands, _bare, reads_two_ways,
point_use, read_number, figure_in_words; read through by _safe_float,
_parse_money_str and _stated_quantity (construction helpers), _to_float
(boq_processor, boq_validation), _num (boq_pricing), _coerce_boq_number and
_coerce_measure (procurement tools).
Bill columns and rows (app/blocks/boq_processor.py): _numbers_its_rows,
_resolve_columns, _is_blank, _process_dataframe.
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
    assert (out["status"], out["action"]) == ("success", "record")
    assert hb.HistoricalBenchmarkBlock.process.__name__ == "process"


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


@pytest.mark.parametrize("quantities, unit, total", [
    ({"concrete": 500}, "m3", 75000.0),
    ({"tiles": {"quantity": 200}}, "m2", 12000.0),
    ({"rebar": 800}, "kg", 800.0),
])
def test_generate_cost_estimate_with_no_unit_says_the_unit_held(quantities, unit, total):
    line = _estimate(quantities)["line_items"][0]
    assert (line["unit"], line["total"]) == (unit, total)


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


# ---- units: one table of spellings, plurals read as singulars --------------

@pytest.mark.parametrize("singular, plural, unit", [
    ("submersible pump", "submersible pumps", "nr"),
    ("palm tree", "palm trees", "nr"),
    ("passenger lift", "passenger lifts", "nr"),
    ("precast chamber", "precast chambers", "nr"),
    ("ceramic tile", "ceramic tiles", "m2"),
    ("long radius bend", "long radius bends", "nr"),
    ("road gully", "road gullies", "nr"),
    ("air handling unit ahu", "ahus on roof", "nr"),
    ("contingency", "contingencies", "sum"),
])
def test_infer_unit_reads_a_plural_as_its_singular(singular, plural, unit):
    assert boq_units.infer_unit(singular) == unit
    assert boq_units.infer_unit(plural) == unit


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


@pytest.mark.parametrize("description, unit, rate", [
    ("Demolition of brick wall, blockwork", "m2", 35.0),
    ("Breaking out concrete", "m3", 300.0),
])
def test_a_line_with_no_unit_is_priced_in_the_unit_of_its_work(monkeypatch, description, unit, rate):
    _card(monkeypatch, [("Demolition", "m2", 35.0, 2), ("Demolition", "m3", 300.0, 2), ("Demolition", None, 9e5, 1)])
    priced, _ = _price([{"description": description, "quantity": 2, "unit": ""}])
    line = priced[0]
    assert (line["unit"], line["unit_source"], line["rate"]) == (unit, "inferred", rate)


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
    ("1,234.50", 1234.5), ("1.250,00", 1250.0), ("2,5", 2.5), ("0,125", 0.125), ("1,234", 1234.0),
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
    ("2,5 m", 2.5, "m"), ("1,500 per m", 1500, "m"), ("1.250,00 kg", 1250.0, "kg"), ("40", 40, None)])
def test_a_measure_keeps_its_number_and_unit(text, number, unit):
    assert procurement._coerce_measure(text) == (number, unit)


@pytest.mark.parametrize("cell, number", [("40 m2", 40.0), ("2,5 m3", 2.5), ("1,200 nos.", 1200.0)])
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
    stripped = boq_ref_codes.strip_ref_codes(text)
    assert [c for c in codes if c in stripped] == []
    assert ("12.5" in stripped) == ("12.5" in text)


@pytest.mark.parametrize("token, is_ref", [("M12.5", False), ("B7.5", False), ("M12.4", True), ("D529.5", True), ("4.5", False)])
def test_is_ref_code(token, is_ref):
    assert boq_ref_codes.is_ref_code(token) is is_ref


@pytest.mark.parametrize("a, b, equal", [("grade M12.5", "grade M12", False), ("grade M7.5", "grade M7.5", True)])
def test_a_grade_keeps_its_half_when_documents_are_compared(a, b, equal):
    (va,), (vb,) = conflicts.extract(f"Mortar {a}"), conflicts.extract(f"Mortar {b}")
    assert conflicts.same(va, vb) is equal


# ---- the priced workbook counts every priced line ----------------------------

def _endpoint(monkeypatch, tmp_path, doc, **req):
    monkeypatch.setattr(exports, "_check_owner", lambda project_id, user_id: {"name": "Invented"})
    monkeypatch.setattr(exports, "_require_document_in_project", lambda project_id, document_id: doc)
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


# ---- a figure that reads two ways, and figures standing in words -------------

@pytest.mark.parametrize("text, two", [
    ("1.250", True), ("SAR 500.000", True), ("(12.375)", True), ("0.250", False), ("1250.000", False), ("12.5", False),
    ("1.250,00", False)])
def test_reads_two_ways(text, two):
    assert written_number.reads_two_ways(text) is two
    for read in (written_number.read_number, helpers._parse_money_str, boq_validation._to_float, boq_pricing._num):
        assert (read(text) is None) is two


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
    ("1,200 AED/m3", 1200.0), ("SAR 1,200.00 per m3", 1200.0), ("45.00/m2", 45.0), ("AED1,250.50/nr", 1250.5),
    ("(8,450.50)", -8450.5), ("(8,450.50) credit", -8450.5), ("less (1,200.00) AED/m2", -1200.0), ("1,200/-", 1200.0), ("Rs500", 500.0), ("Rs.500.50", 500.5), ("2.5 million", 2.5e6),
    ("USD 1.2M", 1.2e6), ("40 cu m", 40.0), ("40 sq m", 40.0), ("15 lin m", 15.0), ("3 lump sum", 3.0),
    ("approx 40", 40.0), ("Qty 40", 40.0), ("-500 AED/m3", -500.0), ("40 m2 (approx)", 40.0), (12.5, 12.5)])
def test_the_one_figure_in_words_is_read(text, number):
    assert helpers._parse_money_str(text) == number
    if not str(text).startswith("Rs"):
        assert written_number.figure_in_words(text) == number
        assert boq_pricing._num(text) == number


@pytest.mark.parametrize("text", ["12-14 m", "10 x 3", "40x60 mm", "3/4", "VO-001", "2 nos 40 mm valves", "as drawn", "1.250 m3"])
def test_words_with_no_one_figure_are_unread(text):
    assert written_number.figure_in_words(text) is None
    assert boq_pricing._num(text) is None


@pytest.mark.parametrize("given, read", [
    ({"quantity": "2,5"}, 2.5), ("40 cu m", 40.0), (None, 0.0), ({"unit": "m3"}, 0.0), ("1.250", None), ("as drawn", None)])
def test_stated_quantity(given, read):
    number, why = helpers._stated_quantity(given)
    assert number == read
    assert bool(why) is (read is None)


@pytest.mark.parametrize("quantity, total", [("2,5", 375.0), ("40 cu m", 6000.0)])
@pytest.mark.parametrize("unread", ["1.250", "as drawn"])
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
@pytest.mark.parametrize("unread", ["1.250", "tbc"])
def test_carbon_names_a_quantity_it_cannot_read(read, kg, unread):
    out = asyncio.run(_container().carbon_footprint_calculator({"quantities": {"concrete_m3": unread, "rebar_kg": read}}, {}))
    assert (out["total_embodied_carbon_kg"], out["unread_quantities"], out["partial"]) == (kg, ["concrete_m3"], True)
    alone = asyncio.run(_container().carbon_footprint_calculator({"quantities": {"concrete_m3": unread}}, {}))
    assert alone["status"] == "error"
    assert repr(unread) in alone["error"]


@pytest.mark.parametrize("text, read", [
    ("carbon of 2,5 m3 of concrete and 3 t of rebar", {"concrete_m3": 2.5, "rebar_kg": 3000.0}),
    ("carbon of 1.250 m3 concrete", {"concrete_m3": "1.250"}), (None, {}), ("", {})])
def test_carbon_quantities_from_message_keeps_what_it_cannot_read(text, read):
    assert construction_boq._carbon_quantities_from_message(text) == read


# ---- variation lines: a credit is taken off, an unread line is named ---------

def _variation(**data):
    return asyncio.run(_container().variation_order_manager(data, {}))


@pytest.mark.parametrize("amount, kind, net", [
    ("(8,450.50)", "OMIT", -8450.5), ("1,200.00-", "OMIT", -1200.0), ("-300", "OMIT", -300.0), ("SAR 1,200.00", "ADD", 1200.0)])
def test_a_credit_is_taken_off(amount, kind, net):
    out = _variation(description="Paving to area B", amount=amount)
    assert (out["lines"][0]["kind"], out["net"]) == (kind, net)


@pytest.mark.parametrize("quantity, rate, net", [("10", "1,200 AED/m3", 12000.0), ("2,5 m2", "45.00/m2", 112.5)])
def test_a_variation_rate_with_a_unit_keeps_its_size(quantity, rate, net):
    lines = [{"description": "Walls", "quantity": quantity, "rate": rate},
             {"description": "Kerbs", "quantity": "1.250", "rate": "3"}]
    out = _variation(variation_data={"description": "Extra works", "lines": lines})
    assert out["net"] == net
    assert ["Kerbs" in n["line"] for n in out["lines_not_priced"]] == [True]
    assert "1 line(s) are not in the net amount" in out["warning"]


@pytest.mark.parametrize("amount", ["1.250", "to follow"])
def test_an_unread_amount_is_asked_for(amount):
    out = _variation(description="Paving", amount=amount, variation_data="none")
    assert out["status"] == "error"
    assert repr(amount) in out["error"]


@pytest.mark.parametrize("rate, priced, left", [("1.250", 0, 1), ("180", 1, 0)])
def test_an_asked_line_that_cannot_be_read_is_kept_as_written(rate, priced, left):
    unread = []
    lines = construction_boq._parse_vo_priced_lines(f"ADD: cable 20 m @ AED {rate}/m", unread)
    assert (len(lines), len(unread)) == (priced, left)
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


@pytest.mark.parametrize("rate, read", [("31.50", 1.25), ("2,5", 1250.0)])
def test_a_quantity_that_reads_two_ways_is_settled_by_the_bill_or_reported(tmp_path, rate, read):
    settled, alone = tmp_path / "settled.csv", tmp_path / "alone.csv"
    settled.write_text(f'Description,Unit,Qty,Rate\nWalls,m3,1.250,"{rate}"\n', encoding="utf-8")
    alone.write_text("Description,Unit,Qty,Rate\nWalls,m3,1.250,2\nSlab,m3,3,2\n", encoding="utf-8")
    assert _BLOCK._parse_csv_sync(str(settled), {})["line_items"][0]["quantity"] == read
    out = _BLOCK._parse_csv_sync(str(alone), {})
    assert (out["item_count"], out["total_cost"]) == (1, 6.0)
    assert out["skipped_items"] == [{"description": "Walls", "raw_value": "1.250"}]
    assert [w for w in out["warnings"] if w.startswith("1 row left out")]


@pytest.mark.parametrize("unit, left", [("m", 1), ("nr", 1), ("", 0)])
def test_an_unpriced_row_with_a_unit_and_no_quantity_is_no_heading(unit, left):
    out = _frame(["Description", "Unit", "Qty", "Rate"], ["Kerb", unit, "", ""], ["Walls", "m3", "2", "5"])
    assert len(out.get("rows_left_out", [])) == left


_PDF_HEADER = ["Item", "Description", "Unit", "Qty", "Rate", "Amount"]
_PDF_ROWS = [["1", "Excavation item", "m3", "120", "25", "3,000"], ["2", "Kerb", "m", "80", "30", "2,400"],
             ["3", "Paint", "m2", "10", "12", "120"]]


@pytest.mark.parametrize("pages, count, total", [
    ([[_PDF_HEADER, _PDF_ROWS[0]], [_PDF_ROWS[1], _PDF_ROWS[2]]], 3, 5520.0),
    ([[_PDF_HEADER, _PDF_ROWS[0]], [_PDF_ROWS[1]]], 2, 5400.0),
    ([[_PDF_HEADER, _PDF_ROWS[0]], [_PDF_HEADER, _PDF_ROWS[1]]], 2, 5400.0),
])
def test_a_page_without_the_header_keeps_its_first_row(monkeypatch, pages, count, total):
    pdfplumber = pytest.importorskip("pdfplumber")

    class _Page:
        def __init__(self, table):
            self.table = table

        def extract_tables(self):
            return [self.table]

        def close(self):
            """Nothing to release."""

    class _Pdf:
        def __init__(self):
            self.pages = [_Page(t) for t in pages]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(pdfplumber, "open", lambda path: _Pdf())
    out = _BLOCK._parse_pdf_pages("bill.pdf", {}, float("inf"))
    assert (out["item_count"], out["total_cost"]) == (count, total)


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


@pytest.mark.parametrize("quantities, unread, total", [(["40 cu m", "1.250"], 1, 1240.0), (["as drawn", "tbc", "2"], 2, 62.0)])
def test_pricing_bill_lines_names_each_unread_quantity(quantities, unread, total):
    lines = [{"description": "Excavation", "unit": "m3", "quantity": q} for q in quantities]
    out = asyncio.run(_container().benchmark_lookup({}, {"line_items": [*lines, "a loose note"],
                                                         "asset_type": "Buildings/Towers", "currency": "AED"}))
    assert (out["summary"]["no_quantity"], out["summary"]["grand_total"]) == (unread, total)
    assert [p["qty"] for p in out["priced_items"] if "quantity_as_written" in p] == [None] * unread
    assert "a loose note" in out["warnings"][0]
    assert f"{unread} line(s) hold no quantity" in out["warnings"][1]


@pytest.mark.parametrize("parsed, no_quantity, inferred, said", [
    ({"warnings": ["1 row left out"]}, 2, 0, ["1 row left out", "2 lines hold no readable quantity"]),
    ({}, 0, 3, ["3 lines state no unit"]), ({}, 0, 0, [])])
def test_bill_reading_notes(parsed, no_quantity, inferred, said):
    notes = exports._bill_reading_notes(parsed, {"no_quantity": no_quantity, "unit_inferred": inferred})
    assert [n.startswith(s) for n, s in zip(notes, said)] == [True] * len(said)
    assert len(notes) == len(said)


@pytest.mark.parametrize("name, cell", [("quantity", "Lot"), ("rate", "as quoted"), ("amount", "1.250")])
def test_the_bill_check_flags_a_cell_it_cannot_read(name, cell):
    row = {"description": "Walls", "quantity": "2", "rate": "5", "amount": "10", name: cell}
    report = boq_validation.validate_boq([row, "not a row"])
    said = [f.description for f in report.flags if f.kind == "input_unparseable"]
    assert said == [f"Row 1 (Walls): the {name} {cell!r} could not be read as one number", "Row 2: not a dict (str)"]


# ---- units: the work named, not the thing it is done for ---------------------

@pytest.mark.parametrize("line, head, unit", [
    ("Excavation in trenches for ducts", "Excavation", "m3"), ("Backfill around chambers", "Backfill", "m3"),
    ("Hardcore under tiles", "Hardcore", "m3"), ("Concrete to lift pits and lifts", "Concrete", "m3"),
    ("Formwork to concrete slab", "Formwork", "m2"), ("Insulation to pipes", "Insulation", "m"),
    ("Excavate for pipes, lay pipes and backfill", "Excavate", "m"), ("Concrete pipes in trench", "Concrete pipes", "m"),
    ("Concrete block wall", "Concrete block wall", "m2"), ("", "", None)])
def test_bulk_work_keeps_its_unit_whatever_it_is_done_for(line, head, unit):
    assert boq_units.work_named(line) == head
    assert boq_units.infer_unit(line) == unit
    assert boq_units._unit_of_words(head) in (unit, "m2", "m3")


@pytest.mark.parametrize("description", ["Excavation in trenches for ducts", "Backfill around chambers"])
def test_bulk_work_with_no_unit_is_priced_by_volume(description):
    priced, summary = boq_pricing.price_line_items([{"description": description, "quantity": 40}], "Buildings/Towers", "AED")
    assert (priced[0]["unit"], priced[0]["rate"], summary["grand_total"]) == ("m3", 31.0, 1240.0)
    assert summary["unit_inferred"] == 1


@pytest.mark.parametrize("written, name", [
    ("cubic metre", "m3"), ("Cubic Meters", "m3"), ("square metres", "m2"), ("sq. m", "m2"), ("linear metre", "m"),
    ("running meters", "m"), ("month", "months"), ("kilograms", "kg"), ("kilometre", "kilometre"), ("mm", "mm")])
def test_a_unit_written_out_is_the_same_unit(written, name):
    assert boq_units.canon_unit(written) == name
    assert boq_units._written_out(name) == name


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
    ("concrete kerb", None, "measured per m;"), ("concrete blocks", None, "measured per m2;")])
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
    ("M12.5 mortar bedding", []), ("M7.5 and M12.5 mortars", []), ("grades M7.5, M12.5 and M17.5", []),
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


@pytest.mark.parametrize("text, group", [("ready mix", "concrete_cast_in_situ"), ("masonry", "bricklayer")])
def test_one_near_group_shows_its_rates_unconfirmed(text, group):
    out = _CAT.estimate_cost(text, 2)
    assert (out["rate"], out["total"], out["near_match"]["group"]) == (None, None, group)
    assert out["near_match"]["low"] <= out["near_match"]["mid"] <= out["near_match"]["high"]
    assert "not confirmed" in out["note"]
    assert _CAT.estimate_cost("zzz qqq", 2)["group"] == "UNKNOWN"


# ---- the same comma in a score, a measurement and a quantity in a text --------

@pytest.mark.parametrize("cell, read", [("82,5", 82.5), ("7,25", 7.25), ("1,200", 1200.0), ("90", 90.0), (True, None),
                                        (None, None), ("good", None)])
def test_a_score_keeps_its_decimal_comma(cell, read):
    assert tender_formulas._score_number(cell) == read


@pytest.mark.parametrize("cell, mm", [("2,5", 2.5), ("1,200", 1200.0), ({"value": "0,75", "unit": "m"}, 750.0)])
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
