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
"""

from __future__ import annotations

import asyncio

import pytest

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
from app.lib import boq_pricing, boq_units
from app.lib import construction_catalog as catalogue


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
    ("concrete blockwork", "m2", "blockwork", 45.0),
    ("concrete blockwork", "m3", "concrete", 150.0),
    ("formwork to concrete walls", "m2", "formwork", 35.0),
    ("steel formwork", "kg", "steel", 1.0),
])
def test_two_rows_named_the_unit_asked_decides(name, unit, row, base):
    out = _lookup(item=name, unit=unit)
    assert out["status"] == "success"
    assert out["matched_key"] == row
    assert out["rates"]["base"] == base
    assert len(out["rows_named"]) == 2


@pytest.mark.parametrize("name, rows", [
    ("concrete blockwork", ["blockwork", "concrete"]),
    ("formwork to concrete walls", ["concrete", "formwork"]),
    ("asphalt over backfill", ["asphalt", "backfill"]),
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
    ({"concrete blockwork": 50}, "more than one benchmark row"),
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
    ("scaffolding", "per m2 of scaffold"), ("chilled beam", "not recorded with the rate"),
    ("urinal", "not recorded with the rate"), ("dishwasher", "not recorded with the rate")])
def test_an_estimate_says_what_its_rate_is_measured_on(text, said):
    assert said in _CAT.estimate_cost(text, 5)["basis"]


@pytest.mark.parametrize("mark", sorted(
    {g.unit for g in catalogue.DEFAULT_MATERIALS if "_" in g.unit}))
def test_the_knowledge_note_explains_every_marked_unit(mark):
    note = catalogue.to_knowledge_markdown()
    assert f"- {mark}: " in note
    assert "- scaffolding system: " in note
    assert "without an operator" in note
