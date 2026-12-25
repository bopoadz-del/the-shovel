"""Points to check: bill readers and prices.

Each test here states a reading rule for a whole class, on two or more sets of
figures or words, and goes red when the fix behind it is taken out.

Benchmark block (app/blocks/historical_benchmark.py): _normalize, _same_word,
_holds_words, _match_item, _held_units_per, _project_factor, _project_note and
HistoricalBenchmarkBlock.process; its caller generate_cost_estimate.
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
