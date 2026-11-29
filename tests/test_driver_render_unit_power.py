"""A unit's power is not a figure the answer states.

The digit of "m3" or "m2" written after a figure was read as a figure of the
answer: "7.875 m3" counted as showing month 3 of a tool's rows, so the
answer got a table it never showed. Four checks read the answer's figures
through ``render._numbers`` (rows shown, rows carried, a calculation
carried, the cited entries) and take the fix there. The release check of a
turn whose tools all failed (``loop._release``) reads them through
``llm_memory.figure_values`` instead; that reader is left as it is here (it
is meant to refuse more, never less), so it still counts the digit of "m3".
Whether the digits glued to letters are a unit's power is answered by the
converter's own unit table, not by a list of spellings here.
"""
import pytest

from app.agents.driver import render
from tests.test_periods_are_rows_in_the_answer import ROWS, _row_lines, _turn
from tests.test_driver_mode import _stream_through_call  # noqa: F401 -- the harness's autouse stream fixture

MONTHS = [{"month": 2, "billing": 0.0}, {"month": 3, "billing": 0.0}]


@pytest.mark.parametrize("text,figures", [
    ("The pour is 7.875 m3.", [7.875]),
    ("Area 12 m2 and 40 ft2.", [12.0, 40.0]),
    ("A load of 3 kN/m2 on the slab", [3.0]),
    ("Output 5 m3/day", [5.0]),
    ("1.2 cm3 and 4 mm2", [1.2, 4.0]),
])
def test_a_unit_power_is_not_read_as_a_figure(text, figures):
    assert render._numbers(text) == figures


@pytest.mark.parametrize("text,figures", [
    ("Rows B10 and Bill5", [10.0, 5.0]),          # a code is no unit
    ("AED1000 in total", [1000.0]),               # an amount written onto its currency
    ("CO2 at 2 t", [2.0, 2.0]),                   # letters and digits the converter does not know
    ("In month 3 nothing", [3.0]),                # a figure after a space
    ("1/2 of 3", [1.0, 2.0, 3.0]),                # a slash between figures
    ("", []),
    (None, []),
])
def test_digits_that_are_no_unit_power_stay_figures(text, figures):
    assert render._numbers(text) == figures


@pytest.mark.parametrize("answer", ["The volume is 7.875 m3.", "The slab area is 40.5 m2."])
def test_a_unit_digit_does_not_show_a_list(answer):
    assert not render.rows_presented(MONTHS, answer)


@pytest.mark.parametrize("answer", ["In month 3 nothing is billed.", "Month 2: nil."])
def test_a_real_figure_still_shows_the_list(answer):
    assert render.rows_presented(MONTHS, answer)


def test_rows_carried_does_not_take_the_unit_digit_for_a_row_figure():
    rows = [{"month": 3, "volume": 7.875}, {"month": 2, "volume": 4.5}]
    assert not render.rows_carried(rows, "Pour 7.875 m3\nPour 4.5 m2")
    assert render.rows_carried(rows, "Month 3: 7.875 m3\nMonth 2: 4.5 m2")


@pytest.mark.parametrize("figure", [3, 2])
def test_a_calculation_is_not_carried_by_a_unit_digit(figure):
    env = {"status": "success", "calculation": "electrical_installation_sequence",
           "result": {"total_days": figure}}
    assert not render.carried(env, {}, "The pour is 7.875 m3 and the slab 40 m2.")
    assert render.carried(env, {}, f"It takes {figure} days; the pour is 7.875 m3.")


@pytest.mark.parametrize("answer", [
    "Billing is priced per m3 of concrete; the peak is in the first month.",
    "Billing is priced per m2 of slab; the peak is in the first month.",
])
def test_a_driver_turn_with_a_unit_digit_gets_no_table(monkeypatch, answer):
    text = _turn(monkeypatch, answer)
    assert "first month" in text and not _row_lines(text), text


@pytest.mark.parametrize("answer", [
    "Month 3 billing is 394,250, priced per m2 of slab.",
    "Month 2 billing is 395,250, priced per m3 of concrete.",
])
def test_a_driver_turn_that_shows_one_month_sideways_still_gets_the_table(monkeypatch, answer):
    text = _turn(monkeypatch, answer)
    assert len(_row_lines(text)) == len(ROWS) + 1, text

def _entries_msg(entry):
    import json
    return {"role": "tool", "name": "knowledge_lookup",
            "content": json.dumps({"name": "knowledge_lookup", "ok": True, "result": {"entries": [entry]}})}


@pytest.mark.parametrize("figure", [3, 2])
def test_a_cited_entry_is_not_used_by_a_unit_digit(figure):
    # sources.cited_entry_rows reads the answer's figures through render._numbers:
    # an entry whose computed figure is 3 (or 2) is not shown as used by "m3" (or "m2").
    from app.agents.driver.sources import cited_entry_rows
    entry = {"id": "r-7", "result": figure, "credibility_tier": 2,
             "provenance": {"source": "Formula register"}}
    trail = [_entries_msg(entry)]
    assert cited_entry_rows(trail, "The pour is 7.875 m3 and the slab 40 m2.") == []
    shown = cited_entry_rows(trail, f"The factor is {figure}; the pour is 7.875 m3.")
    assert len(shown) == 1, shown


def _period_table(rows, unit):
    return "\n".join(f"Month {i}: billing {i}.5 {unit}, total {i},000 AED." for i in range(1, rows + 1))


@pytest.mark.parametrize("unit,rows", [("m2", 3000), ("m3", 4000)])
def test_a_long_answer_is_read_in_linear_time(unit, rows):
    """Each figure reads only the letters touching it, not the text before
    it: a long table of figures is read about as fast as a short one. The
    look-back from the start of the text took 23 s on 100k chars."""
    import time

    text = _period_table(rows, unit)
    assert len(text) > 100_000
    began = time.perf_counter()
    figures = render._numbers(text)
    took = time.perf_counter() - began
    assert len(figures) == 3 * rows
    assert 2 not in figures[2::3] and 3 not in figures[2::3]
    assert took < 2.0, took


@pytest.mark.parametrize("text,figures", [
    ("m3 7", [7]),           # the letters start the text
    ("7 m2", [7]),
    ("x" * 5000 + "m3 4", [3, 4]),   # a long run of letters is no unit
    ("q" * 5000 + " m2 4", [4]),
])
def test_the_letters_touching_the_digits_decide(text, figures):
    assert render._numbers(text) == figures


@pytest.mark.parametrize("text,figures,asked", [
    ("7 and 12", [7.0, 12.0], []),
    ("about 3.5, then -4", [3.5, -4.0], []),
    ("7 m2", [7.0], ["m2"]),
    ("12 kN/m3 and 9", [12.0, 9.0], ["m3"]),
])
def test_render_unit_power_asks_the_converter_only_about_letters_with_digits(monkeypatch, text, figures, asked):
    """A figure with no letters touching it is a figure, whatever the
    converter would say about its digits alone: the converter is asked only
    about letters written onto digits."""
    from app.agents.base.formulas import construction_formulas_planning as planning

    seen = []

    def every_piece_is_a_unit(piece):
        seen.append(piece)
        return "unit"

    monkeypatch.setattr(planning, "parse_unit", every_piece_is_a_unit)
    assert render._numbers(text) == figures
    assert seen == asked


@pytest.mark.parametrize("text,figures", [
    ("Volume 7.875 M3", [7.875]),     # a unit written in capitals
    ("Area 40.5 FT2", [40.5]),
    ("I = 8.5 mm4", [8.5]),           # a second moment of area
    ("2 cm4 and 6", [2.0, 6.0]),
    ("Z = 120 in3", [120.0]),         # a cubic inch, as a section modulus
])
def test_any_power_the_converter_knows_in_any_case(text, figures):
    assert render._numbers(text) == figures


def _boq(rows):
    return "\n".join(f"{i}.{i % 9} Item {i} | {i * 3} m3 | rate {i}.25 AED/m2 | amount {i * 75},000" for i in range(1, rows + 1))


@pytest.mark.parametrize("text,count", [
    (_boq(1000), 5000),
    ("x" * 4000 + " " + " ".join(str(i) for i in range(1, 21)), 20),   # a long run of letters before the figures
], ids=["bill_of_1000_rows", "letters_before_figures"])
def test_render_numbers_reads_a_long_bill_quickly(text, count):
    import time

    began = time.perf_counter()
    figures = render._numbers(text)
    took = time.perf_counter() - began
    assert len(figures) == count
    assert took < 0.5, took
