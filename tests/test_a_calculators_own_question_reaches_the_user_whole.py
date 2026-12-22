"""A calculator's own question reaches the user whole.

Lane 2 + lane 5 on 838e85a (6/6): an out-of-range percent got "The bulking
given (150%) is outside what the Excavation volume calculator accepts." --
no range, no question. The calculator's question states its range (now
"1 to 2, as a ratio") and asks "What bulking factor ... should I use?"; the driver released it, and the exit figure check
removed the range it could not source, and the question with it. The
platform's own words come from the tool's result and keep their figures; the
model's words are checked as before. Invented pit.
"""
import pytest

from tests.lane5_core_support import answer_text, call, drive, install_driver_stream


def test_an_out_of_range_percent_states_the_range_and_asks(monkeypatch):
    install_driver_stream(monkeypatch)
    # The bulking factor is the multiplier, 1 to 2 (owner's policy 12 Dec,
    # C3): bulking of +150% is a factor of 2.5, outside that range.
    events, _ = drive(monkeypatch, "Pit 10 x 8 x 3 m, bulking 150%. Loose volume?", [
        {"content": "", "tool_calls": [call("construction_calc", {"calculation": "excavation_volume", "params": {
            "length_m": 10, "width_m": 8, "depth_m": 3, "bulking_factor": 2.5}}, "c1")]},
        {"content": "It is outside the range."},
    ])
    text = answer_text(events)
    assert "1 to 2" in text and "(2.5)" in text
    assert "?" in text and "What bulking factor (1.25 for +25 percent) should I use" in text


@pytest.mark.parametrize("figure", ["987.65 m3", "412.5 m3"])
def test_the_models_own_unbacked_figure_is_shown_and_marked(monkeypatch, figure):
    install_driver_stream(monkeypatch)
    events, _ = drive(monkeypatch, "What is the loose volume of a 10 x 8 x 3 m pit?", [
        {"content": f"The loose volume is {figure}."},
    ])
    assert f"The loose volume is {figure}." in answer_text(events)
    end = [e for e in events if e.get("type") == "end"][0]
    assert [(e["figure"], e["flag"]) for e in end["provenance"]] == [(figure, "no step result holds this figure")]
