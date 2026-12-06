"""The named-calculator note is retired (D8): an ask that names a platform
calculator gets no system line built from its words; the model chooses from
the tool block alone and still runs the calculator. Synthetic calculators,
scripted model."""
from __future__ import annotations

import pytest

from tests.lane5_core_support import Param, call, drive, registered


def _gate(blend: float) -> dict:
    return {"value": blend * 2}


_INPUTS = {"blend": Param("ratio", lo=0, hi=1, label="blend")}


@pytest.mark.parametrize("name,display,blend", [
    ("lane5_named_gate", "Qxnet blend gate", 0.4),
    ("lane5_named_vane", "Zorvel vane ratio", 0.3),
])
def test_an_ask_that_names_a_calculator_gets_no_note(monkeypatch, name, display, blend):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)
    with registered(name, _gate, display, _INPUTS, {"value": "ratio"}):
        _events, seen = drive(monkeypatch, f"What is the {display.lower()} for a blend of {blend}?", [
            {"content": "", "tool_calls": [call("construction_calc", {
                "calculation": name, "params": {"blend": blend}}, "c1")]},
            {"content": f"The result is {blend * 2:g}."},
        ])
    first = seen[0]["messages"]
    assert not [m for m in first if m.get("role") == "system"
                and "names the platform calculator" in m["content"]]
    assert first[-1]["role"] == "user"  # the ask stays the last message
    assert len(seen) == 2  # the model still ran the calculator, then answered


def test_an_ask_that_names_no_calculator_gets_no_note(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)
    _events, seen = drive(monkeypatch, "Summarise the meeting notes.", [{"content": "Done."}])
    assert not [m for m in seen[0]["messages"] if m.get("role") == "system"
                and "names the platform calculator" in m["content"]]
