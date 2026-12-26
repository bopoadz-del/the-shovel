"""CORE credit line: display labels, the user's units, and no dumped defaults."""
from __future__ import annotations

import json

import pytest

from tests.lane5_core_support import Param, answer_text, call, drive, registered


@pytest.fixture(autouse=True)
def _driver_stream(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)


def _echo_value(messages):
    try:
        payload = json.loads(messages[-1]["content"])
    except ValueError:  # the model reads a calculation as prose: take the run's own result
        from tests.lane5_core_support import _TOOL_RESULTS

        payload = _TOOL_RESULTS[-1]
    result = payload.get("result") or {}
    inner = result.get("result") if isinstance(result, dict) else None
    value = (inner or {}).get("value")
    return {"content": f"The stored total is {value}."}


def test_the_source_line_uses_the_display_label(monkeypatch):
    name = "lane5_credit_label"

    def fn(span_m: float) -> dict:
        return {"value": span_m}

    user = "calculate the qxnet credit reach clear span 12 m"
    with registered(name, fn, "Qxnet credit reach", {
        "span_m": Param("m", lo=0, hi=1e6, label="clear span"),
    }, {"value": "m"}):
        events, _seen = drive(monkeypatch, user, [
            {"content": "", "tool_calls": [call("construction_calc", {
                "calculation": name, "span_m": 12,
            }, "c1")]},
            _echo_value,
        ])
    text = answer_text(events)
    assert "clear span" in text
    assert "span_m" not in text


@pytest.mark.parametrize("factor, shown", [(1.25, "125%"), (1.4, "140%")])
def test_a_default_is_said_once_by_its_label_and_not_as_an_input(monkeypatch, factor, shown):
    """A value the calculator took by itself is told to the reader as an
    assumption, once and by its label. It is not listed in the credit line as
    if the user had given it."""
    name = "lane5_credit_default"

    def fn(span_m: float, blend_f: float = factor) -> dict:
        return {"value": span_m * blend_f, "blend_f": blend_f}

    user = "calculate the qxnet credit scale clear span 4 m"
    with registered(name, fn, "Qxnet credit scale", {
        "span_m": Param("m", lo=0, hi=1e6, label="clear span"),
        "blend_f": Param("fraction", lo=0, hi=10, label="scale factor"),
    }, {"value": "m"}):
        events, _seen = drive(monkeypatch, user, [
            {"content": "", "tool_calls": [call("construction_calc", {
                "calculation": name, "span_m": 4,
            }, "c1")]},
            _echo_value,
        ])
    text = answer_text(events)
    credit = next(line for line in text.splitlines() if line.startswith("Source: Qxnet credit scale"))
    assert "clear span 4 m" in credit and "scale factor" not in credit
    assert text.count("scale factor") == 1 and shown in text and "assumed default" in text
    assert "blend_f" not in text


@pytest.mark.parametrize("args, shown", [
    ({"span_m": "10 ft"}, "clear span 10 ft"), ({"span_m": "25 ft"}, "clear span 25 ft"),
    # Nobody named the input: the run read it from the words, and the credit
    # shows what it used.
    ({"text": "clear span 10 ft"}, "clear span 3.048 m"), ({"text": "clear span 20 ft"}, "clear span 6.096 m"),
])
def test_the_credit_line_shows_the_input_as_given_or_as_read(monkeypatch, args, shown):
    name = "lane5_credit_unit"

    def fn(span_m: float) -> dict:
        return {"value": span_m}

    user = "calculate the qxnet credit length " + str(args.get("text") or f"clear span {args.get('span_m')}")
    with registered(name, fn, "Qxnet credit length", {
        "span_m": Param("m", lo=0, hi=1e6, label="clear span"),
    }, {"value": "m"}):
        events, _seen = drive(monkeypatch, user, [
            {"content": "", "tool_calls": [call("construction_calc", {
                "calculation": name, **({"text": user} if "text" in args else args),
            }, "c1")]},
            _echo_value,
        ])
    text = answer_text(events)
    assert f"Source: Qxnet credit length — platform calculator ({shown})" in text
