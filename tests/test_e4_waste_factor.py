"""Live UI pack E4: raft 30×20×1.5 m including documented waste → 945 m3.

Live on 567147a (Master Corpus / theshovel.ai), construction-pm:

    "Concrete volume for a raft 30x20x1.5 m including your documented
     waste factor."

    Actual FAIL: net 900; waste factor missing.
    Expect: 945 (net 900 × documented 5%).

THE CAUSE. Leftover L6 aliased unnamed L×W×D to excavation_volume, which
returns bank volume only. E4 is a concrete/raft ask; the calc path must
pin concrete_volume.

Owner's policy 12 Dec 2026 (P1, C3): waste is a commercial choice and is
never assumed. The frozen E4 wording names no figure, so it now answers the
net 900 m3 and says that no waste percent was given and none is assumed.
The same ask with the waste stated ("of 5%") answers 945 (900 x 1.05).

These tests pin the machinery (no live LLM, no corpus).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.runtime import (
    _final_text_needs_forced_retry,
    _graft_composed_concrete_volume,
    _looks_like_search_preamble,
    _looks_like_self_contained_calculation,
    _postprocess_answer,
    _recover_answer_from_tool_messages,
    _should_force_synthesis,
    _text_needs_tool_recovery,
)
from app.containers.construction import ConstructionContainer
from app.lib import construction_formulas as _cf
from app.lib.construction_formulas_quantities import (
    answer_states_volume,
    compose_concrete_volume_from_ask,
    format_concrete_volume_line,
    looks_like_concrete_volume_ask,
    parse_lwt_metres,
    resolve_concrete_volume_calc,
)

E4_ASK_ASCII = (
    "Concrete volume for a raft 30x20x1.5 m including your documented "
    "waste factor."
)
E4_ASK_UNICODE = (
    "Concrete volume for a raft 30×20×1.5 m including your documented "
    "waste factor."
)
# The same ask with the documented figure stated in it.
E4_STATED_ASCII = (
    "Concrete volume for a raft 30x20x1.5 m including your documented "
    "waste factor of 5%."
)
E4_STATED_UNICODE = (
    "Concrete volume for a raft 30×20×1.5 m including your documented "
    "waste factor of 5%."
)
# (ask, headline volume, with-waste volume): no figure -> net only.
E4_ASCII_CASES = [(E4_ASK_ASCII, 900.0, None), (E4_STATED_ASCII, 945.0, 945.0)]
E4_UNICODE_CASES = [(E4_ASK_UNICODE, 900.0, None), (E4_STATED_UNICODE, 945.0, 945.0)]
L6_ASK = (
    "Stay on smart-orchestrator. Bank volume of a rectangular trench "
    "14.5 m long by 3.2 m wide by 1.75 m deep."
)

FIXTURES = Path(__file__).parent / "fixtures" / "ui_phys"
CATALOG = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))


def _volume(payload: dict):
    inner = payload.get("result") or payload
    if isinstance(inner, dict) and isinstance(inner.get("result"), dict):
        inner = inner["result"]
    if not isinstance(inner, dict):
        return None
    return inner.get("volume_m3", inner.get("volume_with_waste_m3"))


def _with_waste(payload: dict):
    inner = payload.get("result") or payload
    if isinstance(inner, dict) and isinstance(inner.get("result"), dict):
        inner = inner["result"]
    if not isinstance(inner, dict):
        return None
    return inner.get("volume_with_waste_m3")


def _net(payload: dict):
    inner = payload.get("result") or payload
    if isinstance(inner, dict) and isinstance(inner.get("result"), dict):
        inner = inner["result"]
    if not isinstance(inner, dict):
        return None
    return inner.get("net_volume_m3")


# ── the instrument ──────────────────────────────────────────────────────────


def test_e4_fixture_ask_is_the_instrument_wording():
    """The battery question is frozen. Do not tidy it."""
    assert CATALOG["cases"]["E4"]["ask"] == E4_ASK_UNICODE


def test_e4_still_routes_to_the_calculator():
    assert _looks_like_self_contained_calculation(E4_ASK_ASCII)
    assert _looks_like_self_contained_calculation(E4_ASK_UNICODE)


# ── detectors ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ask", [E4_ASK_ASCII, E4_ASK_UNICODE])
def test_e4_is_a_concrete_volume_ask(ask):
    assert looks_like_concrete_volume_ask(ask)


def test_leftover_l6_is_not_stolen_as_concrete():
    """Mutation killed: matching any 'volume' ask, which would send L6
    to concrete_volume and apply a 5% waste that earthwork does not use."""
    assert not looks_like_concrete_volume_ask(L6_ASK)
    assert not looks_like_concrete_volume_ask(
        "Bank volume of a rectangular trench 14.5 x 3.2 x 1.75"
    )


@pytest.mark.parametrize(
    "text,want",
    [
        ("30x20x1.5 m", (30.0, 20.0, 1.5)),
        ("30×20×1.5 m", (30.0, 20.0, 1.5)),
        ("30 x 20 x 1.5 m", (30.0, 20.0, 1.5)),
        ("30*20*1.5", (30.0, 20.0, 1.5)),
        (E4_ASK_ASCII, (30.0, 20.0, 1.5)),
        (E4_ASK_UNICODE, (30.0, 20.0, 1.5)),
        ("no dimensions here", None),
    ],
)
def test_lwt_chain_parses_e4_dims(text, want):
    assert parse_lwt_metres(text) == want


# ── the calculator ──────────────────────────────────────────────────────────


# net 900 m3 with 5% waste is 945 (900 x 1.05); with 10% it is 990 (900 x 1.10).
@pytest.mark.parametrize("waste, with_waste", [(5, 945.0), (10, 990.0)])
def test_named_concrete_volume_applies_the_waste_given(waste, with_waste):
    r = _cf.run_calculation(
        "concrete_volume",
        {"length_m": 30, "width_m": 20, "thickness_m": 1.5, "waste_percent": waste},
    )
    assert r.get("status") == "success", r
    assert r["calculation"] == "concrete_volume"
    assert _net(r) == pytest.approx(900.0)
    assert _volume(r) == pytest.approx(with_waste)
    # K-T5: the percent is what the envelope says it applied, and the
    # with-waste volume is net x (1 + that percent / 100) -- structure, not a pin.
    wp = r["result"]["waste_percent"]
    assert _volume(r) == pytest.approx(_net(r) * (1 + wp / 100))


# 30 x 20 x 1.5 = 900 m3; 20 x 10 x 0.5 = 100 m3.
@pytest.mark.parametrize("length, width, thickness, net", [(30, 20, 1.5, 900.0), (20, 10, 0.5, 100.0)])
def test_named_concrete_volume_assumes_no_waste(length, width, thickness, net):
    """No waste percent given: the net volume, no with-waste volume, and the
    result says the waste percent is needed for it (policy P1)."""
    r = _cf.run_calculation(
        "concrete_volume",
        {"length_m": length, "width_m": width, "thickness_m": thickness},
    )
    assert r.get("status") == "success", r
    assert _net(r) == pytest.approx(net)
    assert _volume(r) == pytest.approx(net)
    assert _with_waste(r) is None
    assert "waste_percent" in r["result"]["waste_not_given"]
    assert "waste_percent" not in r["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ask, volume, with_waste", E4_ASCII_CASES)
async def test_e4_text_only_construction_calc_is_concrete(ask, volume, with_waste):
    """The live hat often passes the user ask as ``text`` and no calculator
    name. Before this fix leftover L6 either errored or returned bank 900."""
    r = await ConstructionContainer().construction_calc(
        {"text": ask},
        {"action": "construction_calc", "text": ask},
    )
    assert r.get("status") == "success", r
    assert r.get("calculation") == "concrete_volume"
    assert _net(r) == pytest.approx(900.0)
    assert _volume(r) == pytest.approx(volume)
    assert _with_waste(r) == (None if with_waste is None else pytest.approx(with_waste))


@pytest.mark.asyncio
@pytest.mark.parametrize("ask, volume, with_waste", E4_UNICODE_CASES)
async def test_e4_unicode_times_sign_is_concrete(ask, volume, with_waste):
    r = await ConstructionContainer().route(
        "construction_calc",
        {},
        {"action": "construction_calc", "text": ask},
    )
    assert r.get("status") == "success", r
    assert _net(r) == pytest.approx(900.0)
    assert _volume(r) == pytest.approx(volume)
    assert _with_waste(r) == (None if with_waste is None else pytest.approx(with_waste))


@pytest.mark.asyncio
@pytest.mark.parametrize("ask, volume, with_waste", E4_ASCII_CASES)
async def test_e4_formula_string_is_not_excavation(ask, volume, with_waste):
    """Leftover L6 treats a bare 3-number formula as excavation_volume.
    The same shape plus a concrete/raft ask must not."""
    r = await ConstructionContainer().route(
        "construction_calc",
        {},
        {
            "action": "construction_calc",
            "formula": "30 * 20 * 1.5",
            "text": ask,
        },
    )
    assert r.get("status") == "success", r
    assert r.get("calculation") == "concrete_volume"
    assert _volume(r) == pytest.approx(volume)
    assert _with_waste(r) == (None if with_waste is None else pytest.approx(with_waste))
    inner = r.get("result") or {}
    assert "bank_volume_m3" not in inner


@pytest.mark.parametrize("ask, volume, with_waste", E4_ASCII_CASES)
def test_run_calculation_redirects_excavation_name_when_ask_is_e4(ask, volume, with_waste):
    """The model names leftover L6's calculator and still passes the ask."""
    r = _cf.run_calculation(
        "excavation_volume",
        {
            "length_m": 30,
            "width_m": 20,
            "depth_m": 1.5,
            "text": ask,
        },
    )
    assert r.get("status") == "success", r
    assert r.get("calculation") == "concrete_volume"
    assert _net(r) == pytest.approx(900.0)
    assert _volume(r) == pytest.approx(volume)
    assert _with_waste(r) == (None if with_waste is None else pytest.approx(with_waste))


def test_unnamed_earthwork_formula_stays_excavation():
    """Fence: a 3-number formula with no concrete/raft words is still L6."""
    r = _cf.run_calculation(
        None,
        {"formula": "14.5 * 3.2 * 1.75", "text": L6_ASK},
    )
    # resolve must not pin concrete_volume; leftover L6 inference lives
    # on the container. Direct run_calculation with name=None stays unknown
    # unless the ask itself is concrete.
    assert r.get("status") == "error", r
    assert "Unknown calculation" in (r.get("error") or "")


def test_resolve_is_a_no_op_for_leftover_l6():
    calc, params = resolve_concrete_volume_calc(
        None, {"length_m": 14.5, "width_m": 3.2, "depth_m": 1.75}, L6_ASK,
    )
    assert calc is None
    assert params.get("waste_percent") in (None, 0, 0.0) or "waste_percent" not in params
    assert "waste_factor" not in params


# ── kill switch / mutation ──────────────────────────────────────────────────


def test_mutation_resolve_no_op_leaves_excavation_900():
    """If resolve is a no-op, the leftover-L6 name stays excavation and
    the FAIL (bank 900, no concrete volume) returns. Proves the redirect is
    what makes it a concrete volume."""
    r = _cf.CALCULATORS["excavation_volume"](
        length_m=30, width_m=20, depth_m=1.5,
    )
    assert r["bank_volume_m3"] == pytest.approx(900.0)
    assert "volume_with_waste_m3" not in r
    assert "waste_percent" not in r
    assert "waste_factor" not in r


@pytest.mark.asyncio
async def test_leftover_l6_trench_still_returns_81_2():
    r = await ConstructionContainer().route(
        "construction_calc",
        {},
        {
            "action": "construction_calc",
            "name": "excavation_volume",
            "length_m": 14.5,
            "width_m": 3.2,
            "depth_m": 1.75,
        },
    )
    assert r.get("status") == "success", r
    inner = r.get("result") or {}
    assert inner.get("bank_volume_m3") == pytest.approx(81.2)
    assert inner.get("volume_with_waste_m3") is None


@pytest.mark.asyncio
async def test_orchestrator_routes_e4_to_construction_calc():
    from app.blocks.smart_orchestrator import SmartOrchestratorBlock

    r = await SmartOrchestratorBlock().process({"user_message": E4_ASK_ASCII})
    assert r["status"] == "success"
    assert "construction_calc" in (r.get("action_queue") or []), r


# ── leftover E4 hang: validate preamble / never compose 945 ────────────────


E4_VALIDATE_PREAMBLE = "Let me validate…"
E4_VALIDATE_SENTENCE = (
    "Let me validate the volume against the documented waste factor."
)
E4_VALIDATING_STATUS = "Validating the calculation..."
E1_ASK = (
    "Calculate the delay damages per calendar day in SAR for the "
    "whole of the Works."
)
L4_CLAIM = (
    "office floor beam forty metres long on a fifty millimetre steel "
    "I-section carrying eight hundred kilonewtons per metre"
)


def _e4_msgs(ask: str = E4_ASK_UNICODE, extra: list | None = None) -> list:
    out = [{"role": "user", "content": ask}]
    if extra:
        out.extend(extra)
    return out


@pytest.mark.parametrize(
    "text",
    [E4_VALIDATE_PREAMBLE, E4_VALIDATE_SENTENCE, E4_VALIDATING_STATUS],
)
def test_e4_validate_preamble_is_not_an_answer(text):
    """Live leftover E4 hung on this promise and never wrote 945."""
    assert _looks_like_search_preamble(text), text
    assert _final_text_needs_forced_retry(text, user_message=E4_ASK_UNICODE)
    assert _text_needs_tool_recovery(text)


# net 900 m3: 5% stated -> 945 (900 x 1.05); 10% stated -> 990 (900 x 1.10).
@pytest.mark.parametrize("ask, waste, volume, shown", [
    (E4_STATED_UNICODE, 5.0, 945.0, "945"),
    (E4_ASK_UNICODE.replace("waste factor.", "waste factor of 10%."), 10.0, 990.0, "990"),
])
def test_compose_from_the_ask_is_945_when_the_waste_is_stated(ask, waste, volume, shown):
    composed = compose_concrete_volume_from_ask(ask)
    assert composed is not None
    assert composed["volume_m3"] == pytest.approx(volume)
    assert composed["net_volume_m3"] == pytest.approx(900.0)
    assert composed["waste_percent"] == pytest.approx(waste)
    assert shown in composed["line"]
    assert "waste" in composed["line"].lower()
    assert answer_states_volume(composed["line"], volume)


# No figure stated: the net only. 30 x 20 x 1.5 = 900 (945 would be +5%);
# 20 x 10 x 0.5 = 100 (105 would be +5%).
@pytest.mark.parametrize("ask, net, absent", [
    (E4_ASK_UNICODE, 900.0, "945"),
    (E4_ASK_UNICODE.replace("30×20×1.5", "20×10×0.5"), 100.0, "105"),
])
def test_compose_from_the_frozen_ask_is_net_900_and_says_no_waste_assumed(ask, net, absent):
    composed = compose_concrete_volume_from_ask(ask)
    assert composed is not None
    assert composed["volume_m3"] == pytest.approx(net)
    assert composed["net_volume_m3"] == pytest.approx(net)
    assert composed["waste_percent"] is None
    assert absent not in composed["line"]
    assert "none is assumed" in composed["line"]
    assert answer_states_volume(composed["line"], net)


@pytest.mark.parametrize("ask, want, absent", [
    (E4_ASK_UNICODE, "900 m³ net", "945"), (E4_STATED_UNICODE, "945", None)])
def test_graft_replaces_validate_preamble_with_the_volume(ask, want, absent):
    out = _graft_composed_concrete_volume(
        E4_VALIDATE_PREAMBLE, _e4_msgs(ask),
    )
    assert want in out
    assert "900" in out
    if absent:
        assert absent not in out
    assert "Let me validate" not in out


@pytest.mark.parametrize("ask, want", [(E4_ASK_ASCII, "900"), (E4_STATED_ASCII, "945")])
def test_graft_replaces_validate_sentence_with_the_volume(ask, want):
    out = _graft_composed_concrete_volume(
        E4_VALIDATE_SENTENCE, _e4_msgs(ask),
    )
    assert want in out
    assert _looks_like_search_preamble(out) is False


def test_already_composed_945_is_left_alone():
    already = (
        "Concrete volume including documented 5% waste: 945 m³ "
        "(net 900 × 1.05)."
    )
    assert _graft_composed_concrete_volume(already, _e4_msgs()) == already


@pytest.mark.parametrize("ask, want", [(E4_ASK_UNICODE, "900"), (E4_STATED_UNICODE, "945")])
def test_postprocess_cannot_hang_on_validate_preamble(ask, want):
    """The live path: sanitize left the promise, postprocess must compose."""
    out = _postprocess_answer(
        E4_VALIDATE_PREAMBLE,
        None,
        _e4_msgs(ask),
    )
    assert want in out
    assert "Let me validate" not in out


def test_recover_construction_calc_tool_when_validate_hangs():
    envelope = {
        "status": "success",
        "calculation": "concrete_volume",
        "result": {
            "volume_m3": 945.0,
            "net_volume_m3": 900.0,
            "waste_percent": 5.0,
            "note": "Net = 30*20*1.5 = 900.000 m3; +5% waste = 945.000 m3.",
        },
    }
    msgs = _e4_msgs(extra=[
        {"role": "tool", "name": "construction_calc", "content": json.dumps(envelope)},
    ])
    recovered = _recover_answer_from_tool_messages(E4_VALIDATE_PREAMBLE, msgs)
    assert "945" in recovered
    assert "Let me validate" not in recovered


def test_leftover_l6_is_not_composed_as_concrete():
    msgs = _e4_msgs(L6_ASK)
    assert compose_concrete_volume_from_ask(L6_ASK) is None
    assert _graft_composed_concrete_volume("Let me validate…", msgs) == (
        "Let me validate…"
    )


def test_leftover_e1_is_not_stolen_as_concrete_volume():
    msgs = [{"role": "user", "content": E1_ASK}]
    text = "Delay Damages are 0.1% of the Contract Price per calendar day."
    assert compose_concrete_volume_from_ask(E1_ASK) is None
    assert _graft_composed_concrete_volume(text, msgs) == text


def test_e4_validation_claim_does_not_force_synthesis():
    """Checker on the raft ask must not disarm construction_calc."""
    rec = {
        "name": "validation_pipeline",
        "ok": True,
        "result": {
            "status": "success",
            "overall": "pass",
            "stages": {"syntactic": {"pass": True, "reason": "ok"}},
            "claim": E4_ASK_UNICODE,
        },
    }
    assert _should_force_synthesis(rec) is False


def test_leftover_l4_validation_still_forces_synthesis():
    rec = {
        "name": "validation_pipeline",
        "ok": True,
        "result": {
            "status": "success",
            "overall": "fail",
            "first_failure": "physical",
            "tier": 4,
            "stages": {
                "syntactic": {"pass": True, "reason": "ok"},
                "physical": {"pass": False, "reason": "implausible"},
            },
            "claim": L4_CLAIM,
        },
    }
    assert _should_force_synthesis(rec) is True


def test_construction_calc_success_still_forces_synthesis():
    rec = {
        "name": "construction_calc",
        "ok": True,
        "result": {
            "status": "success",
            "calculation": "concrete_volume",
            "result": {"volume_m3": 945.0, "net_volume_m3": 900.0},
        },
    }
    assert _should_force_synthesis(rec) is True


def test_format_line_names_waste_and_945():
    line = format_concrete_volume_line({
        "volume_m3": 945.0,
        "net_volume_m3": 900.0,
        "waste_percent": 5.0,
    })
    assert "945" in line
    assert "900" in line
    assert "5%" in line or "1.05" in line


def test_format_line_without_waste_says_none_is_assumed():
    line = format_concrete_volume_line({
        "volume_m3": 900.0,
        "net_volume_m3": 900.0,
        "waste_not_given": "waste_percent not given",
    })
    assert "900" in line
    assert "945" not in line
    assert "none is assumed" in line
