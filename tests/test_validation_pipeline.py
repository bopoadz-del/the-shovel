"""Tests for app.blocks.validation_pipeline.ValidationPipelineBlock.

Deterministic unit tests for the 5-stage validation pipeline using small JSON
inputs and no external services.
"""

import math

import pytest

from app.blocks.validation_pipeline import ValidationPipelineBlock
from tests._dev_key import DEV_KEY


@pytest.fixture
def block():
    return ValidationPipelineBlock()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def _run(block, payload):
    result = await block.process(payload)
    assert result.get("status") == "success"
    return result


def _stage(result, name):
    return result["stages"][name]


# ---------------------------------------------------------------------------
# Stage 1: syntactic
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_syntactic_valid_number_passes(block):
    result = await _run(block, {"value": 5.9, "context": {"metric": "temperature_degc"}})
    assert _stage(result, "syntactic")["pass"] is True


@pytest.mark.asyncio
async def test_syntactic_none_fails_and_short_circuits(block):
    result = await _run(block, {"value": None, "context": {"metric": "temperature_degc"}})
    assert result["overall"] == "fail"
    assert result["first_failure"] == "syntactic"
    assert "None" in _stage(result, "syntactic")["reason"]
    assert "skipped" in _stage(result, "physical")["reason"]


@pytest.mark.asyncio
async def test_prose_claim_without_value_runs_physical(block):
    """Leftover-hat L4: worded 40 m / 50 mm beam must fail Physical, not skip."""
    result = await _run(block, {
        "value": None,
        "claim": (
            "forty metres span on a fifty millimetre steel section "
            "with eight hundred kilonewtons per metre"
        ),
    })
    assert _stage(result, "syntactic")["pass"] is True
    assert _stage(result, "physical")["pass"] is False
    assert result["first_failure"] == "physical"
    assert result["overall"] == "fail"
    assert result.get("tier") == 4


@pytest.mark.asyncio
async def test_syntactic_bool_fails(block):
    result = await _run(block, {"value": True})
    assert result["first_failure"] == "syntactic"


@pytest.mark.asyncio
async def test_syntactic_non_numeric_string_fails(block):
    result = await _run(block, {"value": "hello"})
    assert result["first_failure"] == "syntactic"


@pytest.mark.asyncio
async def test_syntactic_nan_fails(block):
    result = await _run(block, {"value": float("nan")})
    assert result["first_failure"] == "syntactic"
    assert "non-finite" in _stage(result, "syntactic")["reason"]


@pytest.mark.asyncio
async def test_syntactic_inf_fails(block):
    result = await _run(block, {"value": float("inf")})
    assert result["first_failure"] == "syntactic"


@pytest.mark.asyncio
async def test_syntactic_string_numeric_coerces_and_passes(block):
    result = await _run(block, {"value": "  42.5 ", "context": {"metric": "temperature_degc"}})
    assert _stage(result, "syntactic")["pass"] is True
    assert result["value"] == 42.5


# ---------------------------------------------------------------------------
# Stage 2: dimensional
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dimensional_missing_unit_is_skipped(block):
    result = await _run(block, {"value": 5.9, "context": {"metric": "temperature_degc"}})
    assert _stage(result, "dimensional")["pass"] is True
    assert "skipped" in _stage(result, "dimensional")["reason"]


@pytest.mark.asyncio
async def test_dimensional_valid_unit_parsed(block):
    result = await _run(block, {"value": 5.9, "unit": "m3", "context": {"material_type": "concrete"}})
    assert _stage(result, "dimensional")["pass"] is True
    assert result["metric_inferred"] == "volume_m3"


@pytest.mark.asyncio
async def test_dimensional_unrecognised_unit_fails(block):
    result = await _run(block, {"value": 5.9, "unit": "gibberish_unit"})
    assert _stage(result, "dimensional")["pass"] is False
    assert result["first_failure"] == "dimensional"


@pytest.mark.asyncio
async def test_dimensional_currency_unit_stripped(block):
    result = await _run(block, {"value": 100, "unit": "USD/m3", "context": {"material_type": "concrete"}})
    assert _stage(result, "dimensional")["pass"] is True


@pytest.mark.asyncio
async def test_dimensional_currency_only_unit_skipped(block):
    result = await _run(block, {"value": 100, "unit": "USD"})
    assert _stage(result, "dimensional")["pass"] is True
    assert "currency-only" in _stage(result, "dimensional")["reason"]


@pytest.mark.asyncio
async def test_dimensional_degC_offset_parsed(block):
    result = await _run(block, {"value": 5.9, "unit": "degC", "context": {"material_type": "concrete"}})
    assert _stage(result, "dimensional")["pass"] is True


# ---------------------------------------------------------------------------
# Stage 3: physical
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_physical_default_bounds_non_negative(block):
    result = await _run(block, {"value": -1, "context": {"metric": "volume_m3", "material_type": "concrete"}})
    assert _stage(result, "physical")["pass"] is False
    assert "below physical_min" in _stage(result, "physical")["reason"]


@pytest.mark.asyncio
async def test_physical_negative_temperature_allowed(block):
    result = await _run(block, {"value": -20, "unit": "degC", "context": {"material_type": "concrete"}})
    assert _stage(result, "physical")["pass"] is True


@pytest.mark.asyncio
async def test_physical_custom_bounds(block):
    result = await _run(block, {"value": 150, "context": {"metric": "temperature_degc", "physical_min": 0, "physical_max": 100}})
    assert _stage(result, "physical")["pass"] is False
    assert "above physical_max" in _stage(result, "physical")["reason"]


@pytest.mark.asyncio
async def test_physical_default_ceiling(block):
    result = await _run(block, {"value": 1e31, "context": {"metric": "volume_m3", "material_type": "concrete"}})
    assert _stage(result, "physical")["pass"] is False


# ---------------------------------------------------------------------------
# Stage 4: empirical
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empirical_concrete_rate_in_range_passes(block):
    result = await _run(block, {
        "value": 200,
        "unit": "USD/m3",
        "context": {"material_type": "concrete", "metric": "rate_per_m3"},
    })
    assert _stage(result, "empirical")["pass"] is True


@pytest.mark.asyncio
async def test_empirical_sar_currency_lookup(block):
    result = await _run(block, {
        "value": 1000,
        "unit": "SAR/m3",
        "context": {"material_type": "concrete", "currency": "SAR"},
    })
    assert _stage(result, "empirical")["pass"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("value,extra", [
    (700, {}),
    (1_000_000, {}),
    (600, {"slack_factor": 0.5}),
    (700, {"strict": True}),
])
async def test_empirical_cost_band_is_advisory_not_a_failure(block, value, extra):
    # A cost band is a general figure published in one currency; outside it the
    # check advises (band, source, the currency it was published in) and does
    # NOT fail the answer. strict and slack do not apply to a currency band.
    ctx = {"material_type": "concrete", "metric": "rate_per_m3", **extra}
    result = await _run(block, {"value": value, "unit": "USD/m3", "context": ctx})
    emp = _stage(result, "empirical")
    assert emp["pass"] is True
    assert result.get("first_failure") != "empirical"
    assert emp["advisory"]["band"] == [50.0, 500.0]
    assert emp["advisory"]["band_currency"] == "USD"
    assert emp["advisory"]["source"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value,unit", [(15000, "JPY/m3"), (350000, "VND/m3")])
async def test_empirical_small_unit_currency_rate_is_advised_not_failed(block, value, unit):
    # The yen/dong false-failure the sweep fixes: a small-unit-currency rate is
    # far outside the USD band but must not fail -- it is advised; the model judges.
    result = await _run(block, {
        "value": value, "unit": unit,
        "context": {"material_type": "concrete", "metric": "rate_per_m3"},
    })
    emp = _stage(result, "empirical")
    assert emp["pass"] is True
    assert result.get("first_failure") != "empirical"
    assert emp["advisory"]["band"] == [50.0, 500.0]


@pytest.mark.asyncio
async def test_empirical_explicit_range_overrides_file(block):
    result = await _run(block, {
        "value": 999,
        "context": {"metric": "temperature_degc", "empirical_min": 0, "empirical_max": 100},
    })
    assert _stage(result, "empirical")["pass"] is False
    assert "empirical range [0, 100]" in _stage(result, "empirical")["reason"]


@pytest.mark.asyncio
async def test_empirical_range_spanning_zero_uses_additive_slack(block):
    result = await _run(block, {
        "value": -80,
        "unit": "degC",
        "context": {"metric": "temperature_degc", "empirical_min": -40, "empirical_max": 100},
    })
    # Range [-40, 100] with 2x slack -> [-250, 310]; -80 is inside slack.
    assert _stage(result, "empirical")["pass"] is True
    assert _stage(result, "empirical").get("borderline") is True


@pytest.mark.asyncio
async def test_empirical_no_range_available_is_skipped(block):
    result = await _run(block, {"value": 123, "context": {"material_type": "foo", "metric": "bar"}})
    assert _stage(result, "empirical")["pass"] is True
    assert "skipped" in _stage(result, "empirical")["reason"]


@pytest.mark.parametrize("old,new", [
    ("concrete.rate_usd_per_m3.SAR", "concrete.rate_per_m3"),
    ("steel.rate_usd_per_kg.USD", "steel.rate_per_kg"),
    ("__any__.cost_usd.EUR", "__any__.cost"),
    ("concrete.rate_per_m3", "concrete.rate_per_m3"),
])
def test_old_range_key_maps_to_the_new_one(old, new):
    from app.blocks.validation_pipeline import _canonical_range_key
    assert _canonical_range_key(old) == new


@pytest.mark.parametrize("old_key,expected", [
    ("concrete.rate_usd_per_m3.SAR", (188.0, 1875.0)),
    ("concrete.rate_usd_per_m3.__none__", (60.0, 600.0)),
])
def test_a_learning_engine_override_under_an_old_key_is_read_under_the_new_key(monkeypatch, old_key, expected):
    """Backward-compat: an empirical-range override saved under an old
    material.metric.CURRENCY key is found under the new material.metric key."""
    import app.blocks.validation_pipeline as vp
    from app.blocks import BLOCK_REGISTRY
    from app.dependencies import block_instances

    class _FakeLearningEngine:
        def get_state(self, key):
            return {"ranges": {old_key: list(expected)}} if key == "empirical_ranges" else {}

    monkeypatch.setitem(BLOCK_REGISTRY, "learning_engine", BLOCK_REGISTRY.get("learning_engine", object))
    monkeypatch.setitem(block_instances, "learning_engine", _FakeLearningEngine())
    monkeypatch.setattr(vp, "_RANGES_CACHE", None)
    monkeypatch.setattr(vp, "_RANGES_MTIME", 0.0)
    assert vp._lookup_range("concrete", "rate_per_m3") == expected


# ---------------------------------------------------------------------------
# Stage 5: operational
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_operational_missing_fields_skipped(block):
    result = await _run(block, {"value": 5.9, "context": {"metric": "temperature_degc"}})
    assert _stage(result, "operational")["pass"] is True
    assert "skipped" in _stage(result, "operational")["reason"]


@pytest.mark.asyncio
async def test_operational_duration_fits_available(block):
    result = await _run(block, {"value": 10, "context": {"duration_weeks": 8, "available_weeks": 10}})
    assert _stage(result, "operational")["pass"] is True


@pytest.mark.asyncio
async def test_operational_duration_exceeds_available_fails(block):
    result = await _run(block, {"value": 10, "context": {"duration_weeks": 16, "available_weeks": 8}})
    assert _stage(result, "operational")["pass"] is False
    assert "exceeds" in _stage(result, "operational")["reason"]
    assert result["first_failure"] == "operational"


@pytest.mark.asyncio
async def test_operational_non_numeric_fields_fail(block):
    result = await _run(block, {"value": 10, "context": {"duration_weeks": "many", "available_weeks": 8}})
    assert _stage(result, "operational")["pass"] is False


# ---------------------------------------------------------------------------
# Metric inference
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_infer_metric_kg_steel(block):
    result = await _run(block, {"value": 500, "unit": "kg", "context": {"material_type": "steel"}})
    assert result["metric_inferred"] == "weight_kg"


@pytest.mark.asyncio
async def test_infer_metric_mpa_concrete(block):
    result = await _run(block, {"value": 35, "unit": "MPa", "context": {"material_type": "concrete"}})
    assert result["metric_inferred"] == "compressive_mpa"


@pytest.mark.asyncio
async def test_infer_metric_percent(block):
    result = await _run(block, {"value": 75, "unit": "%"})
    assert result["metric_inferred"] == "percent"


# ---------------------------------------------------------------------------
# Overall / integration
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_input_returns_error(block):
    result = await block.process({})
    assert result.get("status") == "error"
    assert "Provide" in result.get("error", "")


@pytest.mark.asyncio
async def test_params_promoted_to_context(block):
    result = await _run(block, {
        "value": 200,
        "unit": "USD/m3",
        "material_type": "concrete",
        "metric": "rate_per_m3",
    })
    assert result["overall"] == "pass"


@pytest.mark.asyncio
async def test_first_failure_order(block):
    # Multiple failures: syntactic wins, then dimensional, physical, empirical, operational.
    result = await _run(block, {"value": "bad", "unit": "bad_unit"})
    assert result["first_failure"] == "syntactic"

# ---------------------------------------------------------------------------
# Production regression coverage: unit parsing must never crash
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dimensional_value_only_still_passes(block):
    result = await _run(block, {"value": 120})
    assert _stage(result, "syntactic")["pass"] is True
    assert _stage(result, "dimensional")["pass"] is True


@pytest.mark.asyncio
async def test_dimensional_m3_does_not_crash(block):
    result = await _run(block, {"value": 120, "unit": "m3"})
    assert result["status"] == "success"
    assert _stage(result, "dimensional")["pass"] is True


@pytest.mark.asyncio
async def test_dimensional_unicode_cube_does_not_crash(block):
    result = await _run(block, {"value": 120, "unit": "m³"})
    assert result["status"] == "success"
    assert _stage(result, "dimensional")["pass"] is True


@pytest.mark.asyncio
async def test_dimensional_invalid_unit_returns_controlled_failure(block):
    result = await _run(block, {"value": 120, "unit": "gibberish_xyz"})
    assert result["status"] == "success"
    assert _stage(result, "dimensional")["pass"] is False
    assert "not recognised" in _stage(result, "dimensional")["reason"]


@pytest.mark.asyncio
async def test_dimensional_graceful_when_ureg_raises(monkeypatch, block):
    """If Pint/UnitRegistry fails internally, the stage must not propagate."""
    import app.blocks.validation_pipeline as vp

    def _broken_ureg():
        raise SystemError("simulated Pint failure")

    monkeypatch.setattr(vp, "_get_ureg", _broken_ureg)
    result = await block.process({"value": 120, "unit": "m3"})
    assert result["status"] == "success"
    assert _stage(result, "dimensional")["pass"] is True
    assert "unavailable" in _stage(result, "dimensional")["reason"]


@pytest.mark.asyncio
async def test_execute_validation_pipeline_unit_returns_non_500():
    """POST /v1/execute with validation_pipeline + unit must not crash."""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post(
            "/v1/execute",
            json={
                "block": "validation_pipeline",
                "input": {"value": 120, "unit": "m3"},
                "params": {},
            },
            headers={"Authorization": "Bearer " + DEV_KEY},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body.get("status") != "error"
    result = body.get("result", body)
    assert result.get("status") == "success"
