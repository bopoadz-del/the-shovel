"""A feature that is built on another is on only while that one is on too
(app/core/features.py): the site log on WhatsApp is the first such."""
from __future__ import annotations

import pytest

from app.core import features
from app.core.features import Feature


@pytest.fixture
def built(monkeypatch):
    """Two features that are there for this test alone: one with a setting it needs, one built on it."""
    monkeypatch.setitem(features._FEATURES, "ground_of_a_test", Feature(
        "ground_of_a_test", "GROUND_OF_A_TEST_ENABLED", needs=("GROUND_OF_A_TEST_KEY",)))
    monkeypatch.setitem(features._FEATURES, "built_on_it", Feature(
        "built_on_it", "BUILT_ON_IT_ENABLED", requires=("ground_of_a_test",)))


@pytest.mark.parametrize("its_switch,grounds_switch,grounds_setting,is_on", [
    ("true", "true", "set", True), ("false", "true", "set", False), ("", "true", "set", False),
    ("true", "false", "set", False), ("true", "", "set", False), ("true", "true", "", False)])
def test_a_feature_is_on_while_its_own_switch_and_what_it_is_built_on_are(monkeypatch, built, its_switch, grounds_switch,
                                                                         grounds_setting, is_on):
    """features.on"""
    monkeypatch.setenv("BUILT_ON_IT_ENABLED", its_switch)
    monkeypatch.setenv("GROUND_OF_A_TEST_ENABLED", grounds_switch)
    monkeypatch.setenv("GROUND_OF_A_TEST_KEY", grounds_setting)
    assert features.on("built_on_it") is is_on
    assert features.on("ground_of_a_test") is (grounds_switch == "true" and bool(grounds_setting))
