"""A reasoning model's max_tokens must cover its reasoning, or content is
structurally impossible.

A reasoning model spends the shared ``max_tokens`` budget on chain-of-thought
FIRST; a cap below that burn yields finish_reason=length with EMPTY content
every time, the empty-final forced retry runs with the same cap and fails
identically, and the user gets the canned message.

The mechanism is a generic ``reasoning_min_tokens`` hook applied at the same
outbound chokepoint as ``fixed_temperature`` (``_provider_max_tokens``), so a
constrained provider can declare its floor in ``_llm_config`` rather than
hardcoding a value globally. DeepSeek declares one: at 8,192 tokens its
reasoning took the whole allowance on long turns and the reply came back empty.
OpenRouter declares none and applies its credit ceiling separately.
"""
from __future__ import annotations

import pytest

import app.agents.runtime as rt


@pytest.mark.parametrize("model", ["deepseek-flash", "deepseek-v4-pro"])
def test_deepseek_config_declares_its_reasoning_floor(monkeypatch, model):
    """Whichever DeepSeek model the setting names, the floor is declared."""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_MODEL", model)
    cfg = rt._llm_config()
    assert cfg["provider"] == "deepseek"
    assert cfg["reasoning_min_tokens"] == rt.DEEPSEEK_REASONING_MIN_TOKENS > 8192


def test_floor_lifts_a_starving_budget():
    """The generic hook lifts a starving budget when a provider declares it."""
    cfg = {"provider": "deepseek", "reasoning_min_tokens": 4096}
    assert rt._provider_max_tokens(cfg, 1024) == 4096


def test_floor_does_not_shrink_a_generous_budget():
    cfg = {"provider": "deepseek", "reasoning_min_tokens": 4096}
    assert rt._provider_max_tokens(cfg, 8192) == 8192


@pytest.mark.parametrize("asked, sent", [
    (1024, rt.DEEPSEEK_REASONING_MIN_TOKENS), (8192, rt.DEEPSEEK_REASONING_MIN_TOKENS),
    (rt.DEEPSEEK_REASONING_MIN_TOKENS + 1, rt.DEEPSEEK_REASONING_MIN_TOKENS + 1),
])
def test_deepseek_lifts_a_budget_under_its_floor_and_keeps_one_above(monkeypatch, asked, sent):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    assert rt._provider_max_tokens(rt._llm_config(), asked) == sent
