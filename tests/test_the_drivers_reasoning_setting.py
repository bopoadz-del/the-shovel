"""``DRIVER_REASONING``: how hard DeepSeek reasons on a driver turn. Unset, a
word it does not know, or another provider: the request is today's, whole."""
from types import SimpleNamespace

import pytest

from app.agents import runtime as rt
from app.agents.driver import llm

TOOLS = [{"type": "function", "function": {"name": "t", "parameters": {}}}]


def _sent(monkeypatch, level, provider="deepseek", max_tokens=8192, tools=TOOLS):
    if level is None:
        monkeypatch.delenv("DRIVER_REASONING", raising=False)
    else:
        monkeypatch.setenv("DRIVER_REASONING", level)
    agent = SimpleNamespace(model="deepseek-chat", temperature=0.3, max_tokens=max_tokens)
    return llm._payload(rt._llm_config(provider), agent, [{"role": "user", "content": "q"}], tools, "", True)


@pytest.mark.parametrize("tools", [TOOLS, None])
@pytest.mark.parametrize("level, sent, allowance", [
    ("none", "none", 32768), ("low", "low", 32768), (" High ", "high", 32768), ("MAX", "max", 131072)])
def test_a_level_it_knows_is_sent_and_changes_nothing_else(monkeypatch, tools, level, sent, allowance):
    today = _sent(monkeypatch, None, tools=tools)
    assert "reasoning_effort" not in today and today["max_tokens"] == 32768
    assert _sent(monkeypatch, level, tools=tools) == {**today, "reasoning_effort": sent, "max_tokens": allowance}


@pytest.mark.parametrize("level", ["", "  ", "medium", "maximum", "1"])
@pytest.mark.parametrize("max_tokens", [8192, 40000])
def test_unset_or_another_word_is_todays_request(monkeypatch, level, max_tokens):
    assert _sent(monkeypatch, level, max_tokens=max_tokens) == _sent(monkeypatch, None, max_tokens=max_tokens)


@pytest.mark.parametrize("level", ["high", "max"])
def test_another_provider_is_sent_todays_request(monkeypatch, level):
    assert _sent(monkeypatch, level, "openrouter") == _sent(monkeypatch, None, "openrouter")


@pytest.mark.parametrize("asked, effort, allowance", [(200000, "max", 200000), (8192, "max", 131072), (40000, "low", 40000)])
def test_the_allowance_is_only_ever_raised(asked, effort, allowance):
    assert rt._provider_max_tokens(rt._llm_config("deepseek"), asked, effort) == allowance
    assert rt._provider_max_tokens({"provider": "other"}, asked, effort) == asked
