"""Web search is a tool of the model only while its switch is on: it sends
the query off the platform (owner, 27 Dec). Off, it is not offered and
config/not_offered.yaml names its block as switched off. The outside call is
stood in for here; the block's own handling of what comes back is real. The
specialist hand-off is offered to the base path's agent whichever hat is worn."""
from __future__ import annotations

import asyncio

import pytest

from app.agents.core import tool_registry


def _call(name, args, project_id=None):
    tool_registry.load()
    spec = tool_registry.get(name)
    assert spec is not None and name in tool_registry.driver_tools()
    return asyncio.run(spec.handler(tool_registry.ToolCall(agent=None, name=name, args=args,
                                                            project_id=project_id)))


def _switch(monkeypatch, value):
    from app.core import features

    monkeypatch.setattr(features, "on_premise", lambda: False)
    if value is None:
        monkeypatch.delenv("WEB_SEARCH_ENABLED", raising=False)
    else:
        monkeypatch.setenv("WEB_SEARCH_ENABLED", value)


def _offered_names(hat):
    from app.agents import runtime
    from app.agents.driver import tools

    agent = runtime.load_agents()["project-assistant"]
    return [(t.get("function") or {}).get("name") for t in tools.offered(agent, None, hat, [])]


@pytest.mark.parametrize("hat", ["commercial", "planning"])
@pytest.mark.parametrize("value, offered", [(None, False), ("false", False), ("true", True)])
def test_web_search_is_offered_only_while_its_switch_is_on(monkeypatch, hat, value, offered):
    _switch(monkeypatch, value)
    assert ("web_search" in _offered_names(hat)) is offered


@pytest.mark.parametrize("value", [None, "false", "true"])
def test_the_search_block_is_named_whichever_way_the_switch_is(monkeypatch, value):
    from app.agents.driver import reach

    _switch(monkeypatch, value)
    entry = reach.not_offered()["blocks"]["search"]
    assert (entry["because"], entry["switch"]) == ("switched_off", "WEB_SEARCH_ENABLED")
    assert "search" not in reach.out_of_reach()["blocks"]


@pytest.mark.parametrize("value", ["true", "1"])
def test_on_premise_never_searches_the_web(monkeypatch, value):
    from app.core import features

    _switch(monkeypatch, value)
    monkeypatch.setattr(features, "on_premise", lambda: True)
    assert "web_search" in tool_registry.unavailable()


@pytest.mark.parametrize("words", ["project's documents are searched first", "cited with that row's URL"])
def test_the_model_is_told_the_order_and_the_citation(words):
    from app.agents.base import web_search

    assert words in web_search.SCHEMA["function"]["description"]


@pytest.mark.parametrize("args, asked", [
    ({"query": "concrete curing time hot weather"}, 10),
    ({"query": "FIDIC clause 20.2 notice", "num_results": 3}, 3),
])
def test_the_web_search_tool_returns_the_results(monkeypatch, args, asked):
    import app.blocks.search as block

    _switch(monkeypatch, "true")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    async def found(query, num):
        return [{"title": f"{query} {i}", "url": f"https://example.org/{i}", "snippet": "s"} for i in range(num)]

    monkeypatch.setattr(block, "_search_duckduckgo", found)
    out = _call("web_search", args)
    assert out["ok"] is True, out
    assert out["result"]["total"] == asked and out["result"]["provider"] == "duckduckgo"
    assert out["result"]["results"][0]["url"].startswith("https://")


@pytest.mark.parametrize("hat", ["commercial", "planning"])
def test_the_base_paths_agent_is_offered_the_specialist_hand_off(hat):
    assert "delegate_to_agent" in _offered_names(hat)


@pytest.mark.parametrize("unloaded, named, held", [
    (["kit_tool"], "tool:kit_tool", True),
    ([], "tool:kit_tool", False),
])
def test_a_tool_whose_block_this_profile_does_not_load_is_still_a_line_id(monkeypatch, unloaded, named, held):
    from app.agents.driver import kernel_packs, routes

    monkeypatch.setattr(tool_registry, "unavailable", lambda: unloaded)
    monkeypatch.setattr(routes, "cards", lambda: {"some_flow": {}})
    declared = kernel_packs.declared_ids({"tool:loaded": {}})
    assert (named in declared) is held
    assert {"tool:loaded", "workflow:some_flow"} <= declared


@pytest.mark.parametrize("value, loaded, offered", [
    ("true", True, True), ("true", False, False), ("false", True, False), (None, True, False),
])
def test_the_tool_needs_its_switch_and_its_block(monkeypatch, value, loaded, offered):
    import app.blocks
    from app.agents.base import web_search

    _switch(monkeypatch, value)
    monkeypatch.setattr(app.blocks, "BLOCK_REGISTRY", {"search": object} if loaded else {})
    assert web_search._offered() is offered


@pytest.mark.parametrize("installed, allowed", [(False, True), (True, False)])
def test_a_search_that_may_not_run_is_refused_and_asks_nothing(monkeypatch, installed, allowed):
    import app.blocks
    from app.agents.base import web_search
    from app.core import privileges

    asked = []

    class _Search:
        async def process(self, given, params):
            asked.append(given)
            return {"status": "success", "results": []}

    monkeypatch.setattr(app.blocks, "BLOCK_REGISTRY", {"search": _Search} if installed else {})
    monkeypatch.setattr(privileges, "caller_may_use_block", lambda name: allowed)
    out = asyncio.run(web_search.handle_web_search(
        tool_registry.ToolCall(agent=None, name="web_search", args={"query": "x"}, project_id=None)))
    assert out == {"name": "web_search", "ok": False, "result": {
        "status": "error", "error": "web search is not installed here"}}
    assert asked == []


@pytest.mark.parametrize("given, asked", [("50", 20), ("many", 10), (0, 10), (-4, 1)])
def test_the_number_of_results_stays_within_its_range(monkeypatch, given, asked):
    import app.blocks
    from app.agents.base import web_search

    seen = []

    class _Search:
        async def process(self, _given, params):
            seen.append(params["num_results"])
            return {"status": "success", "results": []}

    monkeypatch.setattr(app.blocks, "BLOCK_REGISTRY", {"search": _Search})
    out = asyncio.run(web_search.handle_web_search(
        tool_registry.ToolCall(agent=None, name="web_search", args={"query": "x", "num_results": given}, project_id=None)))
    assert out["ok"] is True and seen == [asked]
