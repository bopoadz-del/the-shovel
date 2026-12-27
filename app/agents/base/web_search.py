"""Web search as a chat tool.

The ``search`` block searches the web (DuckDuckGo, or Serper where its key is
set); this module registers that block as a tool with a declared schema. The
block, not this module, does the searching. It sends the query off the
platform, so it is offered only while its switch is on (``WEB_SEARCH``).
"""
from __future__ import annotations

from app.agents.core.tool_registry import ToolCall, tool
from app.core import features
from app.lib.formula_registry import Param

NAME = "web_search"
BLOCK = "search"

#: Searching the web, off unless the owner sets it, and never on on premise.
WEB_SEARCH = features.register(features.Feature("web_search", "WEB_SEARCH_ENABLED", outside=True))

SCHEMA = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Searches the web (DuckDuckGo, or Serper where it is set up) and returns the top "
            "results, each with its title, URL and snippet. The project's documents are searched "
            "first; use this for what they do not hold. A web page is not one of the project's "
            "documents nor a checked source: a figure taken from a row is cited with that row's URL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search the web for."},
                "num_results": {"type": ["integer", "string"], "description": "How many results (default 10, at most 20)."},
            },
            "required": ["query"],
        },
    },
}


def _offered() -> bool:
    """The switch is on and this boot profile loads the block."""
    from app.blocks import BLOCK_REGISTRY

    return features.on(WEB_SEARCH.name) and BLOCK in BLOCK_REGISTRY


@tool(NAME, stores=False, owner="base", display_name="Web search", schema=SCHEMA, available=_offered, params={
    "query": Param(label="what to search for", kind="text", required=True, for_reader=True),
    "num_results": Param("nr", 1, 20, label="number of results", kind="integer", required=False),
})
async def handle_web_search(call: ToolCall) -> dict:
    """Run the search block on the query the call gives."""
    from app.blocks import BLOCK_REGISTRY
    from app.core.privileges import caller_may_use_block

    block_class = BLOCK_REGISTRY.get(BLOCK)
    if block_class is None or not caller_may_use_block(BLOCK):
        return {"name": call.name, "ok": False, "result": {
            "status": "error", "error": "web search is not installed here"}}
    args = call.args or {}
    try:
        num = max(1, min(20, int(args.get("num_results") or 10)))
    except (TypeError, ValueError):
        num = 10
    result = await block_class().process({"query": str(args.get("query") or "")}, {"num_results": num})
    ok = isinstance(result, dict) and result.get("status") == "success"
    return {"name": call.name, "ok": ok, "result": result}
