"""The sandbox, as a tool the model calls.

The model writes a short piece of Python for a sum, a table or a date and
this tool runs it in the jailed namespace of ``app.core.sandbox``: no file,
no network, a whitelist of modules, a time limit. The code and the values
are the model's; this module adds none and changes none. It returns what the
code bound to ``result`` and what it printed, or the error the code raised,
so the model can correct its own code in one more call.

A figure worked here is the model's own working, not a checked calculator's:
the reply says so every time.
"""
from __future__ import annotations

import json
from typing import Any

from app.agents.core.tool_registry import Statement, ToolCall, tool
from app.lib.formula_registry import Param

NAME = "run_code"

#: Seconds one run may take; a run that passes it is stopped and reported.
TIME_LIMIT_S = 10

#: Characters of printed output and of a non-numeric result returned whole;
#: past it the reply says it was cut and by how much.
OUTPUT_CHARS = 6000

NOTE = ("Worked by code written for this ask, run in the sandbox. It is not a checked "
        "calculator: say so where the figure is used.")

SCHEMA = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Runs a short piece of Python you write, in a sandbox with no file and no "
            "network: sums over rows you already hold, a table built from figures, date "
            "arithmetic. Put the answer in a variable named result (a number, a text, a "
            "list or an object); what you print is returned too. Give the figures in "
            "values, by name, and use those names in the code."),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string",
                         "description": "The Python to run. It must assign result."},
                "values": {"type": "object",
                           "description": "Named inputs the code uses as variables: figures "
                                          "and rows taken from the documents, the user or "
                                          "earlier tool results."},
            },
            "required": ["code"],
        },
    },
}


def _plain(value: Any) -> Any:
    """``value`` as JSON can carry it: unchanged when it already can, else its
    text (a date, a decimal, a numpy number)."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        if isinstance(value, dict):
            return {str(k): _plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_plain(v) for v in value]
        try:
            return float(value) if type(value).__name__.startswith(("float", "int")) else str(value)
        except (TypeError, ValueError):
            return str(value)


def _cut(text: str) -> tuple[str, int]:
    """``text`` within the output limit, and how many characters were left out."""
    return (text, 0) if len(text) <= OUTPUT_CHARS else (text[:OUTPUT_CHARS], len(text) - OUTPUT_CHARS)


def code_statement(result: dict) -> list[Statement]:
    """What a run states: each number the code bound to ``result`` (one
    number, or the numbers of an object by their own keys). A failed run, a
    text or a table states no figure."""
    body = result.get("result") if isinstance(result, dict) and "ok" in result else result
    if not isinstance(body, dict) or body.get("status") != "success":
        return []
    value = body.get("result")
    figures = value.items() if isinstance(value, dict) else [("result", value)]
    return [Statement(figure=float(v), what=str(k))
            for k, v in figures
            if isinstance(v, (int, float)) and not isinstance(v, bool)]


def _error(text: str, **more: Any) -> dict:
    return {"name": NAME, "ok": False, "result": {"status": "error", "error": text, **more}}


@tool(NAME, stores=False, owner="base", display_name="Sandbox code run",
      schema=SCHEMA, kind="computed", statement=code_statement, params={
          "code": Param(label="the Python to run", kind="text", required=True),
          "values": Param(label="named inputs", kind="object", required=False),
      }, when_to_use="For a sum, a table or a date worked from figures already in hand, "
                     "where no checked calculator does that working.",
      when_not="For an engineering or commercial figure a checked calculator gives: call that "
               "calculator. To read a document: the readers do that; the sandbox opens no file.")
async def handle_run_code(call: ToolCall) -> dict:
    """``{status, result, printed, note}`` for one run of the model's code,
    or ``{status: error, error, error_type, printed}``."""
    from app.blocks.formula_executor_v2 import _run_sandboxed_with_timeout
    from app.core.offload import off_loop

    code = call.args.get("code")
    if not isinstance(code, str) or not code.strip():
        return _error("provide code: the Python to run, assigning result")
    values = call.args.get("values")
    if values is None:
        values = {}
    if not isinstance(values, dict):
        return _error("values is an object of named inputs, for example {\"rows\": [...]}")
    bad = [k for k in values if not str(k).isidentifier()]
    if bad:
        return _error("each name in values must be usable as a variable name; not usable: "
                      + ", ".join(map(str, bad)))

    ran = await off_loop(_run_sandboxed_with_timeout, code, dict(values), TIME_LIMIT_S)
    printed, printed_cut = _cut(ran.stdout or "")
    if not ran.success:
        return _error(ran.error or "the code failed", error_type=ran.error_type,
                      printed=printed)
    if ran.result is None:
        return _error("the code ran but assigned nothing to result; assign the answer to a "
                      "variable named result", printed=printed)
    value = _plain(ran.result)
    reply: dict = {"status": "success", "result": value, "printed": printed, "note": NOTE}
    if isinstance(value, str):
        reply["result"], left = _cut(value)
        if left:
            reply["result_cut_chars"] = left
    if printed_cut:
        reply["printed_cut_chars"] = printed_cut
    return {"name": NAME, "ok": True, "result": reply}
