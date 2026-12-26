"""The sandbox, as a tool the model calls.

The model writes a short piece of Python for a sum, a table or a date and
this tool runs it in the jailed namespace of ``app.core.sandbox``: no file,
no network, a whitelist of modules. Each run is its own process
(``app.core.sandbox_process``): killed when its time is up, its memory
capped, no secret in its environment. The code and the values
are the model's; this module adds none and changes none. It returns what the
code bound to ``result`` and what it printed, or the error the code raised,
so the model can correct its own code in one more call.

A figure worked here is the model's own working, not a checked calculator's:
the reply says so every time.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

from app.agents.core.tool_registry import Statement, ToolCall, tool
from app.lib.formula_registry import Param

NAME = "run_code"

_LOG = logging.getLogger(__name__)

#: Seconds one run may take; a run that passes it is stopped and reported.
TIME_LIMIT_S = 10

#: Characters of printed output and of a text result returned whole; past it
#: the reply says it was cut and by how much.
from app.core.sandbox_child import OUTPUT_CHARS  # noqa: E402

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


def _figure(value: object) -> float | None:
    """``value`` as the figure it states; None for what states none: no
    number, a true or false, or a number no float holds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    # Compared as it is: a whole number too large for a float, an infinity and
    # a not-a-number are none of them within the range.
    return float(value) if abs(value) <= sys.float_info.max else None


def code_statement(result: dict) -> list[Statement]:
    """What a run states: each number the code bound to ``result`` (one
    number, or the numbers of an object by their own keys). A failed run, a
    text, a table or a number too large for a float states no figure."""
    body = result.get("result") if isinstance(result, dict) and "ok" in result else result
    if not isinstance(body, dict) or body.get("status") != "success":
        return []
    value = body.get("result")
    figures = value.items() if isinstance(value, dict) else [("result", value)]
    return [Statement(figure=figure, what=str(k))
            for k, v in figures if (figure := _figure(v)) is not None]


def _error(text: str, **more: Any) -> dict:
    return {"name": NAME, "ok": False, "result": {"status": "error", "error": text, **more}}


# Offered on the driver path, and taught by its line in the base pack.
@tool(NAME, stores=False, owner="base", display_name="Sandbox code run",
      schema=SCHEMA, kind="computed", statement=code_statement, own_working=True, driver=True,
      opens_no_document=True, params={
          "code": Param(label="the Python to run", kind="text", required=True),
          "values": Param(label="named inputs", kind="object", required=False),
      }, when_to_use="For a sum, a table or a date worked from figures already in hand, "
                     "where no checked calculator does that working.",
      when_not="For an engineering or commercial figure a checked calculator gives: call that "
               "calculator. To read a document: the readers do that; the sandbox opens no file.")
async def handle_run_code(call: ToolCall) -> dict:
    """``{status, result, printed, note}`` for one run of the model's code,
    or ``{status: error, error, error_type, printed}``."""
    from app.core.offload import off_loop_in
    from app.core.sandbox_process import run_in_process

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

    # Its own process: killed when its time is up, its memory capped, no
    # secret in its environment. Waited for in its own threads, so a run that
    # never ends holds up no other turn's database reads.
    ran = await off_loop_in("sandbox", run_in_process, code, dict(values), TIME_LIMIT_S)
    printed = ran.get("stdout") or ""
    if not ran.get("success"):
        # Why it failed, kept in the server's log. The sandbox's own reason in
        # full, a refused system call by its number; of the code's own error
        # only its type, since its words may carry a document's or a user's
        # figures.
        kind = ran.get("error_type")
        _LOG.warning("run_code failed: %s, exit code %s%s", kind, ran.get("exit_code"),
                     f": {ran.get('error')}" if kind in ("SandboxUnavailable", "SandboxRefused") else "")
        return _error(ran.get("error") or "the code failed", error_type=ran.get("error_type"),
                      printed=printed)
    value = ran.get("result")
    if value is None:
        return _error("the code ran but assigned nothing to result; assign the answer to a "
                      "variable named result", printed=printed)
    reply: dict = {"status": "success", "result": value, "printed": printed, "note": NOTE}
    if ran.get("result_cut_chars"):
        reply["result_cut_chars"] = ran["result_cut_chars"]
    if ran.get("stdout_cut_chars"):
        reply["printed_cut_chars"] = ran["stdout_cut_chars"]
    return {"name": NAME, "ok": True, "result": reply}
