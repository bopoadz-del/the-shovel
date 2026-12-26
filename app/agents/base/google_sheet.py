"""``google_sheet_prepare``: an offer to put this answer into the user's own
Google Sheets. It sends nothing and saves nothing: the page shows the offer
under the finished answer, and only the user's press on the card that follows
writes the sheet (app/core/sheet_delivery.py)."""
from __future__ import annotations

from typing import Any, Dict

from app.agents.core.tool_registry import ToolCall, tool
from app.core import google_sheets, turn_facts
from app.lib.formula_registry import Param

_DESCRIPTION = (
    "Offer the user this answer as a Google Sheet in their own Google account. Call it when they "
    "ask for one, then write the whole content in your answer: its tables become the sheet's tabs. "
    "It writes nothing by itself: a card under the finished answer shows what will be written, and "
    "the sheet is made only when the user presses Write on it. Say that, and never say it is written.")

SCHEMA = {
    "type": "function",
    "function": {
        "name": "google_sheet_prepare",
        "description": _DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string", "description": "The name the sheet should have."}},
            "required": ["title"],
            "additionalProperties": False,
        },
    },
}


def _refusal(call: ToolCall) -> str:
    if call.depth:
        return ("Only the assistant the user is writing to can offer a sheet. Give that assistant the "
                "table in your reply.")
    if not turn_facts.current().present:
        return "Nobody is here to confirm it. Write the table in the answer and say the sheet was not made."
    if not call.project_id or not call.conversation_id:
        return "A sheet is made from an answer in a project's chat, and this is none."
    if not str((call.args or {}).get("title") or "").strip():
        return "Give the sheet a title."
    return ""


@tool("google_sheet_prepare", stores=False, owner="base", display_name="Google Sheet",
      schema=SCHEMA, available=google_sheets.on, opens_no_document=True,
      when_to_use="The user asks for the answer, a table or a list as a Google Sheet.",
      when_not="For an Excel or Word file: every answer already has those buttons.",
      params={"title": Param(label="name of the sheet", kind="text", required=True)})
async def handle_google_sheet_prepare(call: ToolCall) -> Dict[str, Any]:
    refused = _refusal(call)
    if refused:
        return {"name": call.name, "ok": False, "result": {"status": "error", "error": refused}}
    title = str(call.args["title"]).strip()[:google_sheets.TITLE_MAX]
    offer = {"label": f"Google Sheet: {title}", "format": "google_sheet", "method": "POST",
             "endpoint": f"/v1/projects/{call.project_id}/conversations/{call.conversation_id}/export",
             "payload": {"title": title}}
    return {"name": call.name, "ok": True, "exports": [offer],
            "result": {"status": "success", "offered": title,
                       "next": "Write the content in your answer. The user presses Write on the card under it."}}
