"""The vision read of a zone of a drawing sheet.

A zone of one .pdf page (a box in page points, or the whole page) is cut
as an image and sent to the platform's own configured provider and model,
the way the bill page read sends a page (``bill_page_read.provider_ask``).
The deploy setting ``DRAWING_VISION_MODEL`` is optional: it names another
model for this read, a model name only; unset, no setting is needed. A
model that does not take the image fails the call, and the reply says so in
plain words. The model is asked for the texts, dimensions and labels it
sees, as JSON. Each number it returns is then checked against the page's own text
layer (:func:`app.core.drawing_sheet.confirm_numbers`): ``confirmed`` or
``unconfirmed``, and anything it could not read is ``unread``, never filled
in. No area and no figure is worked here.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Mapping, Sequence

from app.core import bill_page_read, drawing_sheet

#: The optional deploy setting naming another model for this read (a model
#: name, never a key). Unset: the platform's configured model reads the image.
SETTING = "DRAWING_VISION_MODEL"
#: Resolution of the cut zone sent to the model.
ZONE_DPI = 200
ZONE_MAX_TOKENS = 4000
PROMPT = (
    "This image is one zone of a construction drawing sheet. List every text you can see: "
    "each dimension, label and note, exactly as written, with nothing worked out or added. "
    "Reply with JSON only: {\"items\": [{\"text\": \"...\", \"type\": \"dimension\" | "
    "\"label\" | \"note\", \"unreadable\": false}]}. Where you can see that something is "
    "written but cannot read it, give it as {\"type\": ..., \"unreadable\": true} with no text."
)


def vision_model() -> str:
    """The model the deploy names for the vision read, or ``""`` when it names
    none and the platform's configured model does the read."""
    return os.environ.get(SETTING, "").strip()


def render_zone_png(file_path: str, page: int, zone: Sequence[float] | None,
                    dpi: int = ZONE_DPI) -> bytes:
    """One zone of a stored PDF page (1-based) as PNG bytes; the whole page with no zone."""
    import fitz  # PyMuPDF

    from app.core import file_crypto

    with file_crypto.open_plaintext(file_path) as readable:
        doc = fitz.open(readable)
        try:
            sheet = doc[page - 1]
            clip = fitz.Rect(*zone) if zone else None
            return sheet.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
        finally:
            doc.close()


def items_of_reply(text: Any) -> list[dict[str, Any]] | None:
    """The items of one reply, or ``None`` when the reply gives no item list."""
    if not isinstance(text, str):
        return None
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").strip()
        if body[:4].lower() == "json":
            body = body[4:]
    try:
        data: Any = json.loads(body)
    except ValueError as exc:
        # not JSON: no item list; the caller keeps the reply text as why
        data = {"not_json": type(exc).__name__}
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        return None
    return items


def provider_ask(model: str = "") -> Callable[[list[dict[str, Any]]], str]:
    """``ask`` through the product's provider client: with the named model, or
    with none named the configured provider and model."""
    import asyncio

    from app.core import llm_client

    def ask(messages: list[dict[str, Any]]) -> str:
        return asyncio.run(llm_client.complete(
            messages, temperature=0.0, max_tokens=ZONE_MAX_TOKENS, model=model or None,
            agent_name="drawing_vision"))

    return ask


def read_zone(png: bytes, texts: Sequence[Mapping[str, Any]],
              ask: Callable[[list[dict[str, Any]]], Any]) -> dict[str, Any]:
    """The vision read of one cut zone, every number checked against
    ``texts`` (the page's text layer within the zone)."""
    messages = bill_page_read.page_read_messages(PROMPT, png)
    try:
        reply = ask(messages)
    except bill_page_read._CALL_ERRORS as exc:  # a failed call, never an empty zone
        return {"read": False, "reason": "the model did not read the image: "
                                         + bill_page_read.attempt_error(exc)
                                         + "; the text layer and the shapes are the whole "
                                           "read of this sheet"}
    items = items_of_reply(reply)
    if items is None:
        return {"read": False, "reason": "the vision model's reply held no list of items",
                "reply": str(reply)[:200]}
    return {"read": True, "items": drawing_sheet.confirm_numbers(items, texts)}
