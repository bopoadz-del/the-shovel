"""Put a question through the one door of a turn (``chat.open_turn``) when no
page is there to read its frames, and read the turn to its end."""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple


async def put(auth: Dict[str, Any], question: str, project_id: str, conversation_id: str,
              history: Optional[List[Dict[str, Any]]] = None,
              each: Optional[Callable[[], Awaitable[None]]] = None) -> Tuple[str, bool]:
    """The turn's own words for an error, else "", and whether the user stopped
    it. What it answered is in the chat. ``each`` is awaited at every frame.
    The caller has said what kind of turn it is (app/core/turn_facts.py)."""
    from app.core import turn_gate
    from app.routers.chat import open_turn

    reason = ""
    frames = await open_turn(auth, {
        "message": question, "project_id": project_id, "conversation_id": conversation_id,
        "history": history or []}, headers={"X-Fork-Driver": "sheet"})
    door = turn_gate.at_door(turn_gate.turn_key(auth["user_id"], conversation_id))
    async for frame in frames:
        if each is not None:
            await each()
        if isinstance(frame, str) and frame.startswith("data: "):
            try:
                event = json.loads(frame[6:])
            except ValueError:
                continue  # not an event of the turn: a keep-alive or a closing mark
            if isinstance(event, dict) and event.get("type") == "error":
                reason = str(event.get("message") or event.get("error") or "")
    return reason, door is not None and door.stopped
