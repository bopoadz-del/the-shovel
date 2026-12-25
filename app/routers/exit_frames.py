"""The exit check on EVERY chat stream, not just the agent's.

``app/routers/chat.py`` and ``app/routers/agents.py`` answer a turn on several
paths (the agent, heavy reasoning, predefined dispatch), and the last two
build their own ``end`` at the router. One wrapper where the response is
built covers every path that exists and the next one somebody adds, the same
way ``hat_frames`` does for hat activation.

The client replaces the streamed bubble with ``end.content`` (or the
accumulated tokens when there is none), so the checked text is put on the
``end`` frame: what stays on screen and what the Sources list shows is what
:mod:`app.agents.answer_exit` let through.

Any failure passes the frame through unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from app.routers.hat_frames import _decode, _encode

_LOG = logging.getLogger(__name__)


async def with_answer_exit(frames: AsyncIterator[str], question: str = "") -> AsyncIterator[str]:
    """``question`` is the user's turn as asked; the answer contract reads it
    to tell which evidence values answer the asked thing. The checked answer's
    structured citations are stored on the assistant message this turn stored
    (W2-a), so a document produced from that answer lists its sources from them.
    The ``end`` frame carries that message's id as ``message_id``."""
    from app.agents import answer_exit
    from app.core import agent_memory
    from app.core.offload import off_loop

    own = answer_exit.open_turn(question)
    # The holder lives for this request's task; the next turn gets its own.
    stored, _ = agent_memory.watch_stored_answer()
    streamed: list[str] = []
    async for frame in frames:
        try:
            event = _decode(frame)
            kind = event.get("type") if event else None
            if kind == "token" and isinstance(event.get("content"), str):
                streamed.append(event["content"])
            elif kind == "end" and event is not None:
                # The agent opens its own record in this same context; read
                # whichever is current so its evidence resolves citations.
                # The router knows the asked text even when the agent's own
                # record was opened without it.
                turn = answer_exit.current_turn() or own
                turn.question = turn.question or own.question
                checked = await off_loop(answer_exit.check_end_event, event, "".join(streamed), turn)
                if stored.get("message_id"):
                    # The id the answer was stored under rides on the end
                    # frame: the answer's own download and feedback controls
                    # name THIS answer by it, never by a position the screen
                    # and the store can count differently.
                    checked = {**checked, "message_id": stored["message_id"]}
                frame = _encode(checked)
                if stored.get("message_id"):
                    await off_loop(_store_citations, stored["message_id"], checked)
                    # The turn that stored the answer, never the frame's own:
                    # an answer no agent's turn made (a workflow's) has no
                    # record of what it read, and is left "not known".
                    if stored.get("turn") not in (None, own):
                        await off_loop(_store_read_documents, stored["message_id"], stored["turn"])
        except Exception:  # noqa: BLE001 - the exit check must never eat a frame
            _LOG.exception("exit_frames: frame passed through unmodified")
        yield frame


def _store_citations(message_id: str, event: dict) -> bool:
    """Never raises: storing the citations must not break the answer."""
    try:
        from app.agents import answer_exit
        from app.core import agent_memory

        return agent_memory.attach_citations(message_id, answer_exit.citations_to_store(event))
    except Exception:  # noqa: BLE001 -- bookkeeping only
        _LOG.exception("exit_frames: citations not stored")
        return False


def _store_read_documents(message_id: str, turn) -> bool:
    """Record on the stored answer which documents the turn put in front of
    the model and whether that list is whole. Its own step: an answer with no
    citations still has a record. A failure is logged by the frame loop, which
    has the checked frame ready before this runs."""
    from app.agents.driver import tools as driver_tools
    from app.core import agent_memory, earlier_chats

    ids, complete = earlier_chats.documents_read(turn.tool_messages, turn.evidence, driver_tools.own())
    return agent_memory.attach_read_documents(message_id, ids, complete and turn.every_call_noted)
