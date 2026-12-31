"""What kind of turn this is: where it came from, the user's time zone, and
whether anyone is there to answer a question.

One statement for every channel, set by whoever opens the turn (the page's
route, a timed run, a phone message) and read by the driver when it builds the
model's messages. ``block()`` is the text the model reads: the date and time
now, and what follows from the channel. It is its own system message, never
part of the prefix all users share.

A turn on the page carries no such message until a block that needs the date
is switched on (``dated_by``), so with every block off the model reads exactly
what it read before.
"""
from __future__ import annotations

import contextvars
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Set

PAGE = "page"
TIMED = "timed"
WHATSAPP = "whatsapp"
CHANNELS = (PAGE, TIMED, WHATSAPP)


@dataclass(frozen=True)
class Facts:
    channel: str = PAGE
    #: IANA name from the browser or the saved item; "" when not known.
    zone: str = ""
    #: A timed run: the time the user chose, as the item holds it.
    planned_at: str = ""
    #: Someone is there to answer a question.
    present: bool = True


_CURRENT: contextvars.ContextVar[Facts] = contextvars.ContextVar("turn_facts", default=Facts())

#: The features (app.core.features names) whose being on puts the date on a
#: page turn. Each block that needs it says so where it is built.
_DATED_BY: Set[str] = set()


def set(facts: Facts) -> contextvars.Token:  # noqa: A001 -- the module is the namespace: turn_facts.set
    if facts.channel not in CHANNELS:
        raise ValueError(f"unknown channel {facts.channel!r}; one of {CHANNELS}")
    return _CURRENT.set(facts)


def current() -> Facts:
    return _CURRENT.get()


#: The channel of an earlier question in this turn's chat that nothing may be
#: learned from; "" when there is none.
_CHAT: contextvars.ContextVar[str] = contextvars.ContextVar("turn_facts_chat", default="")


def of_chat(channel: str) -> contextvars.Token:
    """Each door of a turn says here what its chat holds
    (``agent_memory.taught_nothing``): the whole chat goes to the model with
    every turn. What the turn starts, a specialist's turn too, inherits it."""
    return _CHAT.set(channel)


def unteachable() -> str:
    """The channel for which nothing of this turn may be kept to learn from,
    its own or its chat's: what came over WhatsApp. Else "". What a user
    presses on the page about an answer (a verdict, a corrected route) is a
    request of its own, and is kept as their own word."""
    return WHATSAPP if current().channel == WHATSAPP else _CHAT.get()


def may_teach() -> bool:
    return not unteachable()


def dated_by(feature: str) -> None:
    """While ``feature`` is on, a page turn carries the date and time."""
    _DATED_BY.add(feature)


def known_zone(name: object) -> str:
    """``name`` when it is a time zone the platform can compute in, else "".
    An unknown name counts as not known; it is never guessed."""
    if not isinstance(name, str) or not name.strip():
        return ""
    from zoneinfo import ZoneInfo

    try:
        ZoneInfo(name.strip())
    except (KeyError, ValueError, OSError) as exc:
        logging.getLogger(__name__).info("a time zone name was not known (%s); the zone counts as not known",
                                         type(exc).__name__)
        return ""
    return name.strip()


def _dated() -> bool:
    from app.core import features

    return any(features.on(name) for name in sorted(_DATED_BY))


def block(now: Optional[datetime] = None) -> str:
    """The turn's facts as the model reads them; "" when there is nothing to
    say (a page turn with no block on that needs the date)."""
    facts = current()
    if facts.channel == PAGE and not _dated():
        return ""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    zone = known_zone(facts.zone)
    if zone:
        from zoneinfo import ZoneInfo

        local = moment.astimezone(ZoneInfo(zone))
        lines = [f"Now it is {local:%A} {local:%Y-%m-%d}, {local:%H:%M} in the user's time zone, {zone}."]
    else:
        utc = moment.astimezone(timezone.utc)
        lines = [f"Now it is {utc:%A} {utc:%Y-%m-%d}, {utc:%H:%M} UTC. The user's zone is not known."]
    if facts.channel == TIMED:
        planned = f" planned for {facts.planned_at}" if facts.planned_at else ""
        lines.append(f"This is a timed run{planned}. Nobody is there to answer a question: "
                     "do the work with what is there, and say what is missing.")
    elif facts.channel == WHATSAPP:
        lines.append("The answer is read on a phone.")
    elif not facts.present:
        lines.append("Nobody is there to answer a question: do the work with what is there, "
                     "and say what is missing.")
    return "\n".join(lines)
