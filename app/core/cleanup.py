"""One pass that removes what is over: cards past their date and their
files, what waited too long to be sent, and the old rows of WhatsApp.
The hourly loop in app/main.py calls it. It asks no switch: what a card holds
must not stay because a block was turned off. Each part is on its own, so a fault in one never stops the next."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

from app.core import confirm, deliveries
from app.core.whatsapp import store as whatsapp

logger = logging.getLogger(__name__)

_PARTS: List[Tuple[str, Callable[[], Any]]] = [
    ("confirmations", confirm.clean_up),
    ("deliveries", deliveries.clean_up),
    ("whatsapp", whatsapp.clean_up),
]


def run() -> Dict[str, Any]:
    done: Dict[str, Any] = {}
    for name, part in _PARTS:
        try:
            done[name] = part()
        except Exception:  # noqa: BLE001 -- the next part must still run
            logger.exception("clean-up of %s failed; it runs again in an hour", name)
            done[name] = None
    return done
