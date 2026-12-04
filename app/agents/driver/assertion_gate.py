"""Answer-exit assertion gate: provenance for asserted formulas/kernels.

Fail-closed contract for the Shovel answer path: an answer may name a
registered formula or kernel only when this turn's own evidence backs the
name -- a successful calculator run of it, or a catalogue lookup that
returned its entry. An asserted name with no same-turn evidence is removed
(the whole sentence, so no claim built on it survives), counted in the exit
report, and recorded as a gate event. The assertable names are read from the
formula registry itself; nothing here names a formula.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger(__name__)

#: One gate event per asserted name, under this gate id.
GATE_ID = "answer_assertion"


def _name_rx(name: str) -> "re.Pattern[str]":
    # The same boundaries the readable renderer uses: an identifier inside a
    # longer word is not an assertion of it.
    return re.compile(r"(?<![A-Za-z0-9_])`?" + re.escape(name) + r"`?(?![A-Za-z0-9_])")


def _assertable_names() -> List[str]:
    """Every registered formula/kernel name identifier-shaped enough to be
    asserted (a plain word a key happens to share is never gated), longest
    first so no shorter name shadows a longer one."""
    from app.lib import formula_registry

    return sorted((s.name for s in formula_registry.all_specs() if "_" in s.name),
                  key=len, reverse=True)


def evidenced_names(msgs: Iterable[Dict[str, Any]]) -> set:
    """Names this turn's own tool runs back: a successful calculator result
    for the name, or a catalogue lookup that returned the entry. A failed or
    refused run backs nothing; the model's own words back nothing."""
    out = set()
    for m in msgs or ():
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        try:
            payload = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            continue
        if result.get("status") == "success" and isinstance(result.get("calculation"), str):
            out.add(result["calculation"])
        for entry in result.get("entries") or ():
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                out.add(entry["id"])
    return out


def enforce(answer: str, msgs: Iterable[Dict[str, Any]], *,
            turn_id: Optional[str] = None,
            model_version: Optional[str] = None) -> Tuple[str, List[str]]:
    """``answer`` with every sentence that asserts an unevidenced registered
    formula/kernel removed, and the removed names. Emits one gate event per
    asserted name (allow/refuse); telemetry never blocks the answer."""
    names = [n for n in _assertable_names() if _name_rx(n).search(answer or "")]
    removed: List[str] = []
    if names:
        backed = evidenced_names(msgs)
        removed = [n for n in names if n not in backed]
        from app.core import jsonl_events

        for n in names:
            jsonl_events.emit_gate_event(
                gate_id=GATE_ID, role="answerer",
                decision="allow" if n in backed else "refuse",
                reason_code="same_turn_evidence" if n in backed else "no_same_turn_evidence",
                model_version=model_version, turn_id=turn_id)
        if removed:
            rxs = [_name_rx(n) for n in removed]
            parts = re.split(r"((?<=[.!?])\s+|\n+)", answer)
            kept: List[str] = []
            for i, part in enumerate(parts):
                if i % 2 == 0 and any(rx.search(part) for rx in rxs):
                    continue  # the sentence and its following separator both go
                kept.append(part)
            out = "".join(kept)
            out = re.sub(r"\n{3,}", "\n\n", out).strip("\n")
            return out, removed
    return answer, []
