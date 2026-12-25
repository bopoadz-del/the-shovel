"""Bridge ``generate_wbs`` output into ``generate_cost_loaded_schedule`` input.

``ConstructionContainer.generate_wbs`` emits activities shaped for CPM display
— ``duration_days`` (int), ``resources`` (a trade-name list), ``wbs_phase`` —
with no ``manpower`` and no ``cost``. ``generate_cost_loaded_schedule`` needs
``duration``, ``manpower``, ``wbs`` and, optionally, ``cost``. This module maps
one to the other.

Honesty contract (why cost is not fabricated here):
  A schedule generated from a brief has NO estimate behind it. Man-days
  (crew x duration) can be derived honestly and drive the progress S-curve /
  manpower histogram. Cost cannot — ``cost = man-days x day_rate`` is just the
  man-days curve rescaled by a rate we invented, so we leave ``cost`` UNSET
  unless the caller supplies a real ``day_rate`` (then it is an *indicative
  labor* figure the workbook labels as such) or the activity already carries a
  real cost. We never zero-fill cost as if it were measured.

The per-field derivation only fills what is ABSENT, so passing already
cost-loaded activities through is a no-op — safe to apply at any call site.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.lib.pm_excel import activity_links


def _duration(a: Dict[str, Any]) -> Optional[int]:
    """The activity's days; None when nobody gave them, never 0."""
    for k in ("duration", "duration_days"):
        v = a.get(k)
        if isinstance(v, (int, float)) and v >= 0:
            return int(v)
    return None


def _shift(a: Dict[str, Any]) -> Optional[float]:
    """The hours a day this activity was planned on, where it says so."""
    row = a.get("row") if isinstance(a.get("row"), dict) else {}
    boq = a.get("boq") if isinstance(a.get("boq"), dict) else {}
    stated = row.get("shift_hours")
    for v in (a.get("shift_hours"), stated.get("value") if isinstance(stated, dict) else stated,
              boq.get("hours_per_day")):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return None


def _wbs(a: Dict[str, Any]) -> str:
    """Prefer the chat/staged hierarchical code over a phase slug.

    ``generate_wbs`` used to emit only ``wbs_phase`` (``site_preparation``).
    The L2 workbook then stored those slugs while chat printed ``1.1``.
    ``wbs_code`` / outline ``wbs`` win when present.
    """
    for key in ("wbs_code", "wbs"):
        value = a.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return str(a.get("wbs_phase") or a.get("phase") or "")


def _heads(v: float) -> float:
    """A headcount as it was given: 2.5 stays 2.5, 4.0 is written 4."""
    return int(v) if float(v).is_integer() else float(v)


def _manpower(a: Dict[str, Any], crew_per_trade: Optional[int]) -> Optional[float]:
    """Heads on the activity.

    Order matters, and the middle branch is why this is not just a fallback
    chain: an explicit ``manpower`` wins, then a stated ``crew_size``, and only
    then the trade-count guess.

    ``resources`` is ambiguous by construction — ``generate_wbs`` puts one
    entry per TRADE ("geotech"), while man-hour-derived BOQ activities put one
    entry per HEAD so the histogram can sum them. Multiplying the second shape
    by ``crew_per_trade`` counts a crew of 4 as 16 men and inflates every
    man-day, the S-curve and the histogram together. ``crew_size`` states the
    headcount unambiguously, so it is consulted before the guess.

    ``crew_per_trade=None`` means the caller declared no crew: an activity that
    states no headcount of its own then has none (``None``), never a guess.
    """
    v = a.get("manpower")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return _heads(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0:
        # The activity states it has no one on it: zero, never a guess.
        return 0
    crew = a.get("crew_size")
    if isinstance(crew, (int, float)) and crew > 0:
        return _heads(crew)
    if crew_per_trade is None:
        return None
    res = a.get("resources")
    n = len(res) if isinstance(res, (list, tuple)) else 0
    return max(1, n * crew_per_trade)


def _links_as_given(raw: Any) -> List[Any]:
    """An activity's predecessors as a list, each link kept as it was given.

    A mapping link (``{"id", "type", "lag"}``) stays a mapping so its type and
    lag reach the CPM kernel; an id stays its text. A single value that is not
    a list (``"A"`` or ``"A, B"``) becomes one entry -- the kernel splits the
    comma form -- instead of being iterated character by character."""
    if raw is None or raw == "":
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    return [p if isinstance(p, dict) else str(p) for p in items]


def bridge_activity(
    a: Dict[str, Any],
    *,
    crew_per_trade: Optional[int] = None,
    day_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Map one ``generate_wbs`` activity to a cost-loaded-schedule activity.

    Fills only absent fields, so an already cost-loaded activity is preserved.
    ``cost`` is set only when the activity already has one, or when ``day_rate``
    is supplied (indicative labor cost = man-days x rate).
    """
    dur = _duration(a)
    mp = _manpower(a, crew_per_trade)
    out: Dict[str, Any] = {
        "id": str(a.get("id") or a.get("code") or ""),
        "name": a.get("name") or a.get("activity") or "",
        "wbs": _wbs(a),
        "duration": dur,
        "predecessors": _links_as_given(activity_links(a)),
        "manpower": mp,
    }
    # Carry man-hours through when the activity was planned in them (BOQ-derived
    # schedules are). The workbook's man-days come from Dur x Manpower, so
    # without this the resource curve is a SECOND derivation of the same
    # quantity and the two can silently disagree; with it, a reader can check
    # crew x duration x shift against the planned man-hours in one glance.
    mh = a.get("total_manhours")
    if isinstance(mh, (int, float)) and mh > 0:
        out["manhours"] = round(float(mh), 1)
    shift = _shift(a)
    if shift is not None:
        out["shift_hours"] = shift
    if a.get("order_basis"):
        out["order_basis"] = str(a["order_basis"])

    existing = a.get("cost")
    if isinstance(existing, (int, float)) and existing:
        out["cost"] = float(existing)
    elif day_rate and mp is not None and dur is not None:
        out["cost"] = round(mp * dur * float(day_rate), 2)
    return out


def bridge_wbs_to_cost_loaded(
    activities: List[Dict[str, Any]],
    *,
    crew_per_trade: Optional[int] = None,
    day_rate: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Bridge a list of ``generate_wbs`` activities to cost-loaded shape."""
    return [
        bridge_activity(a, crew_per_trade=crew_per_trade, day_rate=day_rate)
        for a in (activities or [])
    ]


def bridge_assumptions(crew_per_trade: Optional[int] = None,
                       day_rate: Optional[float] = None) -> List[str]:
    """Human-readable basis for the derived numbers, for the ``assumptions`` list."""
    out = [
        (f"Manpower derived as (trades assigned x {crew_per_trade} heads/trade, "
         "the caller's figure) where a real headcount was not supplied."
         if crew_per_trade is not None else
         "No crew per trade was given: an activity that states no headcount "
         "of its own has none, and its man-days are not counted."),
        "Man-days (crew x duration) drive the progress S-curve and manpower "
        "histogram; these are schedule-derived, not estimated.",
    ]
    if day_rate:
        out.append(
            f"Cost is INDICATIVE labor only (man-days x {day_rate:,.0f}/day); "
            "it is not a priced estimate."
        )
    else:
        out.append(
            "No day-rate supplied, so no cost column is generated — a schedule "
            "from a brief carries no estimate to cost-load."
        )
    return out
