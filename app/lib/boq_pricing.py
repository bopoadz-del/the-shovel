"""Price an UNPRICED Bill of Quantities from the typed rate-card.

This is the pure, FastAPI-free core of the platform's "price an unpriced BOQ"
capability. Given a list of boq_processor line items (description / quantity /
unit, with NO usable rate because the source BOQ is unpriced), it classifies
each line, normalises its unit, and looks up a median rate from the deployed
rate-card (``app/lib/data/boq_rate_card.json``):

    exact (work_category + unit)
      -> category median (any unit for that category)
        -> asset median (any category, any unit)
          -> NO RATE (flagged, never invented)

``categorize`` and ``norm_unit`` are ported faithfully from the validated
prototype ``scripts/price_boq.py`` so this endpoint prices identically to it.
Every priced line records its ``rate_source`` and the sample size ``n`` behind
the rate, so confidence stays visible -- and lines with no comparable rate are
kept and flagged (rate 0, ``rate_source == "NO RATE"``), never dropped and
never assigned an invented number.
"""
from __future__ import annotations

import json
import os
import re
import statistics as st
from typing import Any

from app.lib.boq_units import TON_WORDS, canon_unit, in_one_unit, plural_too, unit_key
from app.lib.written_number import figure_in_words, lone_point_reading, point_use, unit_written

# ── rate-card data (loaded once, path relative to this module) ───────────────
_CARD_PATH = os.path.join(os.path.dirname(__file__), "data", "boq_rate_card.json")


def _load_card() -> dict[str, Any]:
    if not os.path.exists(_CARD_PATH):
        raise RuntimeError(
            f"Rate-card data not found at {_CARD_PATH}. The priced-BOQ feature "
            "requires app/lib/data/boq_rate_card.json to be deployed."
        )
    try:
        with open(_CARD_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:  # noqa: BLE001 - surface a clear, actionable error
        raise RuntimeError(f"Rate-card data at {_CARD_PATH} is unreadable: {exc}")
    cards = data.get("cards")
    if not isinstance(cards, dict) or not cards:
        raise RuntimeError(
            f"Rate-card data at {_CARD_PATH} has no 'cards' section."
        )
    return data


_CARD = _load_card()


# ── categorisation + unit normalisation (ported from scripts/price_boq.py) ───
CATS = [
    ("Earthworks/Excavation", r"excavat|earthwork|backfill|\bfill\b|grading|clearing|disposal|dewater|trench"),
    ("Demolition", r"demolit|dismantl|\bbreak|removal|salvage|strip"),
    ("Piling/Foundations", r"pil(e|ing)|bored|caisson|footing|foundation"),
    ("Concrete", r"concrete(?!\s*block)|\brcc\b|blinding|screed|\bslab|grade \d|c\d{2}\b|pour"),
    ("Reinforcement", r"reinforc(?!ed\s+concrete)|rebar|steel bar|\bmesh|bending"),
    ("Formwork", r"formwork|shutter|falsework"),
    ("Structural Steel", r"structural steel|steelwork|\bfabricat|purlin|truss|bracing"),
    ("Masonry/Blockwork", r"block|brick|masonry|thermal ?stone"),
    ("Pipework/Drainage", r"\bpipe|sewer|foul|drainage|manhole|culvert|gully|gravity|rising main|\bgrp\b|vitrified"),
    ("Roads/Paving", r"asphalt|paving|\broad|kerb|pavement|interlock|sub-?base|road base"),
    ("Windows/Doors/Facade", r"window|\bdoor|aluminum|aluminium|glazing|glass|curtain wall|facade|cladding|shopfront"),
    ("Finishes", r"plaster|render|paint|\btile|floor(ing)?|ceiling|gypsum|skirting|coving|wallpaper|screed"),
    ("Waterproofing/Insulation", r"waterproof|membrane|insulat|damp proof|tanking"),
    ("Electrical (MEP)", r"cable|switchgear|transformer|busduct|electric|lighting|\bpanel|\bmv\b|\bhv\b|\blv\b|earthing|containment"),
    ("Mechanical/HVAC (MEP)", r"chiller|\bpump|hvac|cooling|\bcrah|\bcdu\b|ducting|\bahu\b|ventilat|refrigerant|mechanical"),
    ("Fire Protection", r"fire (extinguish|blanket|protec|detec|alarm|fighting)|sprinkler|\bfe-\d"),
    ("Sanitary/Accessories", r"toilet|sanitary|\bwc\b|mirror|towel|holder|\bbin\b|basin|accessor|\btray\b"),
    ("Landscape/Softscape", r"\bplant|\btree|palm|softscape|landscape|irrigat|shrub|turf|topsoil"),
    ("Preliminaries/General", r"prelim|mobiliz|insurance|provisional|general item|attendance|supervision|overhead"),
]


def norm_unit(u: Any) -> str:
    """The unit's one name, from the bill reader's own table (boq_units), or
    '?' when there is none: a blank cell, or the 'nan' a blank cell reads as.

    'ton' keeps its own name: a rate card does not say whether it is a metric
    or a short ton, so its rate is not restated per tonne (see _UNIT_SCALE)."""
    token = "" if u is None or u != u else str(u).strip().lower()
    if unit_key(token) in TON_WORDS:
        return "ton"
    return "?" if token in ("", "nan", "?") else canon_unit(token)


_CATS_RX = [(name, re.compile(plural_too(pat))) for name, pat in CATS]


def categorize(desc: Any) -> str:
    """Classify a line-item description into one of the ~19 work categories.

    The category whose pattern matches EARLIEST wins, not the first one in list
    order. A BOQ line names its work first and its substrate second -- "plaster
    render to blockwork walls", "waterproofing membrane to wet area floors" --
    so first-in-list matching let a trailing substrate keyword decide the trade
    and price the line as the wrong one. Measured 2026-08-15: plaster priced as
    blockwork (88/m2) and waterproofing priced as finishes (38/m2).

    List order remains the tie-break, so two categories matching at the same
    offset resolve exactly as they did before.
    """
    d = str(desc).lower()
    best: tuple[tuple[int, int], str] | None = None
    for idx, (name, rx) in enumerate(_CATS_RX):
        m = rx.search(d)
        if m is None:
            continue
        key = (m.start(), idx)
        if best is None or key < best[0]:
            best = (key, name)
    return best[1] if best else "Other/Uncategorized"


def _num(x: Any, point_groups: bool | None = None) -> float | None:
    """The figure of a quantity cell, or None: words and a unit beside it
    ("40 m2", "40 cu m", "approx 40") are not part of it."""
    return figure_in_words(x, point_groups=point_groups)


def _quantity(item: dict[str, Any], point_groups: bool | None) -> tuple[float | None, str, str]:
    """A bill line's quantity in the line's unit, that unit, and why there is no
    quantity. A unit written with the figure is the line's when it states no
    other, and is turned into the one it states."""
    stated = "" if norm_unit(item.get("unit")) == "?" else str(item["unit"]).strip()
    cell = item.get("quantity")
    figure = _num(cell, point_groups)
    if figure is None:
        return None, stated, f"the quantity {cell!r} does not read as one number" if cell not in (None, "") else "no quantity is given"
    return in_one_unit(figure, unit_written(cell), stated)


# ── rate-card lookup (ported logic: exact -> category -> asset -> NO RATE) ────
def available_assets() -> dict[str, list[str]]:
    """Return ``asset_type -> [currency, ...]`` for every card in the rate-card,
    so the endpoint can validate requests and report the valid options."""
    return {asset: list(ccys.keys()) for asset, ccys in _CARD["cards"].items()}


def card_source() -> str:
    """The rate-card's own provenance line, so a priced answer can state it."""
    meta = _CARD.get("_meta") or {}
    return str(meta.get("source") or "")


def resolve_card(asset_type: Any, currency: Any = None) -> tuple[str | None, str | None]:
    """Match a caller's asset type and currency to a card in the rate-card.

    Matching ignores case and surrounding blanks, because a chat caller writes
    "data center" for the card "Data Center". With no currency given, a card
    held in one currency is used in that currency; a card held in more than
    one is not chosen between here. Returns ``(asset, currency)``; either is
    None when it does not name one card, and the caller reports
    ``available_assets()`` instead of guessing one."""
    want_asset = str(asset_type or "").strip().casefold()
    asset = next((a for a in _CARD["cards"] if a.casefold() == want_asset), None)
    if asset is None:
        return None, None
    currencies = list(_CARD["cards"][asset].keys())
    want_ccy = str(currency or "").strip().casefold()
    if not want_ccy:
        return asset, (currencies[0] if len(currencies) == 1 else None)
    ccy = next((c for c in currencies if c.casefold() == want_ccy), None)
    return asset, ccy


def _build_lookup(asset: str, ccy: str) -> tuple[dict[tuple[str, str], tuple[float, int]],
                                                  dict[str, list[tuple[float, int, str]]],
                                                  list[tuple[float, int, str]]]:
    """Build (exact, by-category, by-asset) rate structures for (asset, ccy).

    Returns empty structures when the asset/currency is not in the card -- the
    caller then flags every line NO RATE rather than raising, so an unknown
    combination degrades gracefully (endpoint-level validation is separate)."""
    rows = _CARD["cards"].get(asset, {}).get(ccy, [])
    exact: dict[tuple[str, str], tuple[float, int, str | None]] = {}
    bycat: dict[str, list[tuple[float, int, str]]] = {}
    byasset: list[tuple[float, int, str]] = []
    for r in rows:
        unit = norm_unit(r["unit"])
        if unit == "?":
            continue  # a rate held with no unit cannot price anything
        median = float(r["median"])
        n = int(r["n"])
        # cell-level provenance: observed cells have no source field; cells
        # transcribed from published references carry it, and the label
        # surfaces all the way into the priced workbook's Rate Basis column.
        exact[(r["cat"], unit)] = (median, n, r.get("source"))
        bycat.setdefault(r["cat"], []).append((median, n, unit))
        byasset.append((median, n, unit))
    return exact, bycat, byasset


# Unit commensurability (F10, phase-3 campaign). A fallback median is only
# meaningful when it is built from rates measured the same WAY as the line
# being priced: an AED 37,250 lump-sum "plumbing works" rate must never price
# a per-metre pipe run just because both classify as Pipework/Drainage. Units
# outside this map (%, months) have no class: they pool only with rates held
# in the very same unit, because nothing else can be compared with them.
_UNIT_CLASS: dict[str, str] = {
    "m": "linear",
    "m2": "area",
    "m3": "volume",
    "kg": "mass", "t": "mass", "ton": "mass",
    "nr": "count", "set": "count", "pair": "count", "bay": "count",
    "sum": "lump",
}


def _unit_class(unit: str) -> str | None:
    return _UNIT_CLASS.get(norm_unit(unit))


# Units of one class are not one unit: a mass rate per tonne is 1,000 times a
# rate per kilogram. A unit listed here carries its size in the class's base
# unit, so a pooled rate can be restated per the line's unit before the median.
# A unit with no listed size (e.g. 'ton', metric or short) is never converted:
# it pools only with itself, and with no other scaled unit of its class.
_UNIT_SCALE: dict[str, float] = {"kg": 1.0, "t": 1000.0}


def _rate_factor(line_unit: str, pooled_unit: str) -> float | None:
    """Multiplier restating a rate per ``pooled_unit`` as a rate per
    ``line_unit`` (same class assumed). None when the two cannot be compared
    because exactly one of them has a known size."""
    line_size = _UNIT_SCALE.get(norm_unit(line_unit))
    pooled_size = _UNIT_SCALE.get(norm_unit(pooled_unit))
    if line_size is None and pooled_size is None:
        return 1.0  # no sizes known in this class: legacy same-class pooling
    if line_size is None or pooled_size is None:
        return None
    return line_size / pooled_size


def _lookup(cat, unit, exact, bycat, byasset):
    """Resolve a rate for (category, unit). Returns (rate, n, rate_source).

    rate_source is one of: 'exact (cat+unit)', 'fallback (category median)',
    'weak (asset median)', 'NO RATE'. NO RATE yields rate None -- never an
    invented number.

    Fallback tiers are unit-commensurable: the category and asset medians are
    computed only over rates whose unit belongs to the same class (linear /
    area / volume / mass / count / lump) as the line being priced; a unit of no
    class pools only with itself, and a line with no unit with nothing. A tier
    with no commensurable rates is skipped -- NO RATE is more honest than a
    number with the wrong dimensions."""
    if (cat, unit) in exact:
        m, n, src = exact[(cat, unit)]
        if src:
            return m, n, f"published reference ({src})"
        return m, n, "exact (cat+unit)"
    cls = _unit_class(unit)

    def _pool(vals):
        if cls is None:
            return [v for v in vals if norm_unit(unit) != "?" and norm_unit(v[2]) == norm_unit(unit)]
        pooled = []
        for rate, n, pooled_unit in vals:
            if _unit_class(pooled_unit) != cls:
                continue
            factor = _rate_factor(unit, pooled_unit)
            if factor is None:
                continue
            pooled.append((rate * factor, n, pooled_unit))
        return pooled

    pool = _pool(bycat.get(cat, []))
    if pool:
        m = st.median([v for v, _, _ in pool])
        n = sum(n for _, n, _ in pool)
        return round(m, 2), n, "fallback (category median)"
    pool = _pool(byasset)
    if pool:
        m = st.median([v for v, _, _ in pool])
        return round(m, 2), sum(n for _, n, _ in pool), "weak (asset median)"
    return None, 0, "NO RATE"


def price_line_items(
    line_items: list[dict[str, Any]],
    asset_type: str,
    currency: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Price a list of UNPRICED boq_processor line items from the rate-card.

    ``line_items``: boq_processor output dicts (keys: description, quantity,
    unit; item_key/section optional). The source rate is 0/blank because the
    BOQ is unpriced -- any source rate is DISCARDED and re-derived from the card.

    Returns ``(priced_items, summary)``:
      - ``priced_items``: [{item_no, description, unit, qty, rate, rate_source,
        n, work_category, section}]. Lines with no comparable rate are kept with
        rate 0 and rate_source 'NO RATE' (flagged, never dropped, never invented).
      - ``summary``: {total, exact, published, fallback, no_rate, no_quantity,
        no_unit, grand_total, asset_type, currency}. ``exact`` and ``published`` lines
        matched the card's own row (observed rates, or a published reference);
        ``fallback`` lines took a pooled median; ``no_quantity`` lines hold no
        readable quantity in their unit: their ``qty`` is None,
        ``quantity_as_written`` keeps the cell, ``quantity_note`` says why, and
        they add nothing to the total. ``no_unit`` lines state no unit, in the
        unit cell or with the quantity: they are NO RATE. ``grand_total`` is the estimated qty*rate
        sum over priced lines. ``quantity_notes`` says why of each quantity
        given and not used. ``lone_point_cells`` and ``lone_point_note``
        name the quantities whose one point reads two ways, when there are any.

    A line with no unit keeps it as not stated (``unit_source``): every rate
    is per a unit, and none is guessed from the wording.

    This never raises on an unknown/empty (asset_type, currency): the lookup is
    empty and every line comes back NO RATE. Request-level validation of the
    asset/currency lives in the endpoint (via ``available_assets``)."""
    exact, bycat, byasset = _build_lookup(asset_type, currency)

    priced: list[dict[str, Any]] = []
    n_exact = n_published = n_fallback = n_norate = n_no_quantity = n_no_unit = 0
    grand_total = 0.0
    notes: list[str] = []
    figure_keys = ("quantity", "unit_cost", "total_cost", "rate", "amount", "total")
    point_groups = point_use(
        (it.get(k) for it in line_items for k in figure_keys),
        ((it.get("quantity"), it.get("unit_cost") or it.get("rate"),
          it.get("total_cost") or it.get("amount") or it.get("total")) for it in line_items))
    point_cells, point_note = lone_point_reading(
        ((f"{it.get('description') or f'line {i}'} quantity", it.get("quantity")) for i, it in enumerate(line_items, 1)),
        point_groups)

    for i, it in enumerate(line_items, 1):
        desc = it.get("description") or ""
        qty, unit_as_given, why = _quantity(it, point_groups)
        if qty is None:
            n_no_quantity += 1
            notes += [f"{desc or f'line {i}'}: {why}"] if it.get("quantity") not in (None, "") else []
        unit = norm_unit(unit_as_given)
        from_quantity = unit != "?" and norm_unit(it.get("unit")) == "?"
        as_written = qty is None or (qty != _num(it.get("quantity"), point_groups))
        if unit == "?":
            n_no_unit += 1
        cat = categorize(desc)
        rate, n, source = _lookup(cat, unit, exact, bycat, byasset)

        if rate is None:
            n_norate += 1
            item_rate = 0.0
            rate_source = "NO RATE"
            n = 0
        else:
            item_rate = rate
            rate_source = source
            if source.startswith("exact"):
                n_exact += 1
            elif source.startswith("published reference"):
                n_published += 1
            else:
                n_fallback += 1
            grand_total += (qty or 0.0) * item_rate

        priced.append({
            "item_no": it.get("item_key") or str(i),
            "description": desc,
            "unit": unit if unit == "?" else unit_as_given if from_quantity else it["unit"],
            "unit_source": "not stated" if unit == "?" else "with the quantity" if from_quantity else "parsed",
            "qty": qty,
            **({"quantity_as_written": it.get("quantity")} if as_written else {}),
            **({"quantity_note": why} if why else {}),
            "rate": round(item_rate, 2),
            "rate_source": rate_source,
            "n": n,
            "work_category": cat,
            "section": it.get("section") or "",
        })

    summary = {
        "total": len(priced),
        "exact": n_exact,
        "published": n_published,
        "fallback": n_fallback,
        "no_rate": n_norate,
        "no_quantity": n_no_quantity,
        "no_unit": n_no_unit,
        **({"quantity_notes": notes} if notes else {}),
        "grand_total": round(grand_total, 2),
        "asset_type": asset_type,
        "currency": currency,
        **({"lone_point_cells": point_cells, "lone_point_note": point_note} if point_cells else {}),
    }
    return priced, summary
