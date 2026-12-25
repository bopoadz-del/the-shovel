"""The concrete volumes and steel weights a drawing's own text states.

Only what is written with its material is read: "SLAB CONCRETE 36 m3",
"REINFORCEMENT 4.2 t". A floor area is not a volume, a concrete volume says
nothing about its steel, and a volume whose material is not written is listed
as such, so a price is never worked on a quantity nobody stated.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.core.word_match import has_any_word

_FIGURE = re.compile(
    r"(?<![\w.,/])(\d[\d.,]*)\s*(?:(?P<volume>m3|m\u00b3|cu\.?\s*m|cum|cubic\s+met(?:re|er)s?)"
    r"|(?P<kg>kgs?|kilograms?|kilos?)|(?P<tonnes>t|mt|tonnes?))(?![\w\u00b2\u00b3])(?!\.?\s*(?:/|per\b))",
    re.IGNORECASE)
_PLAIN_FIGURE = re.compile(r"(?:\d+|[1-9]\d{0,2}(?:,\d{3})+)(?:\.\d+)?")
_LABEL_END = re.compile(r"[;|\n]|,(?!\d)|\.(?:\s|$)")
#: After these a label says where the thing is or what it is for, not what it is.
_WHERE = re.compile(r"\b(?:to|for|in|on|at|under|over|around|between|against|from|by|with)\b", re.IGNORECASE)
_IN_PLACE = re.compile(r"\bin[\s-]*(?:situ|place)\b", re.IGNORECASE)
_WHOLE = ("total", "grand total", "overall", "sum")
#: Words that name no material: a label of these alone does not say what is measured.
_SAYS_NOTHING = frozenset({
    "total", "grand", "overall", "sum", "sub", "subtotal", "volume", "vol", "weight", "wt", "mass", "quantity", "qty",
    "net", "gross", "of", "the", "and", "is", "no", "approx", "say", "unit", "item"})
_CONCRETE = ("concrete", "rc", "r.c", "pcc", "rcc")
_CONCRETE_GRADE = re.compile(r"(?<![A-Za-z0-9])C\s?\d{2}(?:/\d{2})?(?![\w/])")
#: Work on or made of concrete that is not concrete to be placed.
_NOT_PLACED = re.compile(
    r"\b(?:block\w*|brick\w*|demoli\w*|break\w*|remov\w*|excavat\w*|dispos\w*|backfill\w*|fill|formwork"
    r"|shutter\w*|falsework|pipes?|waste|debris|admixture\w*|cur(?:e|ing)|wash\w*|tanks?)\b", re.IGNORECASE)
_STEEL = ("steel", "rebar", "reinforcement", "reinforcing", "reinforcing bar", "steelwork")


def plain_number(text: Any) -> Optional[float]:
    """A figure written with a point for decimals and, if any, commas between
    groups of three digits: "1,250.5". Anything else is None, so "130,50" is
    never read as 13050."""
    written = str(text).strip()
    return float(written.replace(",", "")) if _PLAIN_FIGURE.fullmatch(written) else None


def _says_something(label: str) -> bool:
    return any(w.lower() not in _SAYS_NOTHING for w in re.findall(r"[A-Za-z]{2,}", label)) or bool(
        _CONCRETE_GRADE.search(label))


def _thing(label: str) -> str:
    """The part of a label that names the thing: "Concrete" of "Concrete to
    trench", "excavation" of "excavation for concrete footings"."""
    parts = _WHERE.split(_IN_PLACE.sub(" ", label))
    return next((p for p in parts if _says_something(p)), "")


def _material(label: str) -> str:
    """"concrete", "steel", "other", or "" when the label names no material."""
    thing = _thing(label)
    if not thing:
        return ""
    if has_any_word(_STEEL, thing):
        return "steel"
    if (has_any_word(_CONCRETE, thing) or _CONCRETE_GRADE.search(thing)) and not _NOT_PLACED.search(thing):
        return "concrete"
    return "other"


def _label(text: str, start: int, end: int, taken: int) -> str:
    """The words that say what the figure at ``start:end`` is of: those before
    it on its line, else those after it, else the line above."""
    before = _LABEL_END.split(text[max(taken, start - 160):start])
    if _says_something(before[-1]):
        return before[-1]
    after = re.split(r"\d[\d.,]*\s*(?:m|k|t)", _LABEL_END.split(text[end:end + 100])[0])[0]
    if _says_something(after):
        return f"{before[-1]} {after}"
    above = next((line for line in reversed(before[:-1]) if _says_something(line)), "")
    return f"{above} {before[-1]}"


def stated_quantities(text: str) -> List[Dict[str, Any]]:
    """Every volume and every steel weight written in ``text``, in order, as
    ``{"material", "quantity", "unit", "label", "whole"}``. ``material`` is
    "concrete", "steel", "other", or "" when none is written; ``quantity`` is
    None when the figure cannot be read as one number; steel is in kg."""
    found: List[Dict[str, Any]] = []
    taken = 0
    for m in _FIGURE.finditer(text or ""):
        label = " ".join(_label(text, m.start(), m.end(), taken).split()).strip(" :=-")
        taken = m.end()
        material = _material(label)
        volume = bool(m.group("volume"))
        if (volume and material == "steel") or (not volume and material != "steel"):
            continue  # a weight is read for steel only, a volume never for it
        number = plain_number(m.group(1).rstrip(".,"))
        if number is not None and m.group("tonnes"):
            number *= 1000
        found.append({"material": material, "quantity": number, "unit": "m3" if volume else "kg",
                      "label": label, "written": " ".join(m.group(0).split()),
                      "whole": has_any_word(_WHOLE, label)})
    return found


def _once(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows to add up, without counting a part again in its total: a stated
    total of all the rows stands for them, and rows beside no such total are
    the parts."""
    totals = [r for r in rows if r["whole"]]
    if not totals:
        return rows
    grand = max(totals, key=lambda r: r["quantity"])
    others = [r for r in totals if r is not grand]
    if not others or abs(sum(r["quantity"] for r in others) - grand["quantity"]) <= 0.01 * grand["quantity"]:
        return [grand]
    return totals


def quantities_to_price(pages: List[str]) -> Dict[str, Any]:
    """What the pages of a drawing state that can be priced:
    ``{"concrete_volume_m3", "steel_weight_kg", "rows", "unread"}``. A quantity
    the drawing does not state is None. ``unread`` names each volume that
    cannot be used, and why."""
    rows = [{**row, "page": n} for n, text in enumerate(pages, start=1) for row in stated_quantities(text)]
    unread = []
    for r in rows:
        shown = f"{r['label']} {r['written']}".strip()
        if r["quantity"] is None:
            unread.append(f"{shown} (page {r['page']}): the figure can be read more than one way")
        elif not r["material"] or (r["material"] == "other" and not _NOT_PLACED.search(r["label"])):
            unread.append(f"{shown} (page {r['page']}): not said to be concrete")
    out: Dict[str, Any] = {"unread": unread, "rows": []}
    for material, name in (("concrete", "concrete_volume_m3"), ("steel", "steel_weight_kg")):
        held = [r for r in rows if r["material"] == material]
        if not held or any(r["quantity"] is None for r in held):
            out[name] = None  # a sum with an unreadable part would be short
            continue
        used = _once(held)
        out[name] = round(sum(r["quantity"] for r in used), 4)
        out["rows"] += [{k: r[k] for k in ("material", "quantity", "unit", "label", "page")} for r in used]
    return out
