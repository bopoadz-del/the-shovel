"""The concrete volumes and steel weights a drawing's own text states.

Only what is written with its material is read: "SLAB CONCRETE 36 m3",
"REINFORCEMENT 4.2 t". A floor area is not a volume, a concrete volume says
nothing about its steel, and a volume whose material is not written is listed
as such, so a price is never worked on a quantity nobody stated.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.core.word_match import has_any_word, word_pattern

_UNIT = re.compile(
    r"(?<![A-Za-z/])(?:(?P<volume>m3|m\u00b3|cu\.?\s*m|cum|cubic\s+met(?:re|er)s?)|(?P<kg>kgs?|kilograms?|kilos?)"
    r"|(?P<tonnes>t|mt|tonnes?))(?![\w\u00b2\u00b3])(?!\.?\s*(?:/|per\b))", re.IGNORECASE)
_FIGURE_BEFORE = re.compile(r"(?<![\w.,/])\d[\d.,]*(\s*)$")
#: The figure after its unit ("CONCRETE (m3): 36"), when it has no unit of its own.
_FIGURE_AFTER = re.compile(r"\)?([ \t]*[:=|]?\s*)(\d[\d.,]*)(?![\w.,/%\u00b2\u00b3])(?![ \t]*[A-Za-z])(?!\s*(?:m3|kgs?|t)\b)")
_PLAIN_FIGURE = re.compile(r"(?:\d+|[1-9]\d{0,2}(?:,\d{3})+)(?:\.\d+)?")
_LABEL_END = re.compile(r"[;|\n]|,(?!\d)|\.(?:\s|$)")
#: After these a label says where the thing is or what it is for, not what it is.
_WHERE = re.compile(r"\b(?:to|for|in|on|at|under|over|around|between|against|from|by|with)\b", re.IGNORECASE)
_WHERE_WORDS = frozenset("to for in on at under over around between against from by with".split())
_IN_PLACE = re.compile(r"\bin[\s-]*(?:situ|place)\b", re.IGNORECASE)
_EACH = re.compile(r"\s*(?:each|ea|apiece)\b", re.IGNORECASE)
_WHOLE = ("total", "grand total", "overall", "sum")
#: Words that name no material: a label of these alone does not say what is measured.
_SAYS_NOTHING = frozenset({
    "total", "grand", "overall", "sum", "sub", "subtotal", "volume", "vol", "weight", "wt", "mass", "quantity", "qty",
    "net", "gross", "of", "the", "and", "is", "no", "approx", "say", "unit", "item"})
_CONCRETE = ("concrete", "conc", "rc", "r.c", "pcc", "rcc", "ready mix", "readymix")
_CONCRETE_GRADE = re.compile(r"(?<![A-Za-z0-9])C\s?\d{2}(?:/\d{2})?(?![\w/])")
#: Work on concrete that is already there, or not on concrete at all.
_OTHER_WORK = re.compile(r"\b(?:demoli\w*|break\w*|remov\w*|excavat\w*|dispos\w*|backfill\w*|waste|debris)\b", re.IGNORECASE)
#: Named after concrete, the thing is made of it or serves it: "concrete blocks".
#: "Block B" is a building.
_MADE_OR_USED = re.compile(
    r"\b(?:block\w*(?!\s+(?:[a-z]|\d+)\b)|brick\w*|formwork|shutter\w*|falsework|pipes?|admixture\w*|cur(?:e|ing)|wash\w*|tanks?|pumps?)\b",
    re.IGNORECASE)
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
    named = [m.end() for m in _CONCRETE_GRADE.finditer(thing)] + [
        m.end() for w in _CONCRETE for m in word_pattern(w).finditer(thing)]
    if not named or _OTHER_WORK.search(thing) or _MADE_OR_USED.search(thing, max(named)):
        return "other"
    return "concrete"


def _label(text: str, start: int, end: int, taken: int) -> Tuple[str, int]:
    """The words that say what the figure at ``start:end`` is of, and where they
    or the figure end: the words before it on its line; the words after it when
    those before name no material and these are not the next figure's; else the
    line above."""
    before = _LABEL_END.split(text[max(taken, start - 160):start])
    line_after = _LABEL_END.split(text[end:end + 100])[0]
    after = re.split(r"\d[\d.,]*\s*(?:m|k|t)", line_after)[0]
    alone = not _says_something(before[-1])
    if _says_something(after):
        priced = ("concrete", "steel")
        belongs = after == line_after or re.match(r"\s*(?:of\b|\()", after, re.IGNORECASE)
        if alone:
            return f"{before[-1]} {after}", end + len(after)
        if (belongs and _material(after) in priced and _material(before[-1]) not in priced
                and not _OTHER_WORK.search(before[-1])):
            return after, end + len(after)
    if not alone:
        return before[-1], end
    above = next((line for line in reversed(before[:-1]) if _says_something(line)), "")
    return f"{above} {before[-1]}", end


def _figure_of(text: str, unit: "re.Match[str]") -> Optional[Tuple[int, int, Optional[float]]]:
    """``(start, end, number)`` of the figure a unit belongs to, or None when
    none stands beside it. ``number`` is None when it cannot be read as one
    number, or when a figure stands on both sides on one line."""
    before = _FIGURE_BEFORE.search(text, max(0, unit.start() - 40), unit.start())
    after = _FIGURE_AFTER.match(text, unit.end())
    if before and (not after or "\n" in after.group(1)):
        return before.start(), unit.end(), plain_number(before.group(0).strip().rstrip(".,"))
    if before:
        return before.start(), after.end(), None
    if after and unit.group(0).lower() != "t":  # "T 16" is a bar, not a weight
        return unit.start(), after.end(), plain_number(after.group(2).rstrip(".,"))
    return None


def stated_quantities(text: str) -> List[Dict[str, Any]]:
    """Every volume and every steel weight written in ``text``, in order, as
    ``{"material", "quantity", "unit", "label", "total"}``. ``material`` is
    "concrete", "steel", "other", or "" when none is written; ``quantity`` is
    None when the figure cannot be read as one number or is "each"; steel is in kg."""
    text = text or ""
    found: List[Dict[str, Any]] = []
    taken = 0
    for unit in _UNIT.finditer(text):
        figure = _figure_of(text, unit)
        if figure is None or figure[0] < taken:
            continue
        start, end, number = figure
        label, taken = _label(text, start, end, taken)
        label = " ".join(label.split()).strip(" :=-(|")
        each = _EACH.match(text, end) is not None
        material = _material(label)
        volume = bool(unit.group("volume"))
        if (volume and material == "steel") or (not volume and material != "steel"):
            continue  # a weight is read for steel only, a volume never for it
        if each:
            number = None
        if number is not None and unit.group("tonnes"):
            number *= 1000
        found.append({"material": material, "quantity": number, "unit": "m3" if volume else "kg",
                      "label": label, "written": " ".join(text[start:end].split()), "each": each,
                      "total": has_any_word(_WHOLE, label)})
    return found


def _is_of_everything(row: Dict[str, Any]) -> bool:
    """True for "TOTAL CONCRETE"; "TOTAL CONCRETE LEVEL 1" is of one part."""
    named = {w.lower() for w in re.findall(r"[A-Za-z]{2,}|\d+", _CONCRETE_GRADE.sub(" ", row["label"]))}
    return row["total"] and named <= _SAYS_NOTHING | _WHERE_WORDS | set(_CONCRETE) | set(_STEEL) | {"reinforced"}


def _sum(rows: List[Dict[str, Any]]) -> float:
    return sum(r["quantity"] for r in rows)


def _once(rows: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The rows to add up, no part counted again in its total, or None when the
    stated total is less than the parts beside it. A total stands for the rows
    just before it that add up to it."""
    held: List[Dict[str, Any]] = []
    unmatched = []
    for r in rows:
        run = next((k for k in range(1, len(held) + 1) if abs(_sum(held[-k:]) - r["quantity"]) <= 0.005 * r["quantity"]
                    and not (k == 1 and held[-1]["total"])), 0) if r["total"] else 0
        if run:
            held[-run:] = [r]
        else:
            held.append(r)
            if _is_of_everything(r):
                unmatched.append(r)
    unmatched = [r for r in unmatched if any(r is h for h in held)]
    parts = [r for r in held if not any(r is u for u in unmatched)]
    if not unmatched or not parts:
        return held
    if len(unmatched) == 1 and unmatched[0]["quantity"] >= 0.995 * _sum(parts):
        return unmatched
    return None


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
            unread.append(f"{shown} (page {r['page']}): " + (
                "the figure is for each one, and how many is not worked out" if r["each"]
                else "the figure can be read more than one way"))
        elif not r["material"] or (r["material"] == "other" and not (
                _OTHER_WORK.search(r["label"]) or _MADE_OR_USED.search(r["label"]))):
            unread.append(f"{shown} (page {r['page']}): not said to be concrete")
    out: Dict[str, Any] = {"unread": unread, "rows": []}
    for material, name in (("concrete", "concrete_volume_m3"), ("steel", "steel_weight_kg")):
        held = [r for r in rows if r["material"] == material]
        if not held or any(r["quantity"] is None for r in held):
            out[name] = None  # a sum with an unreadable part would be short
            continue
        used = _once(held)
        if used is None:
            out[name] = None
            unread.append(f"{material}: the total stated is less than the parts stated beside it")
            continue
        out[name] = round(sum(r["quantity"] for r in used), 4)
        out["rows"] += [{k: r[k] for k in ("material", "quantity", "unit", "label", "page")} for r in used]
    return out
