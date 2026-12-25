"""The volumes and weights written on a drawing, and the ones a caller gives to
be priced.

A drawing's words do not say which figure is a quantity of work: a testing
note, a lifting limit and a slab's concrete are all written the same way. So
the figures are only listed here, each with its line, its page and its unit as
written. What is priced is what the caller names: material, quantity, unit and
where it was read.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

_MEASURE = (r"(?:(?P<m3>m3|m\u00b3|cu\.?\s*m|cum|cubic\s+met(?:re|er)s?)|(?P<kg>kgs?|kilograms?|kilos?)"
            r"|(?P<t>t|mt|tonnes?))(?![\w\u00b2\u00b3])")
#: A unit of volume or weight. "kg/m3", "m3/h" and "kg per m3" are rates of
#: another kind and are not one.
_UNIT = re.compile(
    r"(?<![A-Za-z/])" + _MEASURE
    + r"(?!\s*(?:/|\bper\b)\s*(?:m[23\u00b2\u00b3]?|kg|t|l|h|hr|hours?|days?|min|s)(?![\w\u00b2\u00b3]))",
    re.IGNORECASE)
_DIGITS = r"\d(?:[\d.,/]*\d)?"
#: The figure that ends a text, with every number it may be part of: the groups
#: of "1 250", the ends of "10 to 12" and "40 x 3.2", the letters of "C40".
_FIGURE_AT_END = re.compile(
    rf"(?<![^\s(=:])((?:{_DIGITS}\s*(?:[-\u2013+x\u00d7*]|to\b)?\s+)*)([^\s(=:]*\d)[.,]?$", re.IGNORECASE)
_FIGURE_AT_START = re.compile(r"[\s)\].:=|]*(\d[^\s|]*(?:[ \u00a0\u202f]\d[\d.,/]*)*)")
_PLAIN_FIGURE = re.compile(r"(?:\d+|[1-9]\d{0,2}(?:,\d{3})+)(?:\.\d+)?")
_CELL = " | "
#: What joins a figure to a count beside it, so that it may be one of many: "12 @"
#: "2 No. x" or "per pile" before it, "x 40", "4 No", "per pile" or "/pile" after it.
_JOINED_BEFORE = re.compile(r"(?:(?<![^\W\d_])[x\u00d7*@]|\d\s*\|?\s*nos?\b\.?)[\s|(]*$|(?<!as )\bper\b[^\d|.,;]*$", re.IGNORECASE)
_JOINED_AFTER = re.compile(r"[\s|),]*(?:[x\u00d7*@](?![^\W\d_]|-)|per\b|\(?\d[\d.,]*\s*\|?\s*(?:[x\u00d7*@]|nos?\b))|/[^\W\d_]",
                           re.IGNORECASE)
#: How far from its unit, in characters, a figure is looked for.
_REACH = 200


def plain_number(text: Any) -> Optional[float]:
    """A figure written with a point for decimals and, if any, commas between
    groups of three digits: "1,250.5". Anything else is None, so "130,50" is
    never read as 13050."""
    written = str(text).strip()
    return float(written.replace(",", "")) if _PLAIN_FIGURE.fullmatch(written) else None


def _unit_kind(match: "re.Match[str]") -> str:
    return next(k for k in ("m3", "kg", "t") if match.group(k))


def page_lines(page: Any) -> List[str]:
    """The lines of a PDF page as they stand on it. Text at one height is one
    line, its parts from left to right with " | " between, so a table's row is
    read as a row. Turned text is a line of its own."""
    rows: List[Dict[str, Any]] = []
    turned: List[str] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if not text:
                continue
            left, top, _right, bottom = line["bbox"]
            if line["dir"][0] < 0.99:
                turned.append(text)
                continue
            middle = (top + bottom) / 2
            row = next((r for r in rows if r["top"] < middle < r["bottom"] and top < r["middle"] < bottom), None)
            if row is None:
                row = {"top": top, "bottom": bottom, "middle": middle, "parts": []}
                rows.append(row)
            row["parts"].append((left, text))
    rows.sort(key=lambda r: r["middle"])
    return [_CELL.join(text for _left, text in sorted(r["parts"])) for r in rows] + turned


def _with_neighbours(lines: List[str], at: int) -> str:
    """A line, joined to the ones beside it when it holds a unit and nothing
    else: text taken from a table one cell to a line. A bare figure above the
    unit brings the line above it too, which says what the figure is of."""
    line = " ".join(lines[at].split())
    if not _UNIT.fullmatch(line.strip("()[] ")):
        return line
    bare = at > 1 and not re.search(r"[^\W\d_]", lines[at - 1])
    return _CELL.join(" ".join(part.split()) for part in lines[max(0, at - 1 - bare):at + 2] if part.strip())


def _figure_beside(line: str, unit: "re.Match[str]") -> Optional[Tuple[str, Optional[float], str]]:
    """``(as written with its unit, number, why it can be read another way)`` of
    the figure beside a unit, or None when none stands there. The number is None
    whenever there is another way to read it."""
    lead, tail = line[max(0, unit.start() - _REACH):unit.start()], line[unit.end():unit.end() + _REACH]
    left = lead.rstrip(" ([")
    next_cell = left.endswith("|")
    cell = left.rstrip("| ").rsplit("|", 1)[-1].strip()
    before = _FIGURE_AT_END.search(cell)
    after = _FIGURE_AT_START.match(tail)
    alone = lead.rstrip().endswith("|") and tail.lstrip(" )]").startswith("|")
    if after and not before and _unit_kind(unit) == "t" and not alone:
        after = None  # "T 16" is a bar, not a weight
    if before and after:
        rest = tail[after.end():].lstrip()
        own = _UNIT.match(rest)
        if (own and not _FIGURE_AT_START.match(rest, own.end())) or (not own and re.match(r"[A-Za-z]", rest)):
            after = None  # "36 m3 4200 kg", "36 m3 40 PILES": the second figure is of something else
    if not before and not after:
        return None
    if not before:
        bracket = lead[-1] if lead.endswith(("(", "[")) else ""
        return f"{bracket}{unit.group(0)}{after.group(0)}".strip(), None, "the unit stands before the figure"
    figure = before.group(0).strip()
    written = f"{figure} {unit.group(0)}"
    if after:
        return (f"{figure}{_CELL if next_cell else ' '}{unit.group(0)}{after.group(0)}".strip(), None,
                "a figure stands on each side of the unit")
    number = plain_number(figure)
    if number is None:
        return written, None, "the figure is not written as one plain number"
    if next_cell and cell != figure:
        return f"{figure}{_CELL}{unit.group(0)}", None, "the figure may be the end of the description"
    if _JOINED_BEFORE.search(left[:left.rindex(figure)]) or _JOINED_AFTER.match(tail):
        return written, None, "the figure is joined to another by x, @, No or per, so it may be one of several"
    if _in_brackets(line, unit) and not next_cell and cell != figure:
        return f"{figure} ({unit.group(0)})", None, "the figure may be part of the name before the unit"
    return written, number, ""


def _in_brackets(line: str, unit: "re.Match[str]") -> bool:
    return line[:unit.start()].rstrip().endswith(("(", "[")) and line[unit.end():].lstrip().startswith((")", "]"))


def _rows_under_heading(lines: List[str], at: int) -> List[str]:
    """The heading line and the rows under it, when the line holds a unit and
    not its figure: "Item | Volume (m3)" over "Raft | 120". Empty when the line
    is no such heading. The rows end at a line with a unit of its own, or at two
    lines with no figure."""
    line = lines[at]
    units = [u for u in _UNIT.finditer(line)
             # "T" inside a text is as well a grid line, a bar or a thickness
             if u.group(0).lower() != "t" or _in_brackets(line, u) or line[:u.start()].rstrip().endswith("|")]
    beside = [(u, _figure_beside(line, u)) for u in units]
    if not any(figure is None or (figure[1] is None and _in_brackets(line, u)) for u, figure in beside):
        return []
    rows: List[str] = []
    last = 0
    for under in lines[at + 1:]:
        if not under.strip():
            continue
        if _UNIT.search(under) or len(rows) - last > 1:
            break
        rows.append(under)
        if re.search(r"\d", under) and (_CELL in under or _CELL not in line):  # a table's row has its cells
            last = len(rows)
    if not last:
        return []
    beside_cells = _with_neighbours(lines, at)
    if beside_cells != " ".join(line.split()) and any(
            _figure_beside(beside_cells, u) for u in _UNIT.finditer(beside_cells)) and not (
            last > 1 and not re.search(r"\d", lines[at - 1] if at else "")
            and not re.search(r"[^\W\d_]", " ".join(rows[:2]))):
        return []  # one cell to a line: the unit of the figure above or below it
    named = [lines[at - 1]] if at and not re.search(r"[^\W\d_]", _UNIT.sub("", line)) else []
    return [*named, line, *rows[:last]]


def figures_read(pages: List[List[str]]) -> List[Dict[str, Any]]:
    """Every volume and weight written on the pages (each a list of lines), in
    order: ``written``, ``unit`` as written, ``places`` (page and line of each
    place the same figure and unit stand in), and either ``number`` or
    ``more_than_one_way``, the reason it is not read as one. A table with the
    unit in its heading is one entry: the heading and the rows under it."""
    found: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    for number_of_page, lines in enumerate(pages, start=1):
        for at in range(len(lines)):
            table = _rows_under_heading(lines, at)
            if table:
                whole = "\n".join(" ".join(row.split()) for row in table)
                item = found.setdefault((whole.lower(), "table"), {
                    "written": whole, "unit": ", ".join(dict.fromkeys(u.group(0) for u in _UNIT.finditer(lines[at]))),
                    "more_than_one_way": "the unit stands in the heading", "places": []})
                item["places"].append({"page": number_of_page, "line": " ".join(lines[at].split())})
            line = _with_neighbours(lines, at)
            for unit in _UNIT.finditer(line):
                figure = _figure_beside(line, unit)
                if figure is None:
                    continue
                written, number, why = figure
                if table and number is None:
                    continue  # part of the heading
                key = (number if number is not None else written.lower(), _unit_kind(unit))
                item = found.setdefault(key, {
                    "written": written, "unit": unit.group(0),
                    **({"number": number} if number is not None else {"more_than_one_way": why}), "places": []})
                item["places"].append({"page": number_of_page, "line": line})
    return list(found.values())


#: What the estimate prices, and the units it takes for each.
_PRICED_UNITS = {"concrete": ("m3",), "steel": ("kg", "t")}
QUANTITIES_ASKED = ("quantities: a list of {material: concrete or steel, quantity, unit: m3 for concrete, kg or t for "
                    "steel, read_from: the page and line it was read on}")


def not_from_words(measurements: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The measurements less the ones read out of a document's words, and those
    under ``read_but_not_used`` when there are any. A reader gives each of them
    with the words it was read from (``raw``), which do not say what the figure
    is of."""
    read = [m for m in measurements if m.get("raw")]
    return [m for m in measurements if not m.get("raw")], {"read_but_not_used": read} if read else {}


def quantities_given(given: Any) -> Tuple[Dict[str, Any], str]:
    """``(quantities, "")`` for the estimate from the rows a caller gives, or
    ``({}, reason)`` naming the first row that cannot be used. Nothing given is
    ``({}, "")``. Steel in tonnes is turned into kg."""
    if not given:
        return {}, ""
    if not isinstance(given, list):
        return {}, f"Give {QUANTITIES_ASKED}."
    amounts: Dict[str, List[float]] = {}
    for n, row in enumerate(given, start=1):
        row = row if isinstance(row, dict) else {}
        material = str(row.get("material") or "").strip().lower()
        unit = _UNIT.fullmatch(str(row.get("unit") or "").strip())
        quantity = row.get("quantity")
        number = plain_number(quantity) if isinstance(quantity, str) else (
            float(quantity) if isinstance(quantity, (int, float)) and not isinstance(quantity, bool) else None)
        why = ""
        if material not in _PRICED_UNITS:
            why = f"material is {row.get('material')!r}; it is concrete or steel"
        elif unit is None or _unit_kind(unit) not in _PRICED_UNITS[material]:
            why = f"unit is {row.get('unit')!r}; {material} is given in {' or '.join(_PRICED_UNITS[material])}"
        elif number is None or not (math.isfinite(number) and number > 0):
            why = f"quantity is {quantity!r}; it is a number more than 0 written with a point for decimals"
        elif not str(row.get("read_from") or "").strip():
            why = "read_from is missing; say where the quantity was read"
        if why:
            return {}, f"quantities, row {n}: {why}."
        amounts.setdefault(material, []).append(number * (1000 if _unit_kind(unit) == "t" else 1))
    return {"concrete_volume_m3": math.fsum(amounts.get("concrete", [])) or None,
            "steel_weight_kg": math.fsum(amounts.get("steel", [])) or None,
            "rows": [{k: row[k] for k in ("material", "quantity", "unit", "read_from")} for row in given]}, ""
