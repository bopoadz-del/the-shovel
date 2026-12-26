"""An answer's workbook made ready for a Google Sheet: figures become numbers
that add up and still look as they were printed, and a last tab says where
each figure of the answer came from.

A cell becomes a number only when printing that number back gives the same
text. A code ("0012"), a clause ("4.2.1"), a range or anything unclear stays
text, and the caller is told how many cells did. Used for the sheet only; the
Excel download is not touched.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any, Dict, Iterator, List, Optional, Tuple

from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from app.agents.answer_row_totals import _format_like, _number
from app.agents.runtime import _CG_MAGNITUDE
from app.core import currencies
from app.lib.boq_units import is_unit
from app.lib.xlsx_cell_text import as_text

SOURCES_TAB = "Sources"
#: Digits past this are lost in a spreadsheet's number, so they stay text.
_MOST_DIGITS = 15
_FIGURE = r"\d[\d,]*(?:\.\d+)?"
_MONEY_BEFORE = f"(?:{currencies.MONEY_CODE_BEFORE_NUMBER}|{'|'.join(currencies.ABBREVIATIONS)})"
_MONEY_AFTER = f"(?:{currencies.MONEY_CODE_AFTER_NUMBER}|{'|'.join(currencies.ABBREVIATIONS)})"
_CELL_RE = re.compile(
    rf"(?P<sign>[-−]?)(?P<before>(?:{_MONEY_BEFORE}\s*)?)(?P<inner>[-−]?)(?P<figure>{_FIGURE})"
    rf"(?P<after>\s*(?:{_MONEY_AFTER}|[^\W\d_][\w.²³]*|%)?)")
#: A number of several parts, or one with a leading zero: a reference. One of
#: them in a column says what the column holds, so "4.2" beside "4.2.1" is a
#: clause too.
_REFERENCE_RE = re.compile(r"\d+(?:\.\d+){2,}|0\d+")
#: The digits and marks of an Arabic figure, as the reader above takes them.
_WESTERN = {**{ord(c): str(unicodedata.digit(c)) for c in "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"},
            ord("٫"): ".", ord("٬"): ",", ord("٪"): "%"}


def _quoted(text: str) -> str:
    """Words in a number format. A cell read here never holds a quote."""
    return f'"{text}"' if text else ""


def read_cell(text: Any) -> Optional[Tuple[float, str]]:
    """The number a cell prints and the format that prints it the same, or
    None when it is not surely one."""
    if not isinstance(text, str):
        return None
    m = _CELL_RE.fullmatch(text.strip().translate(_WESTERN))
    if m is None or (m["sign"] and m["inner"]):
        return None
    figure, before, after = m["figure"], m["before"], m["after"]
    tail = after.strip()
    value = _number(figure)
    if value is None or _format_like(value, figure) != figure or sum(c.isdigit() for c in figure) > _MOST_DIGITS:
        return None
    if before and tail:
        return None  # "SAR 5 m": two things are said of one figure
    if tail.lower() in _CG_MAGNITUDE and tail != tail.lower():
        return None  # "5 M": metres in capitals, or millions
    if tail and tail != "%" and not re.fullmatch(_MONEY_AFTER, tail) and not _money_after(figure + after) \
            and not is_unit(tail):
        return None
    decimals = len(figure.partition(".")[2])
    shape = ("#,##0" if "," in figure else "0") + ("." + "0" * decimals if decimals else "")
    if tail == "%":
        value, shape, after = value / 100, shape + "%", ""
    printed = _quoted(before) + shape + _quoted(after.rstrip())
    if m["sign"] or m["inner"]:
        value = -value
        printed += ";" + _quoted(m["sign"] + before + m["inner"]) + shape + _quoted(after.rstrip())
    return value, printed


def _money_after(text: str) -> bool:
    """A currency whose reading depends on the figure before it."""
    return re.fullmatch(rf"{_FIGURE}\s*{_MONEY_AFTER}", text.rstrip()) is not None


def set_numbers(ws: Any) -> int:
    """Turn the body cells of a table into numbers where they surely are.
    Returns how many cells that hold a digit stayed text."""
    stayed = 0
    for column in ws.iter_cols(min_row=2):
        cells = [c for c in column if isinstance(c.value, str) and any(ch.isdigit() for ch in c.value)]
        references = any(_REFERENCE_RE.fullmatch(c.value.strip().translate(_WESTERN)) for c in cells)
        for cell in cells:
            read = None if references else read_cell(cell.value)
            if read is None:
                stayed += 1
                continue
            cell.value, cell.number_format = read
    return stayed


def set_direction(ws: Any) -> None:
    """A tab whose letters are mainly right-to-left opens right to left."""
    right = left = 0
    for row in ws.iter_rows(values_only=True):
        for value in row:
            for ch in value if isinstance(value, str) else "":
                way = unicodedata.bidirectional(ch)
                right += way in ("R", "AL")
                left += way == "L"
    if right > left:
        ws.sheet_view.rightToLeft = True


def cell_name(row: int, column: int) -> str:
    return f"{get_column_letter(column)}{row}"


#: One answer: the figures it was stored with, and every cell it was written
#: to with the figures printed there, both in the answer's own order.
Part = Tuple[List[Dict[str, Any]], List[Tuple[str, str, List[str]]]]


def _cells_of(part: Part, source_of: Any) -> Iterator[Tuple[Dict[str, Any], str, str]]:
    """Each stored figure with the cell it is in. One written several times is
    told apart by order, which holds only while it is stored as often as it is
    printed. Otherwise the words around one of them did not come along, and
    which one is not known: a cell is then named only when every one of them
    has the same source, and left empty when they differ."""
    figures, places = part
    at: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for tab, cell, printed in places:
        for figure in printed:
            at[figure].append((tab, cell))
    stored: Dict[str, List[Any]] = defaultdict(list)
    for entry in figures:
        stored[str(entry.get("figure") or "")].append(source_of(entry))
    known = {f: len(at[f]) == len(said) or all(s == said[0] for s in said) for f, said in stored.items()}
    for entry in figures:
        figure = str(entry.get("figure") or "")
        where = at[figure] if known[figure] else []
        tab, cell = (where.pop(0) if len(where) > 1 else where[0]) if where else ("", "")
        yield entry, tab, cell


def add_sources(wb: Any, parts: List[Part], source_of: Any, cited: List[str]) -> None:
    """The last tab: one row for each figure the answers were stored with, in
    their order, and under them the documents the answer cited."""
    ws = wb.create_sheet(SOURCES_TAB)
    for c, head in enumerate(("Tab", "Cell", "Figure", "Source", "Page"), start=1):
        ws.cell(row=1, column=c, value=head).font = Font(bold=True)
    r = 1
    for entry, tab, cell in (found for part in parts for found in _cells_of(part, source_of)):
        source, page = source_of(entry)
        r += 1
        for c, value in enumerate((tab, cell, str(entry.get("figure") or ""), source, page), start=1):
            as_text(ws.cell(row=r, column=c), value)
    if cited:
        r += 2
        ws.cell(row=r, column=1, value="Documents").font = Font(bold=True)
        for line in cited:
            r += 1
            as_text(ws.cell(row=r, column=1), line)
    for column, width in zip("ABCDE", (14, 8, 22, 60, 10)):
        ws.column_dimensions[column].width = width
