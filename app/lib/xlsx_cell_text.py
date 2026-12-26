"""Workbook cell text: a character a worksheet cannot hold is dropped, not fatal.

Every text value the platform writes into an openpyxl workbook -- through
``ws.cell(r, c, v)``, ``ws["A1"] = v``, ``ws.append(row)`` or a write-only
cell -- passes through one check, ``openpyxl.cell.cell.Cell.check_string``.
Stock openpyxl raises ``IllegalCharacterError`` there when the text carries a
control character (U+0000-U+0008, U+000B, U+000C, U+000E-U+001F), so one such
character anywhere in a document-derived string (an activity name, a BOQ
description, a register row) kills the whole export.

``install()`` replaces that check with one that keeps the stock behaviour
(``None`` passes, bytes decode with the cell's encoding, text is cut at the
32,767-character cell limit) and removes the characters the worksheet format
cannot hold instead of raising. Nothing else in the text changes: tab, line
feed and carriage return are legal and stay.

A cell holds a formula only when the platform wrote one with
``write_formula``. Stock openpyxl reads any string that starts with "=" as a
formula, so an activity name or a column label could be run by the spreadsheet
that opens the file, and read back empty by a reader that asks for values.
``install()`` makes every other write of a string a write of text, whichever
of the ways above it takes: "=1+1" stays those four characters, with nothing
added, and "#REF!" is not an error value. Numbers, dates and ``None`` are
written as stock openpyxl writes them.

It is installed once, when the ``app`` package is imported, so every workbook
the platform writes is covered. Reading a workbook is not changed: a formula in
an uploaded file is still read as a formula.
"""

from __future__ import annotations

from openpyxl.cell import cell as _cell
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

_MAX_CELL_CHARS = 32767


def cell_text(value, encoding: str = "utf-8"):
    """Return ``value`` as text a worksheet cell can hold.

    ``None`` stays ``None``. Bytes are decoded with ``encoding``; anything else
    goes through ``str``. The text is cut at the cell limit first (as stock
    openpyxl does), then every illegal control character is removed.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = str(value, encoding)
    text = str(value)[:_MAX_CELL_CHARS]
    return ILLEGAL_CHARACTERS_RE.sub("", text)


def as_text(cell, value):
    """Write ``value`` into ``cell`` and return the cell. A string is text."""
    cell.value = value
    return cell


def append_text(ws, row) -> None:
    """Append ``row``, any iterable, to ``ws``. Every string in it is text."""
    ws.append(list(row))


def write_formula(cell, formula: str):
    """Write ``formula`` into ``cell`` as a live formula and return the cell.

    This is the only way a formula gets into a workbook. It is for formulas the
    platform builds from cell addresses, never for text that came from a
    document, a user or an answer. ``ValueError`` when ``formula`` is not "="
    followed by an expression.
    """
    if not isinstance(formula, str) or not formula.startswith("=") or len(formula) < 2:
        raise ValueError(f"Not a formula: {formula!r}")
    cell.value = formula
    cell.data_type = "f"
    return cell


def _check_string(self, value):
    return cell_text(value, self.encoding)


def _bind_value(self, value, _stock=_cell.Cell._bind_value):
    _stock(self, value)
    # Only the type stock openpyxl guessed from the words is undone.
    if isinstance(value, (str, bytes)):
        self.data_type = "s"


def install() -> None:
    """Make every string written into an openpyxl cell text, without the
    characters a worksheet cannot hold. Idempotent."""
    _cell.Cell.check_string = _check_string
    _cell.Cell._bind_value = _bind_value
