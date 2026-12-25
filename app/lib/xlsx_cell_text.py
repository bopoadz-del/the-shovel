"""Workbook cell text: a character a worksheet cannot hold is dropped, not fatal.

Every text value the platform writes into an openpyxl workbook -- through
``ws.cell(r, c, v)``, ``ws["A1"] = v``, ``ws.append(row)`` or a write-only
cell -- passes through one check, ``openpyxl.cell.cell.Cell.check_string``.
Stock openpyxl raises ``IllegalCharacterError`` there when the text carries a
control character (U+0000-U+0008, U+000B, U+000C, U+000E-U+001F), so one such
character anywhere in a document-derived string (an activity name, a BOQ
description, a register row) kills the whole export.

``install()`` replaces that one check with one that keeps the stock behaviour
(``None`` passes, bytes decode with the cell's encoding, text is cut at the
32,767-character cell limit) and removes the characters the worksheet format
cannot hold instead of raising. Nothing else in the text changes: tab, line
feed and carriage return are legal and stay. It is installed once, when the
``app`` package is imported, so every workbook the platform writes is covered,
not one endpoint.

Text that came from a document, a user or an answer is written with
``as_text`` (one cell) or ``append_text`` (one row). Stock openpyxl reads any
string that starts with "=" as a formula, so a bill description or an activity
name written that way would be run by the spreadsheet that opens the file, and
read back empty by a reader that asks for values. Those two write the words as
words. A formula the platform builds itself is written the stock way and stays
live.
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
    """Write ``value`` into ``cell`` and return the cell.

    A string is stored as text whatever it starts with: "=SUM(A1:A9)" in a
    description is those eleven characters, never a formula, and "#REF!" is
    not an error value. Anything that is not a string (a number, a date,
    ``None``) is written as stock openpyxl writes it.
    """
    cell.value = value
    if isinstance(cell.value, str):
        cell.data_type = "s"
    return cell


def append_text(ws, row) -> None:
    """``ws.append(row)`` for a row of document text: every string in the row
    is stored as text (``as_text``)."""
    row = list(row)
    ws.append(row)
    # The row append() has just written, also when it is the sheet's first or
    # holds nothing: max_row would name the row before it.
    at = ws._current_row
    for column, value in enumerate(row, start=1):
        if isinstance(value, str):
            ws.cell(row=at, column=column).data_type = "s"


def _check_string(self, value):
    return cell_text(value, self.encoding)


def install() -> None:
    """Make openpyxl's cell string check drop illegal characters. Idempotent."""
    _cell.Cell.check_string = _check_string
