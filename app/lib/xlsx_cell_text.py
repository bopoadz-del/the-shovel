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


def _check_string(self, value):
    return cell_text(value, self.encoding)


def install() -> None:
    """Make openpyxl's cell string check drop illegal characters. Idempotent."""
    _cell.Cell.check_string = _check_string
