"""Row ids, paging and refusal wording shared by the tools that read a stored
table row by row and total the rows the model names.

A read prints every row with an id ``<fingerprint>-<part>.<row>``. The
fingerprint is taken over every cell of the copy read, so an id given before
the copy changed does not name a row of the new copy: it is refused, never
matched to whatever row now sits at that place. Part and row are written as
the read prints them: ASCII digits without leading zeros.

Nothing here knows what a table holds; each tool passes its own words for the
document, its parts and its read tool.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

#: Lines in one page of a read. A compact line measures under ~100
#: characters, so a page stays well inside the driver's tool-result cap.
READ_PAGE_LINES = 100

#: ``<fingerprint>-<part>.<row>``: six hex digits, then part and row as
#: ASCII digits without leading zeros (``1.01``, ``01.1`` are not ids).
ROW_ID_RE = re.compile(r"([0-9a-f]{6})-(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def digest(items: Any) -> str:
    """A short, stable fingerprint of ``items``: equal inputs give equal
    digests, so two calls can be compared from the log without the log
    holding any of the words or rows themselves."""
    blob = json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def fingerprint(cells: Any) -> str:
    """Six hex digits over every cell of a copy: two reads of the same copy
    agree, a copy with any cell changed gives another."""
    return digest(cells)[:6]


def page_of(lines: list[Any], page: int) -> tuple[list[Any], int, int]:
    """Page ``page`` (from 1) of ``lines``, the page actually given and the
    page count. A page past the end gives the last page; below 1 the first."""
    count = max(1, -(-len(lines) // READ_PAGE_LINES))
    page = min(max(1, page), count)
    start = (page - 1) * READ_PAGE_LINES
    return lines[start:start + READ_PAGE_LINES], page, count


def next_page(read_tool: str, page: int, count: int, part_key: str, part: int | None) -> str:
    """What to call for the page after ``page``; empty on the last page."""
    if page >= count:
        return ""
    where = f"{part_key}={part}, " if part is not None else ""
    return f"call {read_tool} again with {where}page={page + 1} for the next page"


def refusals(document: str, part: str, read_tool: str) -> dict[str, str]:
    """The refusal reasons for an id, in the tool's own words."""
    return {
        "reread": (f"this {document} was read again since that id was given; "
                   f"read the {part} again with {read_tool}"),
        "unknown": (f"no row has this id in this {document}; "
                    f"read the {part} with {read_tool} for its ids"),
        "not_an_id": f"not a row id; ids look like abc123-12.3 and come from {read_tool}",
        "no_ids": (f"name the rows by id: read the {document}'s {part}s with {read_tool}, "
                   f"then its {part}'s rows, and pass the ids of the rows the question means"),
    }
