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
from collections.abc import Callable
from typing import Any

#: Lines and serialized characters in one page of a read. Both bounds apply.
READ_PAGE_LINES = 100
WIRE_PAGE_CHARS = 20000
TRUNCATED_ROW = " [row truncated to fit tool result limit]"
ROW_TOO_LARGE = "row_exceeds_tool_result_limit"
PAGE_TOO_LARGE = "page_envelope_exceeds_tool_result_limit"


class PageRefusal(ValueError):
    """A page cannot fit within the serialized reply limit."""

    def __init__(self, reason: str, row: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.row = row


def serialized(value: Any) -> str:
    """The tool envelope exactly as the driver serializes it for the model."""
    return json.dumps(value, default=str)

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


def page_of(
    lines: list[Any],
    page: int,
    *,
    limit: int | None = None,
    envelope: Callable[[list[Any], int, int], Any] | None = None,
    truncate: Callable[[Any, int, str], Any] | None = None,
    text_length: Callable[[Any], int] | None = None,
) -> tuple[list[Any], int, int]:
    """Page ``page`` (from 1), bounded by rows and by the serialized envelope.

    ``envelope`` builds the complete reply for candidate rows, page and page
    count. During partitioning the count is conservatively the row count, so
    the final count and a missing last-page next instruction can only shrink
    the reply. A display row can be shortened by ``truncate(item, length,
    marker)``; without it an oversized row is a typed refusal, never an empty
    page with another next pointer.
    """
    if limit is None:
        count = max(1, -(-len(lines) // READ_PAGE_LINES))
        page = min(max(1, page), count)
        start = (page - 1) * READ_PAGE_LINES
        return lines[start:start + READ_PAGE_LINES], page, count
    if envelope is None:
        raise ValueError("a size-bounded page needs its envelope")
    if not lines:
        if len(serialized(envelope([], 1, 1))) > limit:
            raise PageRefusal(PAGE_TOO_LARGE)
        return [], 1, 1

    def fits(shown: list[Any], number: int) -> bool:
        return len(serialized(envelope(shown, number, len(lines)))) <= limit

    pages: list[list[Any]] = []
    start = 0
    while start < len(lines):
        number = len(pages) + 1
        low, high = 1, min(READ_PAGE_LINES, len(lines) - start)
        take = 0
        while low <= high:
            middle = (low + high) // 2
            if fits(lines[start:start + middle], number):
                take = middle
                low = middle + 1
            else:
                high = middle - 1
        if take:
            pages.append(lines[start:start + take])
            start += take
            continue
        candidate = lines[start]
        if truncate is None:
            raise PageRefusal(ROW_TOO_LARGE, start + 1)
        length = text_length(candidate) if text_length else len(candidate)
        low, high = 0, length
        shortened = None
        while low <= high:
            middle = (low + high) // 2
            attempt = truncate(candidate, middle, TRUNCATED_ROW)
            if fits([attempt], number):
                shortened = attempt
                low = middle + 1
            else:
                high = middle - 1
        if shortened is None:
            raise PageRefusal(PAGE_TOO_LARGE, start + 1)
        pages.append([shortened])
        start += 1
    page = min(max(1, page), len(pages))
    return pages[page - 1], page, len(pages)


def next_page(read_tool: str, page: int, count: int, part_key: str, part: int | None,
              extra: str = "") -> str:
    """What to call for the page after ``page``; empty on the last page."""
    if page >= count:
        return ""
    where = f"{part_key}={part}, " if part is not None else ""
    extra = f"{extra}, " if extra else ""
    return f"call {read_tool} again with {where}{extra}page={page + 1} for the next page"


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
