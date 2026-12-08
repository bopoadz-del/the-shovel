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

#: Most lines in one page of a read; a page of wide lines ends sooner.
READ_PAGE_LINES = 100
#: The most characters of an input a reply repeats.
ECHO_CHARS = 200
#: The most characters of one heading path, as serialised.
HEADING_CHARS = 3000

#: Characters of one reply as serialised: the driver's tool-result cap.
PAGE_CHARS = 20000

#: Kept free in every reply for its fixed fields (ids, file name, counts).
RESERVE_CHARS = 2500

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


def cost(item: Any) -> int:
    """The most characters ``item`` adds to a serialised reply: a reply
    carries it in its list and again in the passage text."""
    return 2 * len(json.dumps(item, default=str)) + 2


def room_beside(fixed: Any = None, head: Any = None) -> int:
    """Characters left for a page's lines beside ``fixed``, the content every
    page repeats (a heading may be carried three times over), and ``head``,
    the document's own fields, which a reply and its passage both carry."""
    taken = 0 if fixed is None else 3 * len(json.dumps(fixed, default=str))
    taken += 0 if head is None else 2 * len(json.dumps(head, default=str))
    return PAGE_CHARS - RESERVE_CHARS - taken


def shortened(line: str, room: int) -> str:
    """``line`` cut to fit ``room``, saying so and how long it really is."""
    note = f" [cut: this line is {len(line)} characters long]"
    keep = len(line)
    while keep and cost(line[:keep] + note) > room:
        keep = keep * 9 // 10
    return line[:keep] + note


#: A word of a searched text is what stands between spaces, as written: a
#: figure with its separators ("1,250.50") or a hyphened term stays one word.
_WORD_RE = re.compile(r"\S{2,}")


def words_alone(needle: str, rows: Any, keep: int = 6) -> dict[str, int]:
    """For a text that matched no row: how many of ``rows`` (each a row's
    cells) hold each of its words on its own, by the same plain containment
    the match itself reads. A fact for the next search, never a match: no
    row is chosen by it. Empty for a text of one word."""
    words = [w.strip(".,;:()[]\"'") for w in _WORD_RE.findall(needle.casefold())]
    words = list(dict.fromkeys(w for w in words if len(w) > 1))[:keep]
    if len(words) < 2:
        return {}
    held = [[str(c).casefold() for c in cells if c] for cells in rows]
    return {w: sum(any(w in c for c in cells) for cells in held) for w in words}


def echoed(value: Any, keep: int = ECHO_CHARS) -> str:
    """A text as a reply repeats it: whole up to ``keep`` characters, else
    its start and how long it is, so it cannot outgrow the reply."""
    text = str(value)
    if len(text) <= keep:
        return text
    return f"{text[:keep]} [cut: {len(text)} characters long]"


def headed(path: Any) -> list[str]:
    """A heading path as a reply prints it: whole while it serialises within
    :data:`HEADING_CHARS`; else its long levels are cut, each saying so, and
    every level is still there."""
    levels = [str(p) for p in path]
    shown, keep = levels, max(map(len, levels), default=0)
    while keep and len(json.dumps(shown)) > HEADING_CHARS:
        keep = keep * 9 // 10
        shown = [echoed(p, keep) for p in levels]
    return shown


def page_of(lines: list[Any], page: int, fixed: Any = None,
            head: Any = None) -> tuple[list[Any], int, int]:
    """Page ``page`` (from 1) of ``lines``, the page actually given and the
    page count. A page ends at :data:`READ_PAGE_LINES` lines or before the
    line that would pass the reply's size, so the next page starts at the
    line after it. A text line too long for any page is cut and says so. A
    page past the end gives the last page; below 1 the first."""
    room = room_beside(fixed, head)
    pages: list[list[Any]] = [[]]
    used = 0
    for line in lines:
        if isinstance(line, str) and cost(line) > room:
            line = shortened(line, room)
        size = cost(line)
        if pages[-1] and (len(pages[-1]) >= READ_PAGE_LINES or used + size > room):
            pages.append([])
            used = 0
        pages[-1].append(line)
        used += size
    page = min(max(1, page), len(pages))
    return pages[page - 1], page, len(pages)


def next_page(read_tool: str, page: int, count: int, part_key: str, part: int | None,
              keep: str = "") -> str:
    """What to call for the page after ``page``; empty on the last page.
    ``keep`` names an input the next call must repeat as it was."""
    if page >= count:
        return ""
    where = f"{part_key}={part}, " if part is not None else ""
    where += f"the same {keep}, " if keep else ""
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
