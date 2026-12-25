"""A BOQ item reference is a LABEL, not a figure.

Retrieve it, display it, cite it -- never reason about it arithmetically.
``D529.2`` is the identifier of a bill item; it is not the number 529.2, and
``A.1.2.3`` is not 1.2 and 3. The grounding gate read them as figures because
they are digits in a retrieved chunk, which put label numbers into the set a
cost claim may be grounded against.

TAXONOMY, deliberately narrow, because material grades and bar sizes look
similar and their numbers ARE real (T12 is a 12 mm bar; C30/37 is a strength
class; M20, B500B likewise), as are plain decimals and clause numbers:

    identifier      letter prefix + dot-separated number   D529.2, D.589.1,
                                                           E101.4, BQ.12.4
                    three or more numeric groups           A.1.2.3, 1.2.3
    still numeric   letters + digits, no dot group         T12, C30, C30/37,
                                                           M20, B500B
    either          one letter + a number that stops at     M12.5, B2.5, E10.5
                    the half: a strength class steps by
                    halves, and so may item numbers. One
                    that opens a row or a cell is its
                    label ("B2.5 Concrete in footings").
                    Inside the text the words beside it
                    say which: "mortar M12.5" is a
                    strength, "item B2.5" is a label
    still numeric   one or two plain groups                4.2, 18.75, 142.00
"""
from __future__ import annotations

import re

BOQ_REF_CODE_RE = re.compile(
    r"""(?<![\w.])(?:
            [A-Z]{1,3}\.?\d+(?:\.\d+)+       # D529.2, D.589.1, A.1.2.3, E101.4
          | \d+(?:\.\d+){2,}                 # 1.2.3
        )(?![\w.])""",
    re.VERBOSE,
)


#: The letters strength classes are written with (C30/37, M20, B500B above).
_CLASS_LETTERS = "BCM"
_HALF_CLASS_RE = re.compile(r"[A-Z]\d{1,2}\.5")
# What has a strength class, or names one; and what comes before an item number.
_STRENGTH = (r"(?:grades?|class(?:es)?|strengths?|mortars?|concretes?|grouts?|screeds?|cements?|blinding|"
             r"(?:block|brick)(?:s|work)?|masonry|render|plaster)")
_LABEL = r"(?:items?|refs?|references?|nos?|numbers?|clauses?|sections?|bills?|codes?)"
# A code opens its line, or its table cell, when nothing stands before it but
# marks and the row's own number or letter: "3 B2.5", "(a) B2.5", "Item 3: B2.5".
_OPENS_ROW_RE = re.compile(
    rf"(?:^|[\n|\t])[^\w\n|\t]*(?:(?:(?:{_LABEL}|rows?|s/n|sr)[\s.:]*)*\d+(?:\.\d+)*[a-z]?[^\w\n|\t]+|(?:[a-z]|[ivx]{{1,5}})[.):]\s*)?$",
    re.IGNORECASE)
_STRENGTH_BEFORE_RE = re.compile(rf"\b{_STRENGTH}(?:\s+(?:of|is|to|type))?[\s:(=-]*$", re.IGNORECASE)
_STRENGTH_AFTER_RE = re.compile(rf"[\s)-]*{_STRENGTH}\b", re.IGNORECASE)
_STRENGTH_RE = re.compile(rf"\b{_STRENGTH}\b", re.IGNORECASE)
_LABEL_BEFORE_RE = re.compile(rf"\b{_LABEL}[\s.:(#-]*$", re.IGNORECASE)
_LISTED = r"[A-Z]\d{1,2}(?:\.\d+)?"
_LIST_JOIN = r"\s*(?:,|/|&|-|\band\b|\bor\b|\bto\b)+\s*(?:(?:and|or)\s+)?"
_LIST_BEFORE_RE = re.compile(rf"(?:{_LISTED}{_LIST_JOIN})+$")
_LIST_AFTER_RE = re.compile(rf"(?:{_LIST_JOIN}{_LISTED})+(?![\w.])")
_CLAUSE_END_RE = re.compile(r"[;\n|]|\.\s")


def _is_strength(text: str, m: re.Match[str], numbered: set[str]) -> bool:
    """Whether a code ending in a half is a strength class in ``text``.

    A code that opens a row, alone or in a list, is its label, whatever the row
    is about. Inside the text the nearest words decide: the word before it, then
    other items numbered under its letter, then the word after it. A code in a
    list ("M7.5 and M12.5") is read by the words around the list. With none of
    these it is a strength only when its letter is one classes are written with,
    in a clause about something that has one."""
    before, after = text[:m.start()], text[m.end():]
    if _OPENS_ROW_RE.search(_LIST_BEFORE_RE.sub("", before)):
        return False
    before = before[max((e.end() for e in _CLAUSE_END_RE.finditer(before)), default=0):]
    end = _CLAUSE_END_RE.search(after)
    after = after[:end.start()] if end else after
    before = _LIST_BEFORE_RE.sub("", before)
    after = after[listed.end():] if (listed := _LIST_AFTER_RE.match(after)) else after
    if _LABEL_BEFORE_RE.search(before):
        return False
    if _STRENGTH_BEFORE_RE.search(before):
        return True
    if m.group(0)[0] in numbered:
        return False
    if _STRENGTH_AFTER_RE.match(after):
        return True
    return m.group(0)[0] in _CLASS_LETTERS and _STRENGTH_RE.search(before + " " + after) is not None


def _ref_matches(text: str) -> list[re.Match[str]]:
    """The item references in ``text``; a strength class is not one."""
    text = text or ""
    found = list(BOQ_REF_CODE_RE.finditer(text))
    numbered = {m.group(0)[0] for m in found if not _HALF_CLASS_RE.fullmatch(m.group(0))}
    return [m for m in found
            if not _HALF_CLASS_RE.fullmatch(m.group(0)) or not _is_strength(text, m, numbered)]


def is_ref_code(token: str) -> bool:
    """True when ``token`` is a BOQ item reference in its entirety."""
    return bool(BOQ_REF_CODE_RE.fullmatch((token or "").strip()))


def find_ref_codes(text: str) -> list[str]:
    """Every BOQ item reference in ``text``, in order, deduplicated.

    The retrieval layer labels a chunk with these so a consumer can tell an
    identifier from a figure without re-deriving the taxonomy.
    """
    seen: dict[str, None] = {}
    for m in _ref_matches(text):
        seen.setdefault(m.group(0), None)
    return list(seen)


def strip_ref_codes(text: str) -> str:
    """``text`` with item references blanked, for callers that extract NUMBERS.

    A space replaces each code so neighbouring words never fuse ("D529.2 m" ->
    " m"). Everything else, including the row's real figures, is untouched.
    """
    return BOQ_REF_CODE_RE.sub(" ", text or "")
