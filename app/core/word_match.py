"""Whole-word matching for listed words.

One rule for the readers that look for a listed word in a file name, a title
or a sentence: the word counts only where it stands as a word. "co" is not
read inside "concrete", nor "wind" inside "windows"; "drawings" is the plural
of "drawing" and does count.
"""
from __future__ import annotations

import functools
import re

_LETTER = r"[^\W\d_]"
#: What may stand between two words of a name or a phrase.
_GAP = r"[\s_\-./]"


@functools.lru_cache(maxsize=2048)
def word_pattern(word: str) -> "re.Pattern[str]":
    """The pattern for one listed word or phrase.

    A letter may not touch another letter, nor a digit another digit, so "vo"
    is read in "VO12" and "p6" is not read in "P60". A word ending in a letter
    also matches its plural. A word ending in a hyphen is the stem of a
    reference ("RFI-") and matches only with a number after it: "RFI-012",
    "RFI 012", "RFI012". Words of a phrase may be parted by spaces, hyphens,
    underscores, dots or slashes. A word ending in "*" is a stem and takes any
    ending: "electric*" is read in "electrically".
    """
    stem = word.strip().lower()
    reference = stem.endswith("-")
    parts = [p for p in re.split(_GAP + "+", stem) if p]
    if not parts:
        return re.compile(r"(?!)")
    head, last = parts[:-1], parts[-1]
    if reference:
        tail = re.escape(last) + _GAP + r"*(?=\d)"
    elif last.endswith("*"):
        tail = re.escape(last[:-1]) + f"{_LETTER}*"
    elif last[-1].isalpha():
        plural = last.endswith("y") and last[-2:-1] not in ("", "a", "e", "i", "o", "u")
        forms = f"{re.escape(last[:-1])}(?:y|ies)" if plural else re.escape(last) + "(?:e?s)?"
        tail = forms + f"(?!{_LETTER})"
    else:
        tail = re.escape(last) + (r"(?!\d)" if last[-1].isdigit() else "")
    before = r"(?<!\d)" if parts[0][0].isdigit() else f"(?<!{_LETTER})"
    return re.compile(before + "".join(re.escape(p) + _GAP + "+" for p in head) + tail, re.IGNORECASE)


def has_word(word: str, text: str) -> bool:
    """True when ``word`` stands in ``text`` as a word (``word_pattern``)."""
    return bool(word_pattern(word).search(text or ""))


def has_any_word(words, text: str) -> bool:
    """True when any of ``words`` stands in ``text`` as a word."""
    return any(has_word(w, text) for w in words)


def name_words(filename: str) -> str:
    """A file name with its joined-up words parted: "ConcreteLayout" reads as
    "Concrete Layout" and "NCRReport" as "NCR Report", so each word can be
    found as a word."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})", " ", filename or "")


#: A word this long is not met by chance at the edge of another word, so it is
#: also read in a name written without a break ("masterschedule"). A shorter
#: one ("co", "test", "claim") is not: "contest", "disclaimer".
_LONG_WORD = 6
#: An ending that names a person, not the thing: a contractor is not a contract.
_OTHER_WORD = r"(?!or|er)"


@functools.lru_cache(maxsize=512)
def _joined_pattern(word: str) -> "re.Pattern[str]":
    """A long word at the start or the end of a run of letters."""
    w = re.escape(word.lower())
    return re.compile(rf"{w}s?(?!{_LETTER})|(?<!{_LETTER}){w}{_OTHER_WORD}", re.IGNORECASE)


def name_has_any(words, filename: str) -> bool:
    """True when a file name holds any of ``words``: as a word, joined to
    another of them ("sitephotos"), or, for a long word, joined to any
    neighbour without a break."""
    name = name_words(filename)
    listed = "|".join(re.escape(w.lower()) + "s?" for w in words if w.isalpha())
    if listed and re.search(f"(?<!{_LETTER})(?:{listed}){{2,}}(?!{_LETTER})", name, re.IGNORECASE):
        return True
    return has_any_word(words, name) or any(
        _joined_pattern(w).search(name) for w in words if len(w) >= _LONG_WORD and w.isalpha())
