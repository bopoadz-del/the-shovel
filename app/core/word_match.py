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


#: A version written straight after a word: "Slabv2", "Slabrev3".
_VERSION = re.compile(rf"(?<={_LETTER})((?:v|rev)\d+)(?!{_LETTER})", re.IGNORECASE)


def name_words(filename: str) -> str:
    """A file name with its joined-up words parted: "ConcreteLayout" reads as
    "Concrete Layout", "NCRReport" as "NCR Report" and "Slabv2" as "Slab v2", so
    each word can be found as a word."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})", " ", _VERSION.sub(r" \1", filename or ""))


def _short_form_words(filename: str) -> str:
    """A file name parted where small letters follow a short form in capitals,
    and after a digit and one capital: "IFCmodel" reads as "IFC model", "3Dmodel"
    as "3D model" and "3DMODEL" as "3D MODEL". "NCRReport" can
    only be parted one capital earlier (``name_words``), so both are read."""
    return re.sub(r"(?<=[A-Z0-9][A-Z])(?=[a-z])|(?<=\d[A-Z])(?=[A-Z]{3})", " ", _VERSION.sub(r" \1", filename or ""))


#: A word this long is not met by chance at the edge of another word, so it is
#: also read in a name written without a break ("masterschedule").
_LONG_WORD = 6
#: A shorter one of at least three letters is read there only when what it is
#: joined to can be a word of its own. Before it: four letters or more (three
#: before a five-letter word), not ending in a bare vowel, so "concretetest" and
#: "IFCMODEL" but not "contest" or "composite". After it: five or six, beginning
#: with a consonant, so "specsheet" but not "specimen" or "photovoltaic".
_SHORT_WORD = 3
_WORD_AFTER = rf"(?![aeiou]){_LETTER}{{5,6}}(?!{_LETTER})"
#: An ending that names a person, not the thing: a contractor is not a contract.
_OTHER_WORD = r"(?!or|er)"


@functools.lru_cache(maxsize=512)
def _joined_pattern(word: str) -> "re.Pattern[str]":
    """A listed word at the start or the end of a run of letters."""
    w = re.escape(word.lower())
    if len(word) < _LONG_WORD:
        least = 3 if len(word) == _LONG_WORD - 1 else 4
        before = rf"(?<!{_LETTER}){_LETTER}{{{least - 1},}}[^\W\d_aiou]{w}s?(?!{_LETTER})"
        after = rf"|(?<!{_LETTER}){w}{_WORD_AFTER}" if len(word) > _SHORT_WORD else ""
        return re.compile(before + after, re.IGNORECASE)
    if w.endswith("y"):
        w = f"{w[:-1]}(?:y|ies)"
    return re.compile(rf"{w}s?(?!{_LETTER})|(?<!{_LETTER}){w}{_OTHER_WORD}", re.IGNORECASE)


def name_has_any(words, filename: str) -> bool:
    """True when a file name holds any of ``words``: as a word, joined to
    another of them ("sitephotos"), or joined to a neighbour without a break
    (``_joined_pattern``)."""
    return _parted_name_has_any(words, name_words(filename)) or _parted_name_has_any(
        words, _short_form_words(filename))


def _parted_name_has_any(words, name: str) -> bool:
    listed = "|".join(re.escape(w.lower()) + "s?" for w in words if w.isalpha())
    if listed and re.search(f"(?<!{_LETTER})(?:{listed}){{2,}}(?!{_LETTER})", name, re.IGNORECASE):
        return True
    return has_any_word(words, name) or any(
        _joined_pattern(w).search(name) for w in words if len(w) >= _SHORT_WORD and w.isalpha())
