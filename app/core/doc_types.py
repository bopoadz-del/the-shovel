"""Document-type registry — Roadmap V2 · Epic 2 (custom document types).

Document types are data, not hardcoded `if` branches. Built-ins live in
`config/document_types.yaml`; custom types are added at runtime (no redeploy)
and persisted to `DATA_DIR/custom_document_types.json`. Classification is
content-aware, not filename-only, and an unmatched document is reported as
`unrecognised` so the caller can ASK rather than silently guess.
"""

import functools
import json
import logging
import re
import os
import threading
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)

_lock = threading.Lock()


def _builtin_file() -> str:
    here = os.path.dirname(os.path.abspath(__file__))  # app/core
    return os.path.normpath(os.path.join(here, "..", "..", "config",
                                         "document_types.yaml"))


def _custom_file() -> str:
    data_dir = os.getenv("DATA_DIR", "./data")
    try:
        os.makedirs(data_dir, exist_ok=True)
    except OSError:
        import tempfile
        data_dir = tempfile.gettempdir()
    return os.path.join(data_dir, "custom_document_types.json")


def _table_key(path: str):
    """What identifies one version of the types file on disk: its path, its
    modification time and its size. ``None`` when there is no file. An edit
    to the file changes the key, so a cached read never outlives the file."""
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    return (path, st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=4)
def _read_table(key) -> Dict[str, Any]:
    """The parsed types file for one ``_table_key``: read once per version of
    the file, not once per classify call (the backfill classifies every
    document of a project in one pass)."""
    with open(key[0], "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _builtin_table() -> Dict[str, Any]:
    key = _table_key(_builtin_file())
    return _read_table(key) if key is not None else {}


def _load_builtins() -> List[Dict[str, Any]]:
    return list(_builtin_table().get("document_types", []) or [])


def _load_custom() -> List[Dict[str, Any]]:
    path = _custom_file()
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or []
    except Exception:
        logger.warning("failed to load custom document types from %s", path, exc_info=True)
        return []


def identity() -> tuple:
    """What identifies the current table: the built-in file's and the
    custom file's ``_table_key``. A change to either is a new identity."""
    return (_table_key(_builtin_file()), _table_key(_custom_file()))


def reading() -> List[str]:
    """The built-in table's ``reading`` lines: how a figure read from the
    documents is used, whatever its kind. Blank lines are dropped; no list:
    none."""
    lines = _builtin_table().get("reading") or []
    if not isinstance(lines, list):
        return []
    return [str(line).strip() for line in lines if str(line).strip()]


def list_types() -> List[Dict[str, Any]]:
    """All document types — custom entries override built-ins by name."""
    by_name: Dict[str, Dict[str, Any]] = {}
    for t in _load_builtins():
        by_name[t["name"]] = {**t, "source": "builtin"}
    for t in _load_custom():
        by_name[t["name"]] = {**t, "source": "custom"}
    return list(by_name.values())


def add_type(definition: Dict[str, Any]) -> Dict[str, Any]:
    """Register (or replace) a custom document type. No code change needed."""
    name = (definition.get("name") or "").strip()
    if not name:
        raise ValueError("Document type requires a 'name'")
    entry = {
        "name": name,
        "description": definition.get("description", ""),
        "match": definition.get("match", {}) or {},
        "expected_fields": definition.get("expected_fields", []) or [],
        "holds": definition.get("holds", []) or [],
    }
    with _lock:
        custom = [t for t in _load_custom() if t.get("name") != name]
        custom.append(entry)
        with open(_custom_file(), "w", encoding="utf-8") as f:
            json.dump(custom, f, indent=2)
    return {**entry, "source": "custom"}


def remove_type(name: str) -> bool:
    """Remove a custom document type (built-ins cannot be removed)."""
    with _lock:
        custom = _load_custom()
        kept = [t for t in custom if t.get("name") != name]
        if len(kept) == len(custom):
            return False
        with open(_custom_file(), "w", encoding="utf-8") as f:
            json.dump(kept, f, indent=2)
    return True


#: Separators a file name uses between words. A multi-word keyword
#: ("bill of quantities") must match "Bill_of_Quantities.xlsx" as well as
#: "Bill of Quantities.xlsx", so both sides are folded to single spaces.
_NAME_SEPARATORS = re.compile(r"[\s_\-.]+")

#: Distinct content keywords one type needs before content ALONE (a name and
#: extension that match no type) may decide the type. One shared phrase is
#: too weak: generic words recur across kinds of document. Never below 1, so
#: a document that matches nothing at all always fails the bar.
CONTENT_ONLY_MIN_HITS = max(1, int(os.getenv("DOC_TYPE_CONTENT_MIN_HITS", "2") or 2))


#: Arabic spelling variants folded to one form on BOTH sides (keyword and
#: document): short vowels / tanween / shadda and tatweel dropped, hamza-
#: carrying alefs to bare alef, alef maqsura to ya, ta marbuta to ha. A
#: keyword then matches however the writer spelt the word.
_AR_MARKS = re.compile("[ً-ْٰـ]")
_AR_LETTERS = str.maketrans({"أ": "ا", "إ": "ا",
                             "آ": "ا", "ٱ": "ا",
                             "ى": "ي", "ة": "ه"})


#: Letters and digits that make up one word, in Latin and Arabic script. A
#: keyword matches only a WHOLE word of the folded text: "صور" (photos) must
#: not fire inside "تصور" (concept), nor "عقد" (contract) inside "معقد"
#: (complex). Arabic punctuation (comma, semicolon, question mark) is not a
#: letter and so separates words.
_WORD_CHARS = "a-z0-9\u0621-\u063a\u0641-\u064a\u0660-\u0669\u066e-\u06d3"


def _ar_prefixes() -> List[str]:
    """One-word Arabic clitics (article, conjunction, preposition) that may
    stand glued before a keyword: "والعقد" is "and the contract". Read from
    the types table (``arabic_prefixes``), longest first, so the regex tries
    "لل" before "ل". Cached per version of the file, like the type list."""
    key = _table_key(_builtin_file())
    return list(_prefixes_for(key)) if key is not None else []


@functools.lru_cache(maxsize=4)
def _prefixes_for(key) -> tuple:
    raw = _read_table(key).get("arabic_prefixes") or []
    out = {_norm(str(p)) for p in raw if str(p).strip()}
    return tuple(sorted(out, key=lambda p: (-len(p), p)))


def _has_word(keyword: str, text: str, prefixes: List[str], plural: bool = True) -> bool:
    """``keyword`` (already folded) occurs in ``text`` (already folded) as
    whole words: nothing word-like before or after it. A keyword that starts
    with an Arabic letter may carry ONE leading prefix from ``prefixes``; one
    that ends in a Latin letter may stand in the plural ("drawings") unless
    ``plural`` is False. A keyword
    that ends in a space or a sign ("section ", "scale 1:") already says where
    it ends, so what follows it is free."""
    if not keyword.strip():
        return False
    lead = ""
    if prefixes and re.match(r"[\u0621-\u064a]", keyword):
        lead = "(?:" + "|".join(re.escape(p) for p in prefixes) + ")?"
    end = rf"(?![{_WORD_CHARS}])" if re.match(f"[{_WORD_CHARS}]", keyword[-1]) else ""
    if plural and re.search(r"[a-rt-z]$", keyword) and len(keyword) > 2:
        end = "(?:e?s)?" + end
    return re.search(rf"(?<![{_WORD_CHARS}]){lead}{re.escape(keyword)}{end}", text) is not None


_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec)"
#: A month's short name not written in capitals: "Mar", not "MAR".
_MONTH_NOT_CAPITALS = rf"(?-i:(?![A-Z]{{3}})){_MONTH}(?![a-z])"
_DATE_GAP = r"[\s_\-./,'\u2019]*"
_YEAR4 = r"(?:19|20)\d{2}(?!\d)"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
#: A whole date, with day, month and four-figure year: "14 Mar 2025",
#: "Mar 14, 2025", "2025 Mar 14". The month is part of the date there, not a
#: word of the name. "MAR-01-2025" in capitals can also be form 01 of 2025.
_WHOLE_DATE = re.compile(
    rf"(?<![a-z0-9])(?:{_YEAR4}{_DATE_GAP}{_MONTH}(?![a-z]){_DATE_GAP}\d{{1,2}}(?!\d)"
    rf"|{_DAY}{_DATE_GAP}{_MONTH}(?![a-z]){_DATE_GAP}{_YEAR4}|{_MONTH_NOT_CAPITALS}{_DATE_GAP}{_DAY}{_DATE_GAP}{_YEAR4})",
    re.IGNORECASE)
#: Part of a date: "Mar 2025", "14 Mar", "14-Mar-25", "Mar-25", "Mar", read as a
#: date only in a name that states a kind of its own. In capitals it can as well
#: be a form's short name with an index beside it ("01_MAR_Tiles"), so capitals
#: are a month only with a four-figure year. A short name followed by a running
#: number is left alone, because that is how a controlled document is numbered
#: ("MAR-014", "MAR-2025-014").
_PART_DATE = re.compile(
    rf"(?<![a-z0-9]){_YEAR4}{_DATE_GAP}(?:\d{{1,2}}{_DATE_GAP})?{_MONTH}(?![a-z])(?!{_DATE_GAP}\d)"
    rf"|(?<![a-z0-9]){_MONTH}{_DATE_GAP}{_DAY}{_DATE_GAP}{_YEAR4}"
    rf"|(?<![a-z0-9]){_DAY}{_DATE_GAP}{_MONTH_NOT_CAPITALS}(?:{_DATE_GAP}\d{{2}}(?!\d)|(?!{_DATE_GAP}\d))"
    rf"|(?<![a-z0-9]){_MONTH}{_DATE_GAP}{_YEAR4}(?!{_DATE_GAP}\d)"
    rf"|(?<![a-z0-9]){_MONTH_NOT_CAPITALS}(?:{_DATE_GAP}\d{{1,2}}(?!\d)(?!{_DATE_GAP}\d)|(?!{_DATE_GAP}\d))",
    re.IGNORECASE)


def _without_dates(name: str, parts_too: bool = False) -> str:
    """A file name with the whole dates written in it taken out, and with
    ``parts_too`` the partial ones as well."""
    name = _WHOLE_DATE.sub(" ", name)
    return _PART_DATE.sub(" ", name) if parts_too else name


def _norm(text: str) -> str:
    return _AR_MARKS.sub("", (text or "").lower()).translate(_AR_LETTERS)


def _fold_name(text: str) -> str:
    return _NAME_SEPARATORS.sub(" ", _norm(text)).strip()


def _unrecognised() -> Dict[str, Any]:
    return {
        "name": "unrecognised",
        "score": 0,
        "matched_on": [],
        "expected_fields": [],
        "needs_user_confirmation": True,
    }


def _belongs_to(narrower: List[str], wider: List[str], name: str) -> bool:
    """True when a wider kind's word in a file name only says what a narrower
    kind's document is: directly beside its number ("NCR-012 Report", "Report
    NCR 12"), or directly after it at the head of the name ("NCR Report 22").
    Anywhere else the name states two kinds ("Monthly report NCR status")."""
    stem = _fold_name(name)
    one, other = ("(?:" + "|".join(re.escape(_fold_name(w)) for w in words) + ")" for words in (narrower, wider))
    return re.search(rf"^(?:\d+ )*{one} {other}s?(?![{_WORD_CHARS}])|(?<![{_WORD_CHARS}])(?:{one} ?\d+[a-z]? {other}s?"
                     rf"(?![{_WORD_CHARS}])|{other} {one} ?\d)", stem) is not None


def _scored(name: str, ext: str, content: str, second: bool = False) -> List[Dict[str, Any]]:
    """Each kind with what it scores on a file name, an extension and a folded
    content sample. ``second`` is the second reading of
    a name: the kinds' words in the plural and the short names of
    ``filename_second``, which state a kind once however many are found."""
    fn = _norm(name)
    stem = _fold_name(name)
    prefixes = _ar_prefixes()
    rows: List[Dict[str, Any]] = []
    for t in list_types():
        m = t.get("match", {}) or {}
        ext_score = content_score = 0
        # Word-boundary match, not substring: "spec" must not fire inside
        # "Inspection" (a live Work Inspection Request classified as a
        # specification because of exactly that). File names use hyphens,
        # underscores and parentheses, so those count as separators, and
        # a multi-word keyword matches across any of them.
        # Arabic words are matched the same way (see ``_has_word``).
        words = (m.get("filename", []) or []) + ((m.get("filename_second", []) or []) if second else [])
        matched = [f"filename:{kw}" for kw in words
                   if _has_word(_norm(kw), fn, prefixes, second) or _has_word(_fold_name(kw), stem, prefixes, second)]
        if second:
            matched = matched[:1]
        name_score = 2 * len(matched)
        if ext and ext in [e.lower() for e in (m.get("extensions", []) or [])]:
            ext_score = 3
            matched.append(f"ext:{ext}")
        for kw in m.get("content", []) or []:
            # Content words are whole words too, in either script.
            if _has_word(_norm(kw), content, prefixes):
                content_score += 1
                matched.append(f"content:{kw}")
        rows.append({"type": t, "score": name_score + ext_score + content_score, "matched": matched,
                     "name_score": name_score, "ext_score": ext_score})
    return rows


def classify(filename: str = "", content_sample: str = "") -> Dict[str, Any]:
    """Classify a document by filename + content keywords.

    Scoring: extension +3, filename keyword +2, content keyword +1. A document
    that matches nothing is `unrecognised` with `needs_user_confirmation: True`
    — never a silent default.

    When neither the name nor the extension matches any type, content alone
    decides only if one type has at least ``CONTENT_ONLY_MIN_HITS`` distinct
    content keywords and no other type scores as high. A tie between kinds is
    left `unrecognised`: the table's order is not a precedence among kinds.

    The same holds on every path: when two kinds share the top score (by
    name, extension, content or any mix), the document is `unrecognised`
    rather than given to whichever kind the table lists first. A kind whose
    entry says it ``is_a`` wider kind is not tied by that kind's own word where
    the word belongs to it: an "NCR report" is an NCR.

    A plural states a kind only when nothing else does: "Drawings.pdf" is a
    drawing, "BOQ details.pdf" a bill and "Monthly report - NCRs" a report.
    """
    ext = os.path.splitext(_norm(filename))[1]
    content = _norm(content_sample)
    named = os.path.splitext(filename or "")[0] if ext else (filename or "")
    # The extension is a word of the name too ("dwg", "ifc"); no date is read in it.
    rows = _scored(_without_dates(named) + ext, ext, content)
    if sum(1 for r in rows if r["name_score"]) > 1:
        # The name states more than one kind; a month in it is not one of them.
        rows = _scored(_without_dates(named, parts_too=True) + ext, ext, content)
    verdict = _decided(rows, named)
    if verdict["needs_user_confirmation"] and not any(r["name_score"] for r in rows):
        verdict = _decided(_scored(_without_dates(named) + ext, ext, content, second=True), named)
    return verdict


def _decided(rows: List[Dict[str, Any]], named: str) -> Dict[str, Any]:
    """The kind the scores give, or `unrecognised`."""
    by_name = {r["type"]["name"]: r for r in rows}
    for r in rows:
        wider = by_name.get(r["type"].get("is_a"))
        if not wider or not wider["name_score"] or not r["name_score"]:
            continue
        own, its = (x["type"]["match"]["filename"] for x in (r, wider))
        if wider["name_score"] <= r["name_score"] and _belongs_to(own, its, named):
            wider["score"] = 0

    scores = [r["score"] for r in rows]
    best_score = max(scores, default=0)
    best = next((r for r in rows if r["score"] == best_score and best_score), {"type": {}, "matched": []})
    best_type, best_matched = best["type"], best["matched"]
    name_matched_any = any(r["name_score"] or r["ext_score"] for r in rows)

    # A tie at the top between kinds is unrecognised on every path: no kind
    # wins by its place in the table.
    if scores.count(best_score) > 1:
        return _unrecognised()
    # No name or extension matched, so the score is content hits alone: it
    # decides only with enough distinct evidence for one kind. A document
    # that matched nothing (score 0) fails the bar here too, since the bar
    # is at least 1; any name match scores >= 2.
    if not name_matched_any and best_score < CONTENT_ONLY_MIN_HITS:
        return _unrecognised()
    return {
        "name": best_type["name"],
        "score": best_score,
        "matched_on": best_matched,
        "expected_fields": best_type.get("expected_fields", []),
        "needs_user_confirmation": False,
    }
