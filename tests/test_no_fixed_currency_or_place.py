"""A standing check: app/ code names no currency list, default currency or place.

The platform belongs to no country, project or currency. What app/core/currencies.py
holds is the one table; anything else found here fails unless the baseline lists it
with the reason it stays. The baseline may only shrink.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from app.core.currencies import CODES

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "data" / "currency_place_baseline.json"
TABLE = "app/core/currencies.py"
#: Entries in the baseline when the check was written. Lower it as entries go.
CEILING = 4

#: The RAG retrieval reader and the drawing-indexing classifier the owner left
#: out of the one-currency sweep (15 Dec 2026: "Leave the RAG out of the
#: sweep"). They keep their own currency lists on purpose, so this check does
#: not scan them; every other file under app/ is still swept. A subsystem
#: scope the owner set, not a per-name rescue.
RAG_OUT = ("app/core/rag/", "app/core/drawing_chunk_classifier.py")


def in_rag_out(name: str) -> bool:
    """True for a path the RAG-out scope covers: a listed file, or anything
    under a listed directory prefix."""
    return any(name == p or name.startswith(p) for p in RAG_OUT)

_PLACES = re.compile(
    r"\b(Saudi|KSA|Riyadh|Jeddah|UAE|Emirates|Dubai|Abu Dhabi|Gulf|GCC|Qatar|Doha|Oman|Kuwait|Bahrain|"
    r"Egypt|Jordan|Iraq|India|Pakistan|China|Japan|Korea|Singapore|Malaysia|Australia|New Zealand|Canada|"
    r"United States|United Kingdom|USA|UK|England|London|Europe|Germany|France|Spain|Italy|Turkey|"
    r"South Africa|Nigeria|Kenya|Brazil|Mexico|Saudi Building Code|Civil Defen[cs]e|ZATCA|Muqawil)\b")
_JOINED = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])")


def _is_code(node) -> bool:
    return isinstance(node, ast.Constant) and node.value in CODES


def findings(source: str) -> list[tuple[str, str]]:
    """``(kind, text)`` for each breach in one module's code."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            head = node.body[0] if node.body else None
            if isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant):
                docstrings.add(id(head.value))
    found: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        defaults: list = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            defaults = node.args.defaults + node.args.kw_defaults
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            defaults = [node.value]
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            defaults = node.values[1:]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            defaults = node.args[1:]
        found += [("default", d.value) for d in defaults if d is not None and _is_code(d)]
        if isinstance(node, ast.Dict):
            found += [("default", v.value) for k, v in zip(node.keys, node.values)
                      if _is_code(v) and isinstance(k, ast.Constant) and k.value in ("currency", "unit")]
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and sum(map(_is_code, node.elts)) >= 3:
            found.append(("list", ",".join(e.value for e in node.elts if _is_code(e))))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            codes = [c for c in _JOINED.findall(node.value) if c in CODES]
            if len(codes) >= 3 and re.search(r"[A-Z]{3}(?:\||[\"'], ?[\"'])[A-Z]{3}", node.value):
                found.append(("list", ",".join(codes)))
            found += [("place", m.group(0)) for m in _PLACES.finditer(node.value)]
    return found


def scan() -> Counter:
    seen: Counter = Counter()
    for path in sorted((ROOT / "app").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name == TABLE or in_rag_out(name):
            continue
        for kind, text in findings(path.read_text(encoding="utf-8-sig")):
            seen[(name, kind, text)] += 1
    return seen


def _baseline() -> list[dict]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_app_holds_only_what_the_baseline_lists():
    listed = Counter({(e["file"], e["kind"], e["text"]): e["count"] for e in _baseline()})
    new = scan() - listed
    assert not new, f"new fixed currency or place in app/ code: {sorted(new.items())}"
    gone = listed - scan()
    assert not gone, f"no longer in the code, take it out of the baseline: {sorted(gone.items())}"


def test_the_baseline_only_shrinks_and_says_why():
    entries = _baseline()
    assert len(entries) <= CEILING
    assert all(e["why"].strip() for e in entries)


def test_the_rag_paths_are_left_out_of_the_sweep():
    # The owner left the RAG out of the one-currency sweep (15 Dec), so the RAG
    # reader and the drawing-indexing classifier keep their own currency lists;
    # this check does not scan them. Non-RAG app code is still swept.
    assert in_rag_out("app/core/rag/retriever.py")
    assert in_rag_out("app/core/drawing_chunk_classifier.py")
    assert not in_rag_out("app/core/currencies.py")
    assert not in_rag_out("app/lib/construction_catalog.py")
    scanned = {name for (name, _kind, _text) in scan()}
    assert not any(in_rag_out(n) for n in scanned)


@pytest.mark.parametrize("source, kind", [
    ('X = r"(?:SAR|USD|AED)"', "list"),
    ('X = ("TWD", "MXN", "EGP")', "list"),
    ('def f(currency="TWD"): return currency', "default"),
    ('x = d.get("currency", "EGP")', "default"),
    ('x = currency or "OMR"', "default"),
    ('print("rates for Dubai")', "place"),
    ('NOTE = "Qatar rate card"', "place"),
])
def test_each_kind_of_breach_is_seen(source, kind):
    assert kind in {k for k, _ in findings(source)}


@pytest.mark.parametrize("source", [
    '"""Written for Dubai in SAR."""',
    'x = d.get("currency") or ""  # not SAR',
    'def f(currency: str = ""): return currency',
])
def test_comments_docstrings_and_blank_defaults_pass(source):
    assert findings(source) == []
