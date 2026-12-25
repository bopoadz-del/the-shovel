"""Source is read by name: what a file defines, who names it, what is kept."""
from __future__ import annotations

import pytest

from scripts.affected_tests_code import Code, dotted_of, read_module, read_tree

A = "LIMIT = 3\n\n\nclass Store:\n    size = 1\n\n    def fetch(self):\n        return self.size\n\n\ndef make():\n    return Store()\n"
FILES = {
    "app/a.py": A,
    "app/pkg/__init__.py": "from app.a import LIMIT\nfrom app.a import *\n",
    "app/b.py": "from app.pkg import LIMIT as TOP, make\n\n\ndef over(n):\n    return n > TOP\n\n\ndef get():\n    return make().fetch()\n",
    "app/c.py": "from app import a\n\nDOUBLE = a.LIMIT * 2\n\n\ndef note(s: a.Store):\n    return DOUBLE\n",
    "app/pkg/d.py": "from ..a import make\n\n\ndef again():\n    return make()\n",
}


@pytest.fixture(scope="module")
def code():
    return Code(read_module(p, s) for p, s in FILES.items())


@pytest.mark.parametrize("target, users", [
    (("app/a.py", "LIMIT"), {("app/b.py", "over"), ("app/c.py", "DOUBLE")}),
    (("app/a.py", "make"), {("app/b.py", "get"), ("app/pkg/d.py", "again")}),
    (("app/a.py", "Store.fetch"), {("app/b.py", "get")}),
    (("app/a.py", "Store.size"), {("app/a.py", "Store.fetch")}),
    (("app/c.py", "DOUBLE"), {("app/c.py", "note")}),
])
def test_a_name_is_followed_through_imports_to_its_users(code, target, users):
    found = set()
    for path, owner in code.users_of(target):
        names = code.modules[path].stmts[owner].binds if isinstance(owner, int) else {owner}
        if target[1] not in names:
            found |= {(path, n) for n in names}
    assert found == users


@pytest.mark.parametrize("start, importers, imported", [
    ("app/a.py", {"app/a.py", "app/pkg/__init__.py", "app/b.py", "app/c.py", "app/pkg/d.py"}, {"app/a.py"}),
    ("app/b.py", {"app/b.py"}, {"app/b.py", "app/pkg/__init__.py", "app/a.py"}),
])
def test_imports_are_followed_at_any_depth(code, start, importers, imported):
    assert code.importers([start]) == importers
    assert code.imported_by(p for p in [start]) == imported


@pytest.mark.parametrize("source, cached, stores", [
    ("import functools\n\n@functools.lru_cache(maxsize=1)\ndef f():\n    return 1\n", True, set()),
    ("K = None\n\ndef f():\n    global K\n    K = 1\n", False, {"K"}),
    ("K = {}\n\ndef f():\n    K.setdefault('a', 1)\n", False, {"K"}),
    ("K = {}\n\ndef f():\n    K = {}\n    K['a'] = 1\n", False, set()),
    ("def f(rows):\n    rows.append(1)\n", False, set()),
])
def test_what_a_function_keeps_between_calls(source, cached, stores):
    d = read_module("app/m.py", source).defs["f"]
    assert (d.cached, d.stores) == (cached, stores)


@pytest.mark.parametrize("path, dotted", [("app/a.py", "app.a"), ("app/pkg/__init__.py", "app.pkg")])
def test_a_path_as_a_module_name(path, dotted):
    assert dotted_of(path) == dotted


@pytest.mark.parametrize("text, target", [
    ("app.a.Store.size", ("app/a.py", "Store.size")), ("app.a", ("app/a.py", "")),
    ("app.pkg.make", ("app/a.py", "make")), ("app.a.absent", None), ("json.loads", None),
])
def test_a_dotted_name_finds_its_definition(code, text, target):
    assert code.dotted(text) == target


@pytest.mark.parametrize("bad, said", [(b"def (:\n", "SyntaxError"), (b"\xff\xfe", "UnicodeDecodeError")])
def test_a_file_that_cannot_be_read_is_named(tmp_path, capsys, bad, said):
    (tmp_path / "good.py").write_text("X = 1\n")
    (tmp_path / "bad.py").write_bytes(bad)
    assert set(read_tree(tmp_path, ["good.py", "bad.py", "gone.py", "note.txt"]).modules) == {"good.py"}
    assert f"bad.py: {said}" in capsys.readouterr().out
