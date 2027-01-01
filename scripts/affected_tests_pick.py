"""Picks the test files a pull request's change can reach.

    python -m scripts.affected_tests_pick pick --base origin/main --map map.json --out DIR
    python -m scripts.affected_tests_pick pick --all "a push to main" --out DIR
    python -m scripts.affected_tests_pick pick --by-import --base origin/some-work --map map.json --out DIR
    python -m scripts.affected_tests_pick check --plan DIR --records DIR --profile virgin
    python -m scripts.affected_tests_pick docs --base origin/main --map map.json
    python -m scripts.affected_tests_pick profiles --map map.json --of DIR
    python -m scripts.affected_tests_pick replay --index index.tsv --maps DIR --profiles map.json --out table.md

The map (``scripts/affected_tests_map.py``) says what each test file ran and
read when the whole suite last ran on main. The change is read as Python, not
as lines, so a comment or a moved line changes nothing. A test file is chosen
when one of these holds, and the reason is printed beside it:

1. it is new, it changed, or the map has never seen it;
2. it ran a function whose body changed, on the old side or the new one;
3. the change runs when the module is imported -- a signature, a decorator, a
   docstring, a constant, a class attribute, a registration -- and the test ran
   a function that names the changed thing, or names it itself. A name the
   changed thing is stored under is followed the same way;
4. the changed function's result is kept between calls (a cache, a module
   variable), so only the first test of a process was seen running it: the
   tests that ran whatever uses the kept value;
5. it opened a changed file, or listed the folder of a new or deleted one, or
   used a value kept from it;
6. it started another process that uses the changed file;
7. it names the changed file (a module of the app excepted: 2 to 5 know it).

It answers ALL when it cannot know: no map, a map whose commit is not in the
history or is far behind, a change to what every test stands on
(``EVERY_TEST``, a conftest, a fixture set up once for the run; not a new
migration that only adds, see ``only_adds``), or a change to
the app's code that no test is known to reach. A pull request whose change
reaches no test is told so in words.

Every chosen file runs in the production-like profile. It runs in the virgin
profile as well when the kit can change it, and on PostgreSQL when it uses the
database; ``profiles`` writes both facts into the map (see ``profile_facts``).
A test file the pull request adds or edits, one that changed on main after the
map was built and one the map says nothing of run in the virgin profile too, and
on PostgreSQL unless nothing they import, name or start can open the database.

A pull request into another branch than main is a part of a larger change, and
its branch has left the map behind. ``--by-import`` picks for it as
``scripts/before_push.py`` does before the push: the tests that import what
changed. All of them run in both profiles and on PostgreSQL. The whole suite
runs on the pull request that takes that branch into main.

Standard library only; it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import tokenize
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from scripts.affected_tests_code import (
    Code,
    Module,
    Stmt,
    Target,
    dotted_of,
    read_module,
    read_tree,
)
from scripts.before_push import tests_for

SCHEMA = 1
EVERY = "(every test)"
IMPORT = "(import)"
# What every test stands on: how tests are run, with which packages, on which
# schema, and this mechanism itself. Paths from the repository root.
EVERY_TEST = (
    ".coveragerc", ".github/actions/", ".github/workflows/affected-tests-map.yml",
    ".github/workflows/test.yml", ".python-version", "alembic.ini", "alembic/", "pyproject.toml",
    "pytest.ini", "requirements", "scripts/affected_tests_", "setup.cfg", "tox.ini",
)
MIGRATIONS = "alembic/versions/"
ADDS = {"create_table", "create_index", "add_column", "get_bind"}  # alembic operations that only add
SUITE = ("tests/", "--ignore=tests/browser")
NOT_IN_SUITE = "tests/browser/"
FAR_BEHIND = 25  # commits on main since the map was built
# The three suites of test.yml. The first runs every chosen file.
PROFILES = ("production-like", "virgin", "postgres")
# What tells the app and the tests which kit is loaded, and which database.
READS = {"virgin": ("CEREBRUM_VIRGIN", "CEREBRUM_DOMAIN_KITS"), "postgres": ("DATABASE_URL", "PYTEST_USE_POSTGRES")}
ENGINE = "create_engine"  # SQLAlchemy's; what calls it opens the database
ALONE = ("serial", "timing")  # marks of the tests that have a step of their own
DOCUMENT = re.compile(r"^(docs|FLEET_OPS)/|\.md$")
SQLITE, POSTGRES = 3, 4  # the most shards of a SQLite profile, and of PostgreSQL
WORKERS = 4  # pytest-xdist workers on a hosted runner
SETUP_SECONDS = 90.0  # what a test job costs before its first test
SHARD_SECONDS = 240.0  # a shard's setup costs about 90 s, so split no finer
UNKNOWN_SECONDS = 5.0


def only_adds(path: str, status: str, new: str | None) -> bool:
    """Whether a file is a new migration that only adds to the schema: tables,
    plain indexes, unique ones on its own tables, and columns a row can be
    written without. No test stands on what was not there. The ones that use
    it are reached through the code that does, and every PostgreSQL job runs
    the migration before its first test. Whatever is not plainly one of these
    (SQL of its own, a change, a removal) is not."""
    if status != "A" or not path.startswith(MIGRATIONS):
        return False
    try:
        tree = ast.parse(new or "")
    except SyntaxError as exc:
        raise CannotKnow(f"{path} cannot be read as Python: {exc.msg}") from exc
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "downgrade")]
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if any(n != "alembic" and n.partition(".")[0] not in ("sqlalchemy", "__future__") for n in names):
                return False
            if any(a.asname for a in node.names if "alembic" in (a.name, *names)):
                return False
    of_op = {id(n.value): n.attr for n in nodes if isinstance(n, ast.Attribute)}
    if any(isinstance(n, ast.Name) and n.id == "op" and of_op.get(id(n)) not in ADDS for n in nodes):
        return False
    if any(isinstance(n, ast.Name) and n.id == "downgrade" for n in nodes) or not _only_looks(nodes):
        return False
    calls = [(n.func.attr, n) for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "op"]
    if not any(name != "get_bind" for name, _ in calls):
        return False
    made = {ast.dump(c.args[0]) for name, c in calls if name == "create_table" and c.args}
    return all(_adds_safely(name, call, made) for name, call in calls)


RUNS_SQL = {"execute", "executemany", "exec_driver_sql", "scalar", "scalars", "connection", "cursor"}


def _only_looks(nodes: Sequence[ast.AST]) -> bool:
    """Whether the connection is asked only what is there: it goes to
    ``inspect`` and nowhere else, and nothing by another road runs SQL."""
    if any(isinstance(n, ast.Attribute) and n.attr in RUNS_SQL for n in nodes):
        return False
    looked = {id(a) for n in nodes if isinstance(n, ast.Call) and ast.unparse(n.func).rpartition(".")[2] == "inspect" for a in n.args}
    binds = {id(n) for n in nodes if isinstance(n, ast.Call) and ast.unparse(n.func) == "op.get_bind"}
    held = [n for n in nodes if isinstance(n, ast.Assign) and id(n.value) in binds]
    names = {t.id for n in held for t in n.targets if isinstance(t, ast.Name)}
    return binds <= looked | {id(n.value) for n in held} and all(
        id(n) in looked for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names)


def _adds_safely(name: str, call: ast.Call, made: set[str]) -> bool:
    """One operation of ``only_adds``. ``made``: the tables the migration makes."""
    if name == "create_index":
        plain = all(k.arg != "unique" or (isinstance(k.value, ast.Constant) and k.value.value is False)
                    for k in call.keywords) and all(k.arg for k in call.keywords)
        return plain or (len(call.args) > 1 and ast.dump(call.args[1]) in made)
    if name != "add_column":
        return True
    column = call.args[1] if len(call.args) > 1 else None
    if not isinstance(column, ast.Call) or not all(k.arg for k in column.keywords):
        return False
    given = {k.arg: k.value for k in column.keywords}
    bound = given.keys() & {"unique", "primary_key"} or any(
        isinstance(a, ast.Starred) or (isinstance(a, ast.Call) and "Constraint" in ast.unparse(a.func)) for a in column.args)
    may_be_empty = "nullable" not in given or (isinstance(given["nullable"], ast.Constant) and given["nullable"].value is True)
    default = given.get("server_default")
    filled = default is not None and not (isinstance(default, ast.Constant) and default.value is None)
    return not bound and (may_be_empty or filled)


class CannotKnow(Exception):
    """The honest answer is the whole suite; the message says why."""


@dataclass
class Change:
    path: str
    status: str  # A, M or D
    old: str | None = None
    new: str | None = None


@dataclass
class Edits:
    """What a change to one Python file changes, by name."""

    bodies: set[str] = field(default_factory=set)
    at_import: set[str] = field(default_factory=set)
    called: set[str] = field(default_factory=set)  # named by a changed statement
    unnamed: bool = False  # an import-time statement that binds nothing

    def __bool__(self) -> bool:
        return bool(self.bodies or self.at_import or self.unnamed)


def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if done.returncode != 0:
        raise CannotKnow(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return done.stdout.decode("utf-8", "replace")


def changes(root: Path, base: str, head: str) -> list[Change]:
    words = git(root, "diff", "--name-status", "--no-renames", "-z", base, head).split("\0")
    found = []
    for status, path in zip(words[::2], words[1::2], strict=False):
        change = Change(path, status[0])
        if path.endswith(".py"):
            change.old = git(root, "show", f"{base}:{path}") if change.status != "A" else None
            change.new = git(root, "show", f"{head}:{path}") if change.status != "D" else None
        found.append(change)
    return found


def edits(change: Change) -> Edits:
    """Compare the two sides as Python. A side that does not parse is a
    question this script cannot answer."""
    sides: list[Module] = []
    for text in (change.old, change.new):
        try:
            sides.append(read_module(change.path, text or ""))
        except SyntaxError as exc:
            raise CannotKnow(f"{change.path} cannot be read as Python: {exc.msg}") from exc
    old, new = sides
    out = Edits()
    for name in {*old.defs, *new.defs}:
        a, b = old.defs.get(name), new.defs.get(name)
        if a is None or b is None or a.body != b.body:
            out.bodies.add(name)
        if a is None or b is None or a.interface != b.interface:
            out.at_import.add(name)
            for side in (a, b):
                out.called |= side.interface_refs if side else set()
    out.at_import |= {n for n in old.aliases.keys() & new.aliases.keys() if old.aliases[n] != new.aliases[n]}
    out.unnamed = _imported_for_effect(old, new)
    before = {(tuple(sorted(s.binds)), s.text): s for s in old.stmts if s.text and not s.is_import}
    after = {(tuple(sorted(s.binds)), s.text): s for s in new.stmts if s.text and not s.is_import}
    for key in before.keys() ^ after.keys():
        stmt = before.get(key) or after[key]
        out.at_import |= stmt.binds
        out.called |= stmt.refs
        out.unnamed = out.unnamed or not stmt.binds
    return out


def _imported_for_effect(old: Module, new: Module) -> bool:
    """An import that came or went and that its module never names again: it is
    there for what importing it does. Any other import shows in its users."""
    if set(old.stars) != set(new.stars):
        return True
    for side, other in ((old, new), (new, old)):
        used = {r.partition(".")[0] for d in side.defs.values() for r in d.refs | d.interface_refs}
        used |= {r.partition(".")[0] for s in side.stmts for r in s.refs}
        if any(name not in used for name in side.aliases.keys() - other.aliases.keys()):
            return True
    return False


def is_test(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (path.startswith("tests/") and not path.startswith(NOT_IN_SUITE)
            and name.startswith("test_") and name.endswith(".py"))


class Picker:
    def __init__(self, root: Path, made: dict, files: Iterable[str], base_files: Iterable[str]) -> None:
        self.root, self.map = root, made
        self.files = set(files)
        self.base_folders = {p.rpartition("/")[0] for p in base_files} | {""}
        for folder in list(self.base_folders):
            while folder:
                folder = folder.rpartition("/")[0]
                self.base_folders.add(folder)
        self.test_files = sorted(p for p in self.files if is_test(p))
        self.why: dict[str, list[str]] = {}
        self.notes: list[str] = []
        self.code: Code = read_tree(root, sorted(p for p in self.files if not is_test(p)))
        self._text: dict[str, str] = {}
        self.unlike_the_map: set[str] = set()  # test files the map's facts no longer describe
        self._followed: set[Target] = set()
        self._used: set[Target] = set()
        self._file_users: dict[str, set[str]] = {}
        self._processes: dict[tuple[str, ...], set[str]] = {}
        self._openers: Naming | None = None

    # -- the map ---------------------------------------------------------------
    def names(self, number: int | None) -> set[str]:
        if number is None:
            return set()
        return {self.map["tests"][i] for i in self.map["sets"][number]}

    def ran(self, path: str, function: str) -> set[str]:
        return self.names(self.map["functions"].get(path, {}).get(function))

    def ran_any(self, path: str) -> set[str]:
        return set().union(*(self.names(n) for n in self.map["functions"].get(path, {}).values()), set())

    # -- choosing --------------------------------------------------------------
    def choose(self, tests: Iterable[str], reason: str) -> int:
        tests = set(tests)
        if EVERY in tests:
            raise CannotKnow(f"{reason}: it runs in the setup every test shares")
        chosen = [t for t in sorted(tests) if t in self.files and is_test(t)]
        for test in chosen:
            reasons = self.why.setdefault(test, [])
            if reason not in reasons:
                reasons.append(reason)
        return len(chosen)

    def text(self, test: str) -> str:
        if test not in self._text:
            self._text[test] = (self.root / test).read_text(encoding="utf-8", errors="replace")
        return self._text[test]

    # -- following a name through the code -------------------------------------
    def follow(self, targets: Iterable[Target], reason: str) -> int:
        """Choose the tests that ran a user of one of ``targets``, and go on
        from every name that keeps what a user made of it."""
        todo = [t for t in targets if t not in self._followed]
        count = 0
        while todo:
            target = todo.pop()
            if target in self._followed:
                continue
            self._followed.add(target)
            for path, owner in self.code.users_of(target):
                if (path, owner) == target:
                    continue
                if not path.startswith("app/"):
                    count += self.choose(self.users_of_file(path), reason)
                    continue
                if isinstance(owner, int):
                    todo.extend(self.code.stored_by(path, owner))
                else:
                    count += self.choose(self.ran(path, owner), reason)
                    todo.extend(self.keepers(path, owner))
        return count

    def keepers(self, path: str, function: str) -> set[Target]:
        """The names under which a result of ``function`` outlives the call.

        A caller that keeps what it got shields ``function`` from later tests.
        Callers are followed upward only while every test that ran the caller
        ran the function as well: only then does the caller always use it."""
        found: set[Target] = set()
        todo = [(path, function)]
        while todo:
            one = todo.pop()
            if one in self._used:
                continue
            self._used.add(one)
            module = self.code.modules.get(one[0])
            d = module.defs.get(one[1]) if module else None
            if d is not None:
                found |= {(one[0], v) for v in d.stores}
                if d.cached:
                    found.add(one)
            mine = self.ran(*one)
            at_import = IMPORT in mine
            for user_path, owner in self.code.users_of(one):
                if isinstance(owner, int):
                    stmt = self.code.modules[user_path].stmts[owner]
                    if at_import and stmt.text:  # it did run then; and no def's decorator
                        found |= self.code.stored_by(user_path, owner)
                    continue
                theirs = self.ran(user_path, owner) - {IMPORT}
                if theirs and theirs <= mine:
                    todo.append((user_path, owner))
        return found

    # -- the rules ---------------------------------------------------------------
    def python(self, change: Change) -> None:
        found = edits(change)
        path = change.path
        for name in sorted(found.bodies):
            reached = self.choose(self.ran(path, name), f"ran {path}::{name}")
            kept = self.keepers(path, name)
            reached += self.follow(kept, f"uses a value kept from {path}::{name}")
            if not reached and name in (self.code.modules[path].defs if path in self.code.modules else {}):
                self.notes.append(f"no test in the map runs {path}::{name}")
        module = self.code.modules.get(path)
        targets = {(path, n) for n in found.at_import}
        if module is not None:
            targets |= self.code.registers(module, found.called)
        if targets:
            reason = f"uses what changed at import in {path}"
            reached = self.follow(targets, reason)
            reached += self.choose(self.tests_naming(targets), f"names what changed at import in {path}")
            if not reached and not found.bodies:
                found.unnamed = True
        if found.unnamed:
            self.choose(self.ran_any(path), f"ran something in {path}, which changed at import")

    def tests_naming(self, targets: set[Target]) -> set[str]:
        """Test files that name one of ``targets`` themselves (an import, an
        attribute, or its dotted path as text for a monkeypatch)."""
        last = {t[1].rpartition(".")[2] for t in targets if t[1]}
        if not last:
            return set()
        word = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, last))) + r")\b")
        found = set()
        for test in self.test_files:
            if not word.search(self.text(test)):
                continue
            try:
                module = read_module(test, self.text(test))
            except SyntaxError:
                found.add(test)
                continue
            refs = set().union(*(d.refs | d.interface_refs for d in module.defs.values()),
                               *(s.refs for s in module.stmts), module.aliases.values())
            for ref in refs:
                if ref.rpartition(".")[2] in last and self._names(module, ref, targets):
                    found.add(test)
                    break
        return found

    def _names(self, module: Module, ref: str, targets: set[Target]) -> bool:
        direct = self.code.dotted(ref)
        if direct in targets:
            return True
        head, _, rest = ref.partition(".")
        base = module.aliases.get(head)
        hit = self.code.dotted(f"{base}.{rest}" if rest else base) if base else None
        return hit in targets

    def data(self, change: Change) -> None:
        path = change.path
        page = self.map["read"].get(path)
        if page:
            self.choose(self.names(page["by"]), f"opened {path}")
            self.follow(self._kept(page), f"uses a value kept from {path}")
        if change.status in "AD":
            folder = path.rpartition("/")[0]
            while folder not in self.base_folders:
                folder = folder.rpartition("/")[0]
            page = self.map["listed"].get(folder or ".")
            if page:
                self.choose(self.names(page["by"]), f"listed the folder {folder or '.'}")
                self.follow(self._kept(page), f"uses a value kept from the list of {folder or '.'}")

    def _kept(self, page: dict) -> set[Target]:
        found: set[Target] = set()
        for text in page["kept"]:
            path, _, name = text.partition("::")
            module = self.code.modules.get(path)
            d = module.defs.get(name) if module else None
            if d is None:
                found.add((path, name))
            else:
                found |= {(path, v) for v in d.stores} | ({(path, name)} if d.cached else set())
        return found

    def users_of_file(self, path: str) -> set[str]:
        """Tests that use a Python file outside the app: they loaded it, or
        import it or a file that does. A conftest stands for its folder."""
        if path not in self._file_users:
            self._file_users[path] = self._find_users_of_file(path)
        return self._file_users[path]

    def _find_users_of_file(self, path: str) -> set[str]:
        users = {p for p in self.code.importers([path]) if not p.startswith("app/")} | {path}
        found: set[str] = set()
        for user in users:
            folder, _, name = user.rpartition("/")
            if name == "conftest.py":
                found.update(t for t in self.test_files if t.startswith(folder + "/"))
            found |= self.names(self.map["loaded"].get(user)) - {EVERY}
        words = {dotted_of(u).rpartition(".")[2] for u in users}
        word = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, words))) + r")\b")
        dotted = {dotted_of(u) for u in users}
        for test in self.test_files:
            if test not in found and word.search(self.text(test)):
                try:
                    named = read_module(test, self.text(test))
                except SyntaxError:
                    found.add(test)
                    continue
                full = {*named.aliases.values(), *named.stars}
                if any(d in full or any(f.startswith(d + ".") for f in full) for d in dotted):
                    found.add(test)
        return found

    def processes(self, change: Change) -> None:
        for test, named in self.map["started"].items():
            listed = "." in named and change.status in "AD"
            if listed or change.path in self._process_files(tuple(named)):
                self.choose([test], f"started a process that uses {change.path}")

    def _process_files(self, named: tuple[str, ...]) -> set[str]:
        if named not in self._processes:
            self._processes[named] = self.code.imported_by(n for n in named if n != ".")
        return self._processes[named]

    def mentions(self, change: Change) -> None:
        """A test can depend on a file it only asks the existence of, which is
        not recorded. A module of the app is left out: what uses it is known,
        and prose names it often."""
        name = change.path.rsplit("/", 1)[-1]
        if name in ("__init__.py", "conftest.py") or (change.path.startswith("app/") and name.endswith(".py")):
            return
        word = re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])")
        self.choose((t for t in self.test_files if word.search(self.text(t))), f"names {change.path}")

    def pick(self, change: Change) -> None:
        path = change.path
        if path.startswith(EVERY_TEST) and not only_adds(path, change.status, change.new):
            raise CannotKnow(f"{path} changed: every test stands on it")
        if is_test(path):
            if change.status != "D":
                self.choose([path], "changed or new in this pull request")
                self.unlike_the_map.add(path)
            self.data(change)
            return
        if path.startswith(NOT_IN_SUITE):
            return
        if path.endswith(".py"):
            if not edits(change):
                self.data(change)  # a scan of the source still reads it
                return
            if path.startswith("app/"):
                self.python(change)
            else:
                users = self.users_of_file(path)
                if self.test_files and users >= set(self.test_files):
                    raise CannotKnow(f"{path} changed: every test stands on it")
                self.choose(users, f"uses {path}")
        self.data(change)
        self.processes(change)
        self.mentions(change)

    def since_the_map(self, behind: Sequence[Change], mine: Sequence[Change]) -> None:
        """Main moved after the map was built. The tests that changed there may
        reach more than the map says, and so may the functions that changed
        there and now name something this pull request changes."""
        moved = {c.path for c in behind if is_test(c.path) and c.status != "D"}
        self.choose(moved, "changed on main after the map was built")
        self.unlike_the_map |= moved
        touched: set[Target] = set()
        for change in mine:
            if change.path.endswith(".py") and not is_test(change.path):
                found = edits(change)
                touched |= {(change.path, n) for n in found.bodies | found.at_import}
        users = {u for t in touched for u in self.code.users_of(t)}
        for change in behind:
            if change.path.startswith("app/") and change.path.endswith(".py"):
                for name in edits(change).bodies:
                    if (change.path, name) in users:
                        self.choose(self.ran(change.path, name),
                                    f"ran {change.path}::{name}, which changed on main after the map was built")


    def also_in(self, profile: str, mine: Sequence[Change], behind: Sequence[Change] = ()) -> dict[str, str]:
        """Of the chosen tests, those that run in ``profile`` too, and why."""
        facts = self.map.get("profiles")
        if not facts:
            return dict.fromkeys(self.why, "the map does not say which profiles change a test")
        found: dict[str, str] = {}
        reach = Reach(self.root, self.code, profile)
        for change in (*behind, *mine):
            tests, why = self.moved(change, reach)
            if tests is None:
                return dict.fromkeys(self.why, why)
            found.update(dict.fromkeys(sorted(tests & self.why.keys()), why))
        words = Naming(self.root, self.code, READS[profile])
        for test in self.why.keys() - found.keys():
            unknown = test in self.unlike_the_map or test not in facts["known"]
            if profile == "postgres" and unknown and test not in facts[profile] and not self.can_open_database(test, facts):
                continue
            if test in self.unlike_the_map:
                found[test] = "it changed after the map was built"
            elif test not in facts["known"]:
                found[test] = "the map does not know it"
            elif test in facts[profile]:
                found[test] = facts[profile][test]
            elif words.said_by(test, self.text(test)):
                found[test] = "it names what tells the profiles apart"
        return found

    def moved(self, change: Change, reach: Reach) -> tuple[set[str] | None, str]:
        """The tests to which ``change`` can give a new dependence on the
        profile, and why; None when it can be any of the chosen ones. What the
        map saw says nothing of code that did not run yet: a function that now
        names something that can end at the kit or the database, at any depth,
        or that is changed and asks for it itself."""
        path = change.path
        if not path.endswith(".py") or is_test(path) or change.new is None or path.startswith(NOT_IN_SUITE):
            return set(), ""
        found = edits(change)
        old, new = read_module(path, change.old or ""), read_module(path, change.new)
        tests: set[str] = set()
        why = f"{path} changed where it reaches the {reach.what}"
        for name in found.bodies | found.at_import:
            d, was = new.defs.get(name), old.defs.get(name)
            if d is None:
                continue
            refs = d.refs | d.interface_refs
            before = was.refs | was.interface_refs if was else set()
            if not ((path, name) in reach.asks or reach.hits(new, refs, reach.near) or reach.hits(new, refs - before, reach.far)):
                continue
            if d.cached or d.stores:  # what it keeps reaches tests that never ran it
                return None, why
            if not path.startswith("app/"):
                tests |= self.users_of_file(path)
            elif name in found.at_import and was:  # its decorator or a default runs at import
                return None, why
            else:
                tests |= self.ran(path, name)
        before_text = {stmt.text for stmt in old.stmts}
        for stmt in new.stmts:
            if stmt.text and not stmt.is_import and stmt.text not in before_text and (
                    reach.said(change.new, stmt) or reach.hits(new, stmt.refs, reach.far)):
                return None, why
        if set(new.stars) - set(old.stars):
            return None, why
        return tests, why

    def can_open_database(self, test: str, facts: dict) -> bool:
        """Whether a test file of which the map says nothing now can reach the
        database: by an import, by a path or a module it names, or by a helper
        of the tests that does. Said of the text alone, so it errs on yes."""
        if self._openers is None:
            opens = self.code.importers([r for r in facts["readers"]["postgres"] if r in self.code.modules])
            words = (*READS["postgres"], ENGINE, "import_module", "__import__", "exec_module")
            self._openers = Naming(self.root, self.code, words, opens)
        text = self.text(test).lstrip("\ufeff")
        try:
            module = read_module(test, text)
        except SyntaxError:
            return True
        app = {o for o in self._openers.opens if not o.startswith("tests/")}
        return bool(self.code.files_named(module) & app or self._openers.says(test, text, module)
                    or any(p in text or dotted_of(p) in text for p in app))


def _any_of(words: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, words))) + r")\b")


class Naming:
    """Which files say one of ``words``, or ask for something a helper of the
    tests makes from one of them (a marker, a predicate, a fixture), at any
    depth. A helper's name counts where that helper is imported; a conftest's
    name in its folder and below. With ``opens``, a helper that uses a module
    of ``opens`` counts as well."""

    def __init__(self, root: Path, code: Code, words: Sequence[str], opens: Iterable[str] = ()) -> None:
        self.code, self.word, self.opens = code, _any_of(words), set(opens)
        self.hot: dict[str, set[str]] = {}
        parts: list[tuple[str, set[str], str]] = []
        for path, module in code.modules.items():
            if not path.startswith("tests/") or path.startswith(NOT_IN_SUITE):
                continue
            source = (root / path).read_text(encoding="utf-8", errors="replace")
            lines = source.splitlines()
            for node in ast.parse(source).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                binds = {node.name} if hasattr(node, "name") else {
                    n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                # One that serves every test says nothing of any one of them.
                shared = any("autouse" in ast.dump(d) for d in getattr(node, "decorator_list", ()))
                if binds and not shared:
                    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
                    parts.append((path, binds, "\n".join(lines[first - 1:node.end_lineno])))
        grew = True
        while grew:
            grew = False
            for path, binds, text in parts:
                if not binds <= self.hot.get(path, set()) and self.says(path, text, code.modules[path]):
                    self.hot.setdefault(path, set()).update(binds)
                    grew = True
            for path, module in code.modules.items():
                if path.startswith("tests/"):  # a name taken over from another helper
                    more = {a for a in module.aliases if self._taken(module, a)} - self.hot.get(path, set())
                    if more:
                        self.hot.setdefault(path, set()).update(more)
                        grew = True

    def _taken(self, module: Module, alias: str) -> bool:
        """Whether ``alias`` of ``module`` is a helper's name that counts."""
        source, _, name = module.aliases[alias].rpartition(".")
        return name in self.hot.get(self.code.by_dotted.get(source, ""), ())

    def said_by(self, test: str, text: str) -> bool:
        """The same of a test file; one Python refuses is not known, so yes."""
        try:
            return self.says(test, text, read_module(test, text.lstrip("\ufeff")))
        except SyntaxError:
            return True

    def says(self, path: str, text: str, module: Module) -> bool:
        if self.word.search(text):
            return True
        seen = set(self.hot.get(path, ()))
        for alias, dotted in module.aliases.items():
            file = self.code.by_dotted.get(dotted)
            if {file, self.code.by_dotted.get(dotted.rpartition(".")[0])} & self.opens or self._taken(module, alias):
                seen.add(alias)
            seen.update(f"{alias}.{name}" for name in self.hot.get(file or "", ()))
        for star in module.stars:
            seen |= self.hot.get(self.code.by_dotted.get(star, ""), set())
        for file, names in self.hot.items():
            folder, _, name = file.rpartition("/")
            if name == "conftest.py" and path.startswith(folder + "/"):
                seen |= names
        plain = {name for name in seen if "." not in name}
        return bool(plain and plain & set(re.findall(r"\w+", text))) or any(n in text for n in seen - plain)


def _with_classes(targets: set[Target]) -> set[Target]:
    """``targets``, and the class of each ``__method__`` among them: Python
    calls those without their being named, so naming the class is enough."""
    special = {(path, name.rpartition(".")[0]) for path, name in targets if re.search(r"\.__\w+__$", name)}
    return targets | special


class Reach:
    """Where the app asks which profile it is in.

    ``asks``  the functions that name one of the profile's words, or call one
              that does in the same file
    ``kept``  the names that hold what those made: a registry, an engine
    ``near``  both, and every function that names one of them
    ``far``   whatever can end there, at any depth
    """

    def __init__(self, root: Path, code: Code, profile: str) -> None:
        self.code, self.what = code, "kit" if profile == "virgin" else "database"
        self.word = _any_of((*READS[profile], ENGINE) if profile == "postgres" else READS[profile])
        self.asks: set[Target] = set()
        self.kept: set[Target] = set()
        self.files: set[str] = set()
        for path, module in code.modules.items():
            source = (root / path).read_text(encoding="utf-8")
            if path.startswith("app/") and self.word.search(source):
                self._read(path, module, source)
        self.asks = _with_classes(self.asks)
        self._keep()
        self.near = self.asks | self.kept | self._users(self.asks | self.kept)
        self.far = set(self.near)
        todo = set(self.near)
        while todo:
            todo = _with_classes(self._users(todo)) - self.far
            self.far |= todo

    def _read(self, path: str, module: Module, source: str) -> None:
        self.files.add(path)
        lines = source.splitlines()
        asks = {n for n, d in module.defs.items() if any(self.word.search(lines[i - 1]) for i in d.lines if i <= len(lines))}
        while True:
            last = {a.rpartition(".")[2] for a in asks}
            more = {n for n, d in module.defs.items() if n not in asks and d.refs & last}
            if not more:
                break
            asks |= more
        self.asks |= {(path, n) for n in asks}
        self.kept |= {(path, v) for n in asks for v in module.defs[n].stores}
        self.kept |= {(path, b) for s in module.stmts if s.text and self.said(source, s) for b in s.binds}

    def _keep(self) -> None:
        """The names an import-time statement gives to what an asking function
        or a kept name made, and on from those."""
        todo = self.asks | self.kept
        while todo:
            found: set[Target] = set()
            for target in todo:
                for path, owner in self.code.users_of(target):
                    if isinstance(owner, int) and path.startswith("app/") and self._makes(path, owner):
                        found |= self.code.stored_by(path, owner)
            todo = found - self.kept
            self.kept |= todo

    def _makes(self, path: str, place: int) -> bool:
        stmt = self.code.modules[path].stmts[place]
        return bool(stmt.text) and not stmt.is_import

    def _users(self, targets: Iterable[Target]) -> set[Target]:
        found: set[Target] = set()
        for target in targets:
            for path, owner in self.code.users_of(target):
                found |= {(path, owner)} if isinstance(owner, str) else {(path, b) for b in self.code.modules[path].stmts[owner].binds}
        return found

    def said(self, source: str, stmt: Stmt) -> bool:
        return bool(self.word.search("\n".join(source.splitlines()[stmt.first - 1:stmt.last])))

    def hits(self, module: Module, refs: set[str], goal: set[Target]) -> bool:
        """Whether one of ``refs``, as ``module`` means them, is in ``goal``. A
        module given as text counts when something in it is; one that is
        imported by a name that is not known, always."""
        files = {path for path, _ in goal}
        for ref in refs:
            if ref.rpartition(".")[2] in ("import_module", "__import__", "exec_module"):
                return True
            if any(other.startswith(ref + ".") for other in refs):
                continue  # `db` of `db.ask`: the longer one says what is used
            for path, name in self.code.resolve(module, ref):
                if (path, name) in goal or (not name and path in files):
                    return True
                if path == "*":
                    members = self.code.members.get(name, set())
                    near = {module.path, *self.code.files_named(module)}
                    if any(m in goal and (len(members) == 1 or m[0] in near) for m in members):
                        return True
        return False


def reached(made: dict) -> dict[str, set[str]]:
    """Test file -> the functions it ran, the files and folders it read."""
    sets = [[made["tests"][i] for i in s] for s in made["sets"]]
    found: dict[str, set[str]] = {t: set() for t in made["tests"]}
    for path, book in made["functions"].items():
        for name, number in book.items():
            for test in sets[number]:
                found[test].add(f"{path}::{name}")
    for kind in ("read", "listed"):
        for path, page in made[kind].items():
            for test in sets[page["by"]]:
                found[test].add(f"{kind} {path}")
    return found


@dataclass
class Plan:
    mode: str  # all, chosen or none
    reason: str
    tests: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    suite_files: int = 0
    # Profile -> the test files that run there, and why. Of a profile that is
    # not a key, the answer is every chosen file.
    only: dict[str, dict[str, str]] = field(default_factory=dict)
    spent: dict[str, float] = field(default_factory=dict)  # test file -> seconds on main
    alone: dict[str, list[str]] = field(default_factory=dict)  # mark -> files that carry it

    def tests_in(self, profile: str) -> list[str]:
        """The chosen files of one suite (none is an answer: it has no work)."""
        return sorted(self.only.get(profile, self.tests))

    def mode_in(self, profile: str) -> str:
        return "none" if self.mode == "chosen" and not self.tests_in(profile) else self.mode

    def alone_in(self, profile: str, mark: str) -> list[str]:
        """The files with a test marked ``mark``: its own step opens these and
        not the whole list, which takes minutes to collect."""
        kept = self.alone.get(mark, [])
        return kept if self.mode == "all" else [t for t in kept if t in set(self.tests_in(profile))]


def load_map(path: Path | None) -> dict:
    if path is None or not path.is_file():
        raise CannotKnow("there is no map of what each test reaches")
    try:
        made = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CannotKnow(f"the map cannot be read: {exc}") from exc
    if made.get("schema") != SCHEMA or len(made.get("tests", ())) < 3:
        raise CannotKnow("the map is of another kind or empty")
    return made


def make_plan(root: Path, base: str, map_file: Path | None) -> Plan:
    try:
        made = load_map(map_file)
        start = git(root, "merge-base", base, "HEAD").strip()
        git(root, "cat-file", "-e", f"{made['commit']}^{{commit}}")
        gap = int(git(root, "rev-list", "--count", f"{made['commit']}..{start}"))
        if gap > FAR_BEHIND:
            raise CannotKnow(f"the map is {gap} commits behind main")
        mine = changes(root, start, "HEAD")
        files = [p for p in git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD").split("\0") if p]
        before = [p for p in git(root, "ls-tree", "-r", "-z", "--name-only", start).split("\0") if p]
        for change in mine:  # the cheap answer first
            if change.path.startswith(EVERY_TEST) and not only_adds(change.path, change.status, change.new):
                raise CannotKnow(f"{change.path} changed: every test stands on it")
        picker = Picker(root, made, files, before)
        for change in mine:
            picker.pick(change)
        picker.choose((t for t in picker.test_files if t not in set(made["tests"])), "the map has not seen it")
        behind = changes(root, made["commit"], start) if gap else []
        picker.since_the_map(behind, mine)
        code_changed = [c.path for c in mine if c.path.startswith("app/") and c.path.endswith(".py") and edits(c)]
        if not picker.why and code_changed:
            raise CannotKnow(f"no test is known to reach {', '.join(code_changed[:3])}")
        only = {profile: picker.also_in(profile, mine, behind) for profile in READS}
    except CannotKnow as exc:
        return Plan("all", str(exc), alone=marked(root))
    seconds = made["seconds"]
    plan = Plan("chosen" if picker.why else "none", "", dict(sorted(picker.why.items())), picker.notes,
                sum(seconds.get(t, UNKNOWN_SECONDS) for t in picker.why), len(picker.test_files))
    plan.only = only
    plan.spent = {t: seconds.get(t, UNKNOWN_SECONDS) for t in picker.why}
    plan.alone = marked(root)
    plan.reason = (f"{len(plan.tests)} of {plan.suite_files} test files can be reached by this change"
                   if plan.tests else "this change reaches no test: nothing to run in this suite")
    plan.reason += f" (map of {made['commit'][:10]}, {gap} commits behind the base)"
    return plan


def _as_python_reads(path: Path) -> str:
    """The text of a source file in the coding it names, as Python reads it."""
    raw = path.read_bytes()
    try:
        return raw.decode(tokenize.detect_encoding(io.BytesIO(raw).readline)[0])
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise CannotKnow(f"{path.name} cannot be read as Python: {exc}") from exc


def plan_by_import(root: Path, base: str, map_file: Path | None) -> Plan:
    """The tests ``before_push`` runs for the same change, each in every suite.
    The map says only how long they took, so having none is no fault. A change
    to the app that no test imports is not known to be safe: ALL."""
    try:
        start = git(root, "merge-base", base, "HEAD").strip()
        changed = [c.path for c in changes(root, start, "HEAD")]
        sources = {p.relative_to(root).as_posix(): _as_python_reads(p)
                   for p in sorted((root / "tests").rglob("*.py"))}
        tests = [t for t in tests_for(changed, sources) if is_test(t)]
        app = [p for p in changed if p.startswith("app/")]
        if app and not tests:
            raise CannotKnow(f"no test imports {', '.join(app[:3])}")
    except CannotKnow as exc:
        return Plan("all", str(exc), alone=marked(root))
    except SyntaxError as exc:
        return Plan("all", f"{exc.filename or 'a test file'} cannot be read as Python: {exc.msg}", alone=marked(root))
    try:
        seconds = load_map(map_file)["seconds"]
    except CannotKnow:
        seconds = {}
    spent = {t: seconds.get(t, UNKNOWN_SECONDS) for t in tests}
    count = sum(map(is_test, sources))
    return Plan("chosen" if tests else "none",
                f"{len(tests)} of {count} test files import this change" if tests else "no test imports this change: nothing to run in this suite",
                {t: ["imports what changed, or changed itself"] for t in tests}, seconds=sum(spent.values()),
                suite_files=count, spent=spent, alone=marked(root))


def marked(root: Path) -> dict[str, list[str]]:
    """The suite's files that name each mark of ``ALONE``. ``check`` holds this
    against the marks pytest saw."""
    found: dict[str, list[str]] = {mark: [] for mark in ALONE}
    for file in sorted((root / "tests").rglob("test_*.py")):
        path = file.relative_to(root).as_posix()
        text = file.read_text(encoding="utf-8", errors="replace") if is_test(path) else ""
        for mark in ALONE:
            if f"mark.{mark}" in text:
                found[mark].append(path)
    return found


def shards(plan: Plan, most: int, profile: str = PROFILES[0]) -> list[int]:
    if plan.mode == "all":
        return list(range(1, most + 1))
    spent = sum(plan.spent.get(t, UNKNOWN_SECONDS) for t in plan.tests_in(profile)) if plan.only else plan.seconds
    wanted = math.ceil(spent / (WORKERS * SHARD_SECONDS))
    return list(range(1, max(1, min(most, wanted)) + 1))


def cost(plan: Plan, spent: dict[str, float], sqlite: int = SQLITE, postgres: int = POSTGRES) -> tuple[int, int]:
    """The test jobs of a plan and the minutes of machine they take, from the
    seconds each test file took on main (``spent``)."""
    jobs, seconds = 0, 0.0
    for profile, most in zip(PROFILES, (sqlite, sqlite, postgres), strict=True):
        if plan.mode_in(profile) != "none":
            tests = spent if plan.mode == "all" else plan.tests_in(profile)
            jobs += len(shards(plan, most, profile))
            seconds += sum(spent.get(t, UNKNOWN_SECONDS) for t in tests) / WORKERS
    if plan.mode != "none" and plan.alone_in("postgres", "timing"):
        jobs += 1
    return jobs, round((seconds + jobs * SETUP_SECONDS) / 60)


def describe(plan: Plan) -> str:
    if plan.mode == "all":
        return f"## Tests for this change: ALL\n\n{plan.reason}\n"
    lines = [f"## Tests for this change: {len(plan.tests)} files", "", plan.reason]
    by_reason: dict[str, list[str]] = {}
    for test, reasons in plan.tests.items():
        for reason in reasons:
            by_reason.setdefault(reason, []).append(test)
    for reason, tests in sorted(by_reason.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shown = ", ".join(t.removeprefix("tests/") for t in tests[:6])
        lines.append(f"- {len(tests)}: {reason} -- {shown}{' ...' if len(tests) > 6 else ''}")
    lines += [f"- note: {n}" for n in plan.notes]
    if plan.tests:
        lines += ["", f"In the {PROFILES[0]} profile: all {len(plan.tests)}."]
    for profile, why in plan.only.items():
        if not plan.tests:
            break
        lines.append(f"In {'the virgin profile' if profile == 'virgin' else 'PostgreSQL'} too: {len(why)}.")
        grouped: dict[str, int] = {}
        for reason in why.values():
            grouped[reason] = grouped.get(reason, 0) + 1
        lines += [f"- {n}: {reason}" for reason, n in sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    return "\n".join(lines) + "\n"


def write_plan(plan: Plan, out: Path, sqlite: int, postgres: int) -> dict[str, str]:
    """The files pytest reads its arguments from, and what the jobs ask."""
    out.mkdir(parents=True, exist_ok=True)

    def listed(name: str, paths: Sequence[str]) -> None:
        (out / name).write_text("".join(f"{p}\n" for p in paths), encoding="utf-8", newline="\n")

    for profile in PROFILES:
        listed(f"args-{profile}.txt", SUITE if plan.mode == "all" else plan.tests_in(profile))
        for mark in ALONE:
            listed(f"args-{profile}-{mark}.txt", plan.alone_in(profile, mark))
    (out / "plan.json").write_text(json.dumps({
        "mode": plan.mode, "reason": plan.reason, "tests": plan.tests, "notes": plan.notes,
        "only": plan.only, "alone": plan.alone}, indent=1), encoding="utf-8")
    (out / "why.md").write_text(describe(plan), encoding="utf-8")
    groups = []
    for profile, virgin in (("virgin", "true"), ("production-like", "false")):
        if plan.mode_in(profile) == "none":
            continue
        numbers = shards(plan, sqlite, profile)
        groups += [{"profile": profile, "shard": n, "count": len(numbers), "cerebrum_virgin": virgin,
                    "cerebrum_domain_kits": "" if virgin == "true" else "construction",
                    "timing": "true" if plan.alone_in(profile, "timing") else "false"} for n in numbers]
    b = shards(plan, postgres, "postgres")
    # The merge rules of main require every PostgreSQL shard by name, so all of
    # them are listed and the ones without work say so.
    four = [{"shard": n, "run": "true" if plan.mode_in("postgres") != "none" and n in b else "false"}
            for n in range(1, postgres + 1)]
    return {"mode": plan.mode, "virgin_mode": plan.mode_in("virgin"), "postgres_mode": plan.mode_in("postgres"),
            "timing": "true" if plan.alone_in("postgres", "timing") else "false",
            "sqlite_shards": json.dumps(groups), "postgres_shards": json.dumps(four), "postgres_count": str(len(b))}


def check(plan: dict, records: Sequence[dict], root: Path, profile: str = PROFILES[0]) -> list[str]:
    """Why this run does not prove what the plan asked of one suite (empty =
    it does)."""
    if not records:
        return ["no record of a test run was found"]
    collected = set().union(*(r["collected"] for r in records))
    ran = sum(sum(r["ran"].values()) for r in records)
    faults = []
    for mark, files in plan.get("alone", {}).items():
        carry = {t for r in records for t, marks in r.get("marks", {}).items() if mark in marks}
        faults += [f"it has a {mark} test and its step was not given it: {t}" for t in sorted(carry - set(files))]
    if plan["mode"] == "all":
        return faults if ran else [*faults, "the whole suite was asked for and no test ran"]
    tests = plan.get("only", {}).get(profile, plan["tests"])
    faults += [f"chosen, but no shard opened it: {t}" for t in tests if t not in collected]
    if not ran and not all("mark.timing" in (root / t).read_text(encoding="utf-8") for t in tests):
        faults.append(f"{len(tests)} test files were chosen and no test ran")
    return faults


# -- which profiles change a test ---------------------------------------------
def profile_facts(root: Path, maps: dict[str, dict]) -> dict:
    """What the three suites say of each test file, from one map per suite.

    ``virgin``    the kit can change it: it ran other lines or read other files
                  in the two SQLite profiles, it ran a function that asks for
                  the kit or for what the kit filled, or it names what tells
                  the profiles apart
    ``postgres``  it uses the database: it ran a function that opens or
                  addresses it, started a process that can, or names it
    ``readers``   the files of the app that ask for the kit, or the database
    ``known``     the test files all three suites collected: of any other file
                  nothing is known, and it runs everywhere
    """
    files = [p for p in git(root, "ls-files", "-z").split("\0") if p]
    code = read_tree(root, [p for p in files if not is_test(p)])
    known = set.intersection(*(set(m["tests"]) for m in maps.values())) - {EVERY, IMPORT}
    ran = {name: reached(m) for name, m in maps.items()}
    reach = {profile: Reach(root, code, profile) for profile in READS}
    near = {profile: {f"{path}::{name}" for path, name in reach[profile].near} for profile in READS}
    found: dict[str, dict[str, str]] = {profile: {} for profile in READS}
    names = {profile: Naming(root, code, words) for profile, words in READS.items()}
    started = {t: set().union(*(m["started"].get(t, ()) for m in maps.values())) for t in known}
    for test in sorted(known):
        text = (root / test).read_text(encoding="utf-8", errors="replace")
        both = ran["virgin"][test] | ran["production-like"][test]
        apart = (ran["virgin"][test] ^ ran["production-like"][test]
                 or maps["virgin"]["lines"].get(test) != maps["production-like"]["lines"].get(test))
        if apart or both & near["virgin"]:
            found["virgin"][test] = "the kit changes what it runs"
        if both & near["postgres"]:
            found["postgres"][test] = "it uses the database"
        started_by = code.imported_by(n for n in started[test] if n != ".")
        for profile in READS:
            if test not in found[profile]:
                if names[profile].said_by(test, text):
                    found[profile][test] = "it names what tells the profiles apart"
                elif started_by & reach[profile].files:
                    found[profile][test] = "it starts a process that asks which profile it is in"
    return {**found, "readers": {k: sorted(v.files) for k, v in reach.items()}, "known": sorted(known)}


# -- documents ---------------------------------------------------------------
def documents(root: Path, base: str, map_file: Path | None) -> tuple[bool, str]:
    """Whether the change is only documents that nothing reads, and why.

    ``base`` empty (a push to main) compares with the commit the map was built
    on, the last one whose whole suite passed: a push whose run was replaced by
    this one is then part of the change."""
    try:
        made = load_map(map_file)
        start = git(root, "merge-base", base, "HEAD").strip() if base else made["commit"]
        mine = changes(root, start, "HEAD")
        other = [c.path for c in mine if not DOCUMENT.search(c.path)]
        if other or not mine:
            return False, f"{other[0]} is not a document" if other else "no change was found"
        files = [p for p in git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD").split("\0") if p]
        before = [p for p in git(root, "ls-tree", "-r", "-z", "--name-only", start).split("\0") if p]
        picker = Picker(root, made, files, before)
        for change in mine:
            picker.pick(change)
            if picker.why:
                test, reasons = next(iter(picker.why.items()))
                return False, f"{change.path} is read by a test: {test} ({reasons[0]})"
            reader = named_in_code(root, files, change.path)
            if reader:
                return False, f"{change.path} is read by code: {reader}"
    except CannotKnow as exc:
        return False, str(exc)
    return True, f"{len(mine)} documents changed and nothing reads them"


def named_in_code(root: Path, files: Iterable[str], path: str) -> str:
    """A file of the code that names ``path``, or its folder together with a
    pattern for such files. A comment or a docstring is not a use."""
    folder, _, name = path.rpartition("/")
    suffix = "*." + name.rpartition(".")[2]

    def is_folder(text: str, above: str) -> bool:
        """The folder itself, from the root or from a folder above the file that
        says it; not a longer path that begins with it, nor a web address."""
        text = text.removesuffix("/" + suffix).rstrip("/")
        while text and not text.startswith("/"):
            if (f"{above}/{text}" if above else text) == folder:
                return True
            if not above:
                break
            above = above.rpartition("/")[0]
        return False

    for file in files:
        last = file.rpartition("/")[2]
        if file.startswith("tests/") or not (last == "Dockerfile" or last.endswith(
                (".py", ".sh", ".yml", ".yaml", ".toml", ".js", ".mjs", ".cjs", ".ts", ".tsx"))):
            continue
        text = (root / file).read_text(encoding="utf-8", errors="replace")
        if name not in text and not (folder and folder.rpartition('/')[2] in text):
            continue
        if last.endswith(".py"):
            texts = _strings(text)
        else:
            texts = [line for line in text.splitlines() if not line.lstrip().startswith(("#", "//", "*"))]
        if any(name in t for t in texts):
            return file
        if not last.endswith(".py"):
            texts = [word for t in texts for word in re.split(r"[\s\"'(),=:;]+", t)]
        if folder and any(suffix in t for t in texts) and any(is_folder(t, file.rpartition("/")[0]) for t in texts):
            return file
    return ""


def _strings(source: str) -> list[str]:
    """The texts in a Python file that are not prose, a path given in pieces
    (``ROOT / "docs" / "packs"``, ``Path("docs", "packs")``) as one."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [source]

    def pieces(node: ast.AST) -> list[ast.AST]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return pieces(node.left) + pieces(node.right)
        if isinstance(node, ast.Call):
            return [node.func, *node.keywords, *(p for a in node.args for p in pieces(a))]
        return [node]

    def is_text(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, str)

    found: list[str] = []
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        if is_text(node):
            found.append(node.value)
        elif isinstance(node, ast.Call) or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
            parts = pieces(node)
            found.append("/".join(p.value for p in parts if is_text(p)))
            todo += [p for p in parts if not is_text(p)]
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            todo.extend(ast.iter_child_nodes(node))
    return found


# -- the proof on pull requests already merged ---------------------------------
FAILED = re.compile(r"(?:^|\s)(?:FAILED|ERROR)\s+(tests/[^\s:]+\.py(?:::\S+)?)|crashed while running '(tests/[^\s:]+\.py(?:::[^\s']+)?)")


def failed_in(log: str) -> set[str]:
    """What a pytest log says failed, could not be opened, or was running when
    its worker died: ``file::test``, or the file when it did not open."""
    return {a or b for a, b in FAILED.findall(log)}


def file_of(test: str) -> str:
    return test.partition("::")[0]


def unseen(failed: dict[str, list[str]], plan: Plan) -> dict[str, list[str]]:
    """Suite -> the files of the tests that failed there and whose failure the
    choice would not have shown. A test that failed in more than one suite is
    seen when one of those still runs it; another suite, in which it passed or
    said nothing, does not count."""
    if plan.mode == "all":
        return {}
    seen = {t for suite, tests in failed.items() for t in tests if file_of(t) in plan.tests_in(suite)}
    left = {suite: sorted({file_of(t) for t in tests if t not in seen}) for suite, tests in failed.items()}
    return {suite: tests for suite, tests in left.items() if tests}


def suite_of(job: str) -> str:
    """The suite a job of test.yml or fast.yml runs, by the job's name."""
    if "postgres" in job.lower():
        return "postgres"
    return "production-like" if "production-like" in job else "virgin"


def cases_of(index: Path) -> list[dict]:
    """One case per commit of a pull request, from lines of ``number, commit,
    base, job, log file``; a commit on which nothing failed has no job and no
    log. ``base`` is main as it was before the merge: a pull request landed by a
    merge commit is part of today's main, and compared with it changes nothing."""
    cases: dict[tuple[str, str], dict] = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        number, head, base, job, log = (line.split("\t") + ["", ""])[:5]
        case = cases.setdefault((number, head), {"pr": number, "head": head, "base": base, "failed": {}})
        if log:
            text = (index.parent / log).read_text(encoding="utf-8", errors="replace")
            failed = {t for t in failed_in(text) if is_test(file_of(t))}
            case["failed"][suite_of(job)] = sorted(failed | set(case["failed"].get(suite_of(job), ())))
    return list(cases.values())


def _again(root: Path, case: dict, held: list[tuple[int, str, Path]]) -> dict:
    """What would be chosen for the commit of ``case``, and which of the
    failures it had would not have been seen."""
    base = case["base"]
    case = {**case, "failed": of_the_suite(root, case)}
    start = git(root, "merge-base", base, case["head"]).strip()
    older = [h for h in held if not git(root, "rev-list", "-n1", f"{start}..{h[1]}").strip()]
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder) / "tree"
        git(root, "worktree", "add", "-q", "--detach", str(tree), case["head"])
        try:
            file = (older[-1] if older else held[0])[2]
            plan = make_plan(tree, base, file)
        finally:
            git(root, "worktree", "remove", "--force", str(tree))
    spent = load_map(file)["seconds"]
    return {**case, "mode": plan.mode, "reason": plan.reason, "now": cost(plan, spent),
            "before": cost(replace(plan, only={}), spent),  # every chosen file in all three suites
            "chosen": {p: "all" if plan.mode == "all" else str(len(plan.tests_in(p))) for p in PROFILES},
            "left_out": unseen(case["failed"], plan)}


def of_the_suite(root: Path, case: dict) -> dict[str, list[str]]:
    """The failures of ``case`` in files its run could hold: those of the commit
    and of the main it was merged with. A log also prints what tests say, and a
    test about failures names files that are in no suite."""
    there = {path for commit in (case["head"], case["base"])
             for path in git(root, "ls-tree", "-r", "-z", "--name-only", commit, "--", "tests").split("\0")}
    return {suite: [t for t in tests if file_of(t) in there] for suite, tests in case["failed"].items()}


def replay(root: Path, cases: Sequence[dict], maps: Iterable[Path], facts: dict | None) -> list[dict]:
    """The choice on commits whose result is known, each with the newest map
    that existed when its branch began (or the oldest there is). ``facts`` on
    the profiles stand in for those of a map made before maps held them."""
    held = []
    for file in maps:
        made = load_map(file)
        if facts and "profiles" not in made:
            file.write_text(json.dumps({**made, "profiles": facts}), encoding="utf-8")
        held.append((int(git(root, "show", "-s", "--format=%ct", made["commit"]).strip()), made["commit"], file))
    if not held:
        raise SystemExit("no map to replay with")
    held.sort()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(_again, *zip(*((root, case, held) for case in cases), strict=True)))


def table(rows: Sequence[dict]) -> str:
    lines = ["| PR | commit | production-like | virgin | PostgreSQL | test jobs | machine-minutes | failed | of those, left out |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        failed = {file_of(t) for tests in row["failed"].values() for t in tests}
        left = sorted({f"{t} ({p})" for p, tests in row["left_out"].items() for t in tests})
        lines.append(f"| #{row['pr']} | {row['head'][:7]} | " + " | ".join(str(row["chosen"][p]) for p in PROFILES)
                     + "".join(f" | {was} -> {now}" for was, now in zip(row["before"], row["now"], strict=True))
                     + f" | {len(failed)} | {', '.join(left) or 'none'} |")
    return "\n".join(lines) + "\n"


def _pick(a: argparse.Namespace) -> int:
    choose = plan_by_import if a.by_import else make_plan
    plan = Plan("all", a.all, alone=marked(a.root)) if a.all else choose(a.root, a.base, a.map)
    outputs = write_plan(plan, a.out, a.sqlite, a.postgres)
    print(describe(plan))
    for name, text in (("GITHUB_OUTPUT", "".join(f"{k}={v}\n" for k, v in outputs.items())),
                       ("GITHUB_STEP_SUMMARY", describe(plan))):
        target = os.environ.get(name)
        if target:
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(text)
    return 0


def _check(a: argparse.Namespace) -> int:
    plan = json.loads((a.plan / "plan.json").read_text(encoding="utf-8"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(a.records.rglob("record-*.json"))]
    faults = check(plan, records, a.root, a.profile)
    for fault in faults:
        print(f"::error::{fault}")
    if not faults:
        print(f"{plan['mode']}: {plan['reason']}; every one of them was run")
    return 1 if faults else 0


def _docs(a: argparse.Namespace) -> int:
    answer, why = documents(a.root, a.base, a.map)
    print(f"{'only documents' if answer else 'not only documents'}: {why}", file=sys.stderr)
    print("true" if answer else "false")
    return 0


def _profiles(a: argparse.Namespace) -> int:
    maps = {profile: load_map(a.of / f"{profile}.json") for profile in PROFILES}
    made = load_map(a.map)
    facts = made["profiles"] = profile_facts(a.root, maps)
    a.map.write_text(json.dumps(made, separators=(",", ":")), encoding="utf-8")
    print(f"{len(facts['known'])} test files: the kit can change {len(facts['virgin'])}, "
          f"{len(facts['postgres'])} use the database")
    return 0


def _replay(a: argparse.Namespace) -> int:
    facts = load_map(a.profiles).get("profiles") if a.profiles else None
    rows = replay(a.root, cases_of(a.index), sorted(a.maps.rglob("map.json")), facts)
    a.out.write_text(table(rows), encoding="utf-8")
    print(table(rows))
    return 1 if any(row["left_out"] for row in rows) else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", type=Path, default=Path.cwd())
    sub = ap.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("pick", help="write the plan and the step outputs")
    pick.add_argument("--base", default="", help="the branch the pull request goes to")
    pick.add_argument("--map", type=Path)
    pick.add_argument("--all", default="", metavar="REASON", help="the whole suite, for this reason")
    pick.add_argument("--by-import", action="store_true", help="the tests that import what changed, as before_push picks")
    pick.add_argument("--out", required=True, type=Path)
    pick.add_argument("--sqlite", type=int, default=SQLITE, help="most shards for the SQLite suite")
    pick.add_argument("--postgres", type=int, default=POSTGRES, help="most shards for the PostgreSQL suite")
    pick.set_defaults(run=_pick)
    chk = sub.add_parser("check", help="fail when the chosen tests did not run")
    chk.add_argument("--plan", required=True, type=Path)
    chk.add_argument("--records", required=True, type=Path)
    chk.add_argument("--profile", choices=PROFILES, default=PROFILES[0])
    chk.set_defaults(run=_check)
    docs = sub.add_parser("docs", help="say true when only documents nothing reads changed")
    docs.add_argument("--base", default="", help="the branch the pull request goes to; empty: since the map")
    docs.add_argument("--map", type=Path)
    docs.set_defaults(run=_docs)
    prof = sub.add_parser("profiles", help="write into the map which profiles change each test")
    prof.add_argument("--map", required=True, type=Path)
    prof.add_argument("--of", required=True, type=Path, help="folder with one map per suite, <profile>.json")
    prof.set_defaults(run=_profiles)
    again = sub.add_parser("replay", help="hold the choice against runs that failed")
    again.add_argument("--index", required=True, type=Path, help="lines of: number, commit, base, job, log file")
    again.add_argument("--maps", required=True, type=Path)
    again.add_argument("--profiles", type=Path, help="a map whose facts on the profiles are used throughout")
    again.add_argument("--out", required=True, type=Path)
    again.set_defaults(run=_replay)
    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
