"""Picks the test files a pull request's change can reach.

    python -m scripts.affected_tests_pick pick --base origin/main --map map.json --out DIR
    python -m scripts.affected_tests_pick pick --all "a push to main" --out DIR
    python -m scripts.affected_tests_pick check --plan DIR --records DIR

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
(``EVERY_TEST``, a conftest, a fixture set up once for the run), or a change to
the app's code that no test is known to reach. A pull request whose change
reaches no test is told so in words.

Standard library only; it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from scripts.affected_tests_code import Code, Module, Target, dotted_of, read_module, read_tree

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
SUITE = ("tests/", "--ignore=tests/browser")
NOT_IN_SUITE = "tests/browser/"
FAR_BEHIND = 25  # commits on main since the map was built
WORKERS = 4  # pytest-xdist workers on a hosted runner
SHARD_SECONDS = 240.0  # a shard's setup costs about 90 s, so split no finer
UNKNOWN_SECONDS = 5.0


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
        self._followed: set[Target] = set()
        self._used: set[Target] = set()
        self._file_users: dict[str, set[str]] = {}
        self._processes: dict[tuple[str, ...], set[str]] = {}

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
                    todo.extend(self._stored_by(path, owner))
                else:
                    count += self.choose(self.ran(path, owner), reason)
                    todo.extend(self.keepers(path, owner))
        return count

    def _stored_by(self, path: str, place: int) -> set[Target]:
        """Where an import-time statement puts what it made: the names it binds
        and the module variables the functions it names write to."""
        module = self.code.modules[path]
        stmt = module.stmts[place]
        return {(path, b) for b in stmt.binds} | self.registers(module, stmt.refs)

    def registers(self, module: Module, refs: Iterable[str]) -> set[Target]:
        found: set[Target] = set()
        for ref in refs:
            for path, name in self.code.resolve(module, ref):
                owner = self.code.modules.get(path)
                if owner is None:
                    continue
                for inner, d in owner.defs.items():
                    if inner == name or inner.startswith(f"{name}."):
                        found |= {(path, v) for v in d.stores}
        return found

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
                        found |= self._stored_by(user_path, owner)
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
            targets |= self.registers(module, found.called)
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
        if path.startswith(EVERY_TEST):
            raise CannotKnow(f"{path} changed: every test stands on it")
        if is_test(path):
            if change.status != "D":
                self.choose([path], "changed or new in this pull request")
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
        self.choose((c.path for c in behind if is_test(c.path) and c.status != "D"),
                    "changed on main after the map was built")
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


@dataclass
class Plan:
    mode: str  # all, chosen or none
    reason: str
    tests: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0
    suite_files: int = 0
    timing: bool = True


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
            if change.path.startswith(EVERY_TEST):
                raise CannotKnow(f"{change.path} changed: every test stands on it")
        picker = Picker(root, made, files, before)
        for change in mine:
            picker.pick(change)
        picker.choose((t for t in picker.test_files if t not in set(made["tests"])), "the map has not seen it")
        if gap:
            picker.since_the_map(changes(root, made["commit"], start), mine)
        code_changed = [c.path for c in mine if c.path.startswith("app/") and c.path.endswith(".py") and edits(c)]
        if not picker.why and code_changed:
            raise CannotKnow(f"no test is known to reach {', '.join(code_changed[:3])}")
    except CannotKnow as exc:
        return Plan("all", str(exc))
    seconds = made["seconds"]
    plan = Plan("chosen" if picker.why else "none", "", dict(sorted(picker.why.items())), picker.notes,
                sum(seconds.get(t, UNKNOWN_SECONDS) for t in picker.why), len(picker.test_files))
    plan.timing = any("mark.timing" in picker.text(t) for t in picker.why)
    plan.reason = (f"{len(plan.tests)} of {plan.suite_files} test files can be reached by this change"
                   if plan.tests else "this change reaches no test: nothing to run in this suite")
    plan.reason += f" (map of {made['commit'][:10]}, {gap} commits behind the base)"
    return plan


def shards(plan: Plan, most: int) -> list[int]:
    if plan.mode == "all":
        return list(range(1, most + 1))
    wanted = math.ceil(plan.seconds / (WORKERS * SHARD_SECONDS))
    return list(range(1, max(1, min(most, wanted)) + 1))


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
    return "\n".join(lines) + "\n"


def write_plan(plan: Plan, out: Path, sqlite: int, postgres: int) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    args = list(SUITE) if plan.mode == "all" else sorted(plan.tests)
    (out / "args.txt").write_text("\n".join(args) + "\n", encoding="utf-8", newline="\n")
    (out / "plan.json").write_text(json.dumps({"mode": plan.mode, "reason": plan.reason, "tests": plan.tests,
                                               "notes": plan.notes}, indent=1), encoding="utf-8")
    (out / "why.md").write_text(describe(plan), encoding="utf-8")
    a, b = shards(plan, sqlite), shards(plan, postgres)
    # The merge rules of main require every PostgreSQL shard by name, so all of
    # them are listed and the ones without work say so.
    listed = [{"shard": n, "run": "true" if plan.mode != "none" and n in b else "false"}
              for n in range(1, postgres + 1)]
    return {"mode": plan.mode, "timing": "true" if plan.timing else "false",
            "sqlite_shards": json.dumps(a), "sqlite_count": str(len(a)),
            "postgres_shards": json.dumps(listed), "postgres_count": str(len(b))}


def check(plan: dict, records: Sequence[dict], root: Path) -> list[str]:
    """Why this run does not prove what the plan asked for (empty = it does)."""
    if not records:
        return ["no record of a test run was found"]
    collected = set().union(*(r["collected"] for r in records))
    ran = sum(sum(r["ran"].values()) for r in records)
    if plan["mode"] == "all":
        return [] if ran else ["the whole suite was asked for and no test ran"]
    faults = [f"chosen, but no shard opened it: {t}" for t in plan["tests"] if t not in collected]
    if not ran and not all("mark.timing" in (root / t).read_text(encoding="utf-8") for t in plan["tests"]):
        faults.append(f"{len(plan['tests'])} test files were chosen and no test ran")
    return faults


def _pick(a: argparse.Namespace) -> int:
    plan = Plan("all", a.all) if a.all else make_plan(a.root, a.base, a.map)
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
    faults = check(plan, records, a.root)
    for fault in faults:
        print(f"::error::{fault}")
    if not faults:
        print(f"{plan['mode']}: {plan['reason']}; every one of them was run")
    return 1 if faults else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", type=Path, default=Path.cwd())
    sub = ap.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("pick", help="write the plan and the step outputs")
    pick.add_argument("--base", default="", help="the branch the pull request goes to")
    pick.add_argument("--map", type=Path)
    pick.add_argument("--all", default="", metavar="REASON", help="the whole suite, for this reason")
    pick.add_argument("--out", required=True, type=Path)
    pick.add_argument("--sqlite", type=int, default=3, help="most shards for the SQLite suite")
    pick.add_argument("--postgres", type=int, default=4, help="most shards for the PostgreSQL suite")
    pick.set_defaults(run=_pick)
    chk = sub.add_parser("check", help="fail when the chosen tests did not run")
    chk.add_argument("--plan", required=True, type=Path)
    chk.add_argument("--records", required=True, type=Path)
    chk.set_defaults(run=_check)
    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
