"""One command to run before a push: the checks a pull request fails on, run here first.

    python scripts/before_push.py                 # against origin/main
    python scripts/before_push.py --base origin/main --minutes 25
    python scripts/before_push.py --no-mutants    # everything but the mutation gate

Why it exists (the last 32 pull requests, 27 Dec): 21 check runs failed, and 17
of them failed on a check the repo already had, run for the first time on
GitHub. The mutation gate was 8 of them (a new function no test names, a guard
no test feeds); the rest were a new test never run once, a single-input test,
test doubles left behind by a changed signature, and one test file
(``tests/test_driver_catalogue.py``) that every catalogue or pack change trips
and that only the full suite ran. Each lane picked its own checks, and the gaps
were what each lane skipped. This is the one list.

What it runs, in this order, each reported on one line:

1. this machine has the packages ``requirements.txt`` pins: CI installs
   exactly those, and a test run on other versions fails tests CI passes
   and can pass tests CI fails
   (27 Dec: 18 tests failed here on a newer fastapi and mcp, on a branch
   GitHub had fully green);
2. the two-input test lint;
3. the scans a pull request is blocked on (hardwiring, silent exceptions,
   hollow functions, repo hygiene);
4. the pack check and the catalogue check;
5. in both profiles, the tests that import what changed: every changed test
   file, every test that imports a changed file or names its path or its
   module in its code, itself or through a helper under ``tests/`` (so a test double of a
   function whose signature changed is run: its test imports the module), and
   the tests that a change under a watched path has always tripped
   (``ALWAYS_WITH``). A word a test happens to share with a function's name
   says nothing: for one change of ten files that picked 726 of 1586 files;
6. the mutation gate on the changed functions, under a time limit: a gate
   that did not finish is NOT FINISHED, never a pass;
7. the working tree is as it was before step 6: a gate that was stopped
   leaves the files it was rewriting on disk, and a commit after it would
   carry them.

It changes nothing and pushes nothing. Exit 0 only when every step passed.
"""
from __future__ import annotations

import argparse
import ast
import os
import posixpath
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]

PASS, FAIL, NOT_FINISHED = "PASS", "FAIL", "NOT FINISHED"

#: The two profiles CI runs every test under.
PROFILES = {
    "virgin": {"CEREBRUM_VIRGIN": "true"},
    "production-like": {"CEREBRUM_VIRGIN": "false", "CEREBRUM_DOMAIN_KITS": "construction"},
}
_TEST_ENV = {"ENV": "testing", "RAG_EMBEDDING_MODEL": "fake"}

#: A change under one of these paths has tripped these tests on GitHub before,
#: where only the full suite ran them: they are run here whenever it changes.
ALWAYS_WITH: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("app/agents/driver/", "catalogue/", "catalogue_packs/", "config/teaching_sheets.json",
      "config/driver_standing_rules.md", "config/workflow_cards.yaml", "app/lib/formula_registry.py"),
     ("tests/test_driver_catalogue.py", "tests/test_kernel_packs.py",
      "tests/test_nothing_is_offered_untaught.py")),
)

#: The file CI installs from, and how many of its differences a step prints.
PINS_FILE = "requirements.txt"
PINS_SHOWN = 10
#: ``name==version``, with or without extras, a marker, a line continuation.
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)\s*(?:;\s*([^\\]+?))?\s*\\?$")
_COMPILED_FOR = re.compile(r"pip-compile with Python (\d+\.\d+)")


@dataclass
class Step:
    name: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    #: Seconds before the step is stopped and reported NOT FINISHED; 0 = no limit.
    limit: int = 0


def _marker_applies(marker: str) -> bool:
    from packaging.markers import Marker

    return bool(Marker(marker).evaluate())


def _canonical(name: str) -> str:
    """A package name as an index compares it: ``Pdfminer.Six`` is ``pdfminer-six``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def versions_by_name(found: Iterable[tuple[str | None, str]]) -> dict[str, str]:
    """Name and version of each installed package, in the order python finds
    them. A package installed in two places is the first: the one an import
    gets."""
    versions: dict[str, str] = {}
    for name, version in found:
        if name:
            versions.setdefault(_canonical(name), version)
    return versions


def _installed_here() -> Callable[[str], str | None]:
    """What this python has installed, asked by package name: its version, or
    None for a package it does not have."""
    from importlib import metadata

    versions = versions_by_name((d.metadata["Name"], d.version) for d in metadata.distributions())
    return lambda name: versions.get(_canonical(name))


def pinned_packages(text: str, applies: Callable[[str], bool] = _marker_applies) -> dict[str, str]:
    """Every package a requirements file pins for this machine, with its
    version: each ``name==version`` line, but not one whose marker (``;
    platform_system != "Windows"``) does not apply here."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        m = _PIN.match(raw.strip())
        if m and (not m.group(3) or applies(m.group(3))):
            out[m.group(1)] = m.group(2)
    return out


def compiled_for(text: str) -> str | None:
    """The python a pip-compile header says the pins were compiled for."""
    m = _COMPILED_FOR.search(text)
    return m.group(1) if m else None


def off_the_pins(pins: dict[str, str], installed: Callable[[str], str | None]) -> list[str]:
    """One line for each pinned package this machine does not have at its
    pinned version, by name."""
    lines = []
    for name in sorted(pins):
        have = installed(name)
        if have != pins[name]:
            lines.append(f"{name} {have or 'not installed'}, pinned {pins[name]}")
    return lines


def check_pins(text: str, *, python: str, installed: Callable[[str], str | None] | None = None,
               applies: Callable[[str], bool] = _marker_applies, out: Callable[[str], None] = print) -> int:
    """Say how this machine's packages differ from what CI installs, and
    return 1 when they do: the packages (the first ``PINS_SHOWN``), how many
    in all, and the one command that sets it right, on the python the pins
    were compiled for. Another python with every package at its pin is not a
    difference: no failure has been traced to it."""
    lines = off_the_pins(pinned_packages(text, applies), installed or _installed_here())
    if not lines:
        return 0
    wanted = compiled_for(text) or python
    for line in lines[:PINS_SHOWN]:
        out(line)
    out(f"{len(lines)} package(s) differ from {PINS_FILE} (this python is {python}): a result on this "
        f"machine is not CI's. Use a python {wanted} environment and run: python -m pip install -r {PINS_FILE}")
    return 1


def dotted(path: str) -> str:
    """The name a python file is imported by; a package's is its folder's."""
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


#: What stands for a part of a text or a path that is not known here.
_UNKNOWN = "\0"
#: What stands for a part that is no text at all (a number, a list): what it is joined to is no path.
_NO_TEXT = "\1"
_NOT_IN_A_PATH = re.compile(r"[^\w./@+~\0-]+")
#: Calls that give the path they are given, and those that join their parts.
_SAME = frozenset({"Path", "PurePath", "PurePosixPath", "str", "fspath", "abspath", "realpath", "normpath", "resolve",
                   "absolute", "as_posix"})
_JOINS = frozenset({"Path", "PurePath", "PurePosixPath", "join", "joinpath"})
#: ``os.pardir``, ``os.sep``: parts of a path that have a name.
_PARTS = {"pardir": "..", "sep": "/", "curdir": "."}


class _Texts:
    """The texts of one python file, each as it is when the file runs: a path
    or a text put together from pieces is one text, a name that is given its
    value once (alone or beside others, ``A, B = "a", "b"``) stands for that
    value, and ``__file__`` is the file. What is
    not known (an argument, an imported name) is ``_UNKNOWN`` in its place.
    A docstring is not a text of the code."""

    def __init__(self, path: str, tree: ast.AST) -> None:
        self.path = path
        nodes = list(ast.walk(tree))
        given: dict[str, list[ast.AST]] = {}
        for node in nodes:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                given.setdefault(node.id, [])
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    both = isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List))
                    pairs = zip(target.elts, node.value.elts) if both and len(target.elts) == len(node.value.elts) else [(target, node.value)]
                    for name, value in pairs:
                        if isinstance(name, ast.Name):
                            given.setdefault(name.id, []).append(value)
        stored = [n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        stored += [n.arg for n in nodes if isinstance(n, ast.arg)]
        self.values = {name: v[0] for name, v in given.items() if len(v) == 1 and stored.count(name) == 1}
        self.used: set[int] = {id(n.value) for n in nodes if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
        self.found: set[str] = set()
        for node in nodes:  # the outer ones first: a piece of a text is not a text of its own
            if id(node) not in self.used and isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
                before = set(self.used)
                text = self.read(node)
                if _NO_TEXT in text:  # no text as a whole: what stands inside it is read on its own
                    self.used = before | {id(node)}
                elif text.strip(_UNKNOWN + "/.") or text.count(_UNKNOWN) > 1:
                    self.found.add(text)

    def read(self, node: ast.AST, within: tuple[str, ...] = ()) -> str:
        """The text ``node`` gives. ``within``: the names being read, for one
        that is made from itself."""
        if not within:
            self.used.add(id(node))
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else _NO_TEXT
        if isinstance(node, ast.Name):
            if node.id == "__file__":
                return self.path
            value = None if node.id in within else self.values.get(node.id)
            return self.read(value, (*within, node.id)) if value is not None else _UNKNOWN
        if isinstance(node, ast.JoinedStr):
            return "".join(self._said(v, within) if isinstance(v, ast.FormattedValue) else self.read(v, within) for v in node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            between = "/" if isinstance(node.op, ast.Div) else ""
            return self.read(node.left, within) + between + self.read(node.right, within)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            return _above(self.read(node.value, within), 1)
        if isinstance(node, ast.Attribute) and node.attr in _PARTS:
            return _PARTS[node.attr]
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents"
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int)):
            return _above(self.read(node.value.value, within), node.slice.value + 1)
        if isinstance(node, ast.Call):
            return self._called(node, within)
        return _UNKNOWN if isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred, ast.IfExp, ast.NamedExpr, ast.Await)) else _NO_TEXT

    def _said(self, node: ast.AST, within: tuple[str, ...]) -> str:
        """What ``node`` is once it is written into a text (``f"{n}"``,
        ``str(n)``): a number is its digits, and what is no text there is a
        part that is not known."""
        if isinstance(node, ast.FormattedValue):
            return self._said(node.value, within) if node.format_spec is None and node.conversion == -1 else _UNKNOWN
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return str(node.value)
        value = self.values.get(node.id) if isinstance(node, ast.Name) and node.id not in within else None
        text = self._said(value, (*within, node.id)) if value is not None else self.read(node, within)
        return _UNKNOWN if _NO_TEXT in text else text

    def _called(self, node: ast.Call, within: tuple[str, ...]) -> str:
        of = node.func.value if isinstance(node.func, ast.Attribute) else None
        name = node.func.attr if of is not None else getattr(node.func, "id", "")
        if name == "join" and isinstance(of, ast.Constant):
            return _UNKNOWN  # ", ".join(...)
        if name in _JOINS and (len(node.args) > 1 or name == "joinpath"):
            parts = [*([of] if name == "joinpath" else []), *node.args]
            return "/".join(self.read(p, within) for p in parts)
        if name == "dirname" and len(node.args) == 1:
            return _above(self.read(node.args[0], within), 1)
        if name == "with_name" and len(node.args) == 1 and of is not None:
            return _above(self.read(of, within), 1) + "/" + self.read(node.args[0], within)
        if name == "str" and len(node.args) == 1:
            return self._said(node.args[0], within)
        if name in _SAME and len(node.args) == 1:
            return self.read(node.args[0], within)
        if name in _SAME and not node.args and of is not None:
            return self.read(of, within)
        return _UNKNOWN


def _above(path: str, steps: int) -> str:
    """The folder ``steps`` above; the root of the repository is ``.``, and
    what is above that is not known."""
    for _ in range(steps):
        if path in (".", _UNKNOWN):
            return _UNKNOWN
        path = posixpath.dirname(path) or "."
    return path


@dataclass
class Names:
    """What one python file names: the modules it imports, the paths and
    modules its texts hold whole, those with a part that is not known, and
    its texts."""

    path: str
    imported: set[str]
    whole: set[str]
    #: Paths whose beginning is not known, from there on.
    ends: set[str]
    #: Paths and modules with a part that is not known: whether what stands
    #: before them is not known either, and the parts that are, in their order.
    partly: list[tuple[bool, tuple[str, ...]]]
    texts: set[str]

    def names(self, target: str) -> bool:
        """Whether this file imports ``target``, or names it: by its whole
        path from the root of the repository, or, after a beginning that is
        not known, by its last part or more; or by its dotted name."""
        parts = target.split("/")
        if target in self.whole or any("/".join(parts[n:]) in self.ends for n in range(len(parts))):
            return True
        module = dotted(target) if target.endswith(".py") else ""
        if module:
            folder, _, last = module.rpartition(".")
            above = "/".join(parts[:-1])  # a folder put on the path: what is in it is imported by its bare name
            if module in self.imported or (last in self.imported and (
                    above == posixpath.dirname(self.path) or above in self.whole or above in self.ends)):
                return True
            if folder and any(t == module or t.startswith(module + ".") for t in self.whole):
                return True
        return any(self._filled(target, after, known) or ("." in module and not after and self._filled(module, False, known, True))
                   for after, known in self.partly)

    def _filled(self, text: str, after: bool, known: tuple[str, ...], inside: bool = False) -> bool:
        """Whether ``text`` is the ``known`` parts in their order with, between
        each two, nothing or a text this file holds; a part put in later may
        be several folders deep. ``after``: the parts may begin at any folder.
        ``inside``: ``text`` is a module, and the parts may go on to name what
        is inside it (``app.core.store.`` and a function put in later)."""
        if after:
            starts = [0, *(n + 1 for n, c in enumerate(text) if c == "/")] if text else []
            return any(self._filled(text[n:], False, known) for n in starts)
        if inside and known[0].startswith(text + "."):
            return True
        if not text.startswith(known[0]):
            return False
        rest = text[len(known[0]):]
        if len(known) == 1:
            return not rest
        if inside and rest and any(put.startswith(rest + ".") for put in self.texts):
            return True
        return any((not n or rest[:n] in self.texts) and self._filled(rest[n:], False, known[1:], inside)
                   for n in range(len(rest) + 1))


def names_in(path: str, text: str) -> Names:
    """Read ``Names`` from a file. A comment and a docstring name nothing.
    ``from a import b`` is both ``a`` and ``a.b``: ``b`` may be a module."""
    tree = ast.parse(text.removeprefix("\ufeff"), filename=path)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = path.split("/")[:-node.level] if node.level else []
            of = ".".join([*above, *([node.module] if node.module else [])])
            imported.add(of)
            imported.update(f"{of}.{a.name}" for a in node.names)
    imported = {".".join(name.split(".")[:n]) for name in imported for n in range(1, name.count(".") + 2)}
    texts = _Texts(path, tree).found
    out = Names(path, imported, set(), set(), [], texts)
    for token in {t for text in texts for t in (*_NOT_IN_A_PATH.split(text), text)}:
        token = posixpath.normpath(token.rstrip(".")) if token.rstrip(".") else ""
        rest = re.sub(rf"^(?:{_UNKNOWN}*/|\.\./)+", "", token)
        if not token.strip(_UNKNOWN + "/."):
            if token.count(_UNKNOWN) > 1:  # folder() / name: a text of this file may be the whole name
                out.partly.append((True, ("", "")))
            continue
        _name(out, rest, after=rest != token)
        if rest[:1] == _UNKNOWN:
            _name(out, rest.lstrip(_UNKNOWN), after=True)  # root + "deep/thing.py": the end of a path
            _name(out, rest, after=True)  # root + stem + ".md": a name put in under a folder not known
    return out


def _name(out: Names, rest: str, *, after: bool) -> None:
    """Put one path or module of a text into ``out``. ``after``: what stands
    before it is not known, so it is the end of what it names."""
    if not rest.strip(_UNKNOWN + "/."):
        return
    if _UNKNOWN in rest:
        out.partly.append((after, tuple(re.split(f"{_UNKNOWN}+", rest))))
    else:
        out.whole.add(rest)
        if after:
            out.ends.add(rest)


def always_with(changed: Iterable[str]) -> set[str]:
    """The tests a change under a watched path is always run with."""
    paths = list(changed)
    picked: set[str] = set()
    for watched, tests in ALWAYS_WITH:
        if any(p == w or p.startswith(w) for p in paths for w in watched):
            picked.update(tests)
    return picked


def tests_for(changed: Sequence[str], sources: dict[str, str]) -> list[str]:
    """The test files to run for a change: each changed test file, each test
    that imports or names a changed file (``Names.names``), and
    ``always_with``. ``sources`` is every python file under ``tests`` and its
    text: a test that uses a helper stands on what the helper names. A changed
    ``conftest.py`` brings every test beside and below it; one that only
    imports what changed brings none, or a change to a store it opens would be
    a run of the whole suite. Only test files that exist are returned, sorted."""
    read = {path: names_in(path, text) for path, text in sources.items()}
    reached = {p for p in changed if p in sources}
    todo = list(changed)
    while todo:
        target = todo.pop()
        more = {p for p, one in read.items() if p not in reached and one.names(target)}
        reached |= more
        todo += [p for p in more if not p.endswith("conftest.py")]
    folders = tuple(p.removesuffix("conftest.py") for p in changed if p.rpartition("/")[2] == "conftest.py")
    picked = reached | {p for p in sources if folders and p.startswith(folders)}
    picked |= {t for t in always_with(changed) if t in sources}
    return sorted(p for p in picked if p.rpartition("/")[2].startswith("test_"))


def _per_test_limit() -> list[str]:
    """CI stops a test at 120 seconds; the same limit here when the plugin
    that gives it is installed."""
    import importlib.util

    return ["--timeout=120"] if importlib.util.find_spec("pytest_timeout") else []


def plan(base: str, changed: Sequence[str], tests: Sequence[str], *,
         mutants: bool = True, minutes: int = 25, python: str = sys.executable) -> list[Step]:
    """Every step for this change, in the order they run."""
    gate = [python, "scripts/mutation_gate.py", "--base", base, "--src", "app", "--tests", "tests"]
    steps = [
        Step("this machine has the pinned packages", [python, "scripts/before_push.py", "--pins"]),
        Step("two-input test lint", [*gate, "--lint-only"]),
        Step("no new hardwiring", [python, "scripts/scan_hardwiring.py"]),
        Step("no silent exception", [python, "scripts/scan_exception_pass.py"]),
        Step("no hollow function", [python, "scripts/audit_stubs.py"]),
        Step("repo hygiene", [python, "scripts/scan_repo_hygiene.py"]),
        Step("kernel packs", [python, "scripts/check_kernel_packs.py"]),
        Step("catalogue files", [python, "scripts/build_catalogue_json.py", "--check"]),
    ]
    for profile, env in PROFILES.items():
        if tests:
            steps.append(Step(f"tests that import the change ({profile}, {len(tests)} files)",
                              [python, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider", *_per_test_limit()],
                              env={**_TEST_ENV, **env}))
    if mutants and any(p.startswith("app/") and p.endswith(".py") for p in changed):
        steps.append(Step("mutation gate on the changed functions", [*gate, "--mutants-only"],
                          env={**_TEST_ENV, **PROFILES["production-like"]}, limit=minutes * 60))
    return steps


def verdict(returncode: int | None, timed_out: bool) -> str:
    """A step that was stopped is NOT FINISHED, whatever it had printed."""
    if timed_out or returncode is None:
        return NOT_FINISHED
    return PASS if returncode == 0 else FAIL


def left_changed(before: str, after: str) -> list[str]:
    """The paths ``git status --porcelain`` lists after a step that it did
    not list before it: what the step left rewritten on disk."""
    was = set(before.splitlines())
    return sorted(line[3:] for line in after.splitlines() if line and line not in was)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def _run(step: Step) -> tuple[str, float, str]:
    started = time.monotonic()
    try:
        done = subprocess.run(step.command, cwd=ROOT, env={**os.environ, **step.env},
                              capture_output=True, text=True, timeout=step.limit or None, check=False)
        result, tail = verdict(done.returncode, False), (done.stdout + done.stderr)[-1500:]
    except subprocess.TimeoutExpired as stopped:
        said = stopped.stdout or b""
        result, tail = verdict(None, True), (said.decode("utf-8", "replace") if isinstance(said, bytes) else said)[-800:]
    return result, time.monotonic() - started, tail


def run(steps: Sequence[Step], *, run_step: Callable[[Step], tuple[str, float, str]] = _run,
        status: Callable[[], str] = lambda: _git("status", "--porcelain"),
        out: Callable[[str], None] = print) -> int:
    """Run every step, say each on one line, and return the exit code. The
    tree is compared before and after: what a step left changed is a failure
    named by path."""
    before = status()
    failed = 0
    for step in steps:
        result, seconds, tail = run_step(step)
        out(f"{result:<12} {step.name}  ({seconds:.0f}s)")
        if result != PASS:
            failed += 1
            for line in tail.strip().splitlines()[-12:]:
                out(f"    {line}")
    left = left_changed(before, status())
    if left:
        failed += 1
        out(f"{FAIL:<12} the working tree is not as it was: a step left these rewritten on disk")
        for path in left:
            out(f"    {path}   (git checkout -- {path} before any commit)")
    else:
        out(f"{PASS:<12} the working tree is as it was")
    out("READY TO PUSH" if not failed else f"NOT READY: {failed} step(s) did not pass")
    return 0 if not failed else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The checks a pull request fails on, run before the push.")
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--minutes", type=int, default=25, help="time limit of the mutation gate")
    ap.add_argument("--no-mutants", action="store_true", help="leave the mutation gate out")
    ap.add_argument("--pins", action="store_true", help=f"only compare this machine with {PINS_FILE}")
    args = ap.parse_args(argv)
    if args.pins:
        return check_pins((ROOT / PINS_FILE).read_text(encoding="utf-8"),
                          python=f"{sys.version_info.major}.{sys.version_info.minor}")
    changed = [p for p in _git("diff", "--name-only", f"{args.base}...HEAD").splitlines() if p]
    changed += [line[3:] for line in _git("status", "--porcelain").splitlines() if line[3:] not in changed]
    sources = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="replace")
               for p in sorted((ROOT / "tests").rglob("*.py"))}
    tests = tests_for(changed, sources)
    print(f"{len(changed)} changed file(s) against {args.base}; {len(tests)} test file(s) import the change")
    return run(plan(args.base, changed, tests, mutants=not args.no_mutants, minutes=args.minutes))


if __name__ == "__main__":
    raise SystemExit(main())
