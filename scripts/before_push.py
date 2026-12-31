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
   file, every test that imports a changed file or opens it by its path,
   itself or through a helper under ``tests/`` (so a test double of a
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


def imports_and_paths(path: str, text: str) -> tuple[set[str], set[str]]:
    """What a python file stands on: every dotted name it imports, with the
    packages above it, and every text in it that can name a file or a module
    (``import_module``, ``setattr("app.core.x.f", ...)``, a script it starts).
    A comment and a docstring name nothing. ``from a import b`` is both
    ``a`` and ``a.b``: ``b`` may be a module."""
    imported: set[str] = set()
    texts: set[str] = set()
    tree = ast.parse(text.removeprefix("\ufeff"), filename=path)
    said = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}  # a text on its own: a docstring
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = path.split("/")[:-node.level] if node.level else []
            of = ".".join([*above, *([node.module] if node.module else [])])
            imported.add(of)
            imported.update(f"{of}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in said:
            texts.add(node.value)
    return {".".join(name.split(".")[:n]) for name in imported for n in range(1, name.count(".") + 2)}, texts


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
    that imports a changed file or opens one by its path, and
    ``always_with``. ``sources`` is every python file under ``tests`` and its
    text: a test that imports a helper stands on what the helper imports.
    A changed ``conftest.py`` brings every test beside and below it; one that
    only imports what changed brings none, or a change to a store it opens
    would be a run of the whole suite. Only test files that exist are
    returned, sorted."""
    names = {dotted(p) for p in changed if p.endswith(".py")}
    alternatives = "|".join(re.escape(n) for n in sorted(names | set(changed), key=len, reverse=True))
    opened = re.compile(rf"(?<![\w./]){'(?:' + alternatives + ')'}(?!\w)") if alternatives else None
    imported: dict[str, set[str]] = {}
    reached = {p for p in changed if p in sources}
    for path, text in sources.items():
        imported[path], texts = imports_and_paths(path, text)
        if imported[path] & names or (opened and any(opened.search(t) for t in texts)):
            reached.add(path)
    helpers = {dotted(p): p for p in sources if not p.endswith("/conftest.py")}
    grew = True
    while grew:
        through = {name for name, path in helpers.items() if path in reached}
        more = {p for p in sources if p not in reached and imported[p] & through}
        reached |= more
        grew = bool(more)
    folders = tuple(p.removesuffix("conftest.py") for p in changed if p.endswith("/conftest.py"))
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
