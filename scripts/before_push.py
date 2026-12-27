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

1. the two-input test lint;
2. the scans a pull request is blocked on (hardwiring, silent exceptions,
   hollow functions, repo hygiene);
3. the pack check and the catalogue check;
4. in both profiles, the tests that name what changed: every changed test
   file, every test that names a changed module or a changed function (so a
   test double of a function whose signature changed is run), and the tests
   that a change under a watched path has always tripped (``ALWAYS_WITH``);
5. the mutation gate on the changed functions, under a time limit: a gate
   that did not finish is NOT FINISHED, never a pass;
6. the working tree is as it was before step 5: a gate that was stopped
   leaves the files it was rewriting on disk, and a commit after it would
   carry them.

It changes nothing and pushes nothing. Exit 0 only when every step passed.
"""
from __future__ import annotations

import argparse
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

_DEF = re.compile(r"^\+\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
_HUNK_DEF = re.compile(r"^@@.*@@\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
#: Names too common to select a test by.
_COMMON = frozenset({"main", "run", "get", "load", "read", "write", "check", "test", "setup", "handle"})


@dataclass
class Step:
    name: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    #: Seconds before the step is stopped and reported NOT FINISHED; 0 = no limit.
    limit: int = 0


def changed_names(diff: str) -> set[str]:
    """The functions a diff defines or changes inside: every ``def`` on an added
    line, and the function each hunk header names. Short and common names are
    left out: they would select every test."""
    names: set[str] = set()
    for line in diff.splitlines():
        m = _DEF.match(line) or _HUNK_DEF.match(line)
        if m:
            names.add(m.group(1))
    return {n for n in names if len(n) > 4 and n not in _COMMON}


def module_names(changed: Iterable[str]) -> set[str]:
    """What a test would write to name a changed python file: its dotted
    module (``app.core.projects``) and its path."""
    out: set[str] = set()
    for path in changed:
        if path.endswith(".py") and not path.startswith("tests/"):
            out.add(path)
            out.add(path[:-3].replace("/", "."))
    return out


def always_with(changed: Iterable[str]) -> set[str]:
    """The tests a change under a watched path is always run with."""
    paths = list(changed)
    picked: set[str] = set()
    for watched, tests in ALWAYS_WITH:
        if any(p == w or p.startswith(w) for p in paths for w in watched):
            picked.update(tests)
    return picked


def tests_for(changed: Sequence[str], names: set[str], test_texts: dict[str, str]) -> list[str]:
    """The test files to run for a change: each changed test file, each test
    that names a changed module or a changed function, and ``always_with``.
    ``test_texts`` is every test file's path and text. Only files that exist
    are returned, sorted."""
    picked = {p for p in changed if p in test_texts}
    modules = module_names(changed)
    words = [re.compile(rf"(?<!\w){re.escape(n)}(?!\w)") for n in sorted(names)]
    for path, text in test_texts.items():
        if any(m in text for m in modules) or any(w.search(text) for w in words):
            picked.add(path)
    picked |= {t for t in always_with(changed) if t in test_texts}
    return sorted(picked)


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
            steps.append(Step(f"tests that name the change ({profile}, {len(tests)} files)",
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
    args = ap.parse_args(argv)
    changed = [p for p in _git("diff", "--name-only", f"{args.base}...HEAD").splitlines() if p]
    changed += [line[3:] for line in _git("status", "--porcelain").splitlines() if line[3:] not in changed]
    names = changed_names(_git("diff", f"{args.base}...HEAD") + _git("diff"))
    texts = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8", errors="replace")
             for p in sorted((ROOT / "tests").rglob("test_*.py"))}
    tests = tests_for(changed, names, texts)
    print(f"{len(changed)} changed file(s) against {args.base}; {len(tests)} test file(s) name the change")
    return run(plan(args.base, changed, tests, mutants=not args.no_mutants, minutes=args.minutes))


if __name__ == "__main__":
    raise SystemExit(main())
