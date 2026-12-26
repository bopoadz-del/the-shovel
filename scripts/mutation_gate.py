#!/usr/bin/env python3
"""CI-M -- mutation gate + two-input test lint (ORDERS_29OCT_1710Z-B).

Gate 1 (mutants): for every function CHANGED in ``base...HEAD`` under the
source roots, apply the standard mutants one at a time --

* ``constant_return``   the body becomes ``return None``
* ``drop_rule``         the first ``if`` is removed (its branch never runs)
* ``swallow_exception`` the first ``raise`` becomes ``pass``
* ``bypass_dispatcher`` the first dispatch-like call (``execute`` /
                        ``dispatch*`` / ``route*`` / ``handle*``) is replaced
                        by its first argument

-- and run the tests that reference the function's module: the ones the diff
itself changes first, then the others (``--workers`` spreads them over the
cores, the tests marked ``serial`` alone after them). A mutant the
suite does not kill FAILS the PR. A changed function no test references is
a FAIL too (nothing can kill its mutants). No allowlists.

Gate 2 (lint): every NEW test function in the diff that asserts a computed
value (``assert ... == ...`` / ``!=``) must be ``pytest.mark.parametrize``d
with >= 2 distinct inputs.

Stdlib only. Writes a markdown summary to ``--summary`` (posted on the PR
by the workflow) and exits 1 on any red.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MUTANTS = ("constant_return", "drop_rule", "swallow_exception", "bypass_dispatcher")
DISPATCH_RE = re.compile(r"^(execute|dispatch\w*|route\w*|handle\w*|call_block|run_block)$")
TEST_TIMEOUT_S = 600


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def changed_lines(base: str, repo: Path, roots: Sequence[str]) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    diff = git("diff", "--unified=0", f"{base}...HEAD", "--", *roots, cwd=repo)
    cur: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            p = line[4:]
            cur = p[2:] if p.startswith("b/") and p.endswith(".py") else None
        elif cur and line.startswith("@@"):
            m = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if m:
                start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
                out.setdefault(cur, set()).update(range(start, start + max(n, 1)))
    return out


def functions_touching(tree: ast.AST, lines: set[int]) -> list[ast.FunctionDef]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            span = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            inner = {
                l for c in ast.walk(node) if c is not node and isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
                for l in range(c.lineno, (c.end_lineno or c.lineno) + 1)
            }
            if (span - inner) & lines:
                found.append(node)
    return found


def _is_generator(fn: ast.AST) -> bool:
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn))


def _is_trivial(fn: ast.FunctionDef) -> bool:
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))]
    return not body or all(isinstance(s, ast.Pass) for s in body)


def mutate(fn: ast.FunctionDef, kind: str) -> bool:
    """Mutate ``fn`` in place. False when the mutant does not apply."""
    doc = fn.body[:1] if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant) else []
    if kind == "constant_return":
        if _is_generator(fn) or _is_trivial(fn):
            return False
        fn.body = doc + [ast.Return(value=ast.Constant(value=None))]
        return True
    for parent in ast.walk(fn):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(parent, field, None)
            if not isinstance(stmts, list):
                continue
            for i, s in enumerate(stmts):
                if kind == "drop_rule" and isinstance(s, ast.If):
                    stmts[i : i + 1] = s.orelse or [ast.Pass()]
                    return True
                if kind == "swallow_exception" and isinstance(s, ast.Raise):
                    stmts[i] = ast.Pass()
                    return True
    if kind == "bypass_dispatcher":
        for node in ast.walk(fn):
            for name, val in ast.iter_fields(node):
                if isinstance(val, ast.Call) and val.args:
                    f = val.func
                    fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
                    if DISPATCH_RE.match(fname or ""):
                        setattr(node, name, val.args[0])
                        return True
    return False


def module_tokens(path: str, src_roots: Sequence[str], repo: Path | None = None) -> list[str]:
    p = Path(path)
    prefix: list[str] = []
    for root in src_roots:
        try:
            rel = p.relative_to(root)
            # The import name starts at the root's own package: backend/app/x.py -> app.x
            # ...only when the root is itself a package (src/ layouts are not).
            if ((repo or Path.cwd()) / root / "__init__.py").is_file():
                prefix = [Path(root).name]
            break
        except ValueError:
            continue
    else:
        rel = p
    parts = prefix + list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return [".".join(parts)] if parts else []


def _module_refs(text: str, tok: str) -> bool:
    """True when ``text`` references module ``tok`` by dotted name or by any
    import form: ``import a.b.c``, ``from a.b.c import``, or the submodule
    import ``from a.b import c`` (and ``... as alias``)."""
    leaf = tok.split(".")[-1]
    if tok in text:
        return True
    if re.search(rf"\bimport\s+{re.escape(tok)}\b", text):
        return True
    if re.search(rf"\bfrom\s+{re.escape(tok)}\s+import\b", text):
        return True
    pkg = tok.rsplit(".", 1)[0]
    if pkg and re.search(rf"\bfrom\s+{re.escape(pkg)}\s+import\s+[^\r\n#]*\b{re.escape(leaf)}\b", text):
        return True
    return False


def _callers_in_module(src: str, fn_name: str) -> set[str]:
    """Function names in ``src`` that transitively call ``fn_name`` (within
    the module), including ``fn_name`` itself.

    A test that names any of these can observe a mutant of ``fn_name`` even
    when it never spells ``fn_name``: helper functions are exercised through
    their callers, so a mutant of ``execute`` is killed by the test that names
    ``fee`` when ``fee`` calls ``execute``. Keeping this graph intra-module is
    what stops a hot module (``vector_store``, ``doc_index``) from matching
    every file that merely imports it, while not dropping any indirect killer.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {fn_name}
    defs: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[node.name] = node
    calls: dict[str, set[str]] = {}
    for name, node in defs.items():
        called: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Name):
                    called.add(fn.id)
                elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    called.add(fn.attr)
        calls[name] = called & set(defs)
    reachable = {fn_name}
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            if name not in reachable and callees & reachable:
                reachable.add(name)
                changed = True
    return reachable


def tests_for(path: str, fn_name: str, repo: Path, test_roots: Sequence[str], src_roots: Sequence[str]) -> list[str]:
    """Test files that can kill a mutant of ``fn_name``.

    A killer must reference the function's module (dotted path or any import
    form) AND name ``fn_name`` or any in-module function that transitively
    calls it. Naming the function (or one of its callers) stops a hot module
    from matching every file that merely imports it -- which ran nearly the
    whole suite per mutant and blew the job ceiling -- without dropping a
    legitimate indirect killer.
    """
    toks = module_tokens(path, src_roots, repo)
    try:
        src = (repo / path).read_text("utf-8", "replace")
    except OSError:
        src = ""
    callers = _callers_in_module(src, fn_name)
    name_re = re.compile(r"\b(?:" + "|".join(re.escape(c) for c in sorted(callers)) + r")\b")
    hits = []
    for root in test_roots:
        for t in sorted((repo / root).rglob("test_*.py")):
            text = t.read_text("utf-8", "replace")
            if not name_re.search(text):
                continue
            if any(_module_refs(text, tok) for tok in toks):
                hits.append(str(t.relative_to(repo)))
    return list(dict.fromkeys(hits))


def is_test_file(path: str) -> bool:
    """Test modules are the killers, never the mutated."""
    name = Path(path).name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


#: The only green outcome. Survived, uncovered and timeout are all red.
GREEN_OUTCOMES = frozenset({"killed"})


def is_red(outcome: str) -> bool:
    return outcome not in GREEN_OUTCOMES


def exit_code(results: Sequence[MutantResult], lint: Sequence[str]) -> int:
    """Non-zero on any red mutant result OR any lint finding."""
    return 1 if (any(is_red(r.outcome) for r in results) or lint) else 0


@dataclass
class MutantResult:
    path: str
    function: str
    mutant: str
    outcome: str  # killed | survived | uncovered | timeout


def stages(repo: Path, tests: Sequence[str], workdir: str, own: set[str], workers: str) -> list[list[str]]:
    """``tests`` as pytest arguments, in the order that finds a kill soonest.

    Every file is in it. The ones in ``own`` (changed by the pull request) come
    first: they were written for the change. The others follow, on ``workers``
    cores when there are several; a test marked ``serial`` measures time, so it
    never runs beside another."""
    first = [t for t in tests if t in own]
    rest = [t for t in tests if t not in own]
    found = [first] if first else []
    if workers and len(rest) > 1:
        found.append(["-n", workers, "--dist", "loadfile", "-m", "not serial", *rest])
        alone = [t for t in rest if "mark.serial" in (repo / workdir / t).read_text("utf-8", "replace")]
        found += [["-m", "serial", *alone]] if alone else []
    elif rest:
        found.append(rest)
    return found


def run_tests(repo: Path, tests: Sequence[str], workdir: str, pytest_args: Sequence[str],
              own: frozenset[str] = frozenset(), workers: str = "") -> str:
    """Outcome of the suite against a mutant: ``survived`` (suite passed),
    ``killed`` (suite failed) or ``timeout`` -- a hang proves nothing, so it
    is reported as its own red outcome, never counted as a kill. Neither does
    a stage in which no test was selected (pytest's exit 5)."""
    end = time.monotonic() + TEST_TIMEOUT_S
    for stage in stages(repo, tests, workdir, set(own), workers):
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *pytest_args, *stage],
                check=False, cwd=repo / workdir, capture_output=True, text=True, timeout=max(end - time.monotonic(), 1),
            )
        except subprocess.TimeoutExpired:
            print(f"mutation_gate: suite timed out after {TEST_TIMEOUT_S}s: {list(tests)}", file=sys.stderr)
            return "timeout"
        if proc.returncode not in (0, 5):
            return "killed"
    return "survived"


def diff_key(repo: Path, base: str, roots: Sequence[str]) -> str:
    """A name for what the gate would judge: the pull request's own diff of the
    sources and the tests, and this script. The same diff on a newer base has
    the same name; line numbers and object ids are not part of it."""
    diff = git("diff", "--binary", "--no-color", "--no-ext-diff", f"{base}...HEAD", "--", *roots, cwd=repo)
    kept = [re.sub(r"^@@ .*? @@.*", "@@", line) for line in diff.split("\n") if not line.startswith("index ")]
    return hashlib.sha256("\n".join([*kept, Path(__file__).read_text("utf-8")]).encode("utf-8")).hexdigest()


def workdir_relative(tests: Sequence[str], workdir: str) -> list[str]:
    """Repo-relative test paths re-expressed from where pytest runs."""
    if workdir in ("", "."):
        return list(tests)
    return [str(Path(t).relative_to(workdir)) for t in tests]


def mutation_gate(repo: Path, base: str, src_roots: Sequence[str], test_roots: Sequence[str], workdir: str, pytest_args: Sequence[str], workers: str = "") -> list[MutantResult]:
    results: list[MutantResult] = []
    own = frozenset(workdir_relative(
        git("diff", "--name-only", "--diff-filter=AM", f"{base}...HEAD", "--", *test_roots, cwd=repo).split("\n")[:-1], workdir))
    for path, lines in sorted(changed_lines(base, repo, src_roots).items()):
        file = repo / path
        if not file.is_file() or is_test_file(path):
            continue
        original = file.read_text("utf-8")
        tree = ast.parse(original)
        targets = [f.name for f in functions_touching(tree, lines)]
        for fname in dict.fromkeys(targets):
            wd_rel = workdir_relative(tests_for(path, fname, repo, test_roots, src_roots), workdir)
            for kind in MUTANTS:
                mtree = copy.deepcopy(tree)
                fn = next(f for f in functions_touching(mtree, lines) if f.name == fname)
                if not mutate(fn, kind):
                    continue
                if not wd_rel:
                    results.append(MutantResult(path, fname, kind, "uncovered"))
                    continue
                try:
                    file.write_text(ast.unparse(ast.fix_missing_locations(mtree)) + "\n", "utf-8")
                    outcome = run_tests(repo, wd_rel, workdir, pytest_args, own, workers)
                finally:
                    file.write_text(original, "utf-8")
                results.append(MutantResult(path, fname, kind, outcome))
    return results


# --- Gate 2: two-input lint --------------------------------------------------

def _param_cases(fn: ast.FunctionDef) -> int:
    best = 0
    for d in fn.decorator_list:
        if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize" and len(d.args) >= 2:
            vals = d.args[1]
            if isinstance(vals, (ast.List, ast.Tuple)):
                distinct = {ast.dump(e) for e in vals.elts}
                best = max(best, len(distinct))
            else:
                best = max(best, 2)  # a computed case list: counted by pytest, trusted as >1 only if non-literal
    return best


def _asserts_value(fn: ast.FunctionDef) -> bool:
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Assert)
            and isinstance(n.test, ast.Compare)
            and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in n.test.ops)
        ):
            return True
    return False


def _test_fns(src: str) -> dict[str, ast.FunctionDef]:
    # A test file that does not parse is not linted around: the SyntaxError
    # propagates and the gate goes red with it.
    tree = ast.parse(src)
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
            out[n.name] = n
    return out


def targeted_tests(repo: Path, base: str, src_roots: Sequence[str], test_roots: Sequence[str]) -> list[str]:
    """Union of test files that reference any function changed in base...HEAD.

    This is the FAST-path selection (draft PRs): run the tests that actually
    exercise the changed code, without the full suite or the mutants. A changed
    source function with no referencing test is simply not selected here -- the
    ready-state mutation gate is what fails an uncovered function, not this
    fast selector.
    """
    hits: set[str] = set()
    for path, lines in sorted(changed_lines(base, repo, src_roots).items()):
        file = repo / path
        if not file.is_file() or is_test_file(path):
            continue
        try:
            tree = ast.parse(file.read_text("utf-8"))
        except SyntaxError:
            # An unparsable changed file is surfaced by the ready-state gates;
            # the fast path just has nothing to target from it.
            continue
        for fname in dict.fromkeys(f.name for f in functions_touching(tree, lines)):
            hits.update(tests_for(path, fname, repo, test_roots, src_roots))
    return sorted(hits)


def lint_two_inputs(repo: Path, base: str, test_roots: Sequence[str]) -> list[str]:
    bad = []
    names = git("diff", "--name-only", "--diff-filter=AM", f"{base}...HEAD", "--", *test_roots, cwd=repo).split()
    for path in names:
        if not re.search(r"(^|/)test_[^/]*\.py$", path):
            continue
        try:
            old = git("show", f"{base}:{path}", cwd=repo)
        except subprocess.CalledProcessError:
            old = ""
        before = set(_test_fns(old))
        for name, fn in _test_fns((repo / path).read_text("utf-8")).items():
            if name in before or not _asserts_value(fn):
                continue
            if _param_cases(fn) < 2:
                bad.append(f"{path}::{name}")
    return bad


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--src", action="append", required=True, help="source root(s) to mutate")
    ap.add_argument("--tests", action="append", required=True, help="test root(s)")
    ap.add_argument("--workdir", default=".", help="directory pytest runs from")
    ap.add_argument("--summary", default="")
    ap.add_argument("--pytest-arg", action="append", default=[])
    ap.add_argument("--lint-only", action="store_true", help="run the two-input test lint and exit")
    ap.add_argument(
        "--print-tests", action="store_true", help="print the targeted tests for changed files and exit"
    )
    ap.add_argument("--mutants-only", action="store_true", help="leave the two-input lint to its own run (--lint-only)")
    ap.add_argument("--workers", default="", help="pytest-xdist workers for the tests the diff does not change")
    ap.add_argument("--print-key", action="store_true", help="print the name of what would be judged and exit")
    a = ap.parse_args(argv)
    repo = Path(git("rev-parse", "--show-toplevel", cwd=Path.cwd()).strip())

    if a.print_key:
        print(diff_key(repo, a.base, [*a.src, *a.tests]))
        return 0

    if a.workers and importlib.util.find_spec("xdist") is None:
        # Pytest would refuse its arguments, and a refusal is not a kill.
        ap.error("--workers needs pytest-xdist")

    if a.lint_only:
        lint = lint_two_inputs(repo, a.base, a.tests)
        print(f"Two-input test lint: {len(lint)} new single-input value tests")
        for t in lint:
            print(f"FAIL: {t} (needs parametrize with >= 2 distinct inputs)")
        return 1 if lint else 0

    if a.print_tests:
        for t in targeted_tests(repo, a.base, a.src, a.tests):
            print(t)
        return 0

    results = mutation_gate(repo, a.base, a.src, a.tests, a.workdir, a.pytest_arg, a.workers)
    lint = [] if a.mutants_only else lint_two_inputs(repo, a.base, a.tests)
    red = [r for r in results if is_red(r.outcome)]
    lines = ["## CI-M mutation gate", "", f"Mutants run: {len(results)}; killed: {len(results) - len(red)}; red: {len(red)}", ""]
    lines += [f"- {r.outcome.upper()}: `{r.path}::{r.function}` mutant `{r.mutant}`" for r in red]
    if not a.mutants_only:
        lines += ["", "## Two-input test lint", "", f"New single-input value tests: {len(lint)}"]
    lines += [f"- FAIL: `{t}` (needs parametrize with >= 2 distinct inputs)" for t in lint]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.summary:
        Path(a.summary).write_text(text, "utf-8")
    return exit_code(results, lint)


if __name__ == "__main__":
    sys.exit(main())
