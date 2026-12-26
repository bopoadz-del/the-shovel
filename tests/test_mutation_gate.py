"""CI-M: the mutation gate reddens on a surviving mutant and an untested
function, and the lint reddens on a new single-input value test."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

GATE = next(p / "scripts" / "mutation_gate.py" for p in Path(__file__).resolve().parents if (p / "scripts" / "mutation_gate.py").is_file())
spec = importlib.util.spec_from_file_location("mutation_gate", GATE)
mg = importlib.util.module_from_spec(spec)
sys.modules["mutation_gate"] = mg
spec.loader.exec_module(mg)

FN = (
    "def fee(amount, rate):\n"
    "    if amount < 0:\n"
    "        raise ValueError('negative')\n"
    "    return execute(amount) * rate\n\n"
    "def execute(x):\n"
    "    return x + 1\n"
)
STRONG = (
    "import pytest\nfrom pkg.calc import fee\n\n"
    "@pytest.mark.parametrize('a,r,want', [(10, 2, 22), (3, 3, 12)])\n"
    "def test_fee(a, r, want):\n    assert fee(a, r) == want\n\n"
    "def test_negative():\n    with pytest.raises(ValueError):\n        fee(-1, 2)\n"
)
WEAK = "from pkg.calc import fee\n\ndef test_fee_runs():\n    fee(10, 2)\n"


def _repo(tmp: Path, test_src: str) -> Path:
    (tmp / "src" / "pkg").mkdir(parents=True)
    (tmp / "tests").mkdir()
    (tmp / "src" / "pkg" / "__init__.py").write_text("")
    (tmp / "src" / "pkg" / "calc.py").write_text("def fee(amount, rate):\n    return amount\n")
    (tmp / "tests" / "conftest.py").write_text("import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'src'))\n")
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp, check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    (tmp / "src" / "pkg" / "calc.py").write_text(FN)
    (tmp / "tests" / "test_calc.py").write_text(test_src)
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "head")
    return tmp


@pytest.mark.parametrize("tests,red", [(STRONG, set()), (WEAK, set(mg.MUTANTS) - {"bypass_dispatcher"})])
def test_mutants_killed_or_survive(tmp_path, tests, red):
    repo = _repo(tmp_path, tests)
    res = mg.mutation_gate(repo, "HEAD~1", ["src"], ["tests"], ".", [])
    survived = {r.mutant for r in res if r.function == "fee" and r.outcome != "killed"}
    assert {r.mutant for r in res if r.function == "fee"} == set(mg.MUTANTS)
    assert survived >= red and (not red or survived)
    if not red:
        assert survived == set()


@pytest.mark.parametrize("tests", [STRONG, WEAK])
def test_two_input_lint_passes_parametrized_or_valueless(tmp_path, tests):
    # STRONG: value test parametrized, raises-test asserts no value; WEAK asserts nothing.
    repo = _repo(tmp_path, tests)
    assert mg.lint_two_inputs(repo, "HEAD~1", ["tests"]) == []


@pytest.mark.parametrize("cases,ok", [("[(1, 1)]", False), ("[(1, 1), (2, 2)]", True)])
def test_lint_counts_distinct_cases(tmp_path, cases, ok):
    repo = _repo(tmp_path, STRONG)
    (repo / "tests" / "test_more.py").write_text(
        f"import pytest\n@pytest.mark.parametrize('a,b', {cases})\ndef test_eq(a, b):\n    assert a == b\n"
    )
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "more"], cwd=repo, check=True)
    assert (mg.lint_two_inputs(repo, "HEAD~2", ["tests"]) == []) is ok


@pytest.mark.parametrize("name", ["test_one", "test_two"])
def test_lint_reddens_unparametrized_value_test(tmp_path, name):
    repo = _repo(tmp_path, STRONG + f"\ndef {name}():\n    assert fee(1, 1) == 2\n")
    assert mg.lint_two_inputs(repo, "HEAD~1", ["tests"]) == [f"tests/test_calc.py::{name}"]


@pytest.mark.parametrize("tests", [STRONG, WEAK])
def test_untested_function_is_red(tmp_path, tests):
    repo = _repo(tmp_path, tests)
    (repo / "src" / "pkg" / "other.py").write_text("def lonely(x):\n    if x:\n        return 1\n    return 2\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "o"], cwd=repo, check=True)
    res = mg.mutation_gate(repo, "HEAD~2", ["src"], ["tests"], ".", [])
    assert any(r.function == "lonely" and r.outcome == "uncovered" for r in res)


@pytest.mark.parametrize("root,want", [("src", "pkg.calc"), ("src/pkg", "pkg.calc")])
def test_module_token_follows_package_root(tmp_path, root, want):
    repo = _repo(tmp_path, STRONG)
    assert mg.module_tokens("src/pkg/calc.py", [root], repo) == [want]


# --- G6 repair: timeout, SyntaxError, lint filters, mutate guards, main() --
import ast as _ast


def _commit(repo, msg="c"):
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg], cwd=repo, check=True)


@pytest.mark.parametrize("timeout", [1, 600])
def test_timeout_is_never_a_kill(tmp_path, monkeypatch, timeout):
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=timeout)

    monkeypatch.setattr(mg.subprocess, "run", hang)
    out = mg.run_tests(tmp_path, ["tests/test_x.py"], ".", [])
    assert out == "timeout" and out != "killed" and mg.is_red(out)


@pytest.mark.parametrize("rc,want", [(0, "survived"), (1, "killed"), (5, "survived")])
def test_run_tests_maps_returncode(tmp_path, monkeypatch, rc, want):
    monkeypatch.setattr(mg.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, rc, "", ""))
    assert mg.run_tests(tmp_path, ["t"], ".", []) == want


@pytest.mark.parametrize("outcome,red", [("killed", False), ("survived", True), ("uncovered", True), ("timeout", True)])
def test_every_non_kill_is_red(outcome, red):
    assert mg.is_red(outcome) is red


@pytest.mark.parametrize("src", ["def test_x(:\n", "def test_y()\n    pass\n"])
def test_syntax_error_is_not_swallowed(src):
    with pytest.raises(SyntaxError):
        mg._test_fns(src)


@pytest.mark.parametrize("src,names", [
    ("def test_a():\n    pass\ndef helper():\n    pass\n", ["test_a"]),
    ("async def test_b():\n    pass\nclass T:\n    def test_c(self):\n        pass\n", ["test_b", "test_c"]),
])
def test_test_fns_finds_test_functions_only(src, names):
    assert sorted(mg._test_fns(src)) == names


# Lint filters L1-L5
@pytest.mark.parametrize("fname", ["helpers.py", "test_notes.txt"])
def test_lint_l1_only_test_modules(tmp_path, fname):
    repo = _repo(tmp_path, STRONG)
    (repo / "tests" / fname).write_text("def test_z():\n    assert 1 == 1\n")
    _commit(repo)
    assert mg.lint_two_inputs(repo, "HEAD~2", ["tests"]) == []


@pytest.mark.parametrize("extra", ["\ndef test_old():\n    assert fee(1, 1) == 2\n", "\ndef test_old2():\n    assert fee(2, 1) != 9\n"])
def test_lint_l2_existing_tests_not_relinted(tmp_path, extra):
    repo = _repo(tmp_path, STRONG + extra)
    (repo / "tests" / "test_calc.py").write_text(STRONG + extra + "\n# touch\n")
    _commit(repo)
    assert mg.lint_two_inputs(repo, "HEAD~1", ["tests"]) == []


@pytest.mark.parametrize("op", ["==", "!="])
def test_lint_l3_catches_eq_and_neq(tmp_path, op):
    repo = _repo(tmp_path, STRONG + f"\ndef test_cmp():\n    assert fee(1, 1) {op} 3\n")
    assert mg.lint_two_inputs(repo, "HEAD~1", ["tests"]) == ["tests/test_calc.py::test_cmp"]


@pytest.mark.parametrize("op,rhs", [("<", "3"), ("is", "None"), ("in", "[2]")])
def test_lint_l4_ignores_non_value_compares(tmp_path, op, rhs):
    repo = _repo(tmp_path, STRONG + f"\ndef test_cmp():\n    assert fee(1, 1) {op} {rhs}\n")
    assert mg.lint_two_inputs(repo, "HEAD~1", ["tests"]) == []


@pytest.mark.parametrize("deco,n", [
    ("@pytest.mark.parametrize('a', [1, 1])", 1),
    ("@pytest.mark.parametrize('a', [1, 2, 3])", 3),
    ("@pytest.mark.parametrize('a', CASES)", 2),
    ("@pytest.mark.parametrize('a')", 0),
    ("@pytest.mark.skip('x')", 0),
])
def test_lint_l5_counts_distinct_parametrize_cases(deco, n):
    fn = _ast.parse(f"{deco}\ndef test_x(a):\n    assert a == a\n").body[0]
    assert mg._param_cases(fn) == n


# Mutate guards G1, G2, D1, N1, X1, W1, R1
def _fn(src):
    return _ast.parse(src).body[0]


@pytest.mark.parametrize("src,applies", [
    ("def f(x):\n    return x + 1\n", True),
    ("def f(x):\n    yield x\n", False),            # G1: generators keep their shape
    ("def f(x):\n    '''doc'''\n    pass\n", False),  # G2: trivial body has nothing to mutate
    ("def f(x):\n    '''doc'''\n", False),
])
def test_constant_return_guards(src, applies):
    fn = _fn(src)
    assert mg.mutate(fn, "constant_return") is applies
    if applies:
        assert _ast.unparse(fn.body[-1]) == "return None"


@pytest.mark.parametrize("src,applies,after", [
    ("def f(x):\n    if x:\n        return 1\n    return 2\n", True, "pass"),           # D1
    ("def f(x):\n    if x:\n        return 1\n    else:\n        return 3\n", True, "return 3"),
    ("def f(x):\n    return 2\n", False, "return 2"),
])
def test_drop_rule(src, applies, after):
    fn = _fn(src)
    assert mg.mutate(fn, "drop_rule") is applies
    assert _ast.unparse(fn.body[0]) == after


@pytest.mark.parametrize("src,applies", [
    ("def f(x):\n    raise ValueError(x)\n", True),
    ("def f(x):\n    for i in x:\n        raise KeyError(i)\n", True),
    ("def f(x):\n    return x\n", False),   # N1: no raise, no mutant
])
def test_swallow_exception(src, applies):
    fn = _fn(src)
    assert mg.mutate(fn, "swallow_exception") is applies
    assert not any(isinstance(n, _ast.Raise) for n in _ast.walk(fn)) or not applies


@pytest.mark.parametrize("call,applies", [
    ("execute(x)", True), ("self.dispatch_job(x)", True), ("route_to(x, 1)", True), ("handle(x)", True),
    ("run_block(x)", True), ("call_block(x)", True),
    ("executor(x)", False),     # X1: anchored name match only
    ("dispatch()", False),      # W1: no argument to bypass to
    ("compute(x)", False),      # R1: not a dispatcher
])
def test_bypass_dispatcher_guards(call, applies):
    fn = _fn(f"def f(x):\n    return {call}\n")
    assert mg.mutate(fn, "bypass_dispatcher") is applies
    if applies:
        assert _ast.unparse(fn.body[0]) == "return x"


@pytest.mark.parametrize("name,is_test", [("test_a.py", True), ("a_test.py", True), ("conftest.py", True), ("a.py", False)])
def test_is_test_file(name, is_test):
    assert mg.is_test_file(f"src/pkg/{name}") is is_test


@pytest.mark.parametrize("results,lint,code", [
    ([], [], 0), (["killed"], [], 0), (["killed"], ["t::x"], 1), (["survived"], [], 1), (["timeout"], [], 1), (["uncovered"], [], 1),
])
def test_exit_code(results, lint, code):
    rs = [mg.MutantResult("p.py", "f", "constant_return", o) for o in results]
    assert mg.exit_code(rs, lint) == code


@pytest.mark.parametrize("extra,code", [("", 0), ("\ndef test_one():\n    assert fee(1, 1) == 3\n", 1)])
def test_main_exits_nonzero_when_lint_red(tmp_path, monkeypatch, extra, code):
    repo = _repo(tmp_path, STRONG + extra)
    monkeypatch.chdir(repo)
    summary = tmp_path / "s.md"
    assert mg.main(["--base", "HEAD~1", "--src", "src", "--tests", "tests", "--summary", str(summary)]) == code
    assert ("FAIL: `tests/test_calc.py::test_one`" in summary.read_text()) is bool(code)


# --- G6: N1 nested-def exclusion, X1 test files under src, W1 workdir paths --
NESTED = (
    "def outer(x):\n"      # 1
    "    y = x + 1\n"      # 2
    "    def inner(z):\n"  # 3
    "        return z * 2\n"  # 4
    "    return inner(y)\n"   # 5
)


@pytest.mark.parametrize("lines,want", [
    ({4}, ["inner"]),             # a change only inside the nested def is not the outer's change
    ({2}, ["outer"]),
    ({5}, ["outer"]),
    ({2, 4}, ["outer", "inner"]),
    (set(), []),
])
def test_n1_nested_def_exclusion(lines, want):
    names = [f.name for f in mg.functions_touching(_ast.parse(NESTED), lines)]
    assert names == want


@pytest.mark.parametrize("name", ["test_helpers.py", "conftest.py", "helpers_test.py"])
def test_x1_test_files_under_src_are_skipped(tmp_path, name):
    repo = _repo(tmp_path, STRONG)
    (repo / "src" / "pkg" / name).write_text("def helper(x):\n    if x:\n        return 1\n    return 2\n")
    _commit(repo)
    res = mg.mutation_gate(repo, "HEAD~1", ["src"], ["tests"], ".", [])
    assert [r.path for r in res if r.path.endswith(name)] == []


@pytest.mark.parametrize("name", ["helpers.py", "testing.py"])
def test_x1_non_test_files_under_src_are_mutated(tmp_path, name):
    repo = _repo(tmp_path, STRONG)
    (repo / "src" / "pkg" / name).write_text("def helper(x):\n    if x:\n        return 1\n    return 2\n")
    _commit(repo)
    res = mg.mutation_gate(repo, "HEAD~1", ["src"], ["tests"], ".", [])
    assert {r.outcome for r in res if r.path.endswith(name)} == {"uncovered"}


@pytest.mark.parametrize("tests,workdir,want", [
    (["tests/test_a.py", "tests/sub/test_b.py"], "tests", ["test_a.py", "sub/test_b.py"]),
    (["backend/tests/test_a.py"], "backend", ["tests/test_a.py"]),
    (["tests/test_a.py"], ".", ["tests/test_a.py"]),
    (["tests/test_a.py"], "", ["tests/test_a.py"]),
])
def test_w1_workdir_relative(tests, workdir, want):
    assert mg.workdir_relative(tests, workdir) == want


@pytest.mark.parametrize("tests,survivors", [(STRONG, False), (WEAK, True)])
def test_w1_gate_runs_tests_from_the_workdir(tmp_path, tests, survivors):
    # Run pytest from tests/: a wrong path would error (counted as killed) and
    # hide WEAK's survivors.
    res = mg.mutation_gate(_repo(tmp_path, tests), "HEAD~1", ["src"], ["tests"], "tests", [])
    fee = [r for r in res if r.function == "fee"]
    assert fee and any(r.outcome == "survived" for r in fee) is survivors


# --- one run of each test, and the soonest kill --------------------------------

@pytest.mark.parametrize("own,workers,want", [
    ({"t/b.py"}, "", [["t/b.py"], ["t/a.py", "t/c.py"]]),
    ({"t/b.py"}, "4", [["t/b.py"], ["-n", "4", "--dist", "loadfile", "-m", "not serial", "t/a.py", "t/c.py"],
                       ["-m", "serial", "t/c.py"]]),
    ({"t/a.py", "t/b.py"}, "4", [["t/a.py", "t/b.py"], ["t/c.py"]]),
    (set(), "", [["t/a.py", "t/b.py", "t/c.py"]]),
])
def test_every_file_is_run_and_the_pull_requests_own_first(tmp_path, own, workers, want):
    (tmp_path / "t").mkdir()
    for name, text in (("a", ""), ("b", ""), ("c", "@pytest.mark.serial\n")):
        (tmp_path / "t" / f"{name}.py").write_text(text)
    assert mg.stages(tmp_path, ["t/a.py", "t/b.py", "t/c.py"], ".", own, workers) == want


@pytest.mark.parametrize("codes,want,calls", [
    ([1], "killed", 1), ([0, 1], "killed", 2), ([5, 0], "survived", 2), ([0, 5], "survived", 2), ([5, 2], "killed", 2),
])
def test_a_stage_with_no_test_in_it_kills_nothing(tmp_path, monkeypatch, codes, want, calls):
    seen = []

    def run(args, **_k):
        seen.append(args)
        return subprocess.CompletedProcess(args, codes[len(seen) - 1], "", "")

    monkeypatch.setattr(mg.subprocess, "run", run)
    out = mg.run_tests(tmp_path, ["tests/test_a.py", "tests/test_b.py"], ".", [], frozenset({"tests/test_b.py"}))
    assert (out, len(seen)) == (want, calls)


@pytest.mark.parametrize("tests,survivors", [(STRONG, 0), (WEAK, 4)])
def test_the_verdict_is_the_same_with_workers(tmp_path, tests, survivors):
    """A second file that names the function makes the parallel stage run."""
    repo = _repo(tmp_path, "from pkg.calc import fee\n\ndef test_fee_is_there():\n    assert fee\n")
    for name in ("x", "y"):
        (repo / "tests" / f"test_{name}.py").write_text(tests)
    (repo / "pytest.ini").write_text("[pytest]\nmarkers =\n    serial: alone\n")
    _commit(repo, "more")
    base = _git_out(repo, "rev-list", "--max-parents=0", "HEAD")
    results = [r for r in mg.mutation_gate(repo, base, ["src"], ["tests"], ".", [], "2") if r.function == "fee"]
    assert len([r for r in results if r.outcome != "killed"]) == survivors
    assert len(results) == len(mg.MUTANTS)


def _git_out(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.parametrize("path,text,same", [
    ("docs/a.md", "x\n", True), (".github/w.yml", "a: 1\n", True),
    ("src/pkg/calc.py", FN + "\n\nX = 1\n", False), ("tests/test_calc.py", WEAK + "\n", False),
])
def test_the_result_is_kept_for_the_same_diff_only(tmp_path, path, text, same):
    repo = _repo(tmp_path, STRONG)
    before = mg.diff_key(repo, "HEAD~1", ["src", "tests"])
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    _commit(repo, "next")
    assert (mg.diff_key(repo, "HEAD~2", ["src", "tests"]) == before) is same


@pytest.mark.parametrize("bytes_now,same", [(b"\0one", True), (b"\0two", False)])
def test_a_fixture_with_other_bytes_is_another_diff(tmp_path, bytes_now, same):
    repo = _repo(tmp_path, STRONG)
    keys = []
    for data in (b"\0one", bytes_now):
        (repo / "tests" / "page.bin").write_bytes(data)
        (repo / "note.txt").write_text(f"{len(keys)}")
        _commit(repo, "fixture")
        keys.append(mg.diff_key(repo, _git_out(repo, "rev-list", "--max-parents=0", "HEAD"), ["src", "tests"]))
    assert (keys[0] == keys[1]) is same


@pytest.mark.parametrize("moved,same", [("src/pkg/other.py", True), ("src/pkg/__init__.py", True)])
def test_main_merged_in_keeps_the_result(tmp_path, moved, same):
    repo = _repo(tmp_path, STRONG)
    before = mg.diff_key(repo, "HEAD~1", ["src", "tests"])
    _git_out(repo, "branch", "work")
    _git_out(repo, "checkout", "-q", "-B", "main", "HEAD~1")
    (repo / moved).write_text("Y = 2\n")
    _commit(repo, "main moved")
    _git_out(repo, "checkout", "-q", "work")
    _git_out(repo, "-c", "user.name=t", "-c", "user.email=t@t", "merge", "-q", "--no-edit", "main")
    assert (mg.diff_key(repo, "main", ["src", "tests"]) == before) is same
