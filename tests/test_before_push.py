"""The one command run before a push picks the tests that name a change, runs
the checks a pull request is blocked on in one order, and never reports a
stopped mutation gate, or a tree it left rewritten, as a pass."""
from __future__ import annotations

import pytest

from scripts import before_push as bp


# --- which functions a diff changes ----------------------------------------------

@pytest.mark.parametrize("diff,names", [
    ("+def materialize_document_file(doc):\n+    return 1\n", {"materialize_document_file"}),
    ("+    async def handle_look_at_page(call):\n@@ -10,3 +10,4 @@ def with_defaults(entry):\n+    x = 1\n",
     {"handle_look_at_page", "with_defaults"}),
    ("-def removed_function(a):\n context\n", set()),                 # a removed line names nothing
    ("+def run(x):\n+def main():\n+def load(y):\n", set()),          # too common to select a test by
])
def test_changed_names_are_the_functions_a_diff_defines_or_changes_inside(diff, names):
    assert bp.changed_names(diff) == names


@pytest.mark.parametrize("changed,expected", [
    (["app/core/projects.py"], {"app/core/projects.py", "app.core.projects"}),
    (["app/agents/driver/tools.py", "tests/test_x.py", "config/a.yaml"],
     {"app/agents/driver/tools.py", "app.agents.driver.tools"}),
])
def test_module_names_are_how_a_test_names_a_changed_file(changed, expected):
    assert bp.module_names(changed) == expected


# --- which tests are run ---------------------------------------------------------

TESTS = {
    "tests/test_finder.py": "from app.core import projects\nprojects.materialize_document_file(doc)\n",
    "tests/test_double.py": 'monkeypatch.setattr(store, "with_defaults", lambda e: e)\n',
    "tests/test_other.py": "from app.core.projects_old import thing\n",
    "tests/test_driver_catalogue.py": "the catalogue\n",
    "tests/test_kernel_packs.py": "the packs\n",
    "tests/test_changed.py": "nothing of the above\n",
}


@pytest.mark.parametrize("changed,names,picked", [
    # a test that names the changed function is run: the double of a changed signature is found
    (["app/core/x.py"], {"with_defaults"}, ["tests/test_double.py"]),
    (["app/core/x.py"], {"materialize_document_file"}, ["tests/test_finder.py"]),
    # a changed test file is run itself
    (["tests/test_changed.py"], set(), ["tests/test_changed.py"]),
    # a change under a watched path brings the tests it has always tripped
    (["app/agents/driver/catalogue.py"], set(),
     ["tests/test_driver_catalogue.py", "tests/test_kernel_packs.py"]),
    (["catalogue_packs/commercial.json", "tests/test_changed.py"], {"with_defaults"},
     ["tests/test_changed.py", "tests/test_double.py", "tests/test_driver_catalogue.py", "tests/test_kernel_packs.py"]),
    # a name that only begins another is not that name
    (["app/core/x.py"], {"with_default"}, []),
])
def test_tests_for_a_change(changed, names, picked):
    assert bp.tests_for(changed, names, TESTS) == picked


@pytest.mark.parametrize("changed,brings", [
    (["catalogue/knowledge/a.json"], True), (["config/teaching_sheets.json"], True),
    (["app/lib/formula_registry.py"], True), (["app/core/projects.py"], False),
    (["config/teaching_sheets.json.bak2"], True), (["docs/readme.md"], False),
])
def test_a_watched_path_brings_its_tests_and_no_other_does(changed, brings):
    assert bool(bp.always_with(changed)) is brings


# --- the plan --------------------------------------------------------------------

@pytest.mark.parametrize("changed,tests,mutants,gate", [
    (["app/core/projects.py"], ["tests/test_finder.py"], True, True),
    (["app/core/projects.py"], ["tests/test_finder.py"], False, False),   # asked to leave it out
    (["tests/test_finder.py", "config/a.yaml"], ["tests/test_finder.py"], True, False),  # nothing to mutate
])
def test_the_plan_runs_the_lint_the_scans_both_profiles_and_the_gate_last(changed, tests, mutants, gate):
    steps = bp.plan("origin/main", changed, tests, mutants=mutants, minutes=7, python="py")
    names = [s.name for s in steps]
    assert names[0] == "two-input test lint" and steps[0].command[-1] == "--lint-only"
    assert [s.command[1] for s in steps[1:7]] == [
        "scripts/scan_hardwiring.py", "scripts/scan_exception_pass.py", "scripts/audit_stubs.py",
        "scripts/scan_repo_hygiene.py", "scripts/check_kernel_packs.py", "scripts/build_catalogue_json.py"]
    profiles = [s for s in steps if s.name.startswith("tests that name the change")]
    assert [s.env["CEREBRUM_VIRGIN"] for s in profiles] == ["true", "false"]
    assert all(tests[0] in s.command for s in profiles)
    last = steps[-1]
    assert (last.name == "mutation gate on the changed functions") is gate
    if gate:
        assert last.limit == 7 * 60 and last.command[-1] == "--mutants-only" and "origin/main" in last.command


@pytest.mark.parametrize("tests", [[], ["tests/test_finder.py", "tests/test_double.py"]])
def test_with_no_test_to_run_no_test_step_is_planned(tests):
    steps = bp.plan("origin/main", ["config/a.yaml"], tests, python="py")
    assert bool([s for s in steps if s.name.startswith("tests that name")]) is bool(tests)


# --- the verdicts ----------------------------------------------------------------

@pytest.mark.parametrize("returncode,timed_out,said", [
    (0, False, bp.PASS), (1, False, bp.FAIL), (2, False, bp.FAIL),
    (0, True, bp.NOT_FINISHED), (None, True, bp.NOT_FINISHED), (None, False, bp.NOT_FINISHED),
])
def test_a_stopped_step_is_never_a_pass(returncode, timed_out, said):
    assert bp.verdict(returncode, timed_out) == said


@pytest.mark.parametrize("before,after,left", [
    ("", " M app/agents/driver/catalogue.py\n", ["app/agents/driver/catalogue.py"]),
    (" M scripts/x.py\n", " M scripts/x.py\n M app/a.py\n?? app/b.py\n", ["app/a.py", "app/b.py"]),
    (" M scripts/x.py\n", " M scripts/x.py\n", []),
    ("", "", []),
])
def test_what_a_step_left_rewritten_is_named(before, after, left):
    assert bp.left_changed(before, after) == left


def _steps(*names):
    return [bp.Step(n, ["py", n]) for n in names]


@pytest.mark.parametrize("results,left_after,code,last", [
    ({"a": bp.PASS, "b": bp.PASS}, "", 0, "READY TO PUSH"),
    ({"a": bp.PASS, "b": bp.FAIL}, "", 1, "NOT READY: 1 step(s) did not pass"),
    ({"a": bp.NOT_FINISHED, "b": bp.FAIL}, "", 1, "NOT READY: 2 step(s) did not pass"),
    # every step passed, and the gate left a file rewritten: not ready
    ({"a": bp.PASS, "b": bp.PASS}, " M app/agents/driver/catalogue.py\n", 1, "NOT READY: 1 step(s) did not pass"),
])
def test_run_says_each_step_and_is_ready_only_when_all_passed_and_the_tree_is_as_it_was(
        results, left_after, code, last):
    said: list[str] = []
    states = iter(["", left_after])

    got = bp.run(_steps(*results), run_step=lambda s: (results[s.name], 1.0, "the step's last words"),
                 status=lambda: next(states), out=said.append)

    assert got == code and said[-1] == last
    for name, result in results.items():
        assert any(line.startswith(result) and name in line for line in said)
    assert any("catalogue.py" in line for line in said) is bool(left_after)
    assert any("the step's last words" in line for line in said) is any(r != bp.PASS for r in results.values())
