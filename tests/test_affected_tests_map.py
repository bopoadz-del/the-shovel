"""The map says which test files ran each function, by name, and refuses to be
built from less than the whole run."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

from scripts.affected_tests_code import read_module
from scripts.affected_tests_map import folders_of, functions_of, kept_in, main
from tests import _reach_repo as repo

SOURCE = (
    "from functools import lru_cache\n\nTABLE = {}\n\n\ndef plain():\n    def inner():\n        return 1\n"
    "    return inner\n\n\n@lru_cache\ndef held():\n    return 2\n\n\ndef stored():\n    TABLE['a'] = 1\n"
)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("map")
    base = repo.build(folder / "repo", folder / "records")
    (folder / "seconds.json").write_text(json.dumps(
        {"tests/test_add.py::a": 1.0, "tests/test_add.py::b": 0.5, "tests/test_gone.py::c": 4}))
    args = ["--root", str(folder / "repo"), "--records", str(folder / "records"), "--commit", base,
            "--durations", str(folder / "seconds.json"), "--durations-out", str(folder / "kept.json"),
            "--out", str(folder / "out" / "map.json")]
    assert main(args) == 0
    return folder, args, json.loads((folder / "out" / "map.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path, function, tests", [
    ("app/sums.py", "add", {"tests/test_add.py"}),
    ("app/kept.py", "table", {"tests/test_kept_1.py"}),
    ("app/registry.py", "all_names", {"tests/test_names.py"}),
    ("app/registry.py", "register", {"(import)"}),
    ("app/setup.py", "prepare", {"(every test)"}),
])
def test_a_function_is_tied_to_the_files_that_ran_it(made, path, function, tests):
    book = made[2]
    assert {book["tests"][i] for i in book["sets"][book["functions"][path][function]]} == tests


@pytest.mark.parametrize("path, kept", [
    ("data/rates.json", ["app/rates.py::_load"]), ("app/other.py", []),
])
def test_a_file_read_once_names_the_function_that_keeps_it(made, path, kept):
    assert made[2]["read"][path]["kept"] == kept


@pytest.mark.parametrize("test, seconds", [("tests/test_add.py", 1.5), ("tests/test_gone.py", None)])
def test_seconds_are_summed_and_a_deleted_tests_are_dropped(made, test, seconds):
    folder, _args, book = made
    assert book["seconds"].get(test) == seconds
    kept = json.loads((folder / "kept.json").read_text())
    assert any(name.startswith(test) for name in kept) is (seconds is not None)


@pytest.mark.parametrize("records, shards, why", [("records", "2", "2 expected"), ("bare", "1", "no coverage")])
def test_an_incomplete_run_builds_no_map(made, records, shards, why):
    folder, args, _book = made
    bare = folder / "bare"
    bare.mkdir(exist_ok=True)
    for file in (folder / "records").glob("record-*.json"):
        (bare / file.name).write_bytes(file.read_bytes())
    given = [*args, "--shards", shards]
    given[given.index("--records") + 1] = str(folder / records)
    with pytest.raises(SystemExit, match=why):
        main(given)


@pytest.mark.parametrize("contexts, expected", [
    ({8: ["t1"]}, {"plain.inner": {"t1"}}),
    ({7: ["t1"], 14: ["t2", ""]}, {"plain": {"t1"}, "held": {"t2"}}),
    ({6: ["t1"], 3: ["t2"]}, {}),  # a def line and a constant run at import
])
def test_lines_become_the_innermost_function(contexts, expected):
    assert functions_of(read_module("app/m.py", SOURCE), contexts) == expected


@pytest.mark.parametrize("frame, expected", [
    ("app/m.py::held", {"app/m.py::held"}), ("app/m.py::stored", {"app/m.py::stored"}),
    ("app/m.py::plain", set()), ("app/m.py::<module>:3", {"app/m.py::TABLE"}), ("gone.py::f", set()),
])
def test_only_what_outlives_the_call_is_kept(frame, expected):
    assert kept_in([[frame]], {"app/m.py": read_module("app/m.py", SOURCE)}) == expected


@pytest.mark.parametrize("files, folders", [(["a/b/c.txt"], {".", "a", "a/b"}), (["d.txt"], {"."})])
def test_every_folder_above_a_file_is_known(files, folders):
    assert folders_of(files) == folders


ROOT = Path(__file__).resolve().parents[1]
JOB = (ROOT / ".github/workflows/affected-tests-map.yml").read_text(encoding="utf-8")


def _packages(script: str, seen: set[str]) -> set[str]:
    """Every package ``scripts/<script>.py`` imports, also through this repository's own scripts."""
    if script in seen:
        return set()
    seen.add(script)
    found: set[str] = set()
    for node in ast.walk(ast.parse((ROOT / f"scripts/{script}.py").read_text(encoding="utf-8"))):
        names = ([node.module] if isinstance(node, ast.ImportFrom) and node.module else
                 [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
        for name in names:
            top, _dot, rest = name.partition(".")
            found |= _packages(rest, seen) if top == "scripts" else {top}
    return found - set(sys.stdlib_module_names)


@pytest.mark.parametrize("script", ["affected_tests_map", "affected_tests_record"])
def test_the_job_installs_every_package_the_map_builder_imports(script):
    """The job runs on a bare machine: a package it does not install stops the
    map, and every pull request then runs the whole suite."""
    pattern = re.search(r"grep -E '([^']+)' requirements\.txt \| xargs pip install", JOB)
    pinned = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    installed = {re.split(r"[\[=]", line)[0] for line in pinned if re.search(pattern.group(1), line)}
    needed = _packages(script, set())
    assert needed and needed <= installed, needed - installed
