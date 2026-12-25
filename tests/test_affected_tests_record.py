"""The recorder writes down what a test file opened, listed, loaded and
started, and leaves the run's results as they were."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.affected_tests_record import EVERY, Recorder, _is_test_frame, _source_of, function_name
from tests import _reach_repo as repo


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The small suite run under the recorder: the folder and its record."""
    folder = tmp_path_factory.mktemp("record")
    repo.build(folder / "repo", folder / "records")
    (file,) = (folder / "records").glob("record-*.json")
    return folder, json.loads(file.read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind, path, tests", [
    ("read", "data/rates.json", ["tests/test_rate_1.py"]),
    ("read", "app/other.py", ["tests/test_scan.py"]),
    ("listed", "data/packs", ["tests/test_packs.py"]),
])
def test_a_file_or_folder_is_tied_to_the_test_that_read_it(runs, kind, path, tests):
    assert runs[1][kind][path]["tests"] == tests


@pytest.mark.parametrize("path, function", [
    ("data/rates.json", "app/rates.py::_load"), ("data/packs", "app/packs.py::packs"),
])
def test_the_functions_that_read_it_are_kept(runs, path, function):
    book = runs[1]["read"].get(path) or runs[1]["listed"][path]
    assert any(function in stack for stack in book["stacks"])


@pytest.mark.parametrize("path", ["app/sums.py", "app/rates.py"])
def test_an_import_is_not_a_read(runs, path):
    assert path not in runs[1]["read"]


@pytest.mark.parametrize("test, named", [
    ("tests/test_process.py", ["scripts/tool.py"]), ("tests/test_add.py", None),
])
def test_a_started_process_is_tied_to_the_files_it_names(runs, test, named):
    assert runs[1]["started"].get(test) == named


@pytest.mark.parametrize("test, count", [("tests/test_add.py", 1), ("tests/test_names.py", 1)])
def test_what_ran_is_counted_and_no_fault_is_hidden(runs, test, count):
    assert runs[1]["ran"][test] == count
    assert test in runs[1]["collected"]
    assert not runs[1]["faults"]


@pytest.mark.parametrize("body, code, word", [
    ("def test_x():\n    assert open('data/rates.json').read() == ''\n", 1, "1 failed"),
    ("def test_x():\n    assert open('data/rates.json').read()\n", 0, "1 passed"),
    ("import pytest\npytest.skip('no', allow_module_level=True)\n", 5, "1 skipped"),
])
def test_a_result_is_what_it_would_be_without_the_recorder(runs, tmp_path, body, code, word):
    folder = runs[0]
    repo.write(folder / "repo", {"tests/test_x.py": body})
    try:
        done = repo.run_suite(folder / "repo", tmp_path / "out", "tests/test_x.py", lines=False)
    finally:
        repo.write(folder / "repo", {"tests/test_x.py": None})
    assert (done.returncode, word in done.stdout) == (code, True), done.stdout + done.stderr
    (file,) = (tmp_path / "out").glob("record-*.json")
    assert json.loads(file.read_text(encoding="utf-8"))["ran"] == {"tests/test_x.py": 1}


@pytest.mark.parametrize("path, expected", [
    ("app/x.py", "app/x.py"), (".git/config", None), ("lib/site-packages/a.py", None),
    ("../beside.txt", None), (".", "."), (b"data/a.json", "data/a.json"), (7, None),
])
def test_only_the_repositorys_own_files_count(tmp_path, monkeypatch, path, expected):
    monkeypatch.chdir(tmp_path)
    assert Recorder(str(tmp_path)).inside(path) == expected


@pytest.mark.parametrize("args, seen", [
    (("a.json", "r", 0), True), (("a.json", "w", 0), False), (("a.json", "r+", 0), False),
    (("a.json", None, os.O_RDONLY), True), (("a.json", None, os.O_WRONLY), False),
])
def test_a_write_is_not_a_read(tmp_path, monkeypatch, args, seen):
    monkeypatch.chdir(tmp_path)
    recorder = Recorder(str(tmp_path))
    recorder.note("open", args, sys._getframe())
    assert ("a.json" in recorder.read) is seen


@pytest.mark.parametrize("command, cwd, now, named", [
    (["git", "ls-files"], None, "tests/test_a.py", ["."]),
    (["git", "ls-files"], None, EVERY, None),
    (["python", "-c", "import app.main"], None, EVERY, ["app/main.py"]),
    (["python", "tool.py"], "sub", "tests/test_a.py", ["sub/tool.py"]),
    ('python "sub/tool.py" --now', None, "tests/test_a.py", ["sub/tool.py"]),
    (["git", "status"], "..", "tests/test_a.py", None),
])
def test_what_a_started_process_can_see(tmp_path, monkeypatch, command, cwd, now, named):
    for name in ("app/main.py", "sub/tool.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("")
    caller = tmp_path / "caller.py"
    monkeypatch.chdir(tmp_path)
    recorder = Recorder(str(tmp_path))
    recorder.now = now
    space = {"note": recorder.note, "sys": sys, "args": ("x", command, cwd, None)}
    exec(compile("note('subprocess.Popen', args, sys._getframe())", str(caller), "exec"), space)
    assert recorder.as_json()["started"].get(now) == named


@pytest.mark.parametrize("name, expected", [("a.<locals>.b", "a.b"), ("C.m", "C.m")])
def test_a_nested_function_is_named_as_the_map_names_it(name, expected):
    assert function_name(name) == expected


@pytest.mark.parametrize("loaded, source", [
    ("scripts/a.py", "scripts/a.py"), ("scripts/__pycache__/a.cpython-311.pyc", "scripts/a.py"), ("a.so", None),
])
def test_a_compiled_file_stands_for_its_source(loaded, source):
    assert _source_of(loaded) == source


@pytest.mark.parametrize("frame, expected", [
    ("tests/test_a.py::test_x", True), ("tests/conftest.py::f", True), ("tests/_help.py::f", False),
])
def test_a_helpers_frame_is_kept_and_a_tests_own_is_not(frame, expected):
    assert _is_test_frame(frame) is expected


@pytest.mark.parametrize("errors, expected", [([ValueError()], {"ValueError": 1}),
                                              ([OSError(), OSError()], {"OSError": 2})])
def test_a_fault_of_the_recorder_is_counted(tmp_path, errors, expected):
    recorder = Recorder(str(tmp_path))
    for error in errors:
        recorder.fault(error)
    assert recorder.as_json()["faults"] == expected


@pytest.mark.parametrize("job", ["test-shard", "test-postgres-shard"])
def test_a_recorded_run_with_workers_erases_no_coverage_file(job):
    """The recorder writes to the coverage files during the run. A process that
    starts by erasing them leaves another one writing to a file that is gone,
    and the job fails with every test passed (#1046, first run)."""
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "test.yml"
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    runs = [s["run"] for s in steps if "affected_tests_record" in s.get("run", "") and "-n auto" in s["run"]]
    assert len(runs) == 1
    assert "--cov-append" in runs[0].split()


_THREADS = """
import sys, threading
from pathlib import Path
import coverage
from scripts.affected_tests_record import Plugin, Recorder

Plugin(Recorder("."), Path("."), lines=False).start()
measured = coverage.Coverage(data_file=None, source_pkgs=["app"])
measured.start()
sys.setswitchinterval(1e-6)
tracers = []
for _ in range(int(sys.argv[1])):
    batch = [threading.Thread(target=lambda: tracers.append(type(sys.gettrace()).__name__)) for _ in range(16)]
    for thread in batch:
        thread.start()
    for thread in batch:
        thread.join()
sys.setswitchinterval(0.005)
measured.stop()
print(len(tracers), len(set(tracers)), "NoneType" in tracers)
"""


@pytest.mark.parametrize("rounds, answer", [(1500, "24000 1 False"), (1000, "16000 1 False")])
def test_no_thread_dies_or_goes_unmeasured_while_a_run_is_recorded(rounds, answer):
    """Threads that start together, with coverage on and the recorder's hook in
    place: every one runs, and every one is measured (#1046, second run)."""
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", _THREADS, str(rounds)], cwd=root, capture_output=True,
                          text=True, timeout=100, check=False)
    assert done.stdout.strip() == answer, done.stderr[-800:]
    assert done.stderr == ""


_COLLECTING = """
import gc, sys, threading
import coverage
from scripts.affected_tests_record import _TracersOneByOne

measured = coverage.Coverage(data_file=None)
measured.start()
sys.addaudithook(lambda event, args: None)
threading._sys = _TracersOneByOne()
gc.callbacks.append(lambda phase, info: None)
ran = []
for turn in range(int(sys.argv[1])):
    thread = threading.Thread(target=lambda: ran.append(1))
    gc.set_threshold(1 + turn % 7)
    thread.start()
    thread.join()
    gc.set_threshold(700)
measured.stop()
print(len(ran))
"""


@pytest.mark.parametrize("threads", [3000, 2000])
def test_a_garbage_collection_at_a_threads_first_line_does_not_free_its_tracer(threads):
    """The collector's callback is itself traced, so coverage takes the wrapper
    off before the thread's own first call reaches it (#1046, third run)."""
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", _COLLECTING, str(threads)], cwd=root, capture_output=True,
                          text=True, timeout=100, check=False)
    assert (done.returncode, done.stdout.strip()) == (0, str(threads)), done.stderr[-800:]
    assert done.stderr == ""
