"""A pytest plugin that writes down what each test FILE reaches.

    AFFECTED_TESTS_DIR=out python -m pytest -p scripts.affected_tests_record tests/ --cov=app

With pytest-xdist add ``--cov-append``: without it each process begins by erasing
the coverage files it finds, and this plugin writes to them during the run.

Coverage says which lines of ``app`` ran. It does not say what a test read:
a catalogue file, a list of the modules in a folder, the source of a module it
scans. This plugin records those, and it labels coverage with the test FILE
that was running, so ``scripts/affected_tests_map.py`` can turn both into the
map a pull request picks its tests from.

What it writes, one JSON file per process (each pytest-xdist worker writes its
own), in ``AFFECTED_TESTS_DIR``:

* ``read``     every file of the repository opened for reading, and by which
               test file. The functions of the repository that were on the call
               stack are kept too: when one of them keeps its result for the
               life of the process, only the first test file is seen opening
               the file, and the later ones are found through that function.
* ``listed``   the same for every folder whose entries were read.
* ``loaded``   Python files of the repository that were loaded as code.
* ``started``  what other processes were started, by their command words that
               name a file or a module of the repository.
* ``collected`` / ``ran`` the test files seen, and how many of their tests
               reported a result; ``marks`` the markers their tests carry.

With ``AFFECTED_TESTS_LINES=1`` it also switches coverage's context to the test
file. A line that runs while a module of the repository is being imported is
labelled ``(import)``: it runs once per process, whoever imports first. A line
that runs in a fixture set up once for the whole run is labelled ``(every
test)``.

It adds no assertion and changes no result. A fault inside the recorder is
counted and reported in the JSON file, never raised into a test.
"""
from __future__ import annotations

import importlib.machinery
import json
import linecache
import os
import re
import sys
import sysconfig
import threading
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

EVERY = "(every test)"
IMPORT = "(import)"
NOBODY = ""

_WATCHED = frozenset({"open", "os.listdir", "os.scandir", "subprocess.Popen"})
# A traceback or a warning quotes source lines; that is not a test reading the
# file, and it must not tie a test to every module on a logged stack.
_QUOTES_SOURCE = frozenset({"traceback.py", "warnings.py"})
_RUNNERS = frozenset({"_pytest", "pluggy", "coverage", "pytest_cov", "xdist", "execnet", "pytest_split"})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


def _slashes(path: str) -> str:
    return path.replace("\\", "/")


def function_name(code_name: str) -> str:
    """``outer.<locals>.inner`` as the map names it: ``outer.inner``."""
    return code_name.replace(".<locals>", "")


class Recorder:
    """What one process has seen. ``now`` is the test file being served."""

    def __init__(self, root: str, stdlib: str | None = None) -> None:
        self.root = _slashes(os.path.abspath(root)).rstrip("/") + "/"
        std = stdlib or sysconfig.get_paths()["stdlib"]
        self.stdlib = os.path.normcase(os.path.abspath(std)) + os.sep
        self.now = EVERY
        self.importing = 0
        self.read: dict[str, dict[str, set]] = {}
        self.listed: dict[str, dict[str, set]] = {}
        self.loaded: dict[str, set[str]] = {}
        self.started: dict[str, set[str]] = {}
        self.collected: set[str] = set()
        self.ran: dict[str, int] = {}
        self.marks: dict[str, set[str]] = {}
        self.faults: dict[str, int] = {}

    # -- paths and frames --------------------------------------------------
    def inside(self, path: Any) -> str | None:
        """The path relative to the repository, or None when it is outside it
        or in a folder no commit holds (``.git``, a cache, an environment)."""
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not isinstance(path, (str, os.PathLike)):
            return None
        full = _slashes(os.path.abspath(os.fspath(path)))
        if full + "/" == self.root:
            return "."
        if not os.path.normcase(full).startswith(os.path.normcase(self.root)):
            return None
        rel = full[len(self.root):]
        parts = rel.split("/")
        if parts[0] == ".git" or "site-packages" in parts or "node_modules" in parts:
            return None
        return rel

    def _is_stdlib(self, filename: str) -> bool:
        if filename.startswith("<"):
            return True
        norm = os.path.normcase(filename)
        return norm.startswith(self.stdlib) and "site-packages" not in norm

    def callers(self, frame: FrameType | None) -> tuple[str, tuple[str, ...]]:
        """Who is acting, and the repository functions on the stack.

        The first word is ``import`` (the import system reads its own files),
        ``quote`` (a traceback or warning), ``runner`` (pytest or coverage) or
        ``code``. The functions are ``path::name``, innermost first; code that
        runs while a module is imported is ``path::<module>:line``.
        """
        stack: list[str] = []
        kind = ""
        if frame is not None and frame.f_code.co_filename.startswith("<frozen importlib"):
            return "import", ()
        while frame is not None:
            name = frame.f_code.co_filename
            if not kind:
                if os.path.basename(name) in _QUOTES_SOURCE and self._is_stdlib(name):
                    return "quote", ()
                if not self._is_stdlib(name):
                    parts = _slashes(name).split("/")
                    kind = "runner" if _RUNNERS.intersection(parts) else "code"
                    if kind == "runner":
                        return kind, ()
            rel = self.inside(name) if not name.startswith("<") else None
            if rel is not None:
                qual = function_name(getattr(frame.f_code, "co_qualname", frame.f_code.co_name))
                stack.append(f"{rel}::{qual}:{frame.f_lineno}" if qual == "<module>" else f"{rel}::{qual}")
            frame = frame.f_back
        return kind or "code", tuple(stack)

    # -- events --------------------------------------------------------------
    def note(self, event: str, args: tuple, frame: FrameType | None) -> None:
        if event == "subprocess.Popen":
            self._started(args, frame)
            return
        target = args[0] if args else None
        rel = self.inside("." if target is None and event != "open" else target)
        if rel is None:
            return
        if event == "open" and self._writes(args):
            return
        kind, stack = self.callers(frame)
        if event == "open" and kind == "import":
            source = _source_of(rel)
            if source:
                self.loaded.setdefault(source, set()).add(self.now)
            return
        if kind != "code" or "/__pycache__/" in "/" + rel:
            return
        book = self.read if event == "open" else self.listed
        page = book.setdefault(rel, {"tests": set(), "stacks": set()})
        # Read while a module is imported: once per process, so it belongs to
        # whoever uses the module's names, not to the first test to import it.
        if not self.importing:
            page["tests"].add(self.now)
        own = tuple(s for s in stack if not _is_test_frame(s))
        if own:
            page["stacks"].add(own)

    @staticmethod
    def _writes(args: tuple) -> bool:
        mode = args[1] if len(args) > 1 else None
        if isinstance(mode, str):
            return any(c in mode for c in "wax+")
        flags = args[2] if len(args) > 2 else 0
        return bool(isinstance(flags, int) and flags & _WRITE_FLAGS)

    def _started(self, args: tuple, frame: FrameType | None) -> None:
        kind, _stack = self.callers(frame)
        if kind == "runner":
            return
        command = args[1] if len(args) > 1 else ()
        cwd = args[2] if len(args) > 2 else None
        if isinstance(command, (str, bytes)):  # a shell line, or Windows
            words = [w.strip("\"'") for w in os.fsdecode(command).split()]
        else:
            words = list(command or ())
        here = self.inside(cwd if cwd else ".")
        found: set[str] = set()
        for word in words:
            text = os.fsdecode(word) if isinstance(word, (str, bytes, os.PathLike)) else ""
            if not text:
                continue
            base = os.fspath(cwd) if cwd else "."
            rel = self.inside(os.path.join(os.fsdecode(base), text)) if len(text) < 300 and "\n" not in text else None
            if rel and rel != "." and os.path.isfile(self.root + rel):
                found.add(rel)
            for dotted in _DOTTED.findall(text):
                found.update(self._module_files(dotted))
        if not found and here is not None and self.now not in (EVERY, NOBODY) and self._asked_here(frame):
            # The repository's own code started it, it works in the repository
            # and names nothing in it: what it can see is the list of its
            # files. A library that asks the system about itself is not this.
            found.add(".")
        if found:
            self.started.setdefault(self.now, set()).update(found)

    def _asked_here(self, frame: FrameType | None) -> bool:
        while frame is not None and self._is_stdlib(frame.f_code.co_filename):
            frame = frame.f_back
        return frame is not None and not self.importing and self.inside(frame.f_code.co_filename) is not None

    def _module_files(self, dotted: str) -> list[str]:
        parts = dotted.split(".")
        while parts:
            stem = "/".join(parts)
            for rel in (stem + ".py", stem + "/__init__.py"):
                if os.path.isfile(self.root + rel):
                    return [rel]
            parts.pop()
        return []

    def fault(self, exc: Exception) -> None:
        name = type(exc).__name__
        self.faults[name] = self.faults.get(name, 0) + 1

    def as_json(self) -> dict:
        def pages(book: dict) -> dict:
            return {k: {"tests": sorted(v["tests"]), "stacks": sorted(map(list, v["stacks"]))}
                    for k, v in sorted(book.items())}

        def sets(book: dict) -> dict:
            return {k: sorted(v) for k, v in sorted(book.items())}

        return {
            "root": self.root, "read": pages(self.read), "listed": pages(self.listed),
            "loaded": sets(self.loaded), "started": sets(self.started), "marks": sets(self.marks),
            "collected": sorted(self.collected), "ran": dict(sorted(self.ran.items())),
            "faults": self.faults,
        }


def _is_test_frame(name: str) -> bool:
    """A frame of a test file itself; a helper beside it is not one."""
    file = name.split("::", 1)[0].rsplit("/", 1)[-1]
    return file.startswith("test_") or file == "conftest.py"


def _source_of(rel: str) -> str | None:
    """The .py a loaded file stands for (itself, or the source of a .pyc)."""
    if rel.endswith(".py"):
        return rel
    folder, _, name = rel.rpartition("/")
    if name.endswith(".pyc") and folder.endswith("__pycache__"):
        above = folder[: -len("__pycache__")]
        return above + name.split(".", 1)[0] + ".py"
    return None


class _TracersOneByOne:
    """``sys`` as ``threading`` sees it, with a thread's tracer set under a lock.

    Python announces ``sys.settrace`` to the audit hooks while it is marked as
    under way, and refuses a second one meanwhile. This plugin's hook is Python
    code, so another thread can be let in at that moment: it is refused its
    tracer and dies before its first line, with its test waiting for it (#1046,
    second run). Coverage sets a thread's tracer twice, when the thread begins
    and at its first line, and both are kept apart here.

    One wrapper per tracer, kept for good. Python does not hold the tracer it is
    about to call, and coverage takes the wrapper off during its first call: a
    garbage collection at a thread's first line, with a callback in Python, does
    both. A wrapper with no other owner is freed there and then called.
    """

    def __init__(self) -> None:
        self._wrappers: dict[Any, Any] = {}
        self._renew()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._renew)

    def _renew(self) -> None:
        """A child copied while another thread held the lock starts with a free one.
        Re-entrant: the same garbage collection can come while the lock is held."""
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        return getattr(sys, name)

    def settrace(self, tracer: Any) -> None:
        def first_line(*event: Any) -> Any:
            with self._lock:
                return tracer(*event)

        with self._lock:
            sys.settrace(self._wrappers.setdefault(tracer, first_line))


class Plugin:
    """The pytest side: says which test file is being served, and when."""

    def __init__(self, recorder: Recorder, out: Path, lines: bool) -> None:
        self.recorder, self.out, self.lines = recorder, out, lines
        self.active = False

    # -- the label -----------------------------------------------------------
    def serve(self, name: str) -> str:
        """Make ``name`` the file being served; returns the one before it."""
        before, self.recorder.now = self.recorder.now, name
        if before != name:
            self.label(name)
        return before

    def label(self, name: str) -> None:
        if not self.lines:
            return
        from coverage import Coverage
        from coverage.exceptions import CoverageException

        current = Coverage.current()
        if current is None:
            return
        try:
            current.switch_context(name)
        except CoverageException as exc:  # a run without coverage (--no-cov)
            self.recorder.fault(exc)

    def rel(self, path: Any) -> str:
        return self.recorder.inside(str(path)) or str(path)

    def start(self) -> None:
        recorder = self.recorder

        def hook(event: str, args: tuple) -> None:
            if event not in _WATCHED or not self.active:
                return
            try:
                recorder.note(event, args, sys._getframe(1))
            except Exception as exc:  # noqa: BLE001 - counted; a test must not see it
                recorder.fault(exc)

        self.active = True
        threading._sys = _TracersOneByOne()  # type: ignore[attr-defined]
        sys.addaudithook(hook)
        self._watch_imports()

    def _watch_imports(self) -> None:
        """Label what runs while a module of the repository is imported."""
        loader = importlib.machinery.SourceFileLoader
        plain = loader.exec_module

        def exec_module(this: Any, module: Any) -> None:
            path = getattr(this, "path", "")
            outermost = not self.recorder.importing and self.recorder.inside(path) is not None
            if not (outermost and self.active):
                return plain(this, module)
            self.recorder.importing += 1
            self.label(IMPORT)
            try:
                return plain(this, module)
            finally:
                self.recorder.importing -= 1
                self.label(self.recorder.now)

        # A warning raised at import names the line that imported, found by
        # stepping over the import system's own frames. This one is part of it.
        exec_module.__code__ = exec_module.__code__.replace(co_filename=plain.__code__.co_filename)
        loader.exec_module = exec_module  # type: ignore[method-assign]

    # -- hooks ---------------------------------------------------------------
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_make_collect_report(self, collector: Any) -> Iterator[None]:
        path = getattr(collector, "path", None)
        if path is None or Path(str(path)).suffix != ".py" or Path(str(path)).name == "__init__.py":
            return (yield)
        name = self.rel(path)
        self.recorder.collected.add(name)
        before = self.serve(name)
        try:
            return (yield)
        finally:
            self.serve(NOBODY if before == EVERY else before)

    def pytest_collectreport(self, report: Any) -> None:
        if report.outcome == "skipped":  # the whole file skipped itself
            self.recorder.ran.setdefault(report.nodeid.split("::")[0], 1)

    def pytest_collection_modifyitems(self, items: list) -> None:
        for item in items:
            names = {m.name for m in item.iter_markers()}
            self.recorder.marks.setdefault(self.rel(item.path), set()).update(names)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: Any) -> Iterator[None]:
        name = self.rel(item.path)
        if self.recorder.now != name:
            self.serve(name)
            # Lines kept from an earlier test file would hide this one's read.
            linecache.clearcache()
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_fixture_setup(self, fixturedef: Any) -> Iterator[None]:
        whole_run = fixturedef.scope == "session" and not str(fixturedef.baseid).endswith(".py")
        if not whole_run or str(fixturedef.baseid) == "":
            # An empty base is a plugin's own fixture (tmp_path_factory ...).
            return (yield)
        before = self.serve(EVERY)
        try:
            return (yield)
        finally:
            self.serve(before)

    def pytest_runtest_logreport(self, report: Any) -> None:
        if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
            name = report.nodeid.split("::")[0]
            self.recorder.ran[name] = self.recorder.ran.get(name, 0) + 1

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self) -> None:
        self.active = False
        self.out.mkdir(parents=True, exist_ok=True)
        worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
        target = self.out / f"record-{worker}-{os.getpid()}.json"
        target.write_text(json.dumps(self.recorder.as_json()), encoding="utf-8")


def _begin(config: Any) -> None:
    out = os.environ.get("AFFECTED_TESTS_DIR", "")
    if not out or config.pluginmanager.has_plugin("affected-tests-record"):
        return
    plugin = Plugin(Recorder(str(config.rootpath)), Path(os.path.abspath(out)),
                    os.environ.get("AFFECTED_TESTS_LINES", "") == "1")
    config.pluginmanager.register(plugin, "affected-tests-record")
    plugin.start()


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config: Any) -> None:
    """Before tests/conftest.py is imported: it imports modules of the app."""
    _begin(early_config)


def pytest_configure(config: Any) -> None:
    _begin(config)
