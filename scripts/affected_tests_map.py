"""Builds the map a pull request picks its tests from.

    python -m scripts.affected_tests_map --records DIR --commit SHA --out map.json \
        [--durations test_durations.json --durations-out kept.json]

``DIR`` holds what the suite's shards left behind: their coverage files, whose
contexts name the test file that ran each line, and the JSON records of
``scripts/affected_tests_record.py``. Run it in a checkout of the commit the
suite ran on, because lines become function names here and only here. From then
on the map speaks of ``file -> function -> test files``, so it still reads
after other lines move.

``map.json`` holds:

* ``commit``     the commit the suite ran on
* ``tests``      every test file collected; the lists below point into it.
                 The first two entries are not files: ``(every test)`` and
                 ``(import)`` (see the recorder)
* ``functions``  file -> function -> a number in ``sets``
* ``read`` / ``listed``  file or folder -> ``by`` (a number in ``sets``) and
                 ``kept`` (functions and module names that hold what was read
                 for the life of the process)
* ``loaded``     Python file outside ``app`` -> a number in ``sets``
* ``started``    test file -> the repository files its child processes name
* ``seconds`` / ``marks``  per test file
* ``lines``      test file -> a digest of the lines of the app it ran: two maps
                 of one commit with another digest ran it another way
* ``sets``       lists of places in ``tests``

A record or coverage file that is missing means a map that knows less than it
says, so the count of each is required: ``--shards N`` fails the build when
fewer than N folders of records, or a folder without coverage, are found.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from scripts.affected_tests_code import Module, read_module
from scripts.affected_tests_record import EVERY, IMPORT, NOBODY

SCHEMA = 1


def tracked(root: Path) -> set[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True).stdout
    return {p for p in out.decode("utf-8").split("\0") if p}


def folders_of(files: Iterable[str]) -> set[str]:
    found = {"."}
    for file in files:
        parts = file.split("/")[:-1]
        found.update("/".join(parts[:n]) for n in range(1, len(parts) + 1))
    return found


def functions_of(module: Module, contexts: dict[int, Iterable[str]]) -> dict[str, set[str]]:
    """Function -> the labels under which one of its own lines ran."""
    found: dict[str, set[str]] = {}
    for name, d in module.defs.items():
        labels = {c for line in d.lines for c in contexts.get(line, ()) if c != NOBODY}
        if labels:
            found[name] = labels
    return found


def kept_in(stacks: Iterable[Iterable[str]], modules: dict[str, Module]) -> set[str]:
    """Of the functions on the stack when a file was read, those that keep
    their result; and the names an importing module gave to it."""
    found: set[str] = set()
    for stack in stacks:
        for frame in stack:
            path, _, name = frame.partition("::")
            module = modules.get(path)
            if module is None:
                continue
            if name.startswith("<module>"):
                found.update(f"{path}::{b}" for b in module.bound_at(int(name.rpartition(":")[2])))
            elif name in module.defs and (module.defs[name].cached or module.defs[name].stores):
                found.add(f"{path}::{name}")
    return found


def digest(pages: dict[str, int]) -> str:
    said = "\n".join(f"{path} {bits:x}" for path, bits in sorted(pages.items()))
    return hashlib.sha256(said.encode()).hexdigest()[:16]


class Builder:
    def __init__(self, root: Path, files: set[str]) -> None:
        self.root, self.files, self.folders = root, files, folders_of(files)
        self.modules: dict[str, Module] = {}
        self.tests: set[str] = set()
        self.functions: dict[str, dict[str, set[str]]] = {}
        self.pages: dict[str, dict[str, dict[str, set[str]]]] = {"read": {}, "listed": {}}
        self.loaded: dict[str, set[str]] = {}
        self.started: dict[str, set[str]] = {}
        self.marks: dict[str, set[str]] = {}
        self.faults: dict[str, int] = {}
        self.lines: dict[str, dict[str, int]] = {}  # test file -> file -> one bit per line

    def module(self, path: str) -> Module | None:
        if path not in self.modules and path in self.files and path.endswith(".py"):
            self.modules[path] = read_module(path, (self.root / path).read_text(encoding="utf-8"))
        return self.modules.get(path)

    def add_record(self, record: dict) -> None:
        self.tests.update(t for t in record["collected"] if t in self.files)
        for kind, known in (("read", self.files), ("listed", self.folders)):
            for path, page in record[kind].items():
                if path not in known:
                    continue
                for stack in page["stacks"]:
                    for frame in stack:
                        self.module(frame.partition("::")[0])
                entry = self.pages[kind].setdefault(path, {"by": set(), "kept": set()})
                entry["by"].update(t for t in page["tests"] if t != NOBODY)
                entry["kept"].update(kept_in(page["stacks"], self.modules))
        for path, tests in record["loaded"].items():
            if path in self.files and not path.startswith("app/"):
                self.loaded.setdefault(path, set()).update(t for t in tests if t != NOBODY)
        for test, named in record["started"].items():
            self.started.setdefault(test, set()).update(named)
        for test, marks in record["marks"].items():
            self.marks.setdefault(test, set()).update(marks)
        for name, count in record["faults"].items():
            self.faults[name] = self.faults.get(name, 0) + count

    def add_coverage(self, file: Path, roots: Iterable[str]) -> int:
        from coverage import CoverageData

        data = CoverageData(str(file))
        data.read()
        seen = 0
        for measured in data.measured_files():
            path = measured.replace("\\", "/")
            for root in roots:
                if path.lower().startswith(root.lower()):
                    path = path[len(root):]
                    break
            module = self.module(path)
            if module is None:
                continue
            seen += 1
            book = self.functions.setdefault(path, {})
            contexts = data.contexts_by_lineno(measured)
            for name, labels in functions_of(module, contexts).items():
                book.setdefault(name, set()).update(labels)
            for line, labels in contexts.items():
                for label in labels:
                    page = self.lines.setdefault(label, {})
                    page[path] = page.get(path, 0) | 1 << line
        data.close()
        return seen

    def as_json(self, commit: str, durations: dict[str, float]) -> dict:
        tests = [EVERY, IMPORT, *sorted(self.tests)]
        place = {t: i for i, t in enumerate(tests)}
        sets: dict[tuple[int, ...], int] = {}

        def number(names: Iterable[str]) -> int:
            key = tuple(sorted(place[n] for n in names if n in place))
            return sets.setdefault(key, len(sets))

        seconds: dict[str, float] = {}
        for test, spent in durations.items():
            name = test.split("::", 1)[0]
            if name in place:
                seconds[name] = seconds.get(name, 0.0) + spent
        pages = {
            kind: {p: {"by": number(e["by"]), "kept": sorted(e["kept"])} for p, e in sorted(book.items())}
            for kind, book in self.pages.items()
        }
        return {
            "schema": SCHEMA, "commit": commit, "tests": tests,
            "functions": {p: {n: number(t) for n, t in sorted(book.items())}
                          for p, book in sorted(self.functions.items())},
            **pages,
            "loaded": {p: number(t) for p, t in sorted(self.loaded.items())},
            "started": {t: sorted(n) for t, n in sorted(self.started.items())},
            "seconds": {t: round(s, 2) for t, s in sorted(seconds.items())},
            "marks": {t: sorted(m) for t, m in sorted(self.marks.items())},
            "lines": {t: digest(self.lines[t]) for t in tests[2:] if t in self.lines},
            "faults": self.faults,
            "sets": [list(k) for k in sets],
        }


def build(root: Path, records: Path, commit: str, durations: dict[str, float], shards: int) -> dict:
    builder = Builder(root, tracked(root))
    folders = sorted({p.parent for p in records.rglob("record-*.json")})
    if len(folders) < shards:
        raise SystemExit(f"{len(folders)} folders of records under {records}, {shards} expected")
    for folder in folders:
        roots = set()
        for file in sorted(folder.glob("record-*.json")):
            record = json.loads(file.read_text(encoding="utf-8"))
            roots.add(record["root"])
            builder.add_record(record)
        covered = sorted(f for f in folder.glob(".coverage*") if f.is_file())
        if not covered or not sum(builder.add_coverage(f, roots) for f in covered):
            raise SystemExit(f"no coverage of the app in {folder}")
    return builder.as_json(commit, durations)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--durations", type=Path, help="measured seconds per test (pytest-split's format)")
    ap.add_argument("--durations-out", type=Path, help="the same, without the tests that are gone")
    ap.add_argument("--shards", type=int, default=1, help="how many folders of records there must be")
    ap.add_argument("--root", type=Path, default=Path.cwd())
    a = ap.parse_args(argv)
    durations = json.loads(a.durations.read_text(encoding="utf-8")) if a.durations else {}
    made = build(a.root, a.records, a.commit, durations, a.shards)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(made, separators=(",", ":")), encoding="utf-8")
    if a.durations_out:
        kept = {t: s for t, s in durations.items() if t.split("::", 1)[0] in made["seconds"]}
        a.durations_out.write_text(json.dumps(kept), encoding="utf-8")
    print(f"map of {a.commit[:12]}: {len(made['tests']) - 2} test files, "
          f"{sum(map(len, made['functions'].values()))} functions in {len(made['functions'])} files, "
          f"{len(made['read'])} files read, {len(made['listed'])} folders listed, "
          f"{a.out.stat().st_size // 1024} KB; recorder faults: {made['faults'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
