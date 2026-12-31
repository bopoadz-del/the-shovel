"""A chosen test runs once, and in a second profile only when that profile can
give another answer: the kit, or the database.

The suite of a small repository is really run in the three profiles CI has;
the facts come from what it did there. Then a change is made and the shares of
the three suites are read from the plan.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import affected_tests_map, affected_tests_pick
from scripts.affected_tests_pick import (
    PROFILES,
    Plan,
    cost,
    documents,
    failed_in,
    make_plan,
    replay,
    suite_of,
    unseen,
)
from tests import _reach_repo as repo

APP = {
    "pytest.ini": "[pytest]\nmarkers =\n    timing: wall clock\n",
    "app/__init__.py": "",
    "app/kit.py": "import os\n\n\ndef rows():\n    return full() if os.getenv('CEREBRUM_VIRGIN') == 'false' else few()\n\n\n"
                  "def full():\n    return [1, 2]\n\n\ndef few():\n    return [1]\n",
    "app/db.py": "from sqlalchemy import create_engine, text\n\n\ndef engine():\n    return create_engine('sqlite://')\n\n\n"
                 "def ask():\n    with engine().connect() as c:\n        return c.execute(text('select 1')).scalar()\n",
    "app/store.py": "from app.db import ask\n\n\ndef stored():\n    return ask()\n",
    "app/sums.py": "from app.names import NAME\n\n\ndef add(a, b):\n    assert NAME\n    return a + b\n",
    "app/names.py": "NAME = 'n'\n",
    "docs/GUIDE.md": "read by a test\n", "docs/RULES.md": "read by the app\n", "docs/OLD.md": "read by nobody\n",
    "docs/packs/one.md": "x\n",
    "scripts/pack.py": "from pathlib import Path\n\n# docs/OLD.md is only spoken of here\nprint(open('docs/RULES.md').read())\n"
                       "print(sorted(Path('docs', 'packs').glob('*.md')))\n",
    # Filled from the kit when it is imported, read by a function in one of two ways.
    "app/registry.py": "from app.kit import rows\n\nREG = rows()\n",
    "app/tools.py": "from app import names, registry\n\n\ndef listed():\n    if len(registry.REG) > 1:\n        return names.NAME * 2\n"
                    "    return names.NAME\n",
    # A pure function in a file whose other function opens the database.
    "app/mixed.py": "from app import db\nfrom app.names import NAME\n\n\ndef pure(x):\n    return x if NAME else 0\n\n\n"
                    "def other():\n    return db.ask()\n",
    "app/flat.py": "import os\n\nfrom app.names import NAME\n\n\ndef flat(kind=''):\n    if len(kind) > 7:\n        return NAME\n    return NAME * 2\n",
    "app/lazy.py": "from app import db\n\n\nclass Lazy:\n    def __getattr__(self, name):\n        return db.ask()\n\n\nengine = Lazy()\n",
    "scripts/ask.py": "from app.db import ask\n\nprint(ask())\n",
    "tests/__init__.py": "",
    "tests/conftest.py": "import os\nimport sys\n\nimport pytest\n\nsys.path.insert(0, os.getcwd())\n\n\n"
                         "def loaded():\n    return os.getenv('CEREBRUM_VIRGIN') == 'false'\n\n\n"
                         "needs_kit = pytest.mark.skipif(not loaded(), reason='kit')\n",
    "tests/test_add.py": "from app.sums import add\n\n\ndef test_add():\n    assert add(1, 1) == 2\n",
    "tests/test_kit.py": "from app.kit import rows\nfrom app.names import NAME\n\n\ndef test_rows():\n    assert rows() and NAME\n",
    "tests/test_marked.py": "from app.names import NAME\nfrom tests.conftest import needs_kit\n\n\n"
                            "@needs_kit\ndef test_marked():\n    assert NAME\n",
    "tests/test_tools.py": "from app.tools import listed\n\n\ndef test_listed():\n    assert listed()\n",
    "tests/test_mixed.py": "from app.mixed import pure\n\n\ndef test_pure():\n    assert pure(1) == 1\n",
    # Other lines of one function run with the kit; the test says nothing of it.
    "tests/test_flat.py": "import os\n\nfrom app.flat import flat\n\n\ndef test_flat():\n"
                          "    assert flat(next(v for k, v in os.environ.items() if k.endswith('_KITS')))\n",
    "tests/test_store.py": "from app.names import NAME\nfrom app.store import stored\n\n\ndef test_stored():\n    assert stored() and NAME\n",
    "tests/test_child.py": "import subprocess\nimport sys\n\nfrom app.names import NAME\n\n\ndef test_child():\n"
                           "    assert NAME\n    subprocess.run([sys.executable, '-c', 'import app.db'], check=True)\n",
    "tests/test_guide.py": "def test_guide():\n    assert open('docs/GUIDE.md').read()\n",
}
ENVIRONMENT = {
    "production-like": {"CEREBRUM_VIRGIN": "false", "CEREBRUM_DOMAIN_KITS": "construction"},
    "virgin": {"CEREBRUM_VIRGIN": "true", "CEREBRUM_DOMAIN_KITS": ""},
    "postgres": {"CEREBRUM_VIRGIN": "true", "CEREBRUM_DOMAIN_KITS": ""},
}


class Three:
    """The repository, a map of all suites with the facts, and a way to change it."""

    def __init__(self, folder: Path) -> None:
        self.root, self.map_file = folder / "repo", folder / "maps" / "map.json"
        self.map_file.parent.mkdir()
        self.root.mkdir()
        repo.git(self.root, "init", "-q", "-b", "main")
        self.base = repo.commit(self.root, APP, "base")
        with pytest.MonkeyPatch.context() as patch:
            for profile, values in ENVIRONMENT.items():
                for name, value in values.items():
                    patch.setenv(name, value)
                done = repo.run_suite(self.root, folder / "records" / profile)
                assert done.returncode == 0, done.stdout + done.stderr
                self._map(folder / "records" / profile, folder / "suites" / f"{profile}.json")
        self._map(folder / "records", self.map_file)
        self.said = affected_tests_pick.main(["--root", str(self.root), "profiles", "--map", str(self.map_file),
                                              "--of", str(folder / "suites")])
        self.facts = json.loads(self.map_file.read_text())["profiles"]

    def _map(self, records: Path, out: Path) -> None:
        assert affected_tests_map.main(["--root", str(self.root), "--records", str(records), "--commit", self.base,
                                        "--out", str(out)]) == 0

    def after(self, change: dict[str, str | None]) -> None:
        repo.git(self.root, "checkout", "-q", "-B", "main", self.base)
        repo.git(self.root, "checkout", "-q", "-B", "work", "main")
        repo.commit(self.root, change)

    def shares(self, change: dict[str, str | None], map_file: Path | None = None) -> dict[str, set[str]]:
        self.after(change)
        plan = make_plan(self.root, "main", map_file or self.map_file)
        assert plan.mode == "chosen", plan.reason
        return {p: {t.removeprefix("tests/test_").removesuffix(".py") for t in plan.tests_in(p)} for p in PROFILES}


@pytest.fixture(scope="module")
def three(tmp_path_factory) -> Three:
    return Three(tmp_path_factory.mktemp("three"))


@pytest.mark.parametrize("profile, tests", [
    ("virgin", {"tests/test_kit.py", "tests/test_marked.py", "tests/test_tools.py", "tests/test_flat.py"}),
    ("postgres", {"tests/test_store.py", "tests/test_child.py"}),
])
def test_the_map_says_which_tests_a_profile_can_change(three, profile, tests):
    assert three.said == 0
    assert set(three.facts[profile]) == tests


NAMED = {"add", "kit", "marked", "store", "child", "tools", "mixed", "flat"}
KIT = {"kit", "marked", "tools", "flat"}


@pytest.mark.parametrize("change, virgin, postgres", [
    # A name every one of these uses changes: each runs once, and a second
    # time only where its answer can differ.
    ({"app/names.py": "NAME = 'm'\n"}, KIT, {"store", "child"}),
    # The pull request edits one test and adds one: the map's facts are not theirs.
    ({"tests/test_add.py": APP["tests/test_add.py"] + "\n", "app/names.py": "NAME = 'm'\n",
      "tests/test_new.py": "def test_new():\n    assert True\n"},
     KIT | {"add", "new"}, {"store", "child"}),
    # New tests of which nothing is known go to PostgreSQL when an import, a
    # file they name or a helper they ask for can open the database.
    ({"tests/test_far.py": "def test_far():\n    from app.store import stored\n    assert stored\n",
      "tests/test_script.py": "def test_script():\n    assert open('scripts/ask.py')\n",
      "tests/test_helped.py": "from tests.helpers import rows_of_db as rows\n\n\ndef test_helped(rows):\n    assert rows\n",
      # The same word, and no import of the helper.
      "tests/test_word.py": "def test_word():\n    rows_of_db = 1\n    assert rows_of_db\n",
      "tests/test_near.py": "from app.kit import few\n\n\ndef test_near():\n    assert few()\n",
      "tests/helpers.py": "import pytest\n\nfrom app import store\n\n\n@pytest.fixture\ndef rows_of_db():\n    return store.stored()\n"},
     {"far", "script", "helped", "near", "word"}, {"far", "script", "helped"}),
])
def test_a_chosen_test_runs_again_only_where_its_answer_can_differ(three, change, virgin, postgres):
    shares = three.shares(change)
    assert ("app/names.py" not in change or NAMED <= shares["production-like"]) and virgin <= shares["production-like"]
    assert (shares["virgin"], shares["postgres"]) == (virgin, postgres)


@pytest.mark.parametrize("change, profile, chosen", [
    # The changed code asks for the kit, or for the database, or begins to.
    ({"app/sums.py": "import os\n\n\ndef add(a, b):\n    return a + b + len(os.getenv('CEREBRUM_DOMAIN_KITS', '')) * 0\n"},
     "virgin", {"add"}),
    ({"app/sums.py": "from app.db import ask\n\n\ndef add(a, b):\n    return a + b * ask()\n"}, "postgres", {"add"}),
    ({"app/db.py": APP["app/db.py"].replace("select 1", "select 2")}, "postgres", {"store", "child"}),
    ({"app/kit.py": APP["app/kit.py"].replace("[1]", "[3]")}, "virgin", {"kit", "tools"}),
])
def test_code_that_asks_for_a_profile_takes_its_tests_there(three, change, profile, chosen):
    shares = three.shares(change)
    assert shares["production-like"] == chosen
    assert shares[profile] == chosen


ADD = "from app.names import NAME\n\n\ndef add(a, b):\n    assert NAME\n    return a + b"


@pytest.mark.parametrize("change, profile, test", [
    # Through a module between it and the database, or the kit.
    ({"app/sums.py": "from app.store import stored\n" + ADD + " + stored() * 0\n"}, "postgres", "add"),
    ({"app/sums.py": "from app import registry\n" + ADD + " + len(registry.REG) * 0\n"}, "virgin", "add"),
    ({"app/sums.py": "from app.tools import listed\n" + ADD + " + len(listed()) * 0\n"}, "virgin", "add"),
    # Through a name its file already had.
    ({"app/mixed.py": APP["app/mixed.py"].replace("return x if", "return x * db.ask() if")}, "postgres", "mixed"),
    # Through an object that opens it in a method nobody names.
    ({"app/sums.py": "from app.lazy import engine\n" + ADD + " + engine.one * 0\n"}, "postgres", "add"),
    # Through a module given as text, or a name that is not known.
    ({"app/sums.py": "import importlib\n" + ADD + " + importlib.import_module('app.db').ask() * 0\n"}, "postgres", "add"),
    ({"app/sums.py": "import importlib\n" + ADD + " + len(str(importlib.import_module('app.' + 'db'))) * 0\n"}, "virgin", "add"),
    # Through a default, a decorator or a value made at import.
    ({"app/sums.py": "from app.db import ask\nfrom app.names import NAME\n\nONE = ask()\n\n\ndef add(a, b):\n    assert NAME\n    return a + b * ONE\n"},
     "postgres", "add"),
])
@pytest.mark.parametrize("when", ["in the pull request", "on main after the map"])
def test_code_that_begins_to_reach_a_profile_takes_its_tests_there(three, change, profile, test, when):
    if when == "in the pull request":
        assert test in three.shares(change)[profile]
        return
    repo.git(three.root, "checkout", "-q", "-B", "main", three.base)
    repo.commit(three.root, change)
    repo.git(three.root, "checkout", "-q", "-B", "work", "main")
    repo.commit(three.root, {"app/names.py": "NAME = 'm'\n"})
    plan = make_plan(three.root, "main", three.map_file)
    assert plan.mode == "chosen", plan.reason
    assert f"tests/test_{test}.py" in plan.tests_in(profile)


@pytest.mark.parametrize("change, test", [
    ({"app/sums.py": ADD + " + 0\n"}, "add"), ({"app/mixed.py": APP["app/mixed.py"].replace("else 0", "else 1")}, "mixed")])
def test_a_change_that_reaches_no_profile_runs_once(three, change, test):
    shares = three.shares(change)
    assert (shares["production-like"], shares["virgin"], shares["postgres"]) == ({test}, set(), set())


@pytest.mark.parametrize("profile", ["virgin", "postgres"])
def test_a_map_without_the_facts_runs_every_chosen_test_everywhere(three, tmp_path, profile):
    made = json.loads(three.map_file.read_text())
    del made["profiles"]
    (tmp_path / "map.json").write_text(json.dumps(made))
    shares = three.shares({"app/names.py": "NAME = 'm'\n"}, tmp_path / "map.json")
    assert shares[profile] == shares["production-like"] == NAMED


@pytest.mark.parametrize("change, answer, said", [
    ({"docs/OLD.md": "new\n"}, True, "nothing reads"),
    ({"docs/OLD.md": None, "NOTES.md": "x\n"}, True, "2 documents"),
    ({"docs/GUIDE.md": "new\n"}, False, "tests/test_guide.py"),
    ({"docs/RULES.md": "new\n"}, False, "scripts/pack.py"),
    ({"docs/packs/two.md": "new\n"}, False, "scripts/pack.py"),
    ({"docs/OLD.md": "new\n", "app/names.py": "NAME = 'm'\n"}, False, "app/names.py is not a document"),
])
def test_a_document_that_a_test_or_the_code_reads_is_not_only_a_document(three, change, answer, said):
    three.after(change)
    given, why = documents(three.root, "main", three.map_file)
    assert given is answer, why
    assert said in why


@pytest.mark.parametrize("base, answer", [("main", "true"), ("", "false")])
def test_a_push_is_compared_with_the_last_commit_that_was_tested(three, capsys, base, answer):
    """The run of a code change can be replaced by the run of the document
    pushed after it. Seen from main's last tested commit both are there."""
    repo.git(three.root, "checkout", "-q", "-B", "main", three.base)
    repo.commit(three.root, {"app/names.py": "NAME = 'm'\n"})
    repo.git(three.root, "checkout", "-q", "-B", "work", "main")
    repo.commit(three.root, {"docs/OLD.md": "later\n"})
    capsys.readouterr()
    assert affected_tests_pick.main(["--root", str(three.root), "docs", "--base", base, "--map", str(three.map_file)]) == 0
    assert capsys.readouterr().out.strip() == answer


@pytest.mark.parametrize("map_name", ["none.json", "bad.json"])
def test_without_a_map_no_change_is_only_documents(three, tmp_path, map_name):
    (tmp_path / "bad.json").write_text("{")
    three.after({"docs/OLD.md": "new\n"})
    assert documents(three.root, "main", tmp_path / map_name)[0] is False


@pytest.mark.parametrize("line, found", [
    ("2026-01-01T00:00:00Z FAILED tests/test_a.py::test_x[1] - assert 1 == 2", {"tests/test_a.py::test_x[1]"}),
    ("[gw1] [ 93%] ERROR tests/hats/test_b.py::test_y ", {"tests/hats/test_b.py::test_y"}),
    ("ERROR tests/hats/test_b.py - ImportError: no", {"tests/hats/test_b.py"}),
    ("worker 'gw0' crashed while running 'tests/test_c.py::test_z'", {"tests/test_c.py::test_z"}),
    ("[gw1] [ 93%] PASSED tests/test_d.py::test_x", set()),
])
def test_a_log_says_which_tests_failed(line, found):
    assert failed_in(line) == found


@pytest.mark.parametrize("job, suite", [
    ("test (virgin, shard 1/3)", "virgin"), ("test (production-like, shard 2/3)", "production-like"),
    ("test-postgres (shard 4/4)", "postgres"), ("test-timing (PostgreSQL, alone)", "postgres"),
    ("targeted-tests", "virgin"),
])
def test_a_job_is_tied_to_its_suite(job, suite):
    assert suite_of(job) == suite


@pytest.mark.parametrize("only, alone, jobs, minutes", [
    # Before: both files in every suite. 8 minutes of tests on 4 workers, a
    # job's 90 seconds of setup, the timing tests in a job of their own.
    ({}, ["tests/test_b.py"], 4, 12), ({"virgin": {}, "postgres": {"tests/test_b.py": "db"}}, ["tests/test_b.py"], 3, 6),
    ({"virgin": {}, "postgres": {}}, ["tests/test_b.py"], 1, 4),
])
def test_what_a_choice_costs_follows_the_suites_it_needs(only, alone, jobs, minutes):
    plan = Plan("chosen", "", {"tests/test_a.py": ["x"], "tests/test_b.py": ["x"]}, only=only, alone={"timing": alone})
    spent = {"tests/test_a.py": 480.0, "tests/test_b.py": 0.0}
    plan.spent, plan.seconds = spent, 480.0
    assert cost(plan, spent) == (jobs, minutes)


ONE, TWO = "tests/test_a.py::test_one", "tests/test_a.py::test_two"


@pytest.mark.parametrize("failed, left", [
    # Seen where it failed and still runs; the repeat in another suite is not needed.
    ({"production-like": [ONE], "virgin": [ONE], "postgres": [ONE]}, {}),
    # Only the suite that no longer runs it showed this one.
    ({"virgin": [ONE]}, {"virgin": ["tests/test_a.py"]}),
    # Another test of the same file failing elsewhere does not show this one.
    ({"production-like": [ONE], "postgres": [ONE, TWO]}, {"postgres": ["tests/test_a.py"]}),
    ({}, {}),
])
def test_a_failure_is_seen_only_where_that_test_failed_and_still_runs(failed, left):
    plan = Plan("chosen", "", {"tests/test_a.py": ["x"]}, only={"virgin": {}, "postgres": {}})
    assert unseen(failed, plan) == left
    assert unseen(failed, Plan("all", "")) == {}


@pytest.mark.parametrize("landed", ["squashed", "by a merge commit"])
@pytest.mark.parametrize("failed, job, left", [
    ("tests/test_kit.py", "test (virgin, shard 1/1)", {}),
    ("tests/test_add.py", "test (virgin, shard 1/1)", {"virgin": ["tests/test_add.py"]}),
    ("tests/test_guide.py", "test-postgres (shard 1/4)", {"postgres": ["tests/test_guide.py"]}),
])
def test_the_replay_names_a_failed_test_the_choice_would_leave_out(three, tmp_path, landed, failed, job, left):
    three.after({"app/names.py": "NAME = 'm'\n"})
    head = repo.git(three.root, "rev-parse", "HEAD")
    (tmp_path / "1.log").write_text(f"FAILED {failed}::test_it - boom\n")
    index = tmp_path / "index.tsv"
    base = repo.git(three.root, "rev-parse", "main")
    if landed == "by a merge commit":  # the commit is then part of main
        repo.git(three.root, "checkout", "-q", "main")
        repo.git(three.root, "-c", "user.name=t", "-c", "user.email=t@t", "merge", "-q", "--no-ff", "--no-edit", "work")
    index.write_text(f"7\t{head}\t{base}\t\t\n7\t{head}\t{base}\t{job}\t1.log\n")
    (row,) = replay(three.root, affected_tests_pick.cases_of(index), [three.map_file], None)
    assert row["left_out"] == left
    assert row["chosen"]["production-like"] == str(len(NAMED))
    code = affected_tests_pick.main(["--root", str(three.root), "replay", "--index", str(index),
                                     "--maps", str(three.map_file.parent), "--out", str(tmp_path / "table.md")])
    assert code == (1 if left else 0)
    assert "| #7 |" in (tmp_path / "table.md").read_text()


@pytest.mark.parametrize("printed", ["FAILED tests/test_a.py::test_x - no", "[gw1] [ 9%] ERROR tests/hats/test_b.py::test_y "])
def test_a_file_a_log_only_speaks_of_is_no_failed_test(three, tmp_path, printed):
    three.after({"app/names.py": "NAME = 'm'\n"})
    head, base = (repo.git(three.root, "rev-parse", name) for name in ("HEAD", "main"))
    (tmp_path / "1.log").write_text(f"{printed}\nFAILED tests/test_add.py::test_it - boom\n")
    index = tmp_path / "index.tsv"
    index.write_text(f"7\t{head}\t{base}\ttest (virgin, shard 1/1)\t1.log\n")
    (row,) = replay(three.root, affected_tests_pick.cases_of(index), [three.map_file], None)
    assert row["failed"] == {"virgin": ["tests/test_add.py::test_it"]}
    assert row["left_out"] == {"virgin": ["tests/test_add.py"]}


@pytest.mark.parametrize("on", ["the branch", "main"])
def test_a_failed_test_new_on_either_side_counts(three, on):
    three.after({"tests/test_fresh.py": "def test_fresh():\n    assert True\n"})
    without, having = (repo.git(three.root, "rev-parse", name) for name in ("main", "HEAD"))
    case = {"head": without if on == "main" else having, "base": having if on == "main" else without,
            "failed": {"virgin": ["tests/test_fresh.py::test_fresh", "tests/test_gone.py::t"]}}
    assert affected_tests_pick.of_the_suite(three.root, case) == {"virgin": ["tests/test_fresh.py::test_fresh"]}
