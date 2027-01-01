"""A pull request runs the tests its change can reach, and all of them when
that cannot be known.

The cases run on a small repository whose suite is really run under the
recorder (tests/_reach_repo.py); each one makes a change, commits it and asks
which test files are chosen.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import affected_tests_map, affected_tests_pick
from scripts.affected_tests_pick import (
    Change,
    Plan,
    changes,
    check,
    describe,
    edits,
    is_test,
    load_map,
    make_plan,
    plan_by_import,
    shards,
    write_plan,
)
from tests import _reach_repo as repo

FILES = repo.FILES
SUMS, RATES, KEPT, OTHER = (FILES[f"app/{n}.py"] for n in ("sums", "rates", "kept", "other"))


class Small:
    def __init__(self, folder: Path) -> None:
        self.root, records = folder / "repo", folder / "records"
        self.base = repo.build(self.root, records)
        self.map_file = folder / "map.json"
        seconds = folder / "seconds.json"
        seconds.write_text(json.dumps({"tests/test_add.py::test_add": 2.0, "tests/test_gone.py::t": 9.0}))
        assert affected_tests_map.main([
            "--root", str(self.root), "--records", str(records), "--commit", self.base,
            "--durations", str(seconds), "--out", str(self.map_file)]) == 0
        self.map = json.loads(self.map_file.read_text(encoding="utf-8"))

    def after(self, *steps: dict[str, str | None], main: dict[str, str | None] | None = None) -> Plan:
        """The plan for a branch holding ``steps``; ``main`` first moves main
        on past the commit the map was built on."""
        repo.git(self.root, "checkout", "-q", "-B", "main", self.base)
        if main:
            repo.commit(self.root, main, "main moved")
        repo.git(self.root, "checkout", "-q", "-B", "work", "main")
        for step in steps:
            repo.commit(self.root, step)
        return make_plan(self.root, "main", self.map_file)


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> Small:
    return Small(tmp_path_factory.mktemp("reach"))


def _names(plan: Plan) -> set[str]:
    return {t.removeprefix("tests/test_").removesuffix(".py") for t in plan.tests}


@pytest.mark.parametrize("change, chosen", [
    # a function's body: the tests that ran it, and the scan of its source
    ({"app/other.py": OTHER.replace("return 1", "return 2 - 1")}, {"other", "scan", "process"}),
    ({"app/sums.py": SUMS.replace("x * RATE", "RATE * x")}, {"rated"}),
    # a comment, or lines that moved: the scan still reads them, no test runs them
    ({"app/other.py": "# a remark\n" + OTHER}, {"scan"}),
    ({"app/sums.py": SUMS.replace("# a remark", "# another")}, set()),
    # a constant: the functions that name it, not the whole module
    ({"app/sums.py": SUMS.replace("RATE = 3", "RATE = 1 + 2")}, {"rated"}),
    # a signature and a docstring of a registered function: its callers and
    # whoever reads the registry, also while tests are collected
    ({"app/sums.py": SUMS.replace("b=1", "b=1, c=0")}, {"add", "names"}),
    ({"app/sums.py": SUMS.replace("Two numbers", "Two figures")}, {"add", "names"}),
    # a function behind a cache: only the first test ran it, both use it
    ({"app/kept.py": KEPT.replace("[4, 5]", "[4, 4 + 1]")}, {"kept_1", "kept_2"}),
    # a data file read once and kept: only the first test opened it
    ({"data/rates.json": '{"steel": 3, "sand": 2, "salt": 1}\n'}, {"rate_1", "rate_2"}),
    # a new and a deleted file in a folder a test lists; a changed one is not opened
    ({"data/packs/two.json": "{}\n"}, {"packs"}),
    ({"data/packs/one.json": None, "data/packs/three.json": "{}\n"}, {"packs"}),
    ({"data/packs/one.json": "[]\n"}, set()),
    # a helper beside the tests, and a script a test starts
    ({"tests/_shared.py": "ANSWER = 2 - 1\n"}, {"other"}),
    ({"scripts/tool.py": "from app.other import alone\n\nprint(alone(), 1)\n"}, {"process"}),
    # test files: changed, new, and deleted
    ({"tests/test_add.py": FILES["tests/test_add.py"] + "\n\ndef test_more():\n    assert add(2)\n"}, {"add"}),
    ({"tests/test_fresh.py": "def test_fresh():\n    assert True\n"}, {"fresh"}),
    ({"tests/test_add.py": None}, set()),
    # nothing reads it
    ({"docs/notes.txt": "still nothing\n"}, set()),
])
def test_the_change_picks_exactly_the_tests_it_can_reach(small, change, chosen):
    plan = small.after(change)
    assert _names(plan) == chosen, plan.tests
    assert plan.mode == ("chosen" if chosen else "none"), plan.reason


@pytest.mark.parametrize("change, why", [
    ({"tests/conftest.py": FILES["tests/conftest.py"] + "\nEXTRA = 1\n"}, "tests/conftest.py"),
    ({"pytest.ini": FILES["pytest.ini"] + "    slow: slow\n"}, "pytest.ini"),
    ({"requirements.txt": "x==1\n"}, "requirements.txt"),
    ({"app/setup.py": "def prepare():\n    return 1 == 1\n"}, "setup every test shares"),
    ({"app/sums.py": SUMS.replace("return x\n", "return x + 0\n")}, "no test is known to reach app/sums.py"),
    ({"app/sums.py": "def add(:\n"}, "cannot be read as Python"),
])
def test_what_cannot_be_known_runs_everything(small, change, why):
    plan = small.after(change)
    assert plan.mode == "all"
    assert why in plan.reason
    assert plan.alone_in("postgres", "timing") == ["tests/test_clock.py"]


def _migration(up: str, head: str = "") -> str:
    return (f"import sqlalchemy as sa\nfrom alembic import op\n{head}\nrevision = '2'\n\n\ndef upgrade():\n    conn = op.get_bind()\n"
            + "".join(f"    {line}\n" for line in up.split("\n")) + "\n\ndef downgrade():\n    op.drop_table('notes')\n")


TABLE = 'op.create_table("notes", sa.Column("id", sa.String(), primary_key=True), sa.Column("words", sa.Text()))'
ADDING = [
    TABLE,
    TABLE + '\nop.create_index("a", "notes", ["words"], unique=True)',
    'if "notes" not in sa.inspect(conn).get_table_names():\n    ' + TABLE,
    'op.create_index("b", "people", ["name"])',
    'op.add_column("people", sa.Column("place", sa.String(), nullable=True))',
    'op.add_column("people", sa.Column("place", sa.String(), nullable=False, server_default=""))']
CHANGING = [
    TABLE + '\nop.execute("UPDATE people SET name = 1")', TABLE + '\nconn.execute(sa.text("DELETE FROM people"))',
    TABLE + '\nop.drop_column("people", "name")', TABLE + '\nop.alter_column("people", "name", nullable=False)',
    TABLE + '\nwith op.batch_alter_table("people") as t:\n    t.drop_column("name")',
    'op.create_index("c", "people", ["name"], unique=True)', 'op.create_index("c", "people", ["name"], **more)',
    'op.add_column("people", sa.Column("place", sa.String(), nullable=False))',
    'op.add_column("people", sa.Column("place", sa.String(), unique=True))', 'op.add_column("people", place)',
    'op.add_column("people", sa.Column("place", sa.String(), sa.CheckConstraint("place > 1")))',
    'op.add_column("people", sa.Column("place", sa.String(), nullable=False, server_default=None))',
    'op.add_column("people", sa.Column("place", sa.String(), **more))', 'op.add_column("people", sa.Column("place", *more))',
    TABLE + "\nsa.Table('people', sa.MetaData()).drop(conn)", TABLE + "\nsa.MetaData().drop_all(op.get_bind())",
    TABLE + "\nother = conn", TABLE + "\ndowngrade()",
    TABLE + "\nhelp_with(op)", "pass", "x = ("]


@pytest.mark.parametrize("up", ADDING)
def test_a_new_migration_that_only_adds_runs_the_tests_of_what_it_adds(small, up):
    path = "alembic/versions/0002_notes.py"
    assert affected_tests_pick.only_adds(path, "A", _migration(up))
    plan = small.after({path: _migration(up)})
    assert (plan.mode, _names(plan)) == ("none", set()), plan.reason
    plan = small.after({path: _migration(up), "app/other.py": OTHER.replace("return 1", "return 2 - 1")})
    assert (plan.mode, _names(plan)) == ("chosen", {"other", "scan", "process"}), plan.reason


@pytest.mark.parametrize("up", CHANGING)
def test_a_migration_that_does_anything_else_runs_everything(small, up):
    path = "alembic/versions/0002_notes.py"
    plan = small.after({path: _migration(up)})
    assert plan.mode == "all" and path in plan.reason


@pytest.mark.parametrize("path, status, text", [
    ("alembic/versions/0001_first.py", "M", _migration(TABLE)), ("alembic/versions/0001_first.py", "D", None),
    ("alembic/env.py", "A", _migration(TABLE)), ("alembic/versions/notes.sql", "A", "x"),
    ("alembic/versions/2.py", "A", _migration(TABLE + "\ncontext.execute('DELETE FROM people')", "from alembic import context, op")),
    ("alembic/versions/2.py", "A", _migration(TABLE + "\nalembic.op.execute('DELETE FROM people')", "import alembic\nfrom alembic import op")),
    ("alembic/versions/2.py", "A", _migration(TABLE + "\no.drop_table('people')", "from alembic import op as o")),
    ("alembic/versions/2.py", "A", _migration(TABLE + "\ndrop_table('people')", "from alembic.op import drop_table")),
    ("alembic/versions/2.py", "A", _migration(TABLE, "from app.core import models")),
    ("alembic/versions/2.py", "A", _migration("o.drop_table('people')", "from alembic import op as o"))])
def test_only_a_new_migration_that_shows_all_it_does_counts_as_adding(path, status, text):
    assert not affected_tests_pick.only_adds(path, status, text)


@pytest.mark.parametrize("name, text, why", [
    ("absent.json", None, "there is no map"),
    ("broken.json", "{", "cannot be read"),
    ("empty.json", '{"schema": 1, "tests": []}', "of another kind or empty"),
])
def test_without_a_usable_map_everything_runs(small, tmp_path, name, text, why):
    if text is not None:
        (tmp_path / name).write_text(text)
    plan = make_plan(small.root, "main", tmp_path / name)
    assert (plan.mode, why in plan.reason) == ("all", True)
    with pytest.raises(affected_tests_pick.CannotKnow):
        load_map(tmp_path / name)


@pytest.mark.parametrize("edit, why", [
    ({"commit": "0" * 40}, "git cat-file failed"),
    ({"schema": 99}, "of another kind"),
])
def test_a_map_of_another_history_or_kind_is_refused(small, tmp_path, edit, why):
    file = tmp_path / "map.json"
    file.write_text(json.dumps({**small.map, **edit}), encoding="utf-8")
    plan = make_plan(small.root, "main", file)
    assert (plan.mode, why in plan.reason) == ("all", True), plan.reason


@pytest.mark.parametrize("behind, mode", [(0, "none"), (1, "all")])
def test_a_map_too_far_behind_main_is_refused(small, monkeypatch, behind, mode):
    monkeypatch.setattr(affected_tests_pick, "FAR_BEHIND", 1 - behind)
    plan = small.after({"docs/notes.txt": "x\n"}, main={"docs/more.txt": "y\n"})
    assert plan.mode == mode, plan.reason


@pytest.mark.parametrize("main, chosen", [
    # a test main gained, and one it changed, after the map
    ({"tests/test_later.py": "def test_later():\n    assert True\n"}, {"rated", "later"}),
    ({"tests/test_add.py": FILES["tests/test_add.py"] + "\nMORE = 1\n"}, {"rated", "add"}),
    # a function main changed after the map, which now uses what this change edits
    ({"app/packs.py": "import os\n\nfrom app.sums import rated\n\n\ndef packs():\n"
                      "    return sorted(os.listdir('data/packs')) * rated(1)\n"}, {"rated", "packs"}),
    # and one that has nothing to do with it
    ({"app/packs.py": "import os\n\n\ndef packs():\n    return list(os.listdir('data/packs'))\n"}, {"rated"}),
])
def test_main_moving_on_after_the_map_is_followed(small, main, chosen):
    plan = small.after({"app/sums.py": SUMS.replace("x * RATE", "RATE * x")}, main=main)
    assert _names(plan) == chosen, plan.tests


@pytest.mark.parametrize("old, new, bodies, at_import, unnamed", [
    ("X = 1\n", "X = 2\n", set(), {"X"}, False),
    ("def f():\n    return 1\n", "def f():\n    return 2\n", {"f"}, set(), False),
    ("def f():\n    return 1\n", "\n\ndef f():\n    # why\n    return 1\n", set(), set(), False),
    ("def f(a):\n    return 1\n", "def f(a, b):\n    return 1\n", set(), {"f"}, False),
    ("class C:\n    x = 1\n", "class C:\n    x = 2\n", set(), {"C", "C.x"}, False),
    ("import a\nprint(a)\n", "import a\nprint(a, 1)\n", set(), set(), True),
    # an import nobody names is there for its effect; one in use is not a change
    ("X = 1\n", "import a\nX = 1\n", set(), set(), True),
    ("def f():\n    return 1\n", "import a\ndef f():\n    return a\n", {"f"}, set(), False),
    ("from a import x\nY = x\n", "from b import x\nY = x\n", set(), {"x"}, False),
])
def test_a_change_is_read_as_python_and_not_as_lines(old, new, bodies, at_import, unnamed):
    found = edits(Change("app/m.py", "M", old, new))
    assert (found.bodies, found.at_import, found.unnamed) == (bodies, at_import, unnamed)
    assert bool(found) == bool(bodies or at_import or unnamed)


@pytest.mark.parametrize("path, expected", [
    ("tests/test_a.py", True), ("tests/deep/test_a.py", True), ("tests/browser/test_a.py", False),
    ("tests/_help.py", False), ("tests/conftest.py", False), ("scripts/test_matrix.py", False),
])
def test_which_files_are_tests_of_this_suite(path, expected):
    assert is_test(path) is expected


@pytest.mark.parametrize("mode, seconds, most, expected", [
    ("all", 0, 3, [1, 2, 3]), ("chosen", 10, 4, [1]), ("chosen", 2000, 4, [1, 2, 3]),
    ("chosen", 90000, 4, [1, 2, 3, 4]), ("none", 0, 3, [1]),
])
def test_the_number_of_shards_follows_the_measured_seconds(mode, seconds, most, expected):
    assert shards(Plan(mode, "", seconds=seconds), most) == expected


TWO = {"tests/test_a.py": ["ran x"], "tests/test_b.py": ["ran x"]}


@pytest.mark.parametrize("plan, args, outputs", [
    (Plan("all", "no map", alone={"timing": ["tests/test_c.py"]}),
     {"production-like": ["tests/", "--ignore=tests/browser"], "virgin": ["tests/", "--ignore=tests/browser"],
      "postgres-timing": ["tests/test_c.py"], "virgin-serial": []},
     {"mode": "all", "timing": "true", "virgin_mode": "all", "postgres_mode": "all", "postgres_count": "4"}),
    (Plan("chosen", "two", TWO, only={"virgin": {"tests/test_b.py": "kit"}, "postgres": {}},
          alone={"timing": ["tests/test_a.py"]}),
     {"production-like": ["tests/test_a.py", "tests/test_b.py"], "virgin": ["tests/test_b.py"], "postgres": [],
      "production-like-timing": ["tests/test_a.py"], "virgin-timing": []},
     {"mode": "chosen", "timing": "false", "virgin_mode": "chosen", "postgres_mode": "none", "postgres_count": "1"}),
])
def test_the_plan_is_written_for_pytest_and_for_the_jobs(tmp_path, plan, args, outputs):
    given = write_plan(plan, tmp_path / "out", sqlite=3, postgres=4)
    assert {k: (tmp_path / "out" / f"args-{k}.txt").read_text().split() for k in args} == args
    assert {k: given[k] for k in outputs} == outputs
    assert json.loads((tmp_path / "out" / "plan.json").read_text())["mode"] == plan.mode


@pytest.mark.parametrize("plan, groups", [
    (Plan("all", ""), [("virgin", 1, 3), ("virgin", 2, 3), ("virgin", 3, 3),
                       ("production-like", 1, 3), ("production-like", 2, 3), ("production-like", 3, 3)]),
    (Plan("chosen", "", TWO, only={"virgin": {}, "postgres": {}}, spent={"tests/test_a.py": 1900, "tests/test_b.py": 1}),
     [("production-like", 1, 2), ("production-like", 2, 2)]),
    (Plan("chosen", "", TWO, only={"virgin": {"tests/test_b.py": "kit"}, "postgres": {}},
          spent={"tests/test_a.py": 1900, "tests/test_b.py": 1}),
     [("virgin", 1, 1), ("production-like", 1, 2), ("production-like", 2, 2)]),
])
def test_each_profile_has_the_shards_its_own_tests_need(tmp_path, plan, groups):
    listed = json.loads(write_plan(plan, tmp_path, sqlite=3, postgres=4)["sqlite_shards"])
    assert [(g["profile"], g["shard"], g["count"]) for g in listed] == groups
    assert {g["cerebrum_domain_kits"] for g in listed if g["profile"] == "production-like"} == {"construction"}


@pytest.mark.parametrize("mode, seconds, works", [
    ("all", 0, [1, 2, 3, 4]), ("chosen", 10, [1]), ("chosen", 2000, [1, 2, 3]), ("none", 0, []),
])
def test_every_postgres_shard_is_listed_because_main_requires_it_by_name(tmp_path, mode, seconds, works):
    tests = {"tests/test_a.py": ["ran x"]} if mode == "chosen" else {}
    given = write_plan(Plan(mode, "", tests, seconds=seconds), tmp_path, sqlite=3, postgres=4)
    listed = json.loads(given["postgres_shards"])
    assert [s["shard"] for s in listed] == [1, 2, 3, 4]
    assert [s["shard"] for s in listed if s["run"] == "true"] == works


@pytest.mark.parametrize("plan, said", [
    (Plan("all", "there is no map"), ["ALL", "there is no map"]),
    (Plan("none", "this change reaches no test"), ["0 files", "reaches no test"]),
    (Plan("chosen", "1 of 9", {"tests/test_a.py": ["ran app/x.py::f"]}, ["no test runs g"]),
     ["1: ran app/x.py::f -- test_a.py", "note: no test runs g"]),
])
def test_the_reasons_are_said_in_words(plan, said):
    text = describe(plan)
    assert [s for s in said if s not in text] == []


def _record(collected=(), ran=None, marks=None) -> dict:
    return {"collected": list(collected), "ran": ran or {}, "marks": marks or {}}


@pytest.mark.parametrize("marks, listed, faults", [
    ({"tests/test_clock.py": ["timing"]}, {"timing": ["tests/test_clock.py"]}, 0),
    ({"tests/test_clock.py": ["timing"], "tests/test_add.py": ["serial"]}, {"timing": ["tests/test_clock.py"], "serial": []}, 1),
])
def test_a_marked_test_its_own_step_was_not_given_is_a_fault(small, marks, listed, faults):
    plan = {"mode": "all", "tests": [], "alone": listed}
    found = check(plan, [_record(["tests/test_add.py"], {"tests/test_add.py": 1}, marks)], small.root)
    assert len(found) == faults
    assert all("tests/test_add.py" in f and "serial" in f for f in found)


@pytest.mark.parametrize("profile, faults", [("virgin", 0), ("production-like", 1)])
def test_each_suite_is_held_to_its_own_share(small, profile, faults):
    plan = {"mode": "chosen", "tests": ["tests/test_add.py", "tests/test_rated.py"],
            "only": {"virgin": {"tests/test_add.py": "kit"}}}
    found = check(plan, [_record(["tests/test_add.py"], {"tests/test_add.py": 1})], small.root, profile)
    assert len(found) == faults

@pytest.mark.parametrize("mode, records, faults", [
    ("chosen", [_record(["tests/test_add.py"], {"tests/test_add.py": 1}), _record(["tests/test_clock.py"])], []),
    ("chosen", [_record(["tests/test_add.py"], {"tests/test_add.py": 1})], ["no shard opened it: tests/test_clock.py"]),
    ("chosen", [_record(["tests/test_add.py", "tests/test_clock.py"])], ["no test ran"]),
    ("chosen", [], ["no record"]),
    ("all", [_record(["tests/test_add.py"], {"tests/test_add.py": 1})], []),
    ("all", [_record(["tests/test_add.py"])], ["no test ran"]),
])
def test_an_empty_run_is_never_a_pass(small, mode, records, faults):
    small.after()
    plan = {"mode": mode, "tests": ["tests/test_add.py", "tests/test_clock.py"]}
    found = check(plan, records, small.root)
    assert len(found) == len(faults)
    assert all(want in got for want, got in zip(faults, found, strict=True)), found


@pytest.mark.parametrize("tests, code", [(["tests/test_clock.py"], 0), (["tests/test_add.py"], 1)])
def test_timing_tests_alone_run_in_their_own_job(small, tmp_path, tests, code):
    small.after()
    (tmp_path / "plan.json").write_text(json.dumps({"mode": "chosen", "reason": "", "tests": tests}))
    (tmp_path / "record-main-1.json").write_text(json.dumps(_record(tests)))
    assert affected_tests_pick.main(["--root", str(small.root), "check", "--plan", str(tmp_path),
                                     "--records", str(tmp_path)]) == code


@pytest.mark.parametrize("extra, mode", [(["--all", "a push to main"], "all"), ([], "none")])
def test_the_step_writes_its_outputs_and_its_summary(small, tmp_path, monkeypatch, extra, mode):
    small.after({"docs/notes.txt": "x\n"})
    out, summary = tmp_path / "output", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert affected_tests_pick.main(["--root", str(small.root), "pick", "--base", "main", "--map",
                                     str(small.map_file), "--out", str(tmp_path / "plan"), *extra]) == 0
    assert f"mode={mode}\n" in out.read_text()
    assert summary.read_text() == (tmp_path / "plan" / "why.md").read_text()


@pytest.mark.parametrize("change, expected", [
    ({"docs/notes.txt": "x\n"}, [("docs/notes.txt", "M", None)]),
    ({"app/other.py": None, "app/moved.py": OTHER}, [("app/moved.py", "A", OTHER), ("app/other.py", "D", None)]),
])
def test_changes_carry_both_sides_of_a_python_file(small, change, expected):
    small.after(change)
    found = changes(small.root, "main", "HEAD")
    assert [(c.path, c.status, c.new) for c in found] == expected


# -- a pull request into another branch than main ------------------------------------------

@pytest.mark.parametrize("change, mode, chosen", [
    ({"app/sums.py": SUMS.replace("x * RATE", "RATE * x")}, "chosen", {"add", "rated"}),  # both import it
    ({"tests/_shared.py": "ANSWER = 2 - 1\n", "docs/notes.txt": "x\n"}, "chosen", {"other"}),
    ({"tests/test_add.py": None}, "none", set()),
    ({"docs/notes.txt": "still nothing\n"}, "none", set()),
    # a file of the app that no test imports, or a test nothing can read: not known to be safe
    ({"app/fresh.py": "x = 1\n"}, "all", set()),
    ({"app/fresh.json": "{}\n"}, "all", set()),
    ({"tests/test_add.py": "def (:\n"}, "all", set()),
    ({"tests/test_add.py": "x = 1\0\n"}, "all", set()),
])
def test_by_import_a_part_runs_the_tests_that_import_it_in_every_suite(small, tmp_path, change, mode, chosen):
    small.after(change)
    plan = plan_by_import(small.root, "main", small.map_file)
    assert (plan.mode, _names(plan)) == (mode, chosen)
    given = write_plan(plan, tmp_path, sqlite=3, postgres=4)
    assert (given["mode"], given["virgin_mode"], given["postgres_mode"]) == (mode, mode, mode)
    for suite in affected_tests_pick.PROFILES:
        listed = (tmp_path / f"args-{suite}.txt").read_text().split()
        assert listed == (sorted(plan.tests) if mode != "all" else list(affected_tests_pick.SUITE))


@pytest.mark.parametrize("known, seconds", [(True, 2.0), (False, affected_tests_pick.UNKNOWN_SECONDS)])
def test_by_import_the_map_only_says_how_long_a_test_took(small, tmp_path, known, seconds):
    small.after({"tests/test_add.py": FILES["tests/test_add.py"] + "\n"})
    plan = plan_by_import(small.root, "main", small.map_file if known else tmp_path / "none.json")
    assert (plan.mode, plan.spent, plan.seconds) == ("chosen", {"tests/test_add.py": seconds}, seconds)


@pytest.mark.parametrize("base, mode", [("main", "chosen"), ("no-such-branch", "all")])
def test_by_import_is_asked_for_by_its_flag_and_an_unknown_base_runs_everything(small, tmp_path, base, mode):
    small.after({"app/sums.py": SUMS.replace("x * RATE", "RATE * x")})
    assert affected_tests_pick.main(["--root", str(small.root), "pick", "--by-import", "--base", base, "--map",
                                     str(small.map_file), "--out", str(tmp_path)]) == 0
    made = json.loads((tmp_path / "plan.json").read_text())
    assert made["mode"] == mode and ("tests/test_add.py" in made["tests"]) is (mode == "chosen")


@pytest.mark.parametrize("raw, mode", [
    (b"x = 'caf\xe9'\n", "all"),  # a byte that is no utf-8
    (b"# coding: nosuch\nx = 1\n", "all"),
    (b"# coding: latin-1\nx = 'caf\xe9'\n", "chosen"),  # Python reads it, so the pick does
])
def test_by_import_a_test_is_read_in_the_coding_python_reads_it_in(small, raw, mode):
    small.after({"tests/test_add.py": "x = 1\n"})
    (small.root / "tests" / "test_add.py").write_bytes(raw)
    repo.git(small.root, "commit", "-qam", "bytes")
    plan = plan_by_import(small.root, "main", small.map_file)
    assert (plan.mode, _names(plan)) == (mode, {"add"} if mode == "chosen" else set())
