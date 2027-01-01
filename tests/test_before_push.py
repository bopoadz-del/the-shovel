"""The one command run before a push picks the tests that import a change, runs
the checks a pull request is blocked on in one order, and never reports a
stopped mutation gate, or a tree it left rewritten, as a pass."""
from __future__ import annotations

import pytest

from scripts import before_push as bp


# --- what a test file stands on ----------------------------------------------------

@pytest.mark.parametrize("path,name", [
    ("app/core/projects.py", "app.core.projects"), ("app/core/rag/__init__.py", "app.core.rag"),
])
def test_a_file_is_imported_by_its_dotted_name_and_a_package_by_its_folders(path, name):
    assert bp.dotted(path) == name


@pytest.mark.parametrize("text,imported", [
    ("import app.core.x\n", {"app", "app.core", "app.core.x"}),
    ("def f():\n    from app.core import x as y\n", {"app", "app.core", "app.core.x"}),
    ("from . import people\nfrom .meta import Phone\n",
     {"tests", "tests.sub", "tests.sub.people", "tests.sub.meta", "tests.sub.meta.Phone"}),
    ("\ufeffimport os\n", {"os"}),                 # a file saved with a byte order mark
    ("# import app.core.x\nx = 1\n", set()),
])
def test_what_a_file_imports_is_read_wherever_the_import_stands(text, imported):
    assert bp.names_in("tests/sub/test_a.py", text).imported == imported


@pytest.mark.parametrize("path", ["tests/test_broken.py", "tests/people.py"])
def test_a_file_that_is_not_python_is_named(path):
    with pytest.raises(SyntaxError) as stopped:
        bp.names_in(path, "def (:\n")
    assert stopped.value.filename == path


HERE = "HERE = Path(__file__).resolve().parent\nROOT = HERE.parents[1]\n"


@pytest.mark.parametrize("text", [
    'run("scripts/x.py")', 'run("python ./scripts/x.py --fast")', 'open("../scripts/x.py")', 'say("see scripts/x.py.")',
    HERE + 'load(ROOT / "scripts" / "x.py")', HERE + 'S = ROOT / "scripts"\nload(str(S / "x.py"))',
    'open(Path(__file__).parents[2].joinpath("scripts", "x.py"))',
    'open(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "x.py"))',
    'def f(root):\n    open(root / "scripts/x.py")', 'def f(root):\n    open(f"{root}/scripts/x.py")',
    'def f(root):\n    open(root + "/scripts/x.py")', 'open(scripts_dir() / "x.py")',
    # the name is put in later, and stands elsewhere in the file
    'def load(name):\n    return spec(ROOT / "scripts" / f"{name}.py")\nload("x")',
    'for n in ["x.py", "y.py"]:\n    open(f"scripts/{n}")',
    # by module
    'setattr("scripts.x.f", None)', 'M = "scripts.x"\nsetattr(f"{M}.f", None)', 'import_module("scripts." + "x")',
    "from scripts import x", 'sys.path.insert(0, "scripts")\nimport x',
    # the folder is not known here and the file's name is put in later
    'def load(stem):\n    return Path(folder(), stem + ".py")\nload("x")', 'def load(root, name):\n    return root / f"{name}.py"\nload(1, "x")',
    # what is not known is joined on with no "/" of its own
    'def f(root):\n    open(root + "scripts/x.py")', 'def f(root):\n    open(root + "x.py")', 'def f(root):\n    open(f"{root}scripts/x.py")',
])
def test_a_file_named_in_the_code_is_named_however_its_path_is_put_together(text):
    one = bp.names_in("tests/sub/test_a.py", text)
    assert one.names("scripts/x.py") and not one.names("scripts/z.py")


@pytest.mark.parametrize("text", [
    '"""scripts/x.py and scripts.x"""', "# scripts/x.py\ny = 1", "def f():\n    'scripts/x.py'",
    'run("scripts/x.pyc")', 'run("scripts/x.py.bak")', 'run("old-scripts/x.py")', 'run("scripts/x.py-old")',
    'run("my/scripts/x.py")', 'run("scripts/ax.py")', 'open(f"{root}/other/x.py")', 'open("x.py")',
    'setattr("scripts.x_old.f", None)', 'setattr("my.scripts.x.f", None)', 'say("x")', "import x", "from other import x",
    'S = "scripts"\nS = "other"\nopen(S + "/x.py.bak")', 'def load(name):\n    return ROOT / "scripts" / f"{name}.py"\nload("y")',
    ", ".join(['A = A + "scripts"', "B = Path(__file__).parents[9]"]).replace(", ", "\n"),
    # a name put in later that is another's, and an end that is only the end of a longer name
    'def load(stem):\n    return Path(folder(), stem + ".py")\nload("y")', 'def load(stem):\n    return Path(folder(), stem + ".md")\nload("x")',
    'def f(root):\n    open(root + "pts/x.py")', 'def f(root):\n    open(root + "x.pyc")', 'def f(root):\n    open(f"{root}/my-x.py")',
])
def test_a_word_a_comment_or_a_longer_name_names_nothing(text):
    one = bp.names_in("tests/sub/test_a.py", text)
    assert not one.names("scripts/x.py") and not one.names("other/scripts/x.py")


@pytest.mark.parametrize("text,target,named", [
    ('open(ROOT / "schema.sql")', "schema.sql", True), ('open("schema.sql.bak")', "schema.sql", False),
    ('open("old-schema.sql")', "schema.sql", False), ('build("Dockerfile.worker")', "Dockerfile", False),
    ('build("Dockerfile")', "Dockerfile", True), ('open(Path(__file__).with_name("a") / "fixtures" / "a.json")', "tests/sub/a/fixtures/a.json", True),
    ('open(Path(__file__).with_name("data.json"))', "tests/sub/data.json", True), ('open(Path(__file__).with_name("data.json"))', "tests/data.json", False),
    ('open(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "docs/a.md"))', "docs/a.md", True),
    ('def f(root):\n    open(f"{root}{os.sep}a.md")', "docs/a.md", True),
    ('open(Path(__file__).parent / "fixtures" / "a.json")', "tests/sub/fixtures/a.json", True),
    ('open(Path(__file__).parent / "fixtures" / "a.json")', "tests/fixtures/a.json", False),
    ('open("docs/a plan (new).md")', "docs/a plan (new).md", True), ("import app.core.x", "app/core/__init__.py", True),
])
def test_a_file_that_is_not_a_module_is_named_by_its_path(text, target, named):
    assert bp.names_in("tests/sub/test_a.py", text).names(target) is named


@pytest.mark.parametrize("text,target,named", [
    ('for n in ("lib/deep/x.py", "b.py"):\n    (ROOT / "app" / n).read_text()', "app/lib/deep/x.py", True),
    ('for n in ("lib/deep/x.py",):\n    open(f"app/{n}")', "app/lib/deep/x.py", True),
    ('for m in ("lib/deep",):\n    open(f"app/{m}/x.py")', "app/lib/deep/x.py", True),
    ('def f(a, b):\n    open(f"app/{a}/deep/{b}.py")\nf("lib", "x")', "app/lib/deep/x.py", True),
    ('def f(a, b):\n    open(f"app/{a}/deep/{b}.py")\nf("lib", "y")', "app/lib/deep/x.py", False),
    ('for m in ("lib/deep",):\n    open(f"app/{m}/y.py")', "app/lib/deep/x.py", False),
    ('def f(stem):\n    Path(folder(), stem + ".md")\nf("osha_1926")', "docs/knowledge/osha_1926.md", True),
    ('def f(stem):\n    Path(folder(), stem + ".md")\nf("osha_1926")', "docs/knowledge/osha_1927.md", False),
    ('P = "app"\ndef f(m):\n    import_module(f"{P}.lib.{m}.x")\nf("deep")', "app/lib/deep/x.py", True),
    # the folder is not known and the whole name, or all that follows, is put in later
    ('def f(name):\n    open(docs() / name)\nf("osha.md")', "docs/know/osha.md", True),
    ('def f(name):\n    open(Path(docs(), name))\nf("osha.md")', "docs/know/osha.md", True),
    ('def f(name):\n    open(os.path.join(docs(), name))\nf("know/osha.md")', "docs/know/osha.md", True),
    ('def f(root, name):\n    open(root + name)\nf(1, "know/osha.md")', "docs/know/osha.md", True),
    ('def f(root, stem):\n    open(root + stem + ".md")\nf(1, "osha")', "docs/know/osha.md", True),
    ('def f(stem):\n    open(f"{docs()}{stem}.md")\nf("osha")', "docs/know/osha.md", True),
    ('@pytest.mark.parametrize("name", ["osha.md"])\ndef test_a(name):\n    open(os.path.join(_dir(), name))', "docs/know/osha.md", True),
    ('A, B = "docs", "know/osha.md"\nopen(ROOT / A / B)', "docs/know/osha.md", True),
    # only a whole name, from the start of a folder's or a file's, and only where a path is put together
    ('def f(name):\n    open(docs() / name)\nf("sha.md")', "docs/know/osha.md", False),
    ('def f(name):\n    open(docs() / name)\nf("now/osha.md")', "docs/know/osha.md", False),
    ('def f(root, stem):\n    open(root + stem + ".md")\nf(1, "sha")', "docs/know/osha.md", False),
    ('def f(name):\n    say(f"{name}: {name}")\nf("osha.md")', "docs/know/osha.md", False),
    ('x = "osha.md"\ny = len(x)', "docs/know/osha.md", False),
    ('A, B = "docs", "know/other.md"\nopen(ROOT / A / B)', "docs/know/osha.md", False),
    # a sum or a division of numbers or lists puts no path together
    ('assert 1+1==2\nx = "osha.md"', "docs/know/osha.md", False), ('def f(n):\n    return n+1\nx = "osha.md"', "docs/know/osha.md", False),
    ('def f(n):\n    return n/2\nx = "osha.md"', "docs/know/osha.md", False), ('a = [1]+[2]\nx = "osha.md"', "docs/know/osha.md", False),
    ('N = 5\ndef f(n):\n    return n + N\nx = "osha.md"', "docs/know/osha.md", False),
    # beside a path written out, a number is its digits in an f-string or in str(), and a sum there is a part not known
    ("LIMIT = 10\nrun(f'python app/core/store.py --minutes {LIMIT}')", "app/core/store.py", True),
    ("def f(i):\n    return f'app/core/store.py:{i + 1}'", "app/core/store.py", True),
    ("x = 'app/core/store.py:' + str(12)", "app/core/store.py", True),
    ("V = 2\nopen(ROOT / 'docs' / f'v{V}.md')", "docs/v2.md", True), ("V = 3\nopen(ROOT / 'docs' / f'v{V}.md')", "docs/v2.md", False),
    ("open(ROOT / 'docs' / f'v{2}.md')", "docs/v2.md", True), ("def f(n):\n    open(ROOT / 'docs' / f'v{n:02d}.md')\nf(2)", "docs/v2.md", False),
    ("N = 3\nsetattr(f'app.core.store.f{N}', 1)", "app/core/store.py", True),
    ("def f(n):\n    return [n + 1, 'app/core/store.py']", "app/core/store.py", True),
    ("def f(n):\n    return n + len('app/core/store.py')", "app/core/store.py", True),
    # a module written whole, and what is inside it put in later
    ('def f(door):\n    setattr(f"app.core.store.{door}", 1)', "app/core/store.py", True),
    ('def f(door):\n    setattr(f"app.core.store_old.{door}", 1)', "app/core/store.py", False),
    ('def f(door):\n    setattr(f"app.core.sto.{door}", 1)', "app/core/store.py", False),
    ('def f(m):\n    setattr(f"app.lib.{m}.go", 1)\nf("deep.x")', "app/lib/deep/x.py", True),
    ('def f(m):\n    setattr(f"app.lib.{m}.go", 1)\nf("deep.y")', "app/lib/deep/x.py", False),
    ('def f(m):\n    setattr(f"app.lib.{m}.go", 1)\nf("deep.x_old")', "app/lib/deep/x.py", False),
])
def test_a_part_put_in_later_may_be_a_name_or_several_folders(text, target, named):
    assert bp.names_in("tests/sub/test_a.py", text).names(target) is named


@pytest.mark.parametrize("path,steps,above", [
    ("tests/sub/a.py", 1, "tests/sub"), ("tests/a.py", 2, "."), ("tests/a.py", 3, bp._UNKNOWN), (bp._UNKNOWN, 1, bp._UNKNOWN),
])
def test_above_the_root_of_the_repository_nothing_is_known(path, steps, above):
    assert bp._above(path, steps) == above


# --- which tests are run ---------------------------------------------------------

SOURCES = {
    "tests/conftest.py": "from app.core import store\n",
    "tests/people.py": "from app.core import store\n",
    "tests/meta.py": "from tests.people import Person\n",
    "tests/test_direct.py": "def test_a():\n    from app.core.store import about\n",
    "tests/test_double.py": 'from app.core import store\nmonkeypatch.setattr(store, "about", None)\n',
    "tests/test_by_text.py": 'monkeypatch.setattr("app.core.store.about", None)\n',
    "tests/test_starts_it.py": 'run(["python", "app/core/store.py"])\n',
    "tests/test_through.py": "from tests import meta\n",
    "tests/test_word.py": '"""app.core.store"""\n# app/core/store.py\nsay = "about the store"\nabout = 1\n',
    "tests/test_longer.py": 'from app.core.store_old import a\nopen("app/core/store.pyc")\nopen("my/app/core/store.py")\n',
    "tests/test_schema.py": 'ROOT.joinpath("schema.sql")\n',
    "tests/test_starts_a_helper.py": 'run(["python", "tests/people.py"])\n',
    "tests/test_uses_conftest.py": "from tests.conftest import client\n",
    "tests/sub/conftest.py": "import os\n",
    "tests/sub/test_below.py": "import os\n",
    "tests/test_driver_catalogue.py": "import os\n",
    "tests/test_kernel_packs.py": "import os\n",
}
OF_THE_STORE = ["tests/test_by_text.py", "tests/test_direct.py", "tests/test_double.py",
                "tests/test_starts_a_helper.py", "tests/test_starts_it.py", "tests/test_through.py"]


@pytest.mark.parametrize("changed,picked", [
    # imported, replaced by a text, started as a script, or reached through two
    # helpers; not a word, a comment, a longer name, or a conftest every test has
    (["app/core/store.py"], OF_THE_STORE),
    (["app/core/other.py"], []),
    # what is not python is found by its path
    (["schema.sql"], ["tests/test_schema.py"]),
    (["docs/readme.md"], []),
    # a changed test, a changed helper, a deleted test
    (["tests/test_word.py"], ["tests/test_word.py"]),
    (["tests/people.py"], ["tests/test_starts_a_helper.py", "tests/test_through.py"]),
    (["tests/test_gone.py"], []),
    # a changed conftest brings what is beside and below it
    (["tests/sub/conftest.py"], ["tests/sub/test_below.py"]),
    (["tests/conftest.py"], sorted(p for p in SOURCES if "/test_" in p)),
    (["conftest.py"], sorted(p for p in SOURCES if "/test_" in p)),
    # a change under a watched path brings the tests it has always tripped
    (["app/agents/driver/catalogue.py"], ["tests/test_driver_catalogue.py", "tests/test_kernel_packs.py"]),
    (["catalogue_packs/commercial.json", "app/core/store.py"],
     sorted([*OF_THE_STORE, "tests/test_driver_catalogue.py", "tests/test_kernel_packs.py"])),
    ([], []),
])
def test_tests_for_a_change(changed, picked):
    assert bp.tests_for(changed, SOURCES) == picked


@pytest.mark.parametrize("module,test", [
    ("scripts/before_push.py", "tests/test_before_push.py"),
    ("scripts/affected_tests_pick.py", "tests/test_affected_tests_pick.py"),
])
def test_a_module_of_this_repository_brings_its_own_test(module, test):
    sources = {p.relative_to(bp.ROOT).as_posix(): p.read_text(encoding="utf-8")
               for p in (bp.ROOT / "tests").glob("test_*_p*.py")}
    assert test in bp.tests_for([module], sources)


@pytest.mark.parametrize("changed", [["app/core/store.py"], ["app/core/store.py", "config/a.yaml"]])
def test_the_command_runs_the_tests_of_what_git_says_changed(changed, monkeypatch, capsys):
    asked, planned = [], []
    monkeypatch.setattr(bp, "_git", lambda *args: "\n".join(changed) if args[0] == "diff" else " M tests/x.py\n")
    monkeypatch.setattr(bp, "tests_for", lambda paths, sources: asked.append((paths, sources)) or ["tests/test_a.py"])
    monkeypatch.setattr(bp, "run", lambda steps: planned.extend(steps) or 0)

    assert bp.main(["--base", "origin/work", "--no-mutants"]) == 0

    paths, sources = asked[0]
    assert paths == [*changed, "tests/x.py"] and {"tests/conftest.py", "tests/test_before_push.py"} <= set(sources)
    assert sum("tests/test_a.py" in s.command for s in planned) == 2
    assert f"{len(changed) + 1} changed file(s) against origin/work; 1 test file(s) import the change" in capsys.readouterr().out


@pytest.mark.parametrize("changed,brings", [
    (["catalogue/knowledge/a.json"], True), (["config/teaching_sheets.json"], True),
    (["app/lib/formula_registry.py"], True), (["app/core/projects.py"], False),
    (["config/teaching_sheets.json.bak2"], True), (["docs/readme.md"], False),
])
def test_a_watched_path_brings_its_tests_and_no_other_does(changed, brings):
    assert bool(bp.always_with(changed)) is brings


# --- this machine and the pins ---------------------------------------------------

PINS = """\
#
# This file is autogenerated by pip-compile with Python 3.11
#
aiofiles==25.1.0
    # via -r requirements.in
fastapi==0.136.3
uvicorn[standard]==0.40.0
    # via -r requirements.in
uvloop==0.22.1; platform_system != "Windows"
pdfminer-six==20251230 \\
    --hash=sha256:abc
-e ./local
not a pin >= 2
"""


@pytest.mark.parametrize("applies,pins", [
    (lambda marker: True, {"aiofiles": "25.1.0", "fastapi": "0.136.3", "uvicorn": "0.40.0",
                           "uvloop": "0.22.1", "pdfminer-six": "20251230"}),
    # a line whose marker does not apply on this machine is not a pin here
    (lambda marker: False, {"aiofiles": "25.1.0", "fastapi": "0.136.3", "uvicorn": "0.40.0",
                            "pdfminer-six": "20251230"}),
])
def test_the_pins_are_each_name_and_version_that_applies_here(applies, pins):
    assert bp.pinned_packages(PINS, applies) == pins


@pytest.mark.parametrize("text,markers", [
    (PINS, ['platform_system != "Windows"']),
    ('a==1; python_version < "3.12"\nb==2\nc==3 ; sys_platform == "linux"\n',
     ['python_version < "3.12"', 'sys_platform == "linux"']),
])
def test_a_marker_is_asked_by_its_own_text(text, markers):
    asked: list[str] = []
    bp.pinned_packages(text, lambda marker: asked.append(marker) or True)
    assert asked == markers


@pytest.mark.parametrize("marker,applies", [
    ('python_version >= "3"', True), ('python_version < "3"', False),
])
def test_a_marker_applies_as_this_python_reads_it(marker, applies):
    assert bp._marker_applies(marker) is applies


@pytest.mark.parametrize("text,python", [
    (PINS, "3.11"), ("# autogenerated by pip-compile with Python 3.13\nx==1\n", "3.13"), ("x==1\n", None),
])
def test_the_python_the_pins_were_compiled_for_is_read_from_their_header(text, python):
    assert bp.compiled_for(text) == python


@pytest.mark.parametrize("have,lines", [
    ({"fastapi": "0.136.3", "mcp": "1.30.0"}, []),
    ({"fastapi": "0.168.4", "mcp": "1.30.0"}, ["fastapi 0.168.4, pinned 0.136.3"]),
    ({"fastapi": "0.136.3"}, ["mcp not installed, pinned 1.30.0"]),
    ({"mcp": "2.3.0"}, ["fastapi not installed, pinned 0.136.3", "mcp 2.3.0, pinned 1.30.0"]),
])
def test_each_package_off_its_pin_is_named_with_both_versions(have, lines):
    assert bp.off_the_pins({"mcp": "1.30.0", "fastapi": "0.136.3"}, have.get) == lines


@pytest.mark.parametrize("name,there", [
    ("pytest", True), ("PyTest", True), ("no-such-package-is-installed-here", False),
])
def test_what_is_installed_is_read_from_this_python_by_any_spelling_of_the_name(name, there):
    assert (bp._installed_here()(name) is not None) is there


@pytest.mark.parametrize("name,canonical", [
    ("Pdfminer.Six", "pdfminer-six"), ("typing_extensions", "typing-extensions"), ("a-._b", "a-b"),
])
def test_a_package_name_is_compared_as_an_index_compares_it(name, canonical):
    assert bp._canonical(name) == canonical


@pytest.mark.parametrize("found,versions", [
    # installed in two places: the first is the one an import gets
    ([("PyYAML", "6.0.3"), ("six", "1.17.0"), ("pyyaml", "6.0.1")], {"pyyaml": "6.0.3", "six": "1.17.0"}),
    ([("six", "1.16.0"), (None, "0"), ("", "1"), ("Six", "1.17.0")], {"six": "1.16.0"}),
    ([], {}),
])
def test_a_package_installed_twice_is_the_one_python_finds_first(found, versions):
    assert bp.versions_by_name(found) == versions


ALL_THERE = {"aiofiles": "25.1.0", "fastapi": "0.136.3", "uvicorn": "0.40.0", "uvloop": "0.22.1",
             "pdfminer-six": "20251230"}


@pytest.mark.parametrize("have,python,code,said", [
    (ALL_THERE, "3.11", 0, []),
    # every package at its pin on another python: not a difference
    (ALL_THERE, "3.13", 0, []),
    ({**ALL_THERE, "fastapi": "0.168.4"}, "3.11", 1,
     ["fastapi 0.168.4, pinned 0.136.3", "1 package(s) differ from requirements.txt (this python is 3.11)"]),
    ({}, "3.13", 1, ["aiofiles not installed, pinned 25.1.0",
                     "fastapi not installed, pinned 0.136.3", "pdfminer-six not installed, pinned 20251230",
                     "uvicorn not installed, pinned 0.40.0", "uvloop not installed, pinned 0.22.1",
                     "5 package(s) differ from requirements.txt (this python is 3.13)"]),
])
def test_a_machine_off_the_pins_is_told_so_and_how_to_set_it_right(have, python, code, said):
    lines: list[str] = []

    got = bp.check_pins(PINS, python=python, installed=have.get, applies=lambda marker: True, out=lines.append)

    assert got == code and len(lines) == len(said)
    assert all(line.startswith(start) for line, start in zip(lines, said))
    if said:
        assert lines[-1].endswith("Use a python 3.11 environment and run: python -m pip install -r requirements.txt")
        assert "not CI's" in lines[-1]


@pytest.mark.parametrize("count", [bp.PINS_SHOWN + 1, bp.PINS_SHOWN + 30])
def test_a_long_list_of_differences_is_cut_and_its_count_is_whole(count):
    text = "".join(f"package{n:03d}==1.0\n" for n in range(count))
    lines: list[str] = []

    assert bp.check_pins(text, python="3.12", installed=lambda name: None, out=lines.append) == 1

    assert len(lines) == bp.PINS_SHOWN + 1 and lines[0].startswith("package000 not installed")
    assert lines[-1].startswith(f"{count} package(s) differ from requirements.txt")
    # no header names a python: the fix names the one this ran on
    assert "Use a python 3.12 environment" in lines[-1]


@pytest.mark.parametrize("argv,code", [(["--pins"], 0), (["--pins", "--no-mutants"], 0)])
def test_asked_for_the_pins_only_nothing_else_is_run(argv, code, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(bp, "check_pins", lambda text, *, python: seen.append(python) or code)
    monkeypatch.setattr(bp, "run", lambda steps: pytest.fail("the steps were run"))

    assert bp.main(argv) == code
    assert len(seen) == 1 and seen[0].count(".") == 1


# --- the plan --------------------------------------------------------------------

@pytest.mark.parametrize("changed,tests,mutants,gate", [
    (["app/core/projects.py"], ["tests/test_finder.py"], True, True),
    (["app/core/projects.py"], ["tests/test_finder.py"], False, False),   # asked to leave it out
    (["tests/test_finder.py", "config/a.yaml"], ["tests/test_finder.py"], True, False),  # nothing to mutate
])
def test_the_plan_runs_the_lint_the_scans_both_profiles_and_the_gate_last(changed, tests, mutants, gate):
    steps = bp.plan("origin/main", changed, tests, mutants=mutants, minutes=7, python="py")
    names = [s.name for s in steps]
    assert names[0] == "this machine has the pinned packages" and steps[0].command == ["py", "scripts/before_push.py", "--pins"]
    assert names[1] == "two-input test lint" and steps[1].command[-1] == "--lint-only"
    assert [s.command[1] for s in steps[2:8]] == [
        "scripts/scan_hardwiring.py", "scripts/scan_exception_pass.py", "scripts/audit_stubs.py",
        "scripts/scan_repo_hygiene.py", "scripts/check_kernel_packs.py", "scripts/build_catalogue_json.py"]
    profiles = [s for s in steps if s.name.startswith("tests that import the change")]
    assert [s.env["CEREBRUM_VIRGIN"] for s in profiles] == ["true", "false"]
    assert all(tests[0] in s.command for s in profiles)
    last = steps[-1]
    assert (last.name == "mutation gate on the changed functions") is gate
    if gate:
        assert last.limit == 7 * 60 and last.command[-1] == "--mutants-only" and "origin/main" in last.command


@pytest.mark.parametrize("tests", [[], ["tests/test_finder.py", "tests/test_double.py"]])
def test_with_no_test_to_run_no_test_step_is_planned(tests):
    steps = bp.plan("origin/main", ["config/a.yaml"], tests, python="py")
    assert bool([s for s in steps if s.name.startswith("tests that import")]) is bool(tests)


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
