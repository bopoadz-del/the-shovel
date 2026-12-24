"""A small repository with a real suite, for the tests of the scripts that
record, map and pick the tests a change can reach.

``build`` writes it, commits it, runs its suite under the recorder with
coverage, and builds its map: the same three steps CI takes. Nothing in it
stands in for the scripts.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

FILES = {
    "pytest.ini": "[pytest]\nmarkers =\n    timing: wall clock\n",
    "data/rates.json": '{"steel": 3, "sand": 2}\n',
    "data/packs/one.json": "{}\n",
    "docs/notes.txt": "nothing reads this\n",
    "app/__init__.py": "",
    "app/setup.py": "def prepare():\n    return True\n",
    "app/registry.py": (
        "_REGISTRY = {}\n\n\n"
        "def register(name):\n"
        "    def keep(fn):\n        _REGISTRY[name] = fn\n        return fn\n    return keep\n\n\n"
        "def all_names():\n    from app import sums\n    assert sums\n    return sorted(_REGISTRY)\n"
    ),
    "app/sums.py": (
        "from app.registry import register\n\nRATE = 3\n\n\n"
        "@register('add')\ndef add(a, b=1):\n    \"\"\"Two numbers.\"\"\"\n    return a + b\n\n\n"
        "def rated(x):\n    return x * RATE\n\n\n"
        "def unused(x):\n    # a remark\n    return x\n"
    ),
    "app/rates.py": (
        "import json\nfrom pathlib import Path\n\n_KEPT = {}\n\n\n"
        "def _load():\n"
        "    if not _KEPT:\n"
        "        _KEPT.update(json.loads(Path('data/rates.json').read_text()))\n"
        "    return _KEPT\n\n\n"
        "def rate(name):\n    return _load()[name]\n"
    ),
    "app/kept.py": (
        "from functools import lru_cache\n\n\n"
        "def build():\n    return [4, 5]\n\n\n"
        "@lru_cache(maxsize=1)\ndef table():\n    return build()\n\n\n"
        "def first():\n    return table()[0]\n\n\n"
        "def last():\n    return table()[-1]\n"
    ),
    "app/packs.py": "import os\n\n\ndef packs():\n    return sorted(os.listdir('data/packs'))\n",
    "app/other.py": "def alone():\n    return 1\n",
    "scripts/tool.py": "from app.other import alone\n\nprint(alone())\n",
    "tests/__init__.py": "",
    "tests/conftest.py": (
        "import os\nimport sys\n\nimport pytest\n\n"
        "sys.path.insert(0, os.getcwd())\n\n\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        "def _prepared():\n    from app.setup import prepare\n\n    yield prepare()\n"
    ),
    "tests/_shared.py": "ANSWER = 1\n",
    "tests/test_add.py": "from app.sums import add\n\n\ndef test_add():\n    assert add(1) == 2\n",
    "tests/test_rated.py": "from app import sums\n\n\ndef test_rated():\n    assert sums.rated(2) == 6\n",
    "tests/test_names.py": (
        "import pytest\n\nfrom app.registry import all_names\n\n\n"
        "@pytest.mark.parametrize('name', all_names())\ndef test_name(name):\n    assert name\n"
    ),
    "tests/test_rate_1.py": "from app.rates import rate\n\n\ndef test_steel():\n    assert rate('steel') == 3\n",
    "tests/test_rate_2.py": "from app.rates import rate\n\n\ndef test_sand():\n    assert rate('sand') == 2\n",
    "tests/test_kept_1.py": "from app.kept import first\n\n\ndef test_first():\n    assert first() == 4\n",
    "tests/test_kept_2.py": "from app.kept import last\n\n\ndef test_last():\n    assert last() == 5\n",
    "tests/test_packs.py": "from app.packs import packs\n\n\ndef test_packs():\n    assert packs()\n",
    "tests/test_other.py": (
        "from app.other import alone\nfrom tests._shared import ANSWER\n\n\n"
        "def test_alone():\n    assert alone() == ANSWER\n"
    ),
    "tests/test_scan.py": (
        "import inspect\n\nfrom app import other\n\n\n"
        "def test_source():\n    assert 'eval(' not in inspect.getsource(other)\n"
    ),
    "tests/test_process.py": (
        "import os\nimport subprocess\nimport sys\n\n\n"
        "def test_tool():\n"
        "    env = {**os.environ, 'PYTHONPATH': os.getcwd()}\n"
        "    assert subprocess.run([sys.executable, 'scripts/tool.py'], env=env, check=True).returncode == 0\n"
    ),
    "tests/test_clock.py": (
        "import pytest\n\n\n@pytest.mark.timing\ndef test_clock():\n    assert True\n"
    ),
}


def git(root: Path, *args: str) -> str:
    who = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false")
    return subprocess.run(["git", *who, *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def write(root: Path, files: dict[str, str | None]) -> None:
    for name, text in files.items():
        target = root / name
        if text is None:
            target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")


def commit(root: Path, files: dict[str, str | None], message: str = "change") -> str:
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD")


def run_suite(root: Path, records: Path, *args: str, lines: bool = True) -> subprocess.CompletedProcess:
    records.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("COV_", "PYTEST_", "GITHUB_"))}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", AFFECTED_TESTS_DIR=str(records),
               AFFECTED_TESTS_LINES="1" if lines else "", COVERAGE_FILE=str(records / ".coverage.one"))
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scripts.affected_tests_record", "-q", "-p", "no:cacheprovider",
         "--cov=app", "--cov-report=", *(args or ("tests/",))],
        cwd=root, env=env, capture_output=True, text=True, timeout=100, check=False)


def build(root: Path, records: Path) -> str:
    """The repository, its suite run once under the recorder. Its commit."""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    base = commit(root, FILES, "base")
    done = run_suite(root, records)
    assert done.returncode == 0, done.stdout + done.stderr
    return base
