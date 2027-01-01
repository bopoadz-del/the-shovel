"""What a pull request does not have to run again, it does not run -- and what
was red or never run is never read as done.

The deciding steps of docker-publish.yml and dependency-audit.yml are run as
they stand, in a small repository, with a ``gh`` that answers what GitHub
would. Nothing here copies their logic.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import affected_tests_map
from tests import _reach_repo as repo

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _doc(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _step(name: str, job: str, step: str) -> dict:
    (found,) = [s for s in _doc(name)["jobs"][job]["steps"] if s.get("id") == step]
    return found


def _run(step: dict, root: Path, tmp: Path, env: dict[str, str], runs: list[dict]) -> dict[str, str]:
    """The step's own script; ``gh api ... --jq F`` answers F over ``runs``."""
    if shutil.which("jq") is None:
        pytest.fail("jq is needed to answer for GitHub")
    stub = tmp / "bin"
    stub.mkdir()
    (tmp / "runs.json").write_text(json.dumps({"workflow_runs": runs}))
    (stub / "gh").write_text(f'#!/bin/bash\njq -r "${{@: -1}}" {tmp / "runs.json"}\n')
    (stub / "gh").chmod(0o755)
    out = tmp / "out"
    out.write_text("")
    fixed = {k: str(v) for k, v in step["env"].items() if "${{" not in str(v)}
    done = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]], cwd=root, text=True, timeout=60,
        capture_output=True, check=False,
        env={**os.environ, **fixed, **env, "PATH": f"{stub}:{os.environ['PATH']}", "GITHUB_OUTPUT": str(out),
             "GITHUB_REPOSITORY": "o/r"})
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in out.read_text().splitlines())


@pytest.fixture
def history(tmp_path) -> tuple[Path, dict[str, str]]:
    """main: a base, then the requirements, then a line of code; and
    ``origin/main`` where the clone of a pull request has it."""
    root = tmp_path / "repo"
    root.mkdir()
    repo.git(root, "init", "-q", "-b", "main")
    names = {}
    for name, files in (("base", {"requirements.txt": "a==1\n", "app/x.py": "A = 1\n", "Dockerfile": "FROM a\n"}),
                        ("needs", {"requirements.txt": "a==2\n"}), ("code", {"app/x.py": "A = 2\n"})):
        names[name] = repo.commit(root, files, name)
    repo.git(root, "update-ref", "refs/remotes/origin/main", names["code"])
    return root, names


@pytest.mark.parametrize("files, changed", [
    ({"app/x.py": "A = 3\n"}, "false"), ({"docs/a.md": "x\n"}, "false"),
    ({"requirements-ml.txt": "b==1\n"}, "true"), ({"Dockerfile": "FROM b\n", "app/x.py": "A = 3\n"}, "true"),
    ({"app/main.py": "A = 1\n"}, "true"), ({"docker-compose.edge.yml": "a: 1\n"}, "true"),
    ({"frontend/src/App.tsx": "x\n"}, "true"), ({"tests/Dockerfile.ts": "x\n"}, "false"),
    ({"app/worker/ingest_worker.py": "x = 1\n"}, "true"),
])
def test_a_pull_request_builds_the_image_when_an_input_of_it_changed(history, tmp_path, files, changed):
    root, _names = history
    repo.commit(root, files)
    given = _run(_step("docker-publish.yml", "inputs", "diff"), root, tmp_path, {"BASE_BRANCH": "main"}, [])
    assert given["changed"] == changed


@pytest.mark.parametrize("old, new, changed", [
    ("Dockerfile", "build/Dockerfile.old", "true"), ("app/x.py", "app/y.py", "false")])
def test_an_input_that_was_moved_away_is_an_input_that_changed(history, tmp_path, old, new, changed):
    root, _names = history
    repo.commit(root, {old: None, new: (root / old).read_text()})
    given = _run(_step("docker-publish.yml", "inputs", "diff"), root, tmp_path, {"BASE_BRANCH": "main"}, [])
    assert given["changed"] == changed


@pytest.mark.parametrize("base, changed", [("main", "false"), ("no-such-branch", "true")])
def test_what_cannot_be_compared_is_built(history, tmp_path, base, changed):
    root, _names = history
    repo.commit(root, {"app/x.py": "A = 3\n"})
    given = _run(_step("docker-publish.yml", "inputs", "diff"), root, tmp_path, {"BASE_BRANCH": base}, [])
    assert given["changed"] == changed


def _finished(sha: str, conclusion: str, event: str = "push") -> dict:
    return {"head_sha": sha, "conclusion": conclusion, "event": event}


@pytest.mark.parametrize("event, last, audit", [
    ("pull_request", None, "false"),
    ("schedule", ("code", "success"), "true"),
    ("push", ("needs", "success"), "false"),
    ("push", ("base", "success"), "true"),
    # A red audit stays red until an audit is green: nothing changed since, and
    # it still runs.
    ("push", ("needs", "failure"), "true"),
    ("push", None, "true"),
])
def test_the_audit_runs_when_the_requirements_changed_or_the_last_one_was_not_green(history, tmp_path, event, last, audit):
    root, names = history
    repo.commit(root, {"app/x.py": "A = 4\n"})
    runs = [_finished(names["code"], "success", "pull_request"), _finished(names["code"], "cancelled")]
    runs += [_finished(names[last[0]], last[1])] if last else []
    given = _run(_step("dependency-audit.yml", "pip-audit", "diff"), root, tmp_path,
                 {"EVENT": event, "BASE_BRANCH": "main" if event == "pull_request" else ""}, runs)
    assert given["audit"] == audit


def _files_the_image_starts_from() -> set[str]:
    """What the Dockerfile copies by name or runs, what the entry point reads,
    and the modules the services of docker-compose.yml start."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entry = (ROOT / "entrypoint.sh").read_text(encoding="utf-8")
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    code = "\n".join(x for x in (docker + "\n" + entry).splitlines() if not x.lstrip().startswith("#"))
    found = {w for line in re.findall(r"^COPY (?!--from)(.+)$", docker, re.M) for w in line.split()[:-1]}
    found |= set(re.findall(r"\b(?:scripts|data/models)/[\w./-]+\.(?:py|sh|json)\b", code))
    found |= {m.replace(".", "/") + ".py" for m in re.findall(r"uvicorn (app[\w.]*):", entry)}
    for service in compose["services"].values():
        found |= {w.replace(".", "/") + ".py" for w in service.get("command", []) if w.startswith("app.")}
    # A folder copied by itself is compiled there; `COPY . .` is the app's code.
    folders = {w.rstrip("/") for w in found if w.strip("./") and (ROOT / w).is_dir()}
    found |= {f"{f}/any/file.x" for f in folders}
    return {f for f in found if (ROOT / f).is_file() or f.endswith("/any/file.x")} | {"entrypoint.sh", "Dockerfile", ".dockerignore", "docker-compose.yml"}


@pytest.mark.parametrize("least", ["app/main.py", "requirements.txt", "frontend/any/file.x"])
def test_every_file_the_image_starts_from_is_an_input_of_it(least):
    pattern = _step("docker-publish.yml", "inputs", "diff")["env"]["INPUTS"].replace(" ", "")
    files = _files_the_image_starts_from()
    assert least in files and len(files) > 8
    assert [f for f in sorted(files) if not re.search(pattern, f)] == []


@pytest.mark.parametrize("name", ["docker-publish.yml", "dependency-audit.yml", "affected-tests-map.yml", "test.yml"])
def test_a_run_under_way_on_main_is_never_cancelled(name):
    cancel = str(_doc(name)["concurrency"]["cancel-in-progress"])
    assert cancel in ("${{ github.event_name == 'pull_request' }}", "${{ github.event_name != 'push' }}")


@pytest.mark.parametrize("job, wanted", [("build", "!cancelled()"), ("compose-health", "!cancelled()")])
def test_an_image_job_still_runs_when_the_question_itself_failed(job, wanted):
    """`inputs` failing leaves its answer empty. A required check that is
    skipped reads as passed, so only the word `false` may skip."""
    text = str(_doc("docker-publish.yml")["jobs"][job]["if"])
    assert wanted in text
    assert "needs.inputs.outputs.changed != 'false'" in text and "changed == 'true'" not in text


@pytest.mark.parametrize("job, when", [("targeted-tests", "github.event.pull_request.draft"), ("two-input-lint", None)])
def test_of_the_quick_jobs_only_the_tests_stop_when_test_yml_takes_over(job, when):
    assert _doc("fast.yml")["jobs"][job].get("if") == when


# --- the job time limits ----------------------------------------------------
LIMITS = {"test.yml": {"changes": 5, "test-shard": 45, "test": 15, "test-postgres-shard": 45, "test-timing": 30, "test-postgres": 10},
          "fast.yml": {"two-input-lint": 5, "targeted-tests": 15}, "mutation-gate.yml": {"mutation-gate": 60},
          "docker-publish.yml": {"build": 20, "compose-health": 20}, "dependency-audit.yml": {"pip-audit": 15}}


@pytest.mark.parametrize("name", sorted(LIMITS))
def test_no_limit_was_raised(name):
    jobs = _doc(name)["jobs"]
    assert {j: jobs[j]["timeout-minutes"] for j, most in LIMITS[name].items() if jobs[j]["timeout-minutes"] > most} == {}


@pytest.mark.parametrize("event, base, mode, files", [
    # into another branch: the tests that import the change
    ("pull_request", "work", "chosen", ["tests/test_x.py"]),
    # into main without a map, and a push to main: everything
    ("pull_request", "main", "all", ["tests/", "--ignore=tests/browser"]),
    ("push", "", "all", ["tests/", "--ignore=tests/browser"]),
])
def test_a_part_of_a_larger_change_runs_its_own_tests_and_the_way_into_main_runs_all(
        history, tmp_path, event, base, mode, files):
    root, names = history
    repo.commit(root, {"tests/test_x.py": "from app import x\n", "tests/test_y.py": "import os\n"})
    repo.git(root, "update-ref", "refs/remotes/origin/work", "HEAD")
    repo.commit(root, {"app/x.py": "A = 3\n"})
    given = _run(_step("test.yml", "changes", "pick"), root, tmp_path, {
        "EVENT": event, "BASE_BRANCH": base, "MAIN_BRANCH": "main", "RUNNER_TEMP": str(tmp_path),
        "PYTHONPATH": str(ROOT)}, [])
    assert (given["mode"], given["virgin_mode"], given["postgres_mode"]) == (mode, mode, mode)
    for suite in ("production-like", "virgin", "postgres"):
        assert (tmp_path / "picked" / f"args-{suite}.txt").read_text().split() == files


@pytest.fixture(scope="module")
def mapped(tmp_path_factory) -> tuple[Path, str]:
    """A small repository with the map CI would have built of it, main and a
    work branch at the same commit."""
    made = tmp_path_factory.mktemp("mapped")
    root = made / "repo"
    commit = repo.build(root, made / "records")
    (root / "test-map").mkdir()
    assert affected_tests_map.main(["--root", str(root), "--records", str(made / "records"), "--commit", commit,
                                    "--out", str(root / "test-map" / "map.json")]) == 0
    (root / ".git" / "info" / "exclude").write_text("test-map/\n")
    for name in ("main", "work"):
        repo.git(root, "update-ref", f"refs/remotes/origin/{name}", commit)
    return root, commit


@pytest.mark.parametrize("event, base, path, docs_only, mode", [
    # into another branch the pick decides alone: a file of the app tied to no test is not known to be safe
    ("pull_request", "work", "app/notes.md", "false", "all"),
    ("pull_request", "work", "docs/notes.md", "false", "none"),
    # into main a document that nothing reads runs nothing, as before
    ("pull_request", "main", "docs/notes.md", "true", None),
])
def test_only_the_way_into_main_skips_the_suites_for_a_document(
        mapped, tmp_path, event, base, path, docs_only, mode):
    """``docs_only`` true is what keeps every job after this one from running."""
    root, commit = mapped
    repo.git(root, "checkout", "-q", "-B", "change", commit)
    repo.commit(root, {path: "words\n"})
    env = {"EVENT": event, "BASE_BRANCH": base, "MAIN_BRANCH": "main", "RUNNER_TEMP": str(tmp_path), "PYTHONPATH": str(ROOT)}
    first = _step("test.yml", "changes", "diff")
    first = {**first, "run": first["run"].replace("${{ github.event.pull_request.draft }}", "false")}
    assert "${{" not in first["run"]
    assert _run(first, root, tmp_path, env, []) == {"docs_only": docs_only, "is_draft": "false"}
    if mode:
        shutil.rmtree(tmp_path / "bin")
        assert _run(_step("test.yml", "changes", "pick"), root, tmp_path, env, [])["mode"] == mode
