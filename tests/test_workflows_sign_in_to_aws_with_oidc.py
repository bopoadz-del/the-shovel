"""Workflows sign in to AWS with a role, never with a stored key.

A job that touches AWS assumes the role named by a repository variable, may ask
GitHub for the token that needs, stops first when the variable is empty, and
holds credentials for as long as it may run. The policy file of the role each
job assumes allows every AWS call the job and its scripts make, and nothing
more. A job that may sign in executes no code of a ref that was typed in.
Everything is read from the files: no workflow or script is listed here.
"""
from __future__ import annotations

import ast
import base64
import fnmatch
import json
import os
import posixpath
import re
import shutil
import subprocess
import textwrap
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github"
AWS = ROOT / "deploy" / "aws"

STATIC_KEY = re.compile(r"aws[-_](access[-_]key[-_]id|secret[-_]access[-_]key)", re.IGNORECASE)
ROLE = re.compile(r"\$\{\{\s*vars\.(AWS_([A-Z]+)_ROLE_ARN)\s*\}\}")
SIGN_IN = "aws-actions/configure-aws-credentials"
# Global options of the AWS CLI that take no value; every other one does.
FLAG = re.compile(r"--(no-[a-z-]+|debug|cli-auto-prompt|v2-debug|version)$")
WORD = re.compile(r"[a-z][a-z0-9-]*$")
UNREADABLE = "unreadable aws call"
PYTHON = re.compile(r"(?:.*/)?python[\d.]*$")
SHELL = re.compile(r"(?:.*/)?(?:ba|da|z)?sh$")
HEREDOC = re.compile(r"^(.*?)(?<!<)<<(?!<)-?\s*(['\"]?)(\w+)\2(.*)\n((?:.*\n)*?)[ \t]*\3[ \t]*$", re.MULTILINE)
CALL_VERB = re.compile(
    r"(add|associate|attach|batch|cancel|complete|copy|create|delete|deregister|describe|disable|enable|execute|"
    r"filter|generate|get|head|invoke|list|modify|publish|put|register|restore|run|send|set|start|stop|submit|"
    r"tag|untag|update|upload)-[a-z-]+$")
ECR_PUSH = {"ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:CompleteLayerUpload",
            "ecr:InitiateLayerUpload", "ecr:PutImage", "ecr:UploadLayerPart"}
# What AWS also checks when it runs a call, by the action the call needs.
ALSO_CHECKED = {
    "ecs:RunTask": {"iam:PassRole"},
    "ecs:RegisterTaskDefinition": {"iam:PassRole", "ecs:TagResource"},
    # Naming a task definition on a service hands its roles to ECS.
    "ecs:UpdateService": {"iam:PassRole"},
}


def static_keys(text: str) -> list[str]:
    return [m.group(0) for m in STATIC_KEY.finditer(text)]


def pascal(kebab: str) -> str:
    return "".join(p.capitalize() for p in kebab.split("-"))


def action_of(service: str, verb: str, waiter: str | None = None) -> str:
    """The IAM action behind one CLI call. A waiter polls the describe call of
    the thing it names: ``services-stable`` is ``DescribeServices``."""
    if verb == "wait":
        if not waiter:
            return ""
        verb = "describe-" + waiter.split("-")[0]
    return f"{service}:{pascal(verb)}"


def commands(script: str) -> list[list[str]]:
    """The simple commands of a shell script as word lists: quotes removed,
    command substitutions read as commands of their own, heredoc bodies,
    comments, redirections, keywords and ``case`` patterns left out."""
    text = joined(script)
    found: list[list[str]] = []
    _read_commands(HEREDOC.sub(lambda m: m.group(1) + m.group(4), text), 0, "", found)
    for m in HEREDOC.finditer(text):
        if re.search(r"\b(?:ba|da|z)?sh\b", m.group(1)):
            found += commands(m.group(5))
        elif not m.group(2):  # the shell expands an unquoted body as it does a quoted word
            found += commands(': "' + m.group(5).replace('"', '\\"') + '"')
    return [c for c in map(bare, found) if c]


def joined(script: str) -> str:
    return re.sub(r"\$\{\{.*?\}\}", "EXPRESSION", script + "\n").replace("\\\n", " ")


def _read_commands(text: str, at: int, closer: str, found: list[list[str]]) -> int:
    """Read commands from ``at`` up to an unquoted ``closer`` and return the
    position after it. A quote that never ends is an error, not a guess."""
    words: list[str] = []
    word: str | None = None
    quoted = skip_next = False

    def end_word() -> None:
        nonlocal word, skip_next
        if word is not None and not skip_next:
            words.append(word)
        if word is not None:
            word, skip_next = None, False

    def end_command() -> None:
        end_word()
        found.append(words.copy())
        words.clear()

    while at < len(text):
        char = text[at]
        if text.startswith("$(", at):
            at = _read_commands(text, at + 2, ")", found)
            word = (word or "") + "$(...)"
        elif char == closer and not quoted:
            end_command()
            return at + 1
        elif char == "`":
            at = _read_commands(text, at + 1, "`", found)
            word = (word or "") + "$(...)"
        elif char == "\\":
            word = (word or "") + text[at + 1:at + 2]
            at += 2
        elif char == '"':
            quoted, word, at = not quoted, word or "", at + 1
        elif quoted:
            word, at = (word or "") + char, at + 1
        elif char == "'":
            end = text.index("'", at + 1)
            word, at = (word or "") + text[at + 1:end], end + 1
        elif char == "#" and word is None:
            at = (text + "\n").index("\n", at)
        elif char in " \t\r":
            end_word()
            at += 1
        elif char in "<>":
            if word is not None and word.isdigit():
                word = None  # the number of the redirected stream
            end_word()
            at += len(re.match(r"[<>]+&?", text[at:]).group(0))
            skip_next = True
        elif char == "(" and word is None:
            at = _read_commands(text, at + 1, ")", found)
        elif char == ")":  # the pattern of a case branch
            word = None
            words.clear()
            at += 1
        elif char in "\n;|&(":
            end_command()
            at += 1
        else:
            word, at = (word or "") + char, at + 1
    if quoted or closer:
        raise ValueError(f"shell text ends inside {closer or 'a quote'}")
    end_command()
    return at


KEYWORDS = {"if", "then", "elif", "else", "while", "until", "do", "!", "{", "}", "time", "fi", "done", "esac",
            "sudo", "exec", "nohup", "command", "env"}


def bare(words: list[str]) -> list[str]:
    """A command without the keywords, assignments and wrappers before it."""
    while words:
        if words[0] in KEYWORDS or re.match(r"\w+\+?=", words[0]):
            words = words[1:]
        elif words[0] == "timeout" and len(words) > 1:
            words = words[2:] if not words[1].startswith("-") else [words[0], *words[2:]]
        elif words[0] == "case":
            words = words[3:]
        elif words[0] in {"for", "select"}:
            return []
        else:
            break
    return words


def aws_action(words: list[str]) -> str:
    """The action of the words after ``aws``. A call whose service or verb is
    not written out is reported, so that it cannot pass unseen."""
    rest = list(words)
    while rest and rest[0].startswith("--"):
        option = rest.pop(0)
        if option == "--version":
            return ""
        if "=" not in option and not FLAG.match(option):
            rest = rest[1:]
    if len(rest) < 2 or not (WORD.match(rest[0]) and WORD.match(rest[1])):
        return UNREADABLE
    return action_of(rest[0], rest[1], rest[2] if len(rest) > 2 else None) or UNREADABLE


def python_modules(source: str) -> list[Path]:
    """The files under ``scripts/`` that a Python source imports."""
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [node.module or "", *(f"{node.module or ''}.{a.name}" for a in node.names)]
    return [ROOT / "scripts" / (n.removeprefix("scripts.").replace(".", "/") + ".py") for n in names if n]


def python_in(script: str) -> list[str]:
    """Python written inside a shell script: a heredoc or a ``-c`` text."""
    bodies = [textwrap.dedent(m.group(5)) for m in HEREDOC.finditer(joined(script))
              if re.search(r"\bpython[\d.]*(?=\s)", m.group(1))]
    bodies += [c[c.index("-c") + 1] for c in commands(script) if PYTHON.match(c[0]) and "-c" in c[:-1]]
    return bodies


def scripts_named_in(script: str) -> list[Path]:
    """The repository scripts a shell text starts, by path or by module name.
    One inside a quoted container command is included too."""
    paths = [ROOT / m for m in re.findall(r"scripts/[\w./-]+\.(?:py|sh)\b", script)]
    return paths + [ROOT / (m.replace(".", "/") + ".py") for m in re.findall(r"-m\s+(scripts(?:\.\w+)+)", script)]


def python_actions(source: str) -> set[str]:
    """CLI calls written as argument lists: a service followed by a verb, as
    two neighbouring string literals of one list or one call. A shell text
    given to a call is read as shell. ``boto3`` cannot be read, so it is
    reported."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(n.split(".")[0] in {"boto3", "botocore"} for n in names):
                found.add(UNREADABLE)
        items = node.elts if isinstance(node, (ast.List, ast.Tuple)) else (
            node.args if isinstance(node, ast.Call) else [])
        words = [i.value if isinstance(i, ast.Constant) and isinstance(i.value, str) else None for i in items]
        for service, verb in pairwise(words):
            if service and verb and WORD.match(service) and CALL_VERB.match(verb):
                found.add(action_of(service, verb))
        if isinstance(node, ast.Call) and runs_a_shell(node) and words and words[0]:
            found |= shell_actions(words[0])
    return found


def runs_a_shell(call: ast.Call) -> bool:
    name = getattr(call.func, "attr", getattr(call.func, "id", ""))
    return name in {"system", "popen", "getoutput", "getstatusoutput"} or any(
        k.arg == "shell" and getattr(k.value, "value", False) is True for k in call.keywords)


def shell_actions(script: str) -> set[str]:
    """The calls of a shell text itself, without the scripts it starts."""
    found = set()
    for words in commands(script):
        # `aws` may stand behind a wrapper such as xargs. Text to print is not a call.
        if "aws" in words and words[0] not in {"echo", "printf"}:
            found.add(aws_action(words[words.index("aws") + 1:]))
        if words[0] == "docker" and "push" in words[1:3]:
            found |= ECR_PUSH
        if SHELL.match(words[0]) and "-c" in words[:-1]:
            found |= shell_actions(words[words.index("-c") + 1])
    for source in python_in(script):
        found |= python_actions(source)
    return found - {""}


def scripts_run_by(script: str) -> set[Path]:
    """The repository scripts a shell text starts, and all that those start or
    import."""
    def started(text: str, suffix: str) -> list[Path]:
        if suffix == ".py":
            return python_modules(text)
        return scripts_named_in(text) + [p for source in python_in(text) for p in python_modules(source)]

    todo, seen = started(script, ".sh"), set()
    while todo:
        path = todo.pop()
        if path not in seen and path.is_file():
            seen.add(path)
            todo += started(path.read_text(encoding="utf-8"), path.suffix)
    return seen


def all_actions(script: str) -> set[str]:
    found = shell_actions(script)
    for path in scripts_run_by(script):
        read = python_actions if path.suffix == ".py" else shell_actions
        found |= read(path.read_text(encoding="utf-8"))
    return found


def job_actions(job: dict) -> set[str]:
    steps = job.get("steps") or []
    found = set().union(*(all_actions(str(s["run"])) for s in steps if "run" in s))
    if any("amazon-ecr-login" in str(s.get("uses", "")) for s in steps):
        found.add("ecr:GetAuthorizationToken")
    for action in list(found):
        found |= ALSO_CHECKED.get(action, set())
    return found


def workflows() -> list[Path]:
    return sorted(p for p in (GITHUB / "workflows").iterdir() if p.suffix in {".yml", ".yaml"})


def all_jobs() -> list[tuple[str, dict, dict]]:
    out = []
    for path in workflows():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        out += [(f"{path.stem}/{name}", doc, job) for name, job in (doc.get("jobs") or {}).items()]
    return out


def sign_in_step(job: dict) -> dict | None:
    return next((s for s in job.get("steps") or [] if SIGN_IN in str(s.get("uses", ""))), None)


def uses_aws(job: dict) -> bool:
    return sign_in_step(job) is not None or bool(job_actions(job))


def permissions(doc: dict, job: dict) -> dict:
    """A job's own block replaces the workflow's; it does not add to it."""
    got = job["permissions"] if "permissions" in job else doc.get("permissions")
    return got if isinstance(got, dict) else {}


def sign_in_faults(doc: dict, job: dict) -> list[str]:
    step = sign_in_step(job)
    if step is None:
        return ["calls AWS without signing in"]
    faults = []
    if not ROLE.fullmatch(str((step.get("with") or {}).get("role-to-assume", ""))):
        faults.append("role is not a repository variable")
    if permissions(doc, job).get("id-token") != "write":
        faults.append("no id-token: write")
    steps = job["steps"]
    if any("actions/checkout" in str(s.get("uses", "")) for s in steps) and \
            permissions(doc, job).get("contents") not in {"read", "write"}:
        faults.append("checkout without contents: read")
    if int(step["with"].get("role-duration-seconds", 3600)) < seconds_needed(job):
        faults.append("credentials end before the job may")
    return faults


# Commands that may take long: a waiter, a build, a download, a pause.
SLOW = {"docker", "sleep", "pip", "gh", "npm"}
LONGEST_JOB = 360 * 60


def seconds_needed(job: dict) -> int:
    """How long the job may need its credentials. That is its time limit. A
    job without one needs twice the sum of the limits on its slow steps, or
    the longest a job may run when a slow step has no limit or is in a loop."""
    if "timeout-minutes" in job:
        return job["timeout-minutes"] * 60
    total = 0
    for step in job["steps"]:
        run = str(step.get("run", ""))
        slow = [c for c in commands(run) if c[0] in SLOW or (c[0] == "aws" and "wait" in c)
                or (PYTHON.match(c[0]) and "pip" in c)]
        limits = [int(n) for n in re.findall(r"\btimeout (\d+) aws\b", run)]
        if "timeout-minutes" in step:
            total += step["timeout-minutes"] * 60
        elif len(limits) == len(slow) and not (slow and re.search(r"^\s*(for|while|until)\b", run, re.MULTILINE)):
            total += sum(limits)
        else:
            return LONGEST_JOB
    return min(2 * total, LONGEST_JOB)


# ---- whose code a job that may sign in executes ----------------------------

# Programs that treat the files they are given as data.
READERS = {
    "[", "awk", "aws", "cat", "cp", "cut", "date", "df", "echo", "exit", "export", "false", "find", "git", "grep",
    "head", "jq", "ls", "mkdir", "mv", "printf", "pwd", "read", "realpath", "rm", "sed", "set", "sha256sum", "sleep",
    "sort", "stat", "tail", "tee", "test", "touch", "tr", "true", "uniq", "wc", ":",
}
# What gives a container more than its own file system.
OPENS_A_CONTAINER = re.compile(
    r"(-v|-e|--volume|--mount|--env|--env-file|--privileged|--pid|--ipc|--cap-add|--device|--security-opt|--secret|"
    r"--ssh|--allow|--volumes-from)(=.*)?$|--net(work)?=host$|host$")
MOVES_THE_TREE = {("git", w) for w in ("checkout", "switch", "clone", "pull", "merge", "rebase", "reset", "worktree",
                                       "cherry-pick", "am", "submodule")} | {("gh", "pr"), ("gh", "repo")}
PUSHED_TO_MAIN = ("workflow_run.event == 'push'", "workflow_run.head_branch == 'main'",
                  "workflow_run.head_repository.full_name == github.repository")


def is_own_commit(ref: str, job: dict) -> bool:
    """A checkout of the workflow's own commit, or of the commit of a run that
    the job's condition limits to a push to this repository's main."""
    if not ref:
        return True
    match = re.fullmatch(r"\$\{\{(.*)\}\}", ref.strip())
    parts = {p.strip() for p in match.group(1).split("||")} if match else {ref}
    if "github.event.workflow_run.head_sha" in parts and all(c in str(job.get("if", "")) for c in PUSHED_TO_MAIN):
        parts.remove("github.event.workflow_run.head_sha")
    return parts <= {"github.sha"}


def foreign_code_faults(job: dict) -> list[str]:
    """Where the runner executes code that is not the workflow's own commit."""
    own, foreign, faults = [], [], []
    for step in job.get("steps") or []:
        given = step.get("with") or {}
        if "actions/checkout" in str(step.get("uses", "")):
            mine = "repository" not in given and is_own_commit(str(given.get("ref") or ""), job)
            (own if mine else foreign).append(posixpath.normpath(str(given.get("path", "."))))
    runs = [(s, commands(str(s["run"]))) for s in job.get("steps") or [] if "run" in s]
    faults += [f"{c[0]} {w} changes the checked-out code" for _, cs in runs for c in cs for w in c[1:4]
               if (c[0], w) in MOVES_THE_TREE]
    if not foreign:
        return faults
    if "." in foreign:
        return [*faults, "another ref is checked out over the workspace"]

    def is_own(path: str) -> bool:
        path = posixpath.normpath(path)
        return "$" not in path and not path.startswith(("/", "..")) and \
            not any(path == f or path.startswith(f + "/") for f in foreign) and \
            any(o == "." or path.startswith(o + "/") for o in own)

    for step in job["steps"]:
        uses = str(step.get("uses", ""))
        if uses.startswith("./") and not is_own(uses):
            faults.append(f"runs the action {uses}")
    for step, cs in runs:
        inside = step.get("working-directory")
        for command in cs:
            program, rest = command[0], command[1:]
            if program == "docker":
                if any(OPENS_A_CONTAINER.match(w) for w in rest):
                    faults.append(f"opens a container to the runner: {' '.join(command)}")
            elif PYTHON.match(program) or SHELL.match(program):
                if inside or not rest or not is_own(rest[0]):
                    faults.append(f"runs {' '.join(command[:2])}")
            elif program not in READERS:
                faults.append(f"runs {program}")
    return faults


def guard_step(job: dict) -> tuple[int, dict] | None:
    """The step that refuses an empty role variable."""
    want = (sign_in_step(job) or {}).get("with", {}).get("role-to-assume")
    for i, step in enumerate(job["steps"]):
        if "run" in step and want in (step.get("env") or {}).values() and "if" not in step:
            return i, step
    return None


def statements(name: str) -> list[dict]:
    return json.loads((AWS / name).read_text(encoding="utf-8"))["Statement"]


def policy_of(job: dict) -> str:
    match = ROLE.fullmatch(sign_in_step(job)["with"]["role-to-assume"])
    return f"permissions-{match.group(2).lower()}.json"


def allowed(name: str) -> set[str]:
    return {a for s in statements(name) for a in s["Action"]}


JOBS = {name: (doc, job) for name, doc, job in all_jobs() if uses_aws(job)}
MAY_SIGN_IN = {name: job for name, doc, job in all_jobs() if permissions(doc, job).get("id-token") == "write"}
POLICIES = sorted(p.name for p in AWS.glob("permissions-*.json"))


# ---- the readers see what they must see ------------------------------------

@pytest.mark.parametrize("text, found", [
    ("aws-access-key-id: ${{ secrets.SOMETHING }}", ["aws-access-key-id"]),
    ("env: {K: '${{ secrets.AWS_SECRET_ACCESS_KEY }}'}", ["AWS_SECRET_ACCESS_KEY"]),
    ("role-to-assume: ${{ vars.AWS_OPS_ROLE_ARN }}", []),
])
def test_static_key_reader(text, found):
    assert static_keys(text) == found


@pytest.mark.parametrize("run, found", [
    ("x=$(aws ecs describe-services --a b)", {"ecs:DescribeServices"}),
    ("timeout 9 aws ecs wait services-stable --a", {"ecs:DescribeServices"}),
    ("if aws ecs wait \\\n  tasks-stopped; then", {"ecs:DescribeTasks"}),
    ("# aws ecs stop-task\necho \"\\`aws ecr batch-delete-image\\`\"", set()),
    ("docker push \"$I\"", ECR_PUSH),
    ("aws --region us-west-2 iam create-role --x", {"iam:CreateRole"}),
    ("aws --no-cli-pager --output=json --profile \"a b\" iam list-roles", {"iam:ListRoles"}),
    ("y=\"$(f \"$(aws ssm get-parameter)\")\"", {"ssm:GetParameter"}),
    ("echo a | xargs aws s3api get-object", {"s3api:GetObject"}),
    ("bash -c 'aws ecs stop-task'", {"ecs:StopTask"}),
    ("bash <<'E'\naws ecs stop-task\nE\n", {"ecs:StopTask"}),
    ("cat <<E\n\"$(aws ecs stop-task)\"\nE\n", {"ecs:StopTask"}),
    ("cat <<'E'\n$(aws ecs stop-task)\nE\n", set()),
    ("python3 - <<'PY'\nf(['aws', '--region', r, 'iam', 'get-role'])\nPY\n", {"iam:GetRole"}),
    ("x=$(python3 - \\\n a <<PY\n  f(['aws', 'iam', 'get-role'])\n  PY\n)", {"iam:GetRole"}),
    ("python3 -c \"f(['aws', 'iam', 'get-role'])\"", {"iam:GetRole"}),
    ("aws \"$SERVICE\" describe-things", {UNREADABLE}),
])
def test_shell_reader(run, found):
    assert shell_actions(run) == found


@pytest.mark.parametrize("source, found", [
    ("f(['aws', 'ssm', 'get-parameter', '--name', n])", {"ssm:GetParameter"}),
    ("self._call('logs', 'filter-log-events', '--x')", {"logs:FilterLogEvents"}),
    ("f(['git', 'rev-parse', 'HEAD']); g('a', 'b')", set()),
    ("run('aws --region x iam get-role', shell=True)", {"iam:GetRole"}),
    ("os.system('aws iam get-role')", {"iam:GetRole"}),
    ("print('aws iam get-role')", set()),
    ("from botocore import session", {UNREADABLE}),
])
def test_python_reader(source, found):
    assert python_actions(source) == found


@pytest.mark.parametrize("start", [
    "bash scripts/{0}.sh", "./scripts/{0}.sh", "python scripts/{0}.py", "python -m scripts.{0}",
    "timeout 9 python3 -m scripts.{0} --a", "python3 - <<'PY'\nfrom scripts import {0}\nPY\n",
    "python3 -c 'import scripts.{0}'",
])
def test_a_call_is_found_however_its_script_is_started(tmp_path, monkeypatch, start):
    (tmp_path / "scripts" / "deep").mkdir(parents=True)
    (tmp_path / "scripts" / "one.sh").write_text("exec python3 -m scripts.deep.two\n", encoding="utf-8")
    (tmp_path / "scripts" / "one.py").write_text("from scripts.deep import two\n", encoding="utf-8")
    (tmp_path / "scripts" / "deep" / "two.py").write_text("f(['aws', 'iam', 'get-role'])\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    assert all_actions(start.format("one")) == {"iam:GetRole"}
    assert all_actions(start.format("none")) == set()


_GOOD_STEP = {"uses": f"{SIGN_IN}@v4", "with": {"role-to-assume": "${{ vars.AWS_OPS_ROLE_ARN }}"}}


@pytest.mark.parametrize("doc, job, faults", [
    ({}, {"timeout-minutes": 60, "permissions": {"id-token": "write"}, "steps": [_GOOD_STEP]}, []),
    ({"permissions": {"id-token": "write"}},
     {"timeout-minutes": 60, "permissions": {"contents": "read"}, "steps": [_GOOD_STEP]}, ["no id-token: write"]),
    ({}, {"timeout-minutes": 61, "permissions": {"id-token": "write"}, "steps": [_GOOD_STEP]},
     ["credentials end before the job may"]),
    ({}, {"permissions": {"id-token": "write"}, "steps": [_GOOD_STEP]}, []),
    ({}, {"timeout-minutes": 5, "permissions": {"id-token": "write"},
          "steps": [{"uses": "actions/checkout@v4"}, _GOOD_STEP]}, ["checkout without contents: read"]),
    ({}, {"timeout-minutes": 5, "permissions": {"id-token": "write"},
          "steps": [{"uses": SIGN_IN, "with": {"role-to-assume": "${{ secrets.R }}"}}]},
     ["role is not a repository variable"]),
    ({}, {"steps": [{"run": "aws s3 ls"}]}, ["calls AWS without signing in"]),
    ({}, {"permissions": {"id-token": "write"}, "steps": [_GOOD_STEP, {"run": "timeout 600 aws ecs wait x-y"}]}, []),
    ({}, {"permissions": {"id-token": "write"}, "steps": [_GOOD_STEP, {"run": "docker build ."}]},
     ["credentials end before the job may"]),
    ({}, {"permissions": {"id-token": "write"},
          "steps": [_GOOD_STEP, {"run": "for a in 1 2; do\n  timeout 600 aws ecs wait x-y\ndone"}]},
     ["credentials end before the job may"]),
])
def test_sign_in_checker(doc, job, faults):
    assert sign_in_faults(doc, job) == faults


_OWN = {"uses": "actions/checkout@v4", "with": {"path": "own"}}
_OTHER = {"uses": "actions/checkout@v4", "with": {"path": "other", "ref": "${{ inputs.ref }}"}}
_RUN_SHA = "${{ github.event.workflow_run.head_sha || github.sha }}"


@pytest.mark.parametrize("steps", [
    [{"uses": "actions/checkout@v4"}, {"run": "bash scripts/x.sh && npm ci"}],
    [_OWN, _OTHER, {"run": "python3 own/scripts/x.py --manifest other/m.json"}],
    [_OWN, _OTHER, {"run": "docker build -t a .", "working-directory": "other"}, {"run": "docker run --network none a"}],
    [_OWN, _OTHER, {"uses": "./own/action"}],
])
def test_a_job_may_run_its_own_code_and_build_another_ref(steps):
    assert not foreign_code_faults({"steps": steps})


@pytest.mark.parametrize("steps", [
    [{"uses": "actions/checkout@v4", "with": {"ref": "${{ inputs.ref }}"}}],
    [{"uses": "actions/checkout@v4", "with": {"ref": _RUN_SHA}}],
    [{"uses": "actions/checkout@v4", "with": {"repository": "o/r"}}],
    [{"uses": "actions/checkout@v4"}, {"run": 'git fetch origin "$REF" && git checkout FETCH_HEAD'}],
    [{"run": 'gh pr checkout "$N"'}],
    *([_OWN, _OTHER, step] for step in (
        {"run": "python3 scripts/x.py", "working-directory": "other"},
        {"run": "python3 other/scripts/x.py"},
        {"run": "python3 own/../other/x.py"},
        {"run": 'd=other\nx=$(python3 "$d/x.py")'},
        {"run": "python3 -m scripts.x"},
        {"run": "cd other && true"},
        {"run": "bash other/x.sh"},
        {"run": ". other/env"},
        {"run": "./other/run"},
        {"run": "make -C other"},
        {"run": "pip install -r other/requirements.txt"},
        {"run": "docker run -v /:/host a"},
        {"run": "docker build --network host other"},
        {"uses": "./other/action"},
    )),
])
def test_foreign_code_on_the_runner_is_seen(steps):
    assert foreign_code_faults({"steps": steps})


# ---- the committed workflows -----------------------------------------------

@pytest.mark.parametrize("name", list(MAY_SIGN_IN))
def test_a_job_that_may_sign_in_runs_only_its_own_commit(name):
    assert not foreign_code_faults(MAY_SIGN_IN[name])


def test_no_file_under_github_names_a_static_aws_key():
    bad = {str(p.relative_to(ROOT)): static_keys(p.read_text(encoding="utf-8"))
           for p in GITHUB.rglob("*") if p.is_file()}
    assert not {k: v for k, v in bad.items() if v}


@pytest.mark.parametrize("name", list(JOBS))
def test_every_job_that_uses_aws_assumes_a_role(name):
    assert sign_in_faults(*JOBS[name]) == []


@pytest.mark.parametrize("name", list(JOBS))
def test_an_empty_role_variable_stops_the_job_first(name):
    _, job = JOBS[name]
    at, step = guard_step(job)
    # Only a checkout or a check of the run's own inputs may come before it.
    for before in job["steps"][:at]:
        env = [str(v) for v in (before.get("env") or {}).values()]
        assert "actions/checkout" in str(before.get("uses", "")) or \
            (env and all(v.startswith("${{ inputs.") for v in env))
    assert at < job["steps"].index(sign_in_step(job))

    key = next(iter(step["env"]))
    variable = ROLE.fullmatch(step["env"][key]).group(1)

    def run(value: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, text=True, check=False,
                              env={"PATH": os.environ["PATH"], key: value})

    empty = run("")
    assert empty.returncode == 1 and variable in empty.stdout and "deploy/aws/README.md" in empty.stdout
    assert run("arn:aws:iam::111122223333:role/x").returncode == 0


# ---- the AWS side ----------------------------------------------------------

@pytest.mark.parametrize("name", list(JOBS))
def test_the_role_allows_every_call_the_job_makes(name):
    _, job = JOBS[name]
    assert job_actions(job) - allowed(policy_of(job)) == set()


@pytest.mark.parametrize("policy", POLICIES)
def test_the_role_allows_nothing_no_job_needs(policy):
    needed = set().union(*(job_actions(job) for _, job in JOBS.values() if policy_of(job) == policy))
    assert allowed(policy) - needed == set()
    assert not [a for a in allowed(policy) if "*" in a]


def named_services(doc: dict, job: dict) -> set[str]:
    """Services the job names, with ``$VAR`` read from the workflow's env."""
    env = {**(doc.get("env") or {}), **(job.get("env") or {})}
    run = "\n".join(str(s.get("run", "")) for s in job["steps"])
    found = set()
    for word in re.findall(r"--services?\s+(\S+)", run):
        word = word.strip('"')
        if word.startswith("$"):
            word = str(env.get(word.strip("${}"), ""))
        if re.fullmatch(r"[\w-]+", word):
            found.add(word)
    return found


@pytest.mark.parametrize("name", list(JOBS))
def test_the_role_reaches_the_services_the_job_names(name):
    doc, job = JOBS[name]
    reach = [r for s in statements(policy_of(job)) if "ecs:DescribeServices" in s["Action"] for r in s["Resource"]]
    for service in named_services(doc, job):
        assert any(fnmatch.fnmatch(f"x:service/cerebrum/{service}", "x:" + r.split(":", 5)[-1]) for r in reach), service


def subjects_admitted(statement: dict) -> set[str]:
    """The exact token subjects a trust statement admits. Any other kind of
    condition, or a wildcard, is an error: it could admit another branch."""
    (kind,), (claims,) = statement["Condition"], statement["Condition"].values()
    names = {k.rsplit(":", 1)[-1]: v for k, v in claims.items()}
    subs = names["sub"] if isinstance(names["sub"], list) else [names["sub"]]
    if kind != "StringEquals" or names["aud"] != "sts.amazonaws.com" or any("*" in s for s in subs):
        raise ValueError("the trust policy is not limited to exact subjects")
    return set(subs)


@pytest.mark.parametrize("kind, aud, sub", [
    ("StringLike", "sts.amazonaws.com", "repo:o/r:ref:refs/heads/main"),
    ("StringEquals", "other", "repo:o/r:ref:refs/heads/main"),
    ("StringEquals", "sts.amazonaws.com", "repo:o/r:*"),
])
def test_a_loose_trust_condition_is_refused(kind, aud, sub):
    with pytest.raises(ValueError):
        subjects_admitted({"Condition": {kind: {"host:aud": aud, "host:sub": sub}}})


@pytest.mark.parametrize("part", ["branch", "environment"])
def test_the_trust_policy_admits_only_main_and_the_environments_in_use(part):
    (statement,) = statements("trust-policy.json")
    admitted = [s.split(":", 2) for s in subjects_admitted(statement)]
    assert len({repo for _, repo, _ in admitted}) == 1
    envs = {e["name"] if isinstance(e, dict) else e for _, job in JOBS.values() if (e := job.get("environment"))}
    got = {rest for _, _, rest in admitted if rest.startswith("environment:") is (part == "environment")}
    assert got == ({"ref:refs/heads/main"} if part == "branch" else {f"environment:{e}" for e in envs})


def test_the_role_may_last_as_long_as_the_longest_job():
    (limit,) = re.findall(r"--max-session-duration (\d+)", (AWS / "README.md").read_text(encoding="utf-8"))
    asked = [int(sign_in_step(job)["with"].get("role-duration-seconds", 3600)) for _, job in JOBS.values()]
    assert max(asked) <= int(limit) <= 43200


def fill(tmp_path: Path, name: str, repo: dict, task: dict) -> subprocess.CompletedProcess:
    (tmp_path / "repo.json").write_text(json.dumps(repo), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(json.dumps(task), encoding="utf-8")
    return subprocess.run(["jq", "--arg", "account", "111122223333", "--slurpfile", "repo", str(tmp_path / "repo.json"),
                           "--slurpfile", "tasks", str(tmp_path / "tasks.json"), "-f", str(AWS / "fill-policy.jq"),
                           str(AWS / name)], capture_output=True, text=True, check=False)


needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
REPO = {"id": 456789, "name": "octo-repo", "owner": {"id": 123456, "login": "octo-org"}}


@needs_jq
@pytest.mark.parametrize("repo, subject", [
    (REPO, "repo:octo-org@123456/octo-repo@456789:ref:refs/heads/main"),
    ({"id": 1436999999, "name": "a.b_c", "full_name": "x/y", "owner": {"id": 7, "login": "Me"}},
     "repo:Me@7/a.b_c@1436999999:ref:refs/heads/main"),
])
def test_the_subject_is_filled_from_the_names_and_ids_github_returns(tmp_path, repo, subject):
    (statement,) = json.loads(fill(tmp_path, "trust-policy.json", repo, {}).stdout)["Statement"]
    assert subjects_admitted(statement) == {subject}


@needs_jq
@pytest.mark.parametrize("repo", [
    {"message": "Not Found"}, {**REPO, "id": None}, {**REPO, "name": "*"}, {**REPO, "owner": {"login": "o"}},
])
def test_a_repository_without_names_and_ids_fills_nothing(tmp_path, repo):
    out = fill(tmp_path, "trust-policy.json", repo, {})
    assert out.returncode > 0 and not out.stdout


@needs_jq
@pytest.mark.parametrize("sub", [
    "repo:o@1/r@2:ref:refs/heads/b", "repo:o@1/r@23:ref:refs/heads/b", "repo:o@1/r@234:ref:refs/heads/b\u00ff>?",
])
def test_the_subject_check_prints_the_sub_claim_and_not_the_token(tmp_path, sub):
    doc = yaml.safe_load((AWS / "print-oidc-subject.yml").read_text(encoding="utf-8"))
    (step,) = doc["jobs"]["subject"]["steps"]

    def part(claims: dict) -> str:
        raw = json.dumps(claims, ensure_ascii=False).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    token = f"{part({'alg': 'x'})}.{part({'aud': 'a', 'sub': sub})}.sig"
    curl = tmp_path / "curl"
    curl.write_text(f"#!/bin/sh\necho '{json.dumps({'value': token})}'\n", encoding="utf-8")
    curl.chmod(0o755)
    out = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, text=True, check=True,
                         env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "t",
                              "ACTIONS_ID_TOKEN_REQUEST_URL": "https://x.invalid/?a=b"})
    assert (out.stdout, out.stderr) == (f"sub={sub}\n", "")


@needs_jq
@pytest.mark.parametrize("task, secrets, parameters", [
    ({"roles": ["arn:aws:iam::111122223333:role/a", None], "logs": ["/ecs/a"],
      "refs": ["arn:aws:secretsmanager:us-west-2:111122223333:secret:n/m-AbCdEf:KEY::"]},
     ["arn:aws:secretsmanager:us-west-2:111122223333:secret:n/m-AbCdEf"], None),
    ({"roles": ["arn:aws:iam::111122223333:role/b"], "logs": [None], "refs": ["/p/q"]},
     None, ["arn:aws:ssm:us-west-2:111122223333:parameter/p/q"]),
])
def test_filling_a_policy_uses_the_names_found_and_leaves_no_placeholder(tmp_path, task, secrets, parameters):
    for name in ["trust-policy.json", *POLICIES]:
        out = fill(tmp_path, name, REPO, task)
        assert out.returncode == 0, out.stderr
        assert "<" not in out.stdout
        filled = {a: s.get("Resource") for s in json.loads(out.stdout)["Statement"]
                  for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
        if "ecs:UpdateService" in filled:
            assert filled["iam:PassRole"] == [task["roles"][0]]
        if name == "permissions-ops.json":
            assert filled.get("secretsmanager:GetSecretValue") == secrets
            assert filled.get("ssm:GetParameter") == parameters
