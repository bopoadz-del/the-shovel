"""Workflows sign in to AWS with a role, never with a stored key.

A job that touches AWS assumes the role named by a repository variable, may ask
GitHub for the token that needs, stops first when the variable is empty, and
holds credentials for as long as it may run. The policy file of the role each
job assumes allows every AWS call the job and its scripts make, and nothing
more. Everything is read from the files: no workflow or script is listed here.
"""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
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
# `aws ecr ...` quoted in backticks inside a message is text, not a call.
CLI_CALL = re.compile(r"(?<![\w/.`-])aws\s+([a-z][a-z0-9-]*)\s+([a-z][a-z0-9-]*)(?:\s+([a-z]+-[a-z-]+))?")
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


def shell_actions(run: str) -> set[str]:
    code = "\n".join(ln for ln in run.splitlines() if not ln.lstrip().startswith("#"))
    code = code.replace("\\\n", " ")
    found = {action_of(*m.groups()) for m in CLI_CALL.finditer(code)} - {""}
    if re.search(r"\bdocker\s+(?:image\s+)?push\b", code):
        found |= ECR_PUSH
    return found


def python_actions(source: str) -> set[str]:
    """CLI calls written as argument lists: a service followed by a verb, as
    two neighbouring string literals of one list or one call."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        items = node.elts if isinstance(node, (ast.List, ast.Tuple)) else (
            node.args if isinstance(node, ast.Call) else [])
        words = [i.value if isinstance(i, ast.Constant) and isinstance(i.value, str) else None for i in items]
        for service, verb in pairwise(words):
            if service and verb and re.fullmatch(r"[a-z][a-z0-9-]*", service) and CALL_VERB.match(verb):
                found.add(action_of(service, verb))
    return found


def scripts_run_by(run: str) -> set[Path]:
    """The repository scripts a job runs on the runner, and the scripts those
    import. A path inside a quoted container command is included too."""
    todo = [ROOT / m for m in re.findall(r"scripts/[\w/]+\.py", run)]
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            todo += [ROOT / "scripts" / (n.split(".")[-1] + ".py") for n in names if n]
    return seen


def job_actions(job: dict) -> set[str]:
    steps = job.get("steps") or []
    run = "\n".join(str(s.get("run", "")) for s in steps)
    found = shell_actions(run)
    for path in scripts_run_by(run):
        found |= python_actions(path.read_text(encoding="utf-8"))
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
    timeout = job.get("timeout-minutes", 360) * 60
    if int(step["with"].get("role-duration-seconds", 3600)) < timeout:
        faults.append("credentials end before the job may")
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
])
def test_shell_reader(run, found):
    assert shell_actions(run) == found


@pytest.mark.parametrize("source, found", [
    ("f(['aws', 'ssm', 'get-parameter', '--name', n])", {"ssm:GetParameter"}),
    ("self._call('logs', 'filter-log-events', '--x')", {"logs:FilterLogEvents"}),
    ("f(['git', 'rev-parse', 'HEAD']); g('a', 'b')", set()),
])
def test_python_reader(source, found):
    assert python_actions(source) == found


_GOOD_STEP = {"uses": f"{SIGN_IN}@v4", "with": {"role-to-assume": "${{ vars.AWS_OPS_ROLE_ARN }}"}}


@pytest.mark.parametrize("doc, job, faults", [
    ({}, {"timeout-minutes": 60, "permissions": {"id-token": "write"}, "steps": [_GOOD_STEP]}, []),
    ({"permissions": {"id-token": "write"}},
     {"timeout-minutes": 60, "permissions": {"contents": "read"}, "steps": [_GOOD_STEP]}, ["no id-token: write"]),
    ({}, {"permissions": {"id-token": "write"}, "steps": [_GOOD_STEP]}, ["credentials end before the job may"]),
    ({}, {"timeout-minutes": 5, "permissions": {"id-token": "write"},
          "steps": [{"uses": "actions/checkout@v4"}, _GOOD_STEP]}, ["checkout without contents: read"]),
    ({}, {"timeout-minutes": 5, "permissions": {"id-token": "write"},
          "steps": [{"uses": SIGN_IN, "with": {"role-to-assume": "${{ secrets.R }}"}}]},
     ["role is not a repository variable"]),
    ({}, {"steps": [{"run": "aws s3 ls"}]}, ["calls AWS without signing in"]),
])
def test_sign_in_checker(doc, job, faults):
    assert sign_in_faults(doc, job) == faults


# ---- the committed workflows -----------------------------------------------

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


@pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
@pytest.mark.parametrize("task, secrets, parameters", [
    ({"roles": ["arn:aws:iam::111122223333:role/a", None], "logs": ["/ecs/a"],
      "refs": ["arn:aws:secretsmanager:us-west-2:111122223333:secret:n/m-AbCdEf:KEY::"]},
     ["arn:aws:secretsmanager:us-west-2:111122223333:secret:n/m-AbCdEf"], None),
    ({"roles": ["arn:aws:iam::111122223333:role/b"], "logs": [None], "refs": ["/p/q"]},
     None, ["arn:aws:ssm:us-west-2:111122223333:parameter/p/q"]),
])
def test_filling_a_policy_uses_the_names_found_and_leaves_no_placeholder(tmp_path, task, secrets, parameters):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(task), encoding="utf-8")
    for name in ["trust-policy.json", *POLICIES]:
        out = subprocess.run(["jq", "--arg", "account", "111122223333", "--slurpfile", "tasks", str(tasks), "-f",
                              str(AWS / "fill-policy.jq"), str(AWS / name)], capture_output=True, text=True, check=True)
        assert "<" not in out.stdout
        filled = {a: s.get("Resource") for s in json.loads(out.stdout)["Statement"]
                  for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
        if "ecs:UpdateService" in filled:
            assert filled["iam:PassRole"] == [task["roles"][0]]
        if name == "permissions-ops.json":
            assert filled.get("secretsmanager:GetSecretValue") == secrets
            assert filled.get("ssm:GetParameter") == parameters
