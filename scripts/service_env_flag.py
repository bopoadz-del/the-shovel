"""Flip one non-credential flag in the live service env (P-H1).

Called by `.github/workflows/service-env-flag.yml`. The live ECS task
definition maps service env vars from the Secrets Manager JSON with
`valueFrom = <secret-arn>:<json-key>::`. A flag is changed by rewriting
that one JSON key, then forcing a new deployment so the new tasks read it.

Safety, in order:
  1. The key must be on ALLOWLIST (non-credential, non-URL flags only) and
     the value must fit that key's kind. Anything else is refused before any
     AWS read.
  2. Plan prints ONLY `key=<current value>` and how the key is mapped in the
     live task definition. No other field of the secret is printed.
  3. Execute refuses when the key is not mapped from a Secrets Manager JSON
     key in the live task definition (the write would be a silent no-op), or
     when the mapping pins a version (the new version would not be read).
  4. The write is `json.loads` -> set the one key -> `json.dumps(
     ensure_ascii=False)`, sent as a str (UTF-8 on the wire, never a BOM).
     It is read back and compared before the service is touched.
  5. `update-service --force-new-deployment`, wait for services-stable, then
     read the value back again and search the new tasks' CloudWatch stream
     for the startup line that proves the flag took, when the key has one.

An OFF_ONLY switch may be written `false` and nothing else, so this script can
turn it off and never on. The value `read` reports it as on or off and writes
nothing.

A READ_TEXT key (the model ids live runs on) can only be read: the value
`read` prints its text when the text is a model id, says it is set and
withholds it otherwise, and writes nothing. Any other value is refused before
anything is read.

Map mode (P-H1c, `--map true`) is for an allowlisted key that the live task
definition does not map at all.
  - It copies the LIVE task definition: the revision the service runs, not
    the latest registered one.
  - The copy gets exactly one new `secrets` entry,
    `<key> <- <the secret ARN the container already maps from>:<key>::`.
  - Refused when the key is already mapped in any form (nothing is
    re-registered).
  - Refused when the live revision and the latest registered revision of the
    family differ in anything but the revision, because that means infra was
    changed by hand.
  - Refused when the container maps from no secret, or from more than one.
  - The one-entry diff is printed before anything is registered. Plan mode
    registers nothing.
  - Execute registers the revision, writes the key, rolls the service ONTO
    that revision, and waits for services-stable. It then checks that the
    service runs that revision, reads the value back and proves it as above.
deploy-aws rolls with --force-new-deployment and no --task-definition, so the
service stays on the registered revision and the entry survives later
deploys.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

_BOM = "﻿"

# Key -> value kind. Only flags that are neither credentials nor URLs.
ALLOWLIST: dict[str, str] = {
    "EARLIER_CHATS_ENABLED": "bool",
    "SCHEDULER_ENABLED": "bool",
    "SOURCE_READS_ENABLED": "bool",
    "WEB_SEARCH_ENABLED": "bool",
    "WHATSAPP_ENABLED": "bool",
    "WHATSAPP_ASK_ENABLED": "bool",
    "SITE_LOG_ENABLED": "bool",
    "PHOTO_PROGRESS_ENABLED": "bool",
    "HYDRATION_ENABLED": "bool",
    "HYDRATION_HOUR_UTC": "hour",
    "HYDRATION_LLM_SUMMARY": "bool",
    "PDF_OCR_BOQ_PAGE_CAP": "posint",
    "PDF_OCR_PAGE_CAP": "posint",
    "PDF_OCR_FORCE_PAGE_CAP": "posint",
}

_BOOL_VALUES = {"true", "false"}

# Yes/no switches this script may turn off on live and never on. The value
# "read" tells whether one is on and writes nothing.
OFF_ONLY = frozenset({"ALLOW_OPEN_REGISTRATION"})
READ = "read"
# What the app takes as on (_registration_allowed); anything else is off.
_ON_VALUES = {"1", "true", "yes"}

#: Keys whose text this script may tell and never write.
READ_TEXT = frozenset({"DRIVER_MODEL", "DEEPSEEK_MODEL"})
#: What a model id looks like. Anything else is not printed.
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}")


def tellable(text: str) -> bool:
    """True for text that is a model id and nothing a credential looks like.
    An address (``scheme://``) fits the id characters and is not an id."""
    t = text.strip()
    return bool(_MODEL_ID.fullmatch(t)) and not t.lower().startswith("sk-") \
        and not re.search(r"[A-Za-z0-9]{24,}", t) and "//" not in t


class Refused(Exception):
    """The request is not allowed; nothing was read or written."""


def validate_request(key: str, value: str) -> str:
    """Return the normalised value, or raise Refused. No AWS access."""
    key = (key or "").strip()
    raw = (value or "").strip()
    if key in OFF_ONLY:
        if raw.lower() != "false":
            raise Refused(f"{key} can only be turned off here, got {raw!r}")
        return "false"
    if key not in ALLOWLIST:
        raise Refused(f"key {key!r} is not on the allowlist {sorted(ALLOWLIST)}")
    kind = ALLOWLIST[key]
    if kind == "bool":
        norm = raw.lower()
        if norm not in _BOOL_VALUES:
            raise Refused(f"{key} takes true or false, got {raw!r}")
        return norm
    if not re.fullmatch(r"[0-9]{1,6}", raw):
        raise Refused(f"{key} takes a non-negative integer, got {raw!r}")
    num = int(raw)
    if kind == "hour" and num > 23:
        raise Refused(f"{key} takes an hour 0-23, got {num}")
    if kind == "posint" and num < 1:
        raise Refused(f"{key} takes a positive integer, got {num}")
    return str(num)


def proof_pattern(key: str, value: str) -> str | None:
    """The app.core.hydration_scheduler startup line that proves the flag
    took on a new task, or None when the app logs no line for this key."""
    if key == "HYDRATION_ENABLED":
        if value == "true":
            return "hydration scheduler started, target ="
        return "hydration scheduler disabled via HYDRATION_ENABLED=false"
    if key == "HYDRATION_HOUR_UTC":
        return f"hydration scheduler started, target = {int(value):02d}:00"
    return None


@dataclass(frozen=True)
class Mapping:
    where: str  # "secret", "environment" or "absent"
    container: str = ""
    secret_id: str = ""
    json_key: str = ""
    pinned: bool = False


def parse_value_from(value_from: str) -> tuple[str, str, bool]:
    """Split an ECS secrets valueFrom into (secret_arn, json_key, pinned).

    Form: arn:aws:secretsmanager:region:acct:secret:name[:json-key[:stage[:id]]]
    """
    parts = (value_from or "").split(":")
    if len(parts) < 7 or parts[2] != "secretsmanager":
        raise Refused("the key is not mapped from Secrets Manager")
    secret_id = ":".join(parts[:7])
    json_key = parts[7] if len(parts) > 7 else ""
    pinned = any(p for p in parts[8:10])
    return secret_id, json_key, pinned


def find_mapping(task_definition: dict, key: str) -> Mapping:
    for container in task_definition.get("containerDefinitions") or []:
        name = container.get("name", "")
        for env in container.get("environment") or []:
            if env.get("name") == key:
                return Mapping("environment", container=name)
        for sec in container.get("secrets") or []:
            if sec.get("name") == key:
                secret_id, json_key, pinned = parse_value_from(sec.get("valueFrom", ""))
                return Mapping("secret", name, secret_id, json_key, pinned)
    return Mapping("absent")


# The task-definition fields `register-task-definition` accepts. Everything
# else that describe returns is metadata ECS assigns (arn, revision, status,
# registeredAt/By, requiresAttributes, compatibilities).
REGISTER_FIELDS = (
    "family", "taskRoleArn", "executionRoleArn", "networkMode",
    "containerDefinitions", "volumes", "placementConstraints",
    "requiresCompatibilities", "cpu", "memory", "pidMode", "ipcMode",
    "proxyConfiguration", "inferenceAccelerators", "ephemeralStorage",
    "runtimePlatform", "enableFaultInjection",
)


def register_input(task_definition: dict) -> dict:
    """The registerable spec of a described task definition."""
    return {k: task_definition[k] for k in REGISTER_FIELDS if k in task_definition}


def refuse_if_drifted(live: dict, latest: dict) -> None:
    """Refuse when the latest registered revision differs from the live one
    in anything but its revision. That means someone registered a different
    definition by hand, and copying the live one would silently discard or
    race that change. Only the differing field names are printed, never a
    value."""
    a, b = register_input(live), register_input(latest)
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if differ:
        raise Refused(
            f"the live task definition (revision {live.get('revision')}) and the latest "
            f"registered revision ({latest.get('revision')}) differ in {differ}; "
            "infra was changed outside this workflow, stop and report")


def add_secret_entry(task_definition: dict, key: str) -> tuple[dict, str, dict]:
    """Return (register input with one entry added, container name, entry).

    The entry maps `key` from the one secret ARN that the container already
    maps its JSON keys from. The returned spec is a deep copy; the caller's
    task definition is not mutated."""
    if find_mapping(task_definition, key).where != "absent":
        raise Refused(f"{key} is already mapped in the live task definition; nothing to register")
    spec = json.loads(json.dumps(register_input(task_definition)))
    holders = [c for c in spec.get("containerDefinitions") or [] if c.get("secrets")]
    if len(holders) != 1:
        raise Refused(f"expected exactly one container mapping secrets, found {len(holders)}")
    container = holders[0]
    arns = set()
    for sec in container["secrets"]:
        secret_id, json_key, pinned = parse_value_from(sec.get("valueFrom", ""))
        if json_key and not pinned:
            arns.add(secret_id)
    if len(arns) != 1:
        raise Refused(f"expected the container to map JSON keys from one secret, found {len(arns)}")
    entry = {"name": key, "valueFrom": f"{arns.pop()}:{key}::"}
    container["secrets"].append(entry)
    return spec, container.get("name", ""), entry


def describe_entry(container: str, entry: dict) -> str:
    """The one-entry diff line, with the account id masked."""
    parts = entry["valueFrom"].split(":")
    if len(parts) > 4:
        parts[4] = "***"
    return (f"+ containerDefinitions[{container}].secrets: "
            f"name={entry['name']} valueFrom={':'.join(parts)}")


def refuse_unless_writable(mapping: Mapping) -> None:
    if mapping.where == "absent":
        raise Refused("the key is not mapped in the live task definition; a write would be a silent no-op")
    if mapping.where == "environment":
        raise Refused("the key is a plain environment value in the task definition, not a secret JSON key")
    if not mapping.json_key:
        raise Refused("the key maps the whole secret, not one JSON key")
    if mapping.pinned:
        raise Refused("the mapping pins a secret version; a new version would not be read")


def _load(secret_string: str) -> dict:
    doc = json.loads((secret_string or "").lstrip(_BOM))
    if not isinstance(doc, dict):
        raise Refused("the secret is not a JSON object")
    return doc


def read_value(secret_string: str, json_key: str) -> str:
    doc = _load(secret_string)
    if json_key not in doc:
        return "<absent>"
    return str(doc[json_key])


def rewrite(secret_string: str, json_key: str, value: str) -> str:
    """Set one key and keep every other key and value unchanged."""
    doc = _load(secret_string)
    doc[json_key] = value
    # A dict always serialises starting with "{", so the result never carries
    # a BOM, and a BOM read in is dropped by _load. AwsCli writes it as
    # UTF-8. The 11 Nov break was a BOM-prefixed file written from PowerShell.
    return json.dumps(doc, ensure_ascii=False)


# --------------------------------------------------------------------------
# AWS flow. Clients are injected so the flow is testable without AWS.


@dataclass
class Clients:
    ecs: object
    secrets: object
    logs: object


def _live_task_definition(clients: Clients, cluster: str, service: str) -> dict:
    svc = clients.ecs.describe_services(cluster=cluster, services=[service])["services"][0]
    arn = svc["taskDefinition"]
    return clients.ecs.describe_task_definition(taskDefinition=arn)["taskDefinition"]


def _secret_string(clients: Clients, secret_id: str) -> str:
    return clients.secrets.get_secret_value(SecretId=secret_id)["SecretString"]


def _epoch(started) -> float:
    """ECS startedAt as epoch seconds: a datetime (SDK), an ISO string (CLI
    JSON) or a number. A task that has not started yet counts as 0."""
    if isinstance(started, str):
        return datetime.fromisoformat(started).timestamp()
    if hasattr(started, "timestamp"):
        return started.timestamp()
    return float(started or 0)


def _new_task_streams(clients: Clients, cluster: str, service: str, td: dict,
                      container: str, since: float) -> tuple[str, list[str]]:
    opts = {}
    for c in td.get("containerDefinitions") or []:
        if c.get("name") == container:
            opts = (c.get("logConfiguration") or {}).get("options") or {}
    group = opts.get("awslogs-group", "")
    prefix = opts.get("awslogs-stream-prefix", "")
    if not group or not prefix:
        raise Refused(f"container {container!r} has no awslogs group/stream-prefix")
    arns = clients.ecs.list_tasks(cluster=cluster, serviceName=service,
                                  desiredStatus="RUNNING").get("taskArns") or []
    tasks = clients.ecs.describe_tasks(cluster=cluster, tasks=arns).get("tasks") if arns else []
    streams = []
    for t in tasks or []:
        started = t.get("startedAt")
        ts = _epoch(started)
        if ts >= since:
            streams.append(f"{prefix}/{container}/{t['taskArn'].rsplit('/', 1)[-1]}")
    return group, streams


def _find_proof(clients: Clients, group: str, streams: list[str], pattern: str,
                since: float, attempts: int, sleep: Callable[[float], None]) -> str:
    for i in range(attempts):
        resp = clients.logs.filter_log_events(
            logGroupName=group, logStreamNames=streams,
            filterPattern=json.dumps(pattern), startTime=int(since * 1000))
        for ev in resp.get("events") or []:
            if pattern in ev.get("message", ""):
                return ev["message"].strip()
        if i + 1 < attempts:
            sleep(15)
    return ""


def _live_text(key: str, clients: Clients, cluster: str, service: str) -> tuple[Mapping, str]:
    """How ``key`` is mapped in the live task definition and the text it
    holds there: the one JSON key of the secret, or the plain environment
    value. ``""`` when it is not there. Nothing is written."""
    td = _live_task_definition(clients, cluster, service)
    mapping = find_mapping(td, key)
    held = ""
    if mapping.where == "secret":
        held = read_value(_secret_string(clients, mapping.secret_id), mapping.json_key)
        held = "" if held == "<absent>" else held
    elif mapping.where == "environment":
        held = next(env.get("value") or "" for c in td["containerDefinitions"]
                    if c.get("name", "") == mapping.container
                    for env in c.get("environment") or [] if env.get("name") == key)
    return mapping, held


def read_switch(key: str, clients: Clients, cluster: str, service: str, out=print) -> int:
    """Say whether an :data:`OFF_ONLY` switch is on in the live task: on or
    off, never the stored text. Nothing is written."""
    mapping, held = _live_text(key, clients, cluster, service)
    out(f"mapped_in_task_definition={mapping.where}")
    out(f"{key} is {'on' if held.strip().lower() in _ON_VALUES else 'off'} on live; nothing written")
    return 0


def read_text(key: str, clients: Clients, cluster: str, service: str, out=print) -> int:
    """Tell the text a :data:`READ_TEXT` key holds in the live task when it
    is a model id (:func:`tellable`); otherwise only that it is set. Nothing
    is written."""
    mapping, held = _live_text(key, clients, cluster, service)
    out(f"mapped_in_task_definition={mapping.where}")
    if not held.strip():
        out(f"{key} is not set on live")
    elif tellable(held):
        out(f"{key}={held.strip()}")
    else:
        out(f"{key} is set (value withheld)")
    out("nothing written")
    return 0


def run(key: str, value: str, execute: bool, clients_factory: Callable[[], Clients],
        cluster: str, service: str, out=print, sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time, log_attempts: int = 20,
        map_key: bool = False) -> int:
    if key in READ_TEXT:
        if value != READ:
            out(f"REFUSED: {key} can only be read here")
            return 2
        return read_text(key, clients_factory(), cluster, service, out)
    if key in OFF_ONLY and value == READ:
        return read_switch(key, clients_factory(), cluster, service, out)
    try:
        value = validate_request(key, value)
    except Refused as exc:
        out(f"REFUSED: {exc}")
        return 2
    clients = clients_factory()
    td = _live_task_definition(clients, cluster, service)
    mapping = find_mapping(td, key)
    out(f"mapped_in_task_definition={mapping.where}"
        + (f" container={mapping.container} json_key={mapping.json_key} pinned={mapping.pinned}"
           if mapping.where == "secret" else ""))
    new_spec = None
    try:
        if map_key:
            latest = clients.ecs.describe_task_definition(
                taskDefinition=td["family"])["taskDefinition"]
            refuse_if_drifted(td, latest)
            new_spec, container, entry = add_secret_entry(td, key)
            out(f"map: copy of live revision {td.get('revision')}, one entry added:")
            out(describe_entry(container, entry))
            secret_id, _, _ = parse_value_from(entry["valueFrom"])
            mapping = Mapping("secret", container, secret_id, key, False)
        else:
            refuse_unless_writable(mapping)
    except Refused as exc:
        out(f"key={key} <not read>")
        out(f"REFUSED: {exc}")
        return 2
    current = read_value(_secret_string(clients, mapping.secret_id), mapping.json_key)
    out(f"plan: {key}={current} (requested {value})")
    if not execute:
        out("execute=false: nothing registered or written" if map_key
            else "execute=false: nothing written")
        return 0

    new_arn = ""
    if new_spec is not None:
        registered = clients.ecs.register_task_definition(**new_spec)["taskDefinition"]
        new_arn = registered["taskDefinitionArn"]
        out(f"registered: {new_arn.rsplit('/', 1)[-1]}")

    new_string = rewrite(_secret_string(clients, mapping.secret_id), mapping.json_key, value)
    clients.secrets.put_secret_value(SecretId=mapping.secret_id, SecretString=new_string)
    back = read_value(_secret_string(clients, mapping.secret_id), mapping.json_key)
    out(f"secret read-back: {key}={back}")
    if back != value:
        out(f"FAILED: read-back {back!r} != requested {value!r}; service not rolled")
        return 1

    since = now()
    roll = {"taskDefinition": new_arn} if new_arn else {}
    clients.ecs.update_service(cluster=cluster, service=service, forceNewDeployment=True, **roll)
    clients.ecs.get_waiter("services_stable").wait(
        cluster=cluster, services=[service], WaiterConfig={"Delay": 15, "MaxAttempts": 40})
    out("rollout: services-stable")

    td_after = _live_task_definition(clients, cluster, service)
    if new_arn:
        revision = new_arn.rsplit("/", 1)[-1]
        if td_after.get("taskDefinitionArn") != new_arn:
            out(f"FAILED: the service does not run the registered revision {revision}")
            return 1
        if find_mapping(td_after, key).json_key != key:
            out(f"FAILED: the live task definition does not map {key}")
            return 1
        out(f"live task definition maps {key}: {revision}")
    after = read_value(_secret_string(clients, mapping.secret_id), mapping.json_key)
    out(f"post-rollout read-back: {key}={after}")
    if after != value:
        out(f"FAILED: post-rollout value {after!r} != requested {value!r}")
        return 1

    pattern = proof_pattern(key, value)
    if pattern is None:
        out(f"proof: the app logs no startup line for {key}; read-back only")
        return 0
    group, streams = _new_task_streams(clients, cluster, service, td_after,
                                       mapping.container, since)
    if not streams:
        out("FAILED: no task started after the forced deployment")
        return 1
    line = _find_proof(clients, group, streams, pattern, since, log_attempts, sleep)
    if not line:
        out(f"FAILED: no new task logged {pattern!r}")
        return 1
    out(f"proof ({len(streams)} new task(s)): {line}")
    return 0


class AwsCli:
    """The AWS CLI behind the client methods `run` uses. The repository keeps
    no AWS SDK import (tests/test_ingest_no_archive.py), so the workflow's
    `aws` CLI does the calls and this class only shapes the JSON. stdout is
    parsed, never printed. A failed call raises with the CLI's stderr, which
    carries the AWS error text, not the secret."""

    def __init__(self, region: str, runner: Callable = subprocess.run):
        self.region, self.runner = region, runner

    def _call(self, *args: str, parse: bool = True, env: dict | None = None):
        cmd = ["aws", *args, "--region", self.region, "--output", "json"]
        proc = self.runner(cmd, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, **(env or {})})
        if proc.returncode != 0:
            raise RuntimeError(f"aws {args[0]} {args[1]} failed: {proc.stderr.strip()[:500]}")
        return json.loads(proc.stdout) if parse and proc.stdout.strip() else {}

    # ECS
    def describe_services(self, cluster, services):
        return self._call("ecs", "describe-services", "--cluster", cluster, "--services", *services)

    def describe_task_definition(self, taskDefinition):
        return self._call("ecs", "describe-task-definition", "--task-definition", taskDefinition)

    def update_service(self, cluster, service, forceNewDeployment, taskDefinition=None):
        flag = "--force-new-deployment" if forceNewDeployment else "--no-force-new-deployment"
        pin = ("--task-definition", taskDefinition) if taskDefinition else ()
        self._call("ecs", "update-service", "--cluster", cluster, "--service", service,
                   *pin, flag, parse=False)

    def register_task_definition(self, **spec):
        # Passed through a 0600 temp file, not argv, because the spec carries
        # the container environment. stdout is parsed, never printed.
        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                json.dump(spec, fh, ensure_ascii=False)
            return self._call("ecs", "register-task-definition", "--cli-input-json",
                              f"file://{path}", env={"AWS_CLI_FILE_ENCODING": "UTF-8"})
        finally:
            os.unlink(path)

    def get_waiter(self, name):
        cli = self

        class _Wait:
            def wait(self, cluster, services, WaiterConfig=None):
                cli._call("ecs", "wait", name.replace("_", "-"), "--cluster", cluster,
                          "--services", *services, parse=False)
        return _Wait()

    def list_tasks(self, cluster, serviceName, desiredStatus):
        return self._call("ecs", "list-tasks", "--cluster", cluster, "--service-name",
                          serviceName, "--desired-status", desiredStatus)

    def describe_tasks(self, cluster, tasks):
        return self._call("ecs", "describe-tasks", "--cluster", cluster, "--tasks", *tasks)

    # Secrets Manager
    def get_secret_value(self, SecretId):
        return self._call("secretsmanager", "get-secret-value", "--secret-id", SecretId)

    def put_secret_value(self, SecretId, SecretString):
        # Through a 0600 temp file, not argv. AWS_CLI_FILE_ENCODING makes the
        # CLI read it as UTF-8; the file is written without a BOM.
        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(SecretString)
            self._call("secretsmanager", "put-secret-value", "--secret-id", SecretId,
                       "--secret-string", f"file://{path}",
                       env={"AWS_CLI_FILE_ENCODING": "UTF-8"})
        finally:
            os.unlink(path)

    # CloudWatch Logs
    def filter_log_events(self, logGroupName, logStreamNames, filterPattern, startTime):
        return self._call("logs", "filter-log-events", "--log-group-name", logGroupName,
                          "--log-stream-names", *logStreamNames, "--filter-pattern",
                          filterPattern, "--start-time", str(startTime))


def _cli_clients(region: str) -> Callable[[], Clients]:
    def make() -> Clients:
        cli = AwsCli(region)
        return Clients(ecs=cli, secrets=cli, logs=cli)
    return make


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--execute", default="false")
    ap.add_argument("--map", default="false",
                    help="true = add the key's secrets entry to a copy of the live task definition")
    ap.add_argument("--cluster", default="cerebrum")
    ap.add_argument("--service", default="the-fork")
    ap.add_argument("--region", default="us-west-2")
    args = ap.parse_args(argv)
    execute = str(args.execute).strip().lower() == "true"
    map_key = str(args.map).strip().lower() == "true"
    return run(args.key, args.value, execute, _cli_clients(args.region),
               args.cluster, args.service, map_key=map_key)


if __name__ == "__main__":
    sys.exit(main())
