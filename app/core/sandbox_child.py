"""The child side of the sandbox process: run one piece of jailed code and exit.

Started by ``app.core.sandbox_process.run_in_process`` as a separate Python
process. It reads one JSON request on standard input, puts hard limits on
itself where the operating system gives them (memory and processor time),
runs the code in the RestrictedPython jail of ``app.core.sandbox``, writes one
JSON reply on standard output and exits. The parent kills it when its time is
up, so nothing here can outlive the call or take memory from the server.
"""
from __future__ import annotations

import json
import sys
from typing import Any

#: Characters of printed output and of a text result sent back; the rest is
#: counted and left out.
OUTPUT_CHARS = 6000
#: Characters of the whole reply; a result past this is refused, not sent.
REPLY_CHARS = 200_000


def _limit_self(memory_mb: int, cpu_s: int) -> None:
    """Hard caps on this process where the system has them (POSIX). On
    Windows the parent holds the process in a job object with the same cap."""
    try:
        import resource
    except ImportError:
        return
    size = int(memory_mb) * 1024 * 1024
    for name, value in (("RLIMIT_DATA", size), ("RLIMIT_AS", 4 * size), ("RLIMIT_CPU", int(cpu_s))):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        hard = resource.getrlimit(limit)[1]
        cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(limit, (cap, cap))


def plain(value: Any) -> Any:
    """``value`` as JSON can carry it: unchanged when it already can, else
    its parts made plain, else its text (a date, a decimal, a numpy number)."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return str(value)


def _cut(text: str) -> tuple[str, int]:
    return (text, 0) if len(text) <= OUTPUT_CHARS else (text[:OUTPUT_CHARS], len(text) - OUTPUT_CHARS)


def main() -> None:
    request = json.loads(sys.stdin.read())
    _limit_self(request["memory_mb"], request["cpu_s"])
    from app.core.sandbox import run_sandboxed

    try:
        ran = run_sandboxed(request["code"], state=request.get("values") or {})
        error = ran.error
        if ran.error_type == "MemoryError":
            error = f"the code passed the memory limit of {request['memory_mb']} MB"
        reply = {"success": ran.success, "error": error, "error_type": ran.error_type}
        printed, printed_cut = _cut(ran.stdout or "")
        reply["stdout"], reply["stdout_cut_chars"] = printed, printed_cut
        value = plain(ran.result) if ran.success else None
        if isinstance(value, str):
            value, reply["result_cut_chars"] = _cut(value)
        reply["result"] = value
        text = json.dumps(reply)
        if len(text) > REPLY_CHARS:
            text = json.dumps({"success": False, "error_type": "ResultTooLarge", "stdout": printed,
                               "error": f"the result is {len(text):,} characters, past the "
                                        f"{REPLY_CHARS:,} a run may return: return a summary, "
                                        "totals or the rows that matter"})
    except MemoryError:
        text = json.dumps({"success": False, "error_type": "MemoryError", "stdout": "",
                           "error": f"the code passed the memory limit of {request['memory_mb']} MB"})
    sys.stdout.write(text)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
