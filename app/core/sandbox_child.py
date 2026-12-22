"""The child side of the sandbox process: run one piece of jailed code and exit.

Started by ``app.core.sandbox_process.run_in_process`` as a separate Python
process. It reads one JSON request on standard input, puts hard limits on
itself where the operating system gives them (memory and processor time),
locks itself in on Linux (:func:`_jail_self`), runs the code in the
RestrictedPython jail of ``app.core.sandbox``, writes one JSON reply on
standard output and exits. The parent kills it when its time is up, so
nothing here can outlive the call or take memory from the server.

On Linux the first line of defence is the operating system, not the name
list: before any code runs, the child loads every module the jail allows and
then asks the kernel (Landlock) to refuse it every file outside its own empty
folder except the Python libraries it reads, every TCP connection, signals to
other processes and abstract sockets, for good. A child the kernel cannot
lock in does not run the code.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

#: Characters of printed output and of a text result sent back; the rest is
#: counted and left out.
OUTPUT_CHARS = 6000
#: Characters of the whole reply; a result past this is refused, not sent.
REPLY_CHARS = 200_000


def _end_me_first(score_file: str = "/proc/self/oom_score_adj") -> None:
    """Ask the kernel to end this process, never the web service that started
    it, when the machine runs out of memory. Linux only: a system without the
    file has no such choice, and the memory cap still holds."""
    if not os.path.exists(score_file):
        return
    with open(score_file, "w", encoding="ascii") as handle:
        handle.write("1000")


def _limit_self(memory_mb: int, cpu_s: int) -> None:
    """Hard caps on this process where the system has them (POSIX). On
    Windows the parent holds the process in a job object with the same cap."""
    if os.name == "nt":
        return
    import resource

    size = int(memory_mb) * 1024 * 1024
    for name, value in (("RLIMIT_DATA", size), ("RLIMIT_AS", 4 * size), ("RLIMIT_CPU", int(cpu_s))):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        hard = resource.getrlimit(limit)[1]
        cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(limit, (cap, cap))


# -- Landlock (Linux): the kernel's own refusal of files and network -----------

_SYS_CREATE_RULESET, _SYS_ADD_RULE, _SYS_RESTRICT_SELF = 444, 445, 446
_PR_SET_NO_NEW_PRIVS = 38
_RULE_PATH_BENEATH = 1
_READ_FILE, _READ_DIR = 1 << 2, 1 << 3
#: Filesystem rights each Landlock ABI version knows (all of them handled, so
#: none is left open by being unnamed).
_FS_BY_ABI = {1: (1 << 13) - 1, 2: (1 << 14) - 1, 3: (1 << 15) - 1, 4: (1 << 15) - 1,
              5: (1 << 16) - 1}
_NET_TCP = (1 << 0) | (1 << 1)          # bind and connect
_SCOPED = (1 << 0) | (1 << 1)           # abstract unix sockets and signals


class JailError(RuntimeError):
    """The kernel could not lock the child in; the code is not run."""


def _landlock_abi(libc: Any) -> int:
    abi = libc.syscall(_SYS_CREATE_RULESET, None, 0, 1)   # LANDLOCK_CREATE_RULESET_VERSION
    return int(abi) if abi > 0 else 0


def _read_only_trees(app_root: str) -> list:
    """The folders the child may still read: each directory on its import
    path, the Python libraries, except the app's own root and any folder that
    holds it (the root keeps the settings and the data)."""
    import sys

    root = os.path.realpath(app_root)
    out = []
    for entry in sys.path:
        path = os.path.realpath(entry or os.getcwd())
        if not os.path.isdir(path) or path == root:
            continue
        if root.startswith(path.rstrip(os.sep) + os.sep):
            continue
        if path not in out:
            out.append(path)
    return out


def preload() -> None:
    """Import every module the jail allows, while files are still readable:
    after the lock a module not yet loaded may not be found."""
    import importlib

    from app.core import sandbox

    names = sorted(sandbox.ALLOWED_MODULES) + [
        f"{root}.{sub}" for root, subs in sorted(sandbox.ALLOWED_SUBPACKAGES.items()) for sub in sorted(subs)]
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            continue


def no_text_as_code() -> None:
    """Take away the two ways sympy runs a text as plain Python: a string it
    parses (``sympify``, ``parse_expr``, ``S("...")`` and every function that
    sympifies a text) ends in ``eval`` inside ``sympy.parsing.sympy_parser``,
    and ``lambdify`` (and what calls it, such as ``nsolve``) writes source and
    runs it with ``exec``. Inside the child both refuse."""
    import importlib

    def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("the sandbox runs no text as code: build the expression from "
                         "symbols and numbers, not from a string")

    for module, names in (("sympy.parsing.sympy_parser", ("eval",)),
                          ("sympy.utilities.lambdify", ("eval", "exec"))):
        try:
            loaded = importlib.import_module(module)
        except ImportError:
            continue
        for name in names:
            setattr(loaded, name, refused)


def _jail_self(folder: str, app_root: str) -> None:
    """Lock this process in with Landlock: read and write in ``folder`` only,
    read the Python libraries, no TCP, no signal or abstract socket outside.
    Raises :class:`JailError` when the kernel cannot do all of it."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = _landlock_abi(libc)
    if abi < 4:
        raise JailError(f"the kernel cannot keep the run off files and the network "
                        f"(Landlock ABI {abi}, 4 or later needed)")
    fs = _FS_BY_ABI.get(abi, _FS_BY_ABI[5])
    fields = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64)]
    values = [fs, _NET_TCP]
    if abi >= 6:
        fields.append(("scoped", ctypes.c_uint64))
        values.append(_SCOPED)
    attr = type("RulesetAttr", (ctypes.Structure,), {"_fields_": fields})(*values)

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    ruleset = libc.syscall(_SYS_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise JailError(f"the kernel refused the sandbox's rules ({os.strerror(ctypes.get_errno())})")
    try:
        grants = [(path, _READ_FILE | _READ_DIR) for path in _read_only_trees(app_root)]
        grants.append((folder, fs))
        for path, allowed in grants:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathBeneath(allowed & fs, fd)
                if libc.syscall(_SYS_ADD_RULE, int(ruleset), _RULE_PATH_BENEATH, ctypes.byref(rule), 0) < 0:
                    raise JailError(f"the kernel refused a sandbox rule "
                                    f"({os.strerror(ctypes.get_errno())})")
            finally:
                os.close(fd)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise JailError("the sandbox could not drop the right to gain privileges")
        if libc.syscall(_SYS_RESTRICT_SELF, int(ruleset), 0) < 0:
            raise JailError(f"the kernel did not lock the run in ({os.strerror(ctypes.get_errno())})")
    finally:
        os.close(int(ruleset))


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
    _end_me_first()
    _limit_self(request["memory_mb"], request["cpu_s"])
    if sys.platform.startswith("linux"):
        preload()
        no_text_as_code()
        try:
            _jail_self(request["folder"], request["app_root"])
        except (JailError, OSError, KeyError) as exc:
            sys.stdout.write(json.dumps({"success": False, "error_type": "SandboxUnavailable",
                                         "stdout": "", "result": None,
                                         "error": f"the sandbox did not run the code: {exc}"}))
            sys.stdout.flush()
            return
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
