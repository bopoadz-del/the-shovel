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
then takes two locks, for good. Landlock refuses it the contents of every file
outside its own empty folder except the Python libraries it reads. A
system-call filter (seccomp) lets it make only the calls that working a sum
needs, and refuses every other: no socket, no signal, no hold on another
process, no new process or thread, no change to a file's mode or owner. The
filter is the same on every kernel, so a server whose Landlock knows files
only (version 2, the live one on 24 Dec 2026) is held as tightly as a newer
one. A child that cannot be locked in does not run the code: it says why and
exits with ``REFUSED_EXIT``.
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
#: What the child exits with when it could not be locked in and ran nothing.
REFUSED_EXIT = 3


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

    _end_me_first()
    size = int(memory_mb) * 1024 * 1024
    for name, value in (("RLIMIT_DATA", size), ("RLIMIT_AS", 4 * size), ("RLIMIT_CPU", int(cpu_s))):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        hard = resource.getrlimit(limit)[1]
        cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(limit, (cap, cap))


# -- Landlock (Linux): the kernel's own refusal of files ------------------------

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
#: The oldest Landlock that keeps the run off files. What version 2 does not
#: know, emptying a file, the filter below refuses.
_LEAST_ABI = 2

# -- seccomp (Linux): the few system calls a run may make, x86-64 numbers ------

_SYS_SECCOMP, _SET_FILTER, _EVERY_THREAD = 317, 1, 1
_ARCH_X86_64 = 0xC000003E
_ALLOW, _NOT_PERMITTED, _END = 0x7FFF0000, 0x00050001, 0x80000000
_ALLOWED_CALLS = {
    # files already open, and those Landlock lets it open
    "read": 0, "write": 1, "close": 3, "stat": 4, "fstat": 5, "lstat": 6, "poll": 7, "lseek": 8,
    "pread64": 17, "pwrite64": 18, "readv": 19, "writev": 20, "access": 21, "ftruncate": 77,
    "getdents": 78, "getcwd": 79, "rename": 82, "mkdir": 83, "rmdir": 84, "unlink": 87, "readlink": 89,
    "getdents64": 217, "newfstatat": 262, "unlinkat": 263, "readlinkat": 267, "faccessat": 269,
    "statx": 332, "faccessat2": 439,
    # its own memory
    "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "mremap": 25, "madvise": 28,
    # its own running: signals it handles, waiting, the clock, chance, its end
    "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15, "sigaltstack": 131, "sched_yield": 24,
    "nanosleep": 35, "futex": 202, "set_robust_list": 273, "restart_syscall": 219, "clock_nanosleep": 230,
    "gettimeofday": 96, "time": 201, "clock_gettime": 228, "clock_getres": 229, "getrandom": 318,
    "membarrier": 324, "rseq": 334, "exit": 60, "exit_group": 231,
    # facts about itself and the machine
    "getpid": 39, "uname": 63, "getrlimit": 97, "getrusage": 98, "sysinfo": 99, "times": 100, "getuid": 102,
    "getgid": 104, "geteuid": 107, "getegid": 108, "getppid": 110, "gettid": 186, "sched_getaffinity": 204,
    "getcpu": 309,
}
#: Calls allowed for some values of one argument only: number -> (which
#: argument, the values). ``fcntl``: read or set close-on-exec, read the mode,
#: copy a descriptor; ``ioctl``: is it a terminal, close-on-exec;
#: ``prlimit64``: this process (0), no other.
_ALLOWED_VALUES = {72: (1, (1, 2, 3, 1030)), 16: (1, (0x5401, 0x5450, 0x5451)), 302: (0, (0,))}
#: ``open`` and ``openat``: which argument holds the flags. Refused: access
#: mode 3 (Landlock asks no right for it), and emptying (0x200) a file opened
#: to be read.
_OPENS = {2: 1, 257: 2}
_OPEN_BITS, _REFUSED_OPENS = 0x203, (0x003, 0x203, 0x200)


class JailError(RuntimeError):
    """The kernel could not lock the child in; the code is not run."""


def _landlock_abi(libc: Any) -> int:
    abi = libc.syscall(_SYS_CREATE_RULESET, None, 0, 1)   # LANDLOCK_CREATE_RULESET_VERSION
    return int(abi) if abi > 0 else 0


def _call_filter() -> bytes:
    """The filter as the kernel reads it: end a process of another
    architecture, allow the calls named above, refuse every other one (the
    32-bit numbering and calls newer than this list among them)."""
    import struct

    load, both, equal, answer = 0x20, 0x54, 0x15, 0x06

    def when(value: int, *then: tuple) -> list:
        """``then`` runs when the value held is ``value``, else it is stepped over."""
        return [(equal, 0, len(then), value), *then]

    def argument(which: int) -> tuple:
        return (load, 0, 0, 16 + 8 * which)

    allow, refuse = (answer, 0, 0, _ALLOW), (answer, 0, 0, _NOT_PERMITTED)
    steps = [(load, 0, 0, 4), (equal, 1, 0, _ARCH_X86_64), (answer, 0, 0, _END), (load, 0, 0, 0)]
    for call in _ALLOWED_CALLS.values():
        steps += when(call, allow)
    for call, (which, values) in _ALLOWED_VALUES.items():
        checks = [step for value in values for step in when(value, allow)]
        steps += when(call, argument(which), *checks, refuse)
    for call, which in _OPENS.items():
        checks = [step for bits in _REFUSED_OPENS for step in when(bits, refuse)]
        steps += when(call, argument(which), (both, 0, 0, _OPEN_BITS), *checks, allow)
    return b"".join(struct.pack("=HBBI", *step) for step in [*steps, refuse])


def _refuse_calls(libc: Any) -> None:
    """Put the call filter on this process, every thread of it. Raises
    :class:`JailError` where it does not go on whole."""
    import ctypes
    import platform

    if platform.machine() != "x86_64":
        raise JailError(f"no system-call lock is written for this processor ({platform.machine()})")
    raw = _call_filter()
    steps = ctypes.create_string_buffer(raw, len(raw))

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_void_p)]

    program = Program(len(raw) // 8, ctypes.addressof(steps))
    if libc.syscall(_SYS_SECCOMP, _SET_FILTER, _EVERY_THREAD, ctypes.byref(program)) != 0:
        raise JailError(f"the kernel refused the sandbox's system-call lock "
                        f"({os.strerror(ctypes.get_errno())})")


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
    """Lock this process in: read and write in ``folder`` only, read the
    Python libraries (Landlock, for this thread and what it starts); only the
    calls a sum needs (seccomp, for every thread). Raises :class:`JailError`
    when the kernel cannot do all of it."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = _landlock_abi(libc)
    if abi < _LEAST_ABI:
        raise JailError(f"the kernel cannot keep the run off files "
                        f"(Landlock ABI {abi}, {_LEAST_ABI} or later needed)")
    fs = _FS_BY_ABI.get(abi, _FS_BY_ABI[5])
    fields = [("fs", ctypes.c_uint64)]
    values = [fs]
    if abi >= 4:
        fields.append(("net", ctypes.c_uint64))
        values.append(_NET_TCP)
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
    _refuse_calls(libc)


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
    try:
        _limit_self(request["memory_mb"], request["cpu_s"])
        if sys.platform.startswith("linux"):
            preload()
            no_text_as_code()
            _jail_self(request["folder"], request["app_root"])
    except Exception as exc:  # noqa: BLE001 - whatever stopped the locking, the code is not run and the reason is told
        sys.stdout.write(json.dumps({"success": False, "error_type": "SandboxUnavailable",
                                     "stdout": "", "result": None,
                                     "error": f"the sandbox did not run the code: {exc}"}))
        sys.stdout.flush()
        sys.exit(REFUSED_EXIT)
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
    except (SystemExit, KeyboardInterrupt, GeneratorExit) as exc:  # the code's own, not an end of this child
        text = json.dumps({"success": False, "error_type": type(exc).__name__, "stdout": "",
                           "error": f"the code raised {type(exc).__name__} and gave no result; "
                                    "bind the answer to result instead"})
    except MemoryError:
        text = json.dumps({"success": False, "error_type": "MemoryError", "stdout": "",
                           "error": f"the code passed the memory limit of {request['memory_mb']} MB"})
    sys.stdout.write(text)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
