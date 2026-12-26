"""Run jailed code in its own process, with a hard kill and a memory cap.

``app.core.sandbox.run_sandboxed`` jails what code may do (no file, no
network, a module whitelist) but runs it inside the caller's process: a loop
that never ends keeps a thread spinning in the server for good, and a huge
table takes the server's memory. This module runs the same jail in a child
process instead:

* the child is killed, not abandoned, when its time is up;
* its memory is capped by the operating system (a resource limit the child
  sets on itself on POSIX; a job object the parent puts it in on Windows);
* its environment carries no secret (``scrubbed_env``);
* it starts in an empty folder of its own, removed after the run, and on
  Linux the kernel keeps it to that folder and off the network
  (``app.core.sandbox_child``);
* one runs at a time, so a burst of calls cannot crowd the server, and when
  the machine is out of memory the child is the process the kernel ends.

The reply is the child's JSON, or the reason it was stopped.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.sandbox_child import REPLY_CHARS
from app.core.subprocess_env import scrubbed_env

#: Megabytes one run may hold.
MEMORY_MB = 512
#: Runs at once; a call past this waits ``BUSY_WAIT_S`` and is then refused.
#: One: the service rests near 1,100 MB of its 2,048 MB, and two runs at their
#: cap would leave it nothing for its own work.
AT_ONCE = 1
BUSY_WAIT_S = 5.0
#: Bytes of a reply read back: the child's own limit, with room for what stands
#: around it. A run that writes more is ended there: the server never holds it.
REPLY_BYTES = REPLY_CHARS + 50_000

_slots = threading.BoundedSemaphore(AT_ONCE)
_ROOT = str(Path(__file__).resolve().parent.parent.parent)


def _stopped(error: str, error_type: str, exit_code: Optional[int] = None) -> Dict[str, Any]:
    return {"success": False, "error": error, "error_type": error_type, "stdout": "", "result": None,
            "exit_code": exit_code}


def _cap_on_windows(process: subprocess.Popen, memory_mb: int) -> Optional[int]:
    """Hold ``process`` in a job object that caps its memory and dies with
    its handle. Returns the job handle (kept open by the caller for the run),
    or ``None`` where the system call is refused."""
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Io(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", _Io),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _Extended()
    # process memory limit | kill every process in the job when its handle closes
    info.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00002000
    info.ProcessMemoryLimit = int(memory_mb) * 1024 * 1024
    ok = kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
        and kernel.AssignProcessToJobObject(job, wintypes.HANDLE(int(process._handle)))
    if not ok:
        kernel.CloseHandle(job)
        return None
    return job


def _close_job(job: Optional[int]) -> None:
    if job:
        import ctypes
        from ctypes import wintypes

        close = ctypes.WinDLL("kernel32").CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close(job)


def values_refusal(values: Dict[str, Any]) -> Optional[str]:
    """Why ``values`` cannot be handed to a run, or ``None``: they travel to
    the child as JSON."""
    try:
        json.dumps(values)
    except (TypeError, ValueError) as exc:
        return f"values must be plain data (numbers, text, lists, objects): {exc}"
    return None


def run_in_process(code: str, values: Dict[str, Any], time_limit_s: float,
                   memory_mb: int = MEMORY_MB, wait_s: Optional[float] = None) -> Dict[str, Any]:
    """One run of ``code`` with ``values`` as its variables, in a child
    process, started within ``wait_s`` (``BUSY_WAIT_S`` when not given) or
    refused as busy. Always returns ``{success, result, stdout, error,
    error_type}``; the child is gone when this returns."""
    refusal = values_refusal(values)
    if refusal:
        return _stopped(refusal, "TypeError")
    if not _slots.acquire(timeout=BUSY_WAIT_S if wait_s is None else wait_s):
        return _stopped("the sandbox is busy with other runs; call again", "Busy")
    try:
        # An empty folder of its own: a relative path finds nothing of the app.
        with tempfile.TemporaryDirectory(prefix="run_code_") as folder:
            request = json.dumps({"code": code, "values": values, "memory_mb": memory_mb,
                                  "cpu_s": int(time_limit_s) + 2, "folder": folder,
                                  "app_root": _ROOT})
            return _run(request, folder, time_limit_s, memory_mb)
    finally:
        _slots.release()


def child_env() -> Dict[str, str]:
    """The child's environment: no secret, the app's code to import (the
    folder it starts in is empty), and one thread per numeric library, since a
    run is small and thread pools reserve memory the cap would count."""
    one = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    return {**scrubbed_env(), "PYTHONPATH": _ROOT, **one}


def _exchange(process: subprocess.Popen, request: bytes) -> bytes:
    """Hand the child its request and read what it says, up to one byte past
    the limit."""
    with contextlib.suppress(OSError):      # a child that ended first: what it said is read below
        process.stdin.write(request)
        process.stdin.close()
    return process.stdout.read(REPLY_BYTES + 1)


def _end(process: subprocess.Popen, reader: threading.Thread) -> int:
    """End the child if it has not ended, see its output closed, and give its
    exit code. Nothing of it is left when this returns."""
    if process.poll() is None:
        process.kill()
    reader.join()
    while process.stdout.read(65536):
        continue
    process.stdout.close()
    return process.wait()


def _run(request: str, folder: str, time_limit_s: float, memory_mb: int) -> Dict[str, Any]:
    """Start the child in ``folder``, hand it ``request`` and read its reply."""
    job = None
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "app.core.sandbox_child"], cwd=folder, env=child_env(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if os.name == "nt":
            job = _cap_on_windows(process, memory_mb)
            if job is None:
                process.kill()
                process.wait()
                return _stopped("the sandbox could not put its memory limit on the run, so it "
                                "did not run it", "SandboxUnavailable")
        stop_at, said = time.monotonic() + time_limit_s, []
        reader = threading.Thread(target=lambda: said.append(_exchange(process, request.encode("utf-8"))),
                                  name="sandbox-reply", daemon=True)
        reader.start()
        reader.join(time_limit_s)
        late, too_long = not said, bool(said) and len(said[0]) > REPLY_BYTES
        if not late and not too_long:       # it has closed its output: its end is still to come
            try:
                process.wait(timeout=max(0.1, stop_at - time.monotonic()))
            except subprocess.TimeoutExpired:
                late = True
        ended = _end(process, reader)
        if late:
            return _stopped(f"stopped after {time_limit_s} s: the code did not finish", "TimeoutError", ended)
        if too_long:
            return _stopped(f"the run wrote more than the {REPLY_CHARS:,} characters it may return: return "
                            "a summary, totals or the rows that matter", "ResultTooLarge", ended)
        out = said[0]
        try:
            reply = json.loads(out.decode("utf-8"))
        except (ValueError, RecursionError):
            if ended == 1:      # Python's own end on a fault, before the child could say anything
                return _stopped("the sandbox itself failed, so the code was not run (exit code 1)",
                                "SandboxUnavailable", ended)
            return _stopped(f"the run was stopped by the system (exit code {ended}); "
                            f"the usual cause is passing the memory limit of {memory_mb} MB",
                            "MemoryError", ended)
        if not isinstance(reply, dict) or "success" not in reply:
            return _stopped("the run gave no readable reply", "RuntimeError", ended)
        if ended != 0 and reply["success"]:
            return _stopped(f"the run ended with exit code {ended}, so its result is not used",
                            "RuntimeError", ended)
        return {**reply, "exit_code": ended}
    finally:
        _close_job(job)
