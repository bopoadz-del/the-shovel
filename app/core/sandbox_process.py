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

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.subprocess_env import scrubbed_env

#: Megabytes one run may hold.
MEMORY_MB = 512
#: Runs at once; a call past this waits ``BUSY_WAIT_S`` and is then refused.
#: One: the service rests near 1,100 MB of its 2,048 MB, and two runs at their
#: cap would leave it nothing for its own work.
AT_ONCE = 1
BUSY_WAIT_S = 5.0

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


def run_in_process(code: str, values: Dict[str, Any], time_limit_s: float,
                   memory_mb: int = MEMORY_MB) -> Dict[str, Any]:
    """One run of ``code`` with ``values`` as its variables, in a child
    process. Always returns ``{success, result, stdout, error, error_type}``;
    the child is gone when this returns."""
    try:
        json.dumps(values)
    except (TypeError, ValueError) as exc:
        return _stopped(f"values must be plain data (numbers, text, lists, objects): {exc}", "TypeError")
    if not _slots.acquire(timeout=BUSY_WAIT_S):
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


def _run(request: str, folder: str, time_limit_s: float, memory_mb: int) -> Dict[str, Any]:
    """Start the child in ``folder``, hand it ``request`` and read its reply."""
    job = None
    try:
        env = scrubbed_env()
        # The child's code is the app's; the folder it starts in is empty.
        env["PYTHONPATH"] = _ROOT
        # one thread per numeric library: a run is small, and thread pools
        # reserve memory the cap would count
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = "1"
        process = subprocess.Popen(
            [sys.executable, "-m", "app.core.sandbox_child"], cwd=folder, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if os.name == "nt":
            job = _cap_on_windows(process, memory_mb)
            if job is None:
                process.kill()
                process.wait()
                return _stopped("the sandbox could not put its memory limit on the run, so it "
                                "did not run it", "SandboxUnavailable")
        try:
            out, _ = process.communicate(request.encode("utf-8"), timeout=time_limit_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return _stopped(f"stopped after {time_limit_s} s: the code did not finish", "TimeoutError")
        try:
            reply = json.loads(out.decode("utf-8"))
        except ValueError:
            return _stopped(f"the run was stopped by the system (exit code {process.returncode}); "
                            f"the usual cause is passing the memory limit of {memory_mb} MB",
                            "MemoryError", process.returncode)
        if not isinstance(reply, dict) or "success" not in reply:
            return _stopped("the run gave no readable reply", "RuntimeError", process.returncode)
        if process.returncode != 0 and reply["success"]:
            return _stopped(f"the run ended with exit code {process.returncode}, so its result "
                            "is not used", "RuntimeError", process.returncode)
        return {**reply, "exit_code": process.returncode}
    finally:
        _close_job(job)
