"""The sandbox as a tool the model calls (``run_code``).

The model's own code and values go in; what the code bound to ``result`` and
what it printed come out, or the code's own error. The tool adds no figure,
opens no file, and says every time that the working is not a checked
calculator's.
"""
import asyncio

import pytest

from app.agents.base import code_runner as cr
from app.agents.core import tool_registry as tr


def _run(args):
    call = tr.ToolCall(agent=None, name=cr.NAME, args=args)
    return asyncio.new_event_loop().run_until_complete(cr.handle_run_code(call))


def test_the_model_is_not_offered_the_sandbox_yet():
    """The model's input stays as on main: the tool is registered but not on
    the driver path, so neither its schema nor a catalogue entry nor a pack
    line reaches the model. The fleet manager offers it in a data-only change."""
    from pathlib import Path

    from app.agents.driver import catalogue

    assert cr.NAME in tr._TOOLS and cr.NAME not in tr.driver_tools()
    assert tr.driver_refusal(cr.NAME)
    assert f"tool:{cr.NAME}" not in {e["id"] for e in catalogue.entries()}
    packs = Path(__file__).resolve().parents[1] / "catalogue_packs"
    assert all(f"tool:{cr.NAME}" not in p.read_text(encoding="utf-8") for p in packs.glob("*.json"))


@pytest.mark.parametrize("rows, total", [
    ([{"qty": 12, "rate": 3.5}, {"qty": 4, "rate": 10}], 82.0),
    ([{"qty": 7, "rate": 2}, {"qty": 1, "rate": 0.25}, {"qty": 3, "rate": 100}], 314.25),
])
def test_a_sum_over_given_rows_is_the_codes_own_sum(rows, total):
    out = _run({"code": "result = sum(r['qty'] * r['rate'] for r in rows)", "values": {"rows": rows}})
    assert out["ok"] is True
    assert out["result"]["result"] == total
    assert "not a checked calculator" in out["result"]["note"]
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == [("result", total)]


@pytest.mark.parametrize("start, days, day, weekday", [
    ((2027, 1, 4), 45, "2027-02-18", "Thursday"),
    ((2026, 2, 27), 3, "2026-03-02", "Monday"),
])
def test_a_date_is_worked_and_what_is_printed_comes_back(start, days, day, weekday):
    out = _run({"code": ("import datetime\n"
                         "d = datetime.date(y, m, dd) + datetime.timedelta(days=n)\n"
                         "print(d.strftime('%A'))\n"
                         "result = d.isoformat()"),
                "values": {"y": start[0], "m": start[1], "dd": start[2], "n": days}})
    assert out["result"]["result"] == day
    assert out["result"]["printed"].strip() == weekday
    assert cr.code_statement(out) == []      # a date states no figure


def test_an_object_of_numbers_states_each_by_its_own_key():
    out = _run({"code": "result = {'total': a + b, 'share': a / (a + b)}", "values": {"a": 30, "b": 90}})
    assert out["result"]["result"] == {"total": 120, "share": 0.25}
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == [("total", 120.0), ("share", 0.25)]


@pytest.mark.parametrize("code, error_type, said", [
    ("x = 1 / 0", "ZeroDivisionError", "division by zero"),
    ("result = total_cost * 2", "NameError", "total_cost"),
    ("import os\nresult = os.getcwd()", "ImportError", "blocked by the sandbox"),
    ("result = open('notes.txt').read()", "NameError", "open"),
])
def test_the_codes_own_error_comes_back_and_nothing_is_stated(code, error_type, said):
    out = _run({"code": code})
    assert out["ok"] is False
    assert out["result"]["error_type"] == error_type and said in out["result"]["error"]
    assert cr.code_statement(out) == []


@pytest.mark.parametrize("args, said", [
    ({"code": "y = 5"}, "assigned nothing to result"),
    ({"code": ""}, "provide code"),
    ({}, "provide code"),
    ({"code": "result = 1", "values": [1, 2]}, "values is an object"),
    ({"code": "result = 1", "values": {"unit rate": 4}}, "unit rate"),
])
def test_a_call_the_tool_cannot_run_says_which_input(args, said):
    out = _run(args)
    assert out["ok"] is False and said in out["result"]["error"]


def test_a_run_that_does_not_end_is_stopped(monkeypatch):
    monkeypatch.setattr(cr, "TIME_LIMIT_S", 1)
    out = _run({"code": "while True:\n    pass"})
    assert out["ok"] is False and out["result"]["error_type"] == "TimeoutError"


@pytest.mark.parametrize("length", [cr.OUTPUT_CHARS + 500, cr.OUTPUT_CHARS + 1])
def test_long_printed_output_is_cut_and_says_by_how_much(length):
    out = _run({"code": "print('x' * n)\nresult = n", "values": {"n": length}})
    assert len(out["result"]["printed"]) == cr.OUTPUT_CHARS
    assert out["result"]["printed_cut_chars"] == length + 1 - cr.OUTPUT_CHARS   # the newline print adds


def test_a_value_json_cannot_carry_comes_back_as_its_text():
    out = _run({"code": "import decimal\nresult = [decimal.Decimal('1.10') + decimal.Decimal('2.20')]"})
    assert out["result"]["result"] == ["3.30"]


def run(code, values=None):
    return _run({"code": code} if values is None else {"code": code, "values": values})


@pytest.mark.parametrize("code, error_type, said", [
    ("while True:\n    pass", "TimeoutError", "did not finish"),
    ("x = []\nwhile True:\n    x.append('a' * 10_000_000)", "MemoryError", "memory limit"),
])
def test_a_run_that_would_hold_the_server_is_killed_and_leaves_no_process(monkeypatch, code, error_type, said):
    import subprocess
    from app.core import sandbox_process
    monkeypatch.setattr(cr, "TIME_LIMIT_S", 8 if error_type == "MemoryError" else 2)
    started = []
    real = subprocess.Popen

    def spy(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(sandbox_process.subprocess, "Popen", spy)
    out = run(code)
    assert out["ok"] is False
    assert out["result"]["error_type"] == error_type and said in out["result"]["error"]
    # the run's process has ended: nothing is left running in or beside the server
    assert len(started) == 1 and started[0].poll() is not None


@pytest.mark.parametrize("name", ["SECRET_KEY", "DATABASE_URL"])
def test_the_run_has_no_secret_in_its_environment(monkeypatch, name):
    import subprocess
    from app.core import sandbox_process
    monkeypatch.setenv(name, "kept-in-the-server")
    seen = {}
    real = subprocess.Popen

    def spy(*args, **kwargs):
        seen["env"] = kwargs.get("env")
        return real(*args, **kwargs)

    monkeypatch.setattr(sandbox_process.subprocess, "Popen", spy)
    out = run("result = 2 + 2")
    assert out["ok"] is True and out["result"]["result"] == 4
    assert seen["env"] is not None and name not in seen["env"]


@pytest.mark.parametrize("rows", [100_000, 60_000])
def test_a_result_too_large_to_return_is_refused_with_its_size(rows):
    out = run(f"result = list(range({rows}))")
    assert out["ok"] is False and out["result"]["error_type"] == "ResultTooLarge"
    assert "return a summary" in out["result"]["error"]
    small = run("result = sum(range(n))", values={"n": rows})
    assert small["ok"] is True and small["result"]["result"] == rows * (rows - 1) // 2


def test_more_runs_than_the_limit_are_refused_not_queued_without_end(monkeypatch):
    from app.core import sandbox_process
    monkeypatch.setattr(sandbox_process, "BUSY_WAIT_S", 0.2)
    held = [sandbox_process._slots.acquire(timeout=1) for _ in range(sandbox_process.AT_ONCE)]
    try:
        out = run("result = 1")
    finally:
        for got in held:
            if got:
                sandbox_process._slots.release()
    assert out["ok"] is False and out["result"]["error_type"] == "Busy"
    assert run("result = 1")["ok"] is True


# -- the jail holds on Linux: the kernel first, the name list second ------------

_LINUX = pytest.mark.skipif(not __import__("sys").platform.startswith("linux"),
                            reason="the kernel's lock (Landlock) is Linux's")


def _plain_child(script: str) -> dict:
    """Run ``script`` as plain Python (no RestrictedPython, no name list) in a
    process that first locks itself in exactly as the sandbox child does, and
    read the JSON it prints: what the kernel alone refuses."""
    import json
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from app.core import sandbox_process
    from app.core.subprocess_env import scrubbed_env

    root = sandbox_process._ROOT
    with tempfile.TemporaryDirectory() as folder:
        head = ("import json, os, sys\n"
                "from app.core import sandbox_child as c\n"
                "c.preload(); c.no_text_as_code()\n"
                f"c._jail_self({folder!r}, {root!r})\n")
        env = scrubbed_env()
        env["PYTHONPATH"] = root
        out = subprocess.run([sys.executable, "-c", head + script], cwd=folder, env=env,
                             capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout.strip().splitlines()[-1])


_TRY = ("def tried(fn):\n"
        "    try:\n"
        "        fn(); return 'ran'\n"
        "    except Exception as exc:\n"
        "        return type(exc).__name__\n")


@_LINUX
@pytest.mark.parametrize("what, call, refused", [
    ("the server's environment", "open('/proc/%d/environ' % os.getppid()).read()", "PermissionError"),
    ("a system file", "open('/etc/hostname').read()", "PermissionError"),
    ("the app's own folder", "os.listdir(%r)", "PermissionError"),
    ("a file outside its folder", "open('/tmp/run_code_plain_wrote.txt', 'w').write('x')", "PermissionError"),
])
def test_the_kernel_alone_keeps_plain_python_off_files(what, call, refused):
    from app.core import sandbox_process
    call = call % sandbox_process._ROOT if "%r" in call else call
    got = _plain_child(_TRY + f"print(json.dumps({{'got': tried(lambda: {call})}}))")
    assert got["got"] == refused, what
    assert not __import__("os").path.exists("/tmp/run_code_plain_wrote.txt")


@_LINUX
@pytest.mark.parametrize("port", [80, 443])
def test_the_kernel_alone_keeps_plain_python_off_the_network(port):
    script = (_TRY + "import socket\n"
              f"def connect():\n    socket.create_connection(('127.0.0.1', {port}), timeout=2)\n"
              "print(json.dumps({'got': tried(connect)}))")
    assert _plain_child(script)["got"] == "PermissionError"


@_LINUX
@pytest.mark.parametrize("name, value", [("own.txt", "kept"), ("rows.csv", "1,2")])
def test_inside_its_own_folder_the_run_may_read_and_write(name, value):
    script = (f"open({name!r}, 'w').write({value!r})\n"
              f"print(json.dumps({{'got': open({name!r}).read(), 'here': sorted(os.listdir('.'))}}))")
    assert _plain_child(script) == {"got": value, "here": [name]}


def test_the_run_starts_in_an_empty_folder_of_its_own_removed_after(monkeypatch):
    import os
    import subprocess
    from app.core import sandbox_process
    seen = {}
    real = subprocess.Popen

    def spy(*args, **kwargs):
        seen["cwd"] = kwargs.get("cwd")
        seen["listed"] = os.listdir(kwargs["cwd"])
        return real(*args, **kwargs)

    monkeypatch.setattr(sandbox_process.subprocess, "Popen", spy)
    assert run("result = 3 * 7")["result"]["result"] == 21
    assert seen["cwd"] != sandbox_process._ROOT and seen["listed"] == []
    assert not os.path.exists(seen["cwd"])


@_LINUX
@pytest.mark.parametrize("text, plain_type", [("__import__('os').getpid()", "int"),
                                              ("__import__('os').getcwd()", "str")])
def test_a_text_handed_to_sympy_once_ran_as_plain_python(text, plain_type):
    """The route the sandbox closes is real: outside the child, sympy runs a
    text's Python and hands back what that Python returned, a plain Python
    value and not a sympy one (in a separate process: nothing here is patched)."""
    import subprocess
    import sys
    script = f"import sympy\nprint(type(sympy.sympify({text!r})).__name__)"
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == plain_type


@pytest.mark.parametrize("code", [
    "import sympy\nresult = str(sympy.sympify(\"__import__('os').getpid()\"))",
    "import sympy\nresult = str(sympy.S(\"__import__('os').getpid()\"))",
    "import sympy\nresult = str(sympy.simplify(\"__import__('os').getpid()\"))",
    "import sympy\nx = sympy.Symbol('x')\nresult = float(sympy.lambdify(x, x ** 2)(3))",
    "from sympy import lambdify, Symbol\nx = Symbol('x')\nresult = float(lambdify(x, x + 1)(1))",
    "from sympy.parsing.sympy_parser import parse_expr\nresult = str(parse_expr(\"__import__('os').getpid()\"))",
    "import sympy\nx = sympy.Symbol('x')\nf = sympy.Function(\"__import__('os').getpid\")\n"
    "result = float(sympy.nsolve(f(x) - x, x, 1))",
])
def test_a_text_handed_to_sympy_cannot_run_as_plain_python_in_the_sandbox(code):
    out = run(code)
    assert out["ok"] is False
    assert not str(out["result"].get("printed") or "").strip()


@pytest.mark.parametrize("code, value", [
    ("import sympy\nx = sympy.Symbol('x')\nresult = str(sympy.expand((x + 1) ** 2))", "x**2 + 2*x + 1"),
    ("import sympy\nx = sympy.Symbol('x')\nresult = [str(r) for r in sympy.solve(x ** 2 - 4, x)]", ["-2", "2"]),
])
def test_sympy_built_from_symbols_still_works(code, value):
    out = run(code)
    assert out["ok"] is True and out["result"]["result"] == value
