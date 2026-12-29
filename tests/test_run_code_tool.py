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


def test_the_sandbox_is_offered_and_taught():
    """Owner approved offering it: the tool is now on the driver path, so its
    schema reaches the model, and its base-pack line is approved, so the
    catalogue the model reads teaches it."""
    import json
    from pathlib import Path

    assert cr.NAME in tr._TOOLS and cr.NAME in tr.driver_tools()
    assert not tr.driver_refusal(cr.NAME)
    base = json.loads((Path(__file__).resolve().parents[1]
                       / "catalogue_packs" / "base.json").read_text(encoding="utf-8"))
    line = [e for e in base.get("rag", []) if e["id"] == f"tool:{cr.NAME}"]
    assert line and line[0]["approved"] is True


@pytest.mark.parametrize("args, computes, check", [
    ({"code": "result = a + b", "values": {"a": 40, "b": 2}}, True, 42),
    ({"code": "result = 1 / 0"}, False, "division by zero"),
])
def test_offered_run_code_computes_a_number_or_returns_its_error(args, computes, check):
    """The tool is on the driver path now; a call either computes a number or
    comes back with its own error text."""
    assert cr.NAME in tr.driver_tools()
    out = _run(args)
    if computes:
        assert out["ok"] is True and out["result"]["result"] == check
    else:
        assert out["ok"] is False and check in out["result"]["error"]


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


@pytest.mark.parametrize("a, b, total, share", [(30, 90, 120, 0.25), (1, 4, 5, 0.2)])
def test_an_object_of_numbers_states_each_by_its_own_key(a, b, total, share):
    out = _run({"code": "result = {'total': a + b, 'share': a / (a + b)}", "values": {"a": a, "b": b}})
    assert out["result"]["result"] == {"total": total, "share": share}
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == [("total", float(total)), ("share", share)]


@pytest.mark.parametrize("body", [
    {"ok": False, "result": {"status": "error", "result": 7}},
    {"status": "error", "result": 12.5},
])
def test_a_run_that_did_not_succeed_states_no_figure_even_with_a_result(body):
    assert cr.code_statement(body) == []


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


@pytest.mark.parametrize("a, b, text", [("1.10", "2.20", "3.30"), ("0.5", "0.25", "0.75")])
def test_a_value_json_cannot_carry_comes_back_as_its_text(a, b, text):
    out = _run({"code": f"import decimal\nresult = [decimal.Decimal('{a}') + decimal.Decimal('{b}')]"})
    assert out["result"]["result"] == [text]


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
    assert out["result"]["error"] == "the sandbox is busy with other runs; call again"
    assert run("result = 1")["ok"] is True


# -- what a run does to the service around it -----------------------------------

@pytest.mark.parametrize("value, stated", [
    ("10**400", []),
    ("{'huge': 10**400, 'kept': 2.5}", [("kept", 2.5)]),
    ("float('inf')", []),
    ("2432902008176640000", [("result", 2432902008176640000.0)]),
])
def test_a_number_no_float_holds_states_no_figure_and_the_turn_still_answers(value, stated):
    import json

    from app.agents.runtime import _turn_computed_statements

    out = _run({"code": f"result = {value}"})
    assert out["ok"] is True
    assert [(s.what, s.figure) for s in cr.code_statement(out)] == stated
    turn = [{"role": "user", "content": "work it out"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": cr.NAME, "arguments": "{}"}}]},
            {"role": "tool", "name": cr.NAME, "tool_call_id": "c1", "content": json.dumps(out)}]
    assert [(s.what, s.figure) for s in _turn_computed_statements(turn)] == stated


@pytest.mark.parametrize("raised", [OverflowError("too large"), ValueError("not a number")])
def test_a_tool_whose_figure_cannot_be_read_does_not_break_the_turn(monkeypatch, raised):
    import dataclasses
    import json

    from app.agents.runtime import _turn_computed_statements

    def unreadable(_result):
        raise raised

    tr.load()
    monkeypatch.setitem(tr._TOOLS, cr.NAME, dataclasses.replace(tr._TOOLS[cr.NAME], statement=unreadable))
    turn = [{"role": "user", "content": "work it out"},
            {"role": "tool", "name": cr.NAME, "tool_call_id": "c1",
             "content": json.dumps({"name": cr.NAME, "ok": True, "result": {"status": "success", "result": 4}})}]
    assert _turn_computed_statements(turn) == []


@pytest.mark.parametrize("task_mb, at_rest_mb, own_work_mb", [(2048, 1100, 400), (2048, 1200, 300)])
def test_all_the_runs_together_leave_the_service_room_for_its_own_work(task_mb, at_rest_mb, own_work_mb):
    from app.core import sandbox_process
    assert sandbox_process.AT_ONCE * sandbox_process.MEMORY_MB <= task_mb - at_rest_mb - own_work_mb


@pytest.mark.parametrize("before", ["0", "-500"])
def test_the_run_asks_to_be_the_process_ended_when_memory_is_out(tmp_path, before):
    from app.core import sandbox_child
    score = tmp_path / "oom_score_adj"
    score.write_text(before)
    sandbox_child._end_me_first(str(score))
    assert score.read_text() == "1000"
    sandbox_child._end_me_first(str(tmp_path / "no such file"))        # a system without one: nothing to do
    assert not (tmp_path / "no such file").exists()


@pytest.mark.parametrize("code, ok", [("result = 6 * 7", True), ("result = 1 / 0", False)])
def test_a_run_is_waited_for_outside_the_turns_own_threads(monkeypatch, code, ok):
    import threading

    from app.core import sandbox_process
    real, where = sandbox_process.run_in_process, []

    def seen(*args, **kwargs):
        where.append(threading.current_thread().name)
        return real(*args, **kwargs)

    monkeypatch.setattr(sandbox_process, "run_in_process", seen)
    assert _run({"code": code})["ok"] is ok
    assert len(where) == 1 and where[0].startswith("sandbox-work")


# -- the jail holds on Linux: the kernel first, the name list second ------------

_LINUX = pytest.mark.skipif(not __import__("sys").platform.startswith("linux"),
                            reason="the kernel's lock (Landlock) is Linux's")


def _plain_child(script: str, abi: int | None = None) -> dict:
    """Run ``script`` as plain Python (no RestrictedPython, no name list) in a
    process that first locks itself in exactly as the sandbox child does, and
    read the JSON it prints: what the kernel alone refuses. ``abi`` holds the
    child to the lock an older kernel has."""
    import json
    import subprocess
    import sys
    import tempfile

    from app.core import sandbox_process

    root = sandbox_process._ROOT
    with tempfile.TemporaryDirectory() as folder:
        head = ("import json, os, sys\n"
                "from app.core import sandbox_child as c\n"
                "c.preload(); c.no_text_as_code()\n"
                + (f"c._landlock_abi = lambda libc: {abi}\n" if abi else "") +
                f"c._jail_self({folder!r}, {root!r})\n")
        out = subprocess.run([sys.executable, "-c", head + script], cwd=folder, env=sandbox_process.child_env(),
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
    script = ("import socket\ntry:\n"
              f"    socket.create_connection(('127.0.0.1', {port}), timeout=2); got = 'IT RAN'\n"
              "except OSError as exc:\n    got = exc.errno\n"
              "print(json.dumps({'got': got}))")
    assert _plain_child(script)["got"] == 2041      # refused, by its own call number (41, socket)


@_LINUX
@pytest.mark.parametrize("name, value", [("own.txt", "kept"), ("rows.csv", "1,2")])
def test_inside_its_own_folder_the_run_may_read_and_write(name, value):
    script = (f"open({name!r}, 'w').write({value!r})\n"
              f"print(json.dumps({{'got': open({name!r}).read(), 'here': sorted(os.listdir('.'))}}))")
    assert _plain_child(script) == {"got": value, "here": [name]}


@pytest.mark.parametrize("code, value", [("result = 3 * 7", 21), ("result = 2 ** 5", 32)])
def test_the_run_starts_in_an_empty_folder_of_its_own_removed_after(monkeypatch, code, value):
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
    assert run(code)["result"]["result"] == value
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
    assert out["ok"] is False and out["result"]["error_type"] != "SandboxUnavailable"
    assert not str(out["result"].get("printed") or "").strip()


_TEXT = "\"__import__('os').getpid()\""
_X = "import sympy\nx = sympy.Symbol('x')\n"


#: sympy's own refusal is set by the Linux child, so these pairs run where it does.
_SYMPY_PAIRS = [
    (f"import sympy\nresult = str(sympy.sympify({_TEXT}))", f"import sympy\nresult = str(sympy.sympify(*[{_TEXT}]))"),
    (f"import sympy\nresult = str(sympy.S({_TEXT}))", f"import sympy\nresult = str(sympy.S(*[{_TEXT}]))"),
    (f"import sympy\nresult = str(sympy.simplify({_TEXT}))", f"import sympy\nresult = str(sympy.simplify(*[{_TEXT}]))"),
    (_X + f"result = str(x.subs(x, {_TEXT}))", _X + f"result = str(x.subs(*[x, {_TEXT}]))"),
    (_X + "result = float(sympy.lambdify(x, x ** 2)(3))", _X + "result = float(sympy.lambdify(*[x, x ** 2])(*[3]))"),
    ("from sympy import lambdify, Symbol\nx = Symbol('x')\nresult = float(lambdify(x, x + 1)(1))",
     "from sympy import lambdify, Symbol\nx = Symbol(*['x'])\nresult = float(lambdify(*[x, x + 1])(*[1]))"),
    (f"from sympy.parsing.sympy_parser import parse_expr\nresult = str(parse_expr({_TEXT}))",
     f"from sympy.parsing.sympy_parser import parse_expr\nresult = str(parse_expr(*[{_TEXT}]))"),
    (_X + "f = sympy.Function(\"__import__('os').getpid\")\nresult = float(sympy.nsolve(f(x) - x, x, 1))",
     _X + "f = sympy.Function(*[\"__import__('os').getpid\"])\nresult = float(sympy.nsolve(*[f(x) - x, x, 1]))"),
]


#: A run that asks for more processes, which the kernel refuses by its own call.
_WORKER_PAIRS = [
    ("from scipy.optimize import brute\nresult = float(brute(lambda x: (x - 1) ** 2, ((0, 2),), Ns=5, "
     f"finish=None, workers={workers}))",
     "from scipy.optimize import brute\nresult = float(brute(*[lambda x: (x - 1) ** 2, ((0, 2),)], "
     f"**{{'Ns': 5, 'finish': None, 'workers': {workers}}}))")
    for workers in (2, -1)
]


@pytest.mark.parametrize("plain, star", [
    *(pytest.param(*pair, marks=_LINUX) for pair in [*_SYMPY_PAIRS, *_WORKER_PAIRS]),
    ("import os\nresult = os.getcwd()", "import os\nresult = os.getcwd(*[])"),
    ("result = open('notes.txt').read()", "result = open(*['notes.txt']).read(**{})"),
])
def test_the_tool_refuses_a_call_with_a_star_in_the_same_words(plain, star):
    """The same exception class and the same message as the plain call."""
    one, other = run(plain), run(star)
    # Two runs that never came to the call would agree and prove nothing.
    assert one["ok"] is False and one["result"]["error_type"] not in ("SandboxUnavailable", "TimeoutError", "Busy")
    assert other["ok"] is False and not str(other["result"].get("printed") or "").strip()
    assert (other["result"]["error_type"], other["result"]["error"]) == (
        one["result"]["error_type"], one["result"]["error"])


@pytest.mark.parametrize("code, value", [
    ("import sympy\nx = sympy.Symbol('x')\nresult = str(sympy.expand((x + 1) ** 2))", "x**2 + 2*x + 1"),
    ("import sympy\nx = sympy.Symbol('x')\nresult = [str(r) for r in sympy.solve(x ** 2 - 4, x)]", ["-2", "2"]),
])
def test_sympy_built_from_symbols_still_works(code, value):
    out = run(code)
    assert out["ok"] is True and out["result"]["result"] == value


# -- each guard, by name ----------------------------------------------------------

@pytest.mark.parametrize("code, name", [
    ("import numpy\nresult = numpy.loadtxt", "loadtxt"),
    ("import numpy\nresult = numpy.lib", "lib"),
])
def test_guarded_getattr_refuses_a_denied_name_in_the_servers_own_jail(code, name):
    """In-process (no kernel lock), the name list alone refuses the route."""
    from app.core.sandbox import run_sandboxed
    out = run_sandboxed(code)
    assert out.success is False and out.error == f"'{name}' is not available in the sandbox"


@pytest.mark.parametrize("module, name", [("numpy", "loadtxt"), ("numpy", "save")])
def test_guarded_getattr_refuses_a_denied_name_on_any_object(module, name):
    import importlib
    from app.core.sandbox import _guarded_getattr
    with pytest.raises(AttributeError, match=f"'{name}' is not available in the sandbox"):
        _guarded_getattr(importlib.import_module(module), name)


@pytest.mark.parametrize("obj, name, toward", [
    ("module:app", "lib", True),
    ("module:numpy", "lib", False),
    ("named:app", "lib", False),
])
def test_toward_a_listed_module_lets_a_name_pass_only_toward_a_listed_module(obj, name, toward):
    import types
    from app.core import sandbox
    target = (types.ModuleType(obj.split(":")[1]) if obj.startswith("module:")
              else types.SimpleNamespace(__name__=obj.split(":")[1]))
    assert sandbox._toward_a_listed_module(target, name) is toward


@pytest.mark.parametrize("op, a, b, out", [("+=", 2, 3, 5), ("-=", 9, 4, 5), ("*=", 3, 4, 12),
                                           ("/=", 9, 2, 4.5), ("//=", 9, 2, 4), ("%=", 9, 4, 1),
                                           ("**=", 2, 5, 32)])
def test_inplace_does_each_in_place_operator(op, a, b, out):
    from app.core.sandbox import _inplace
    assert _inplace(op, a, b) == out


@pytest.mark.parametrize("op", ["<<=", "@="])
def test_inplace_refuses_any_other_operator(op):
    from app.core.sandbox import _inplace
    with pytest.raises(SyntaxError, match=op):
        _inplace(op, 1, 1)


@pytest.mark.parametrize("value, plain", [
    ({"day": __import__("datetime").date(2027, 1, 4)}, {"day": "2027-01-04"}),
    ({"n": __import__("decimal").Decimal("1.5"), "rows": (1, 2)}, {"n": "1.5", "rows": (1, 2)}),
])
def test_plain_makes_each_part_of_a_record_carriable(value, plain):
    from app.core.sandbox_child import plain as make_plain
    assert make_plain(value) == plain


@pytest.mark.parametrize("os_name, capped", [("posix", True), ("nt", False)])
def test_limit_self_caps_memory_and_time_on_posix_only(monkeypatch, os_name, capped):
    import resource
    from app.core import sandbox_child
    set_to = []
    monkeypatch.setattr(sandbox_child.os, "name", os_name)
    monkeypatch.setattr(resource, "setrlimit", lambda which, value: set_to.append((which, value)))
    first = []
    monkeypatch.setattr(sandbox_child, "_end_me_first", lambda: first.append(True))
    sandbox_child._limit_self(256, 7)
    assert bool(set_to) is capped and first == ([True] if capped else [])
    if capped:
        assert (resource.RLIMIT_DATA, (256 * 1024 * 1024,) * 2) in set_to
        assert (resource.RLIMIT_CPU, (7, 7)) in set_to
        assert (resource.RLIMIT_FSIZE, (sandbox_child.FILE_BYTES,) * 2) in set_to


@_LINUX
@pytest.mark.parametrize("abi", [0, 1])
def test_jail_self_refuses_a_kernel_that_cannot_keep_the_run_off_files(abi):
    """Run in its own process: a lock that went through would hold the tests."""
    import subprocess
    import sys
    import tempfile
    from app.core import sandbox_process
    with tempfile.TemporaryDirectory() as folder:
        script = ("from app.core import sandbox_child as c\n"
                  f"c._landlock_abi = lambda libc: {abi}\n"
                  "try:\n"
                  f"    c._jail_self({folder!r}, {sandbox_process._ROOT!r})\n"
                  "    print('locked')\n"
                  "except c.JailError as exc:\n"
                  "    print('refused:', exc)\n")
        out = subprocess.run([sys.executable, "-c", script], cwd=folder, capture_output=True,
                             text=True, timeout=60, env={**__import__("os").environ,
                                                         "PYTHONPATH": sandbox_process._ROOT})
    assert out.stdout.startswith(f"refused: the kernel cannot keep the run off files "
                                 f"(Landlock ABI {abi}, 2 or later needed)"), out.stderr


# -- the live server's kernel has Landlock version 2 (files only). Each of these
# -- runs on this machine's own lock (None) and held to version 2.

_OLD_AND_OWN = pytest.mark.parametrize("abi", [None, 2])


def _child_reply(code: str, folder: str, abi: int | None, before: str = ""):
    """The product's own child, given one request; its exit code and reply."""
    import json
    import subprocess
    import sys

    from app.core import sandbox_process
    root = sandbox_process._ROOT
    script = ("from app.core import sandbox_child as c\n"
              + (f"c._landlock_abi = lambda libc: {abi}\n" if abi is not None else "") + before + "c.main()\n")
    out = subprocess.run([sys.executable, "-c", script], cwd=folder, capture_output=True, text=True, timeout=60,
                         env=sandbox_process.child_env(),
                         input=json.dumps({"code": code, "values": {}, "memory_mb": 512, "cpu_s": 12,
                                           "folder": folder, "app_root": root}))
    return out.returncode, json.loads(out.stdout)


@_LINUX
@_OLD_AND_OWN
@pytest.mark.parametrize("code, value", [
    ("result = 1 + 1", 2),
    ("import numpy as np\nresult = float(np.mean([1, 2, 6]))", 3.0),
    ("import datetime\nresult = (datetime.date(2027, 2, 23) - datetime.date(2026, 12, 23)).days", 62),
    ("import sympy\nx = sympy.Symbol('x')\nresult = str(sympy.expand((x + 1) ** 2))", "x**2 + 2*x + 1"),
    ("import numpy as np\na = np.arange(90000.0).reshape(300, 300) + np.eye(300) * 1e6\n"
     "result = round(float(np.linalg.norm(a @ np.linalg.inv(a) - np.eye(300))), 6)", 0.0),
    ("import scipy.stats\nresult = round(float(scipy.stats.norm.ppf(0.9)), 4)", 1.2816),
    ("import pint\nresult = float(pint.UnitRegistry().Quantity(2.5, 'tonne').to('kg').magnitude)", 2500.0),
    ("from scipy.optimize import linprog\n"      # its solver counts the processors and starts threads
     "result = round(float(linprog([-1, -2], A_ub=[[1, 1]], b_ub=[4], bounds=[(0, 3), (0, 3)]).fun), 6)", -7.0),
    ("import time, statistics\ntime.sleep(0.05)\nresult = statistics.median([3, 1, 2])", 2),
    ("rows = [{'n': i, 'v': i * 1.5} for i in range(200000)]\nresult = sum(r['v'] for r in rows)", 29999850000.0),
])
def test_a_good_snippet_runs_on_the_live_servers_kernel_lock(tmp_path, abi, code, value):
    exit_code, reply = _child_reply(code, str(tmp_path), abi)
    assert (exit_code, reply["success"], reply["result"]) == (0, True, value), reply["error"]


_HEAVY = [
    ("a 900 by 900 inverse", "import numpy as np\nr = np.random.default_rng(1)\na = r.random((900, 900)) + 900 * np.eye(900)\n"
                             "result = bool(np.allclose(a @ np.linalg.inv(a), np.eye(900)))", True),
    ("eigenvalues and singular values", "import numpy as np\na = np.random.default_rng(2).random((250, 250))\na = a + a.T\n"
     "result = bool(np.allclose(np.sort(np.abs(np.linalg.eigvalsh(a))), np.sort(np.linalg.svd(a, compute_uv=False))))", True),
    ("a fit", "import numpy as np\nfrom scipy.optimize import curve_fit\nx = np.linspace(0, 4, 5000)\n"
              "p, _ = curve_fit(lambda x, a, b: a * np.exp(-b * x), x, 2.5 * np.exp(-1.3 * x))\n"
              "result = [round(float(v), 4) for v in p]", [2.5, 1.3]),
    ("a search over a range", "from scipy.optimize import differential_evolution\n"
     "result = round(float(differential_evolution(lambda v: (v[0] - 3) ** 2 + (v[1] + 1) ** 2, [(-9, 9)] * 2, seed=1).fun), 6)", 0.0),
    ("a plan of 60 amounts", "import numpy as np\nfrom scipy.optimize import linprog\n"
     "result = round(float(linprog(-np.ones(60), A_ub=np.eye(60), b_ub=np.arange(60.0), bounds=(0, None)).fun), 4)", -1770.0),
    ("a plan in whole numbers", "import numpy as np\nfrom scipy.optimize import milp, LinearConstraint\n"
     "result = round(float(milp(-np.array([5.0, 4.0]), integrality=[1, 1], "
     "constraints=LinearConstraint([[6, 4], [1, 2]], ub=[24, 6])).fun), 4)", -20.0),
    ("an equation over time", "from scipy.integrate import solve_ivp\n"
     "result = round(float(solve_ivp(lambda t, y: -y, (0, 1), [1.0], rtol=1e-9, atol=1e-9).y[0, -1]), 5)", 0.36788),
]


@_LINUX
@_OLD_AND_OWN
@pytest.mark.parametrize("what, code, value", _HEAVY, ids=[what for what, _, _ in _HEAVY])
def test_heavier_maths_still_works_on_the_one_processor(tmp_path, abi, what, code, value):
    """The product's own child, then what the kernel says it was held to."""
    import json
    import subprocess
    import sys
    from app.core import sandbox_process
    script = ("import os\nfrom app.core import sandbox_child as c\n"
              + (f"c._landlock_abi = lambda libc: {abi}\n" if abi is not None else "")
              + "c.main()\nprint('\\n' + str(len(os.sched_getaffinity(0))))\n")
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=60,
                         env=sandbox_process.child_env(),
                         input=json.dumps({"code": code, "values": {}, "memory_mb": 512, "cpu_s": 12,
                                           "folder": str(tmp_path), "app_root": sandbox_process._ROOT}))
    reply, processors = out.stdout.strip().split("\n")
    reply = json.loads(reply)
    assert (reply["success"], reply["result"], processors) == (True, value, "1"), (what, reply["error"])


@pytest.mark.parametrize("codes, values", [
    (["result = 1 + 1", "result = 2 + 2", "result = 3 + 3"], [2, 4, 6]),
    (["import numpy as np\nresult = float(np.ones(9).sum())", "result = missing", "result = 5"], [9.0, None, 5]),
])
def test_runs_one_after_another_are_each_served(codes, values):
    outs = [run(code) for code in codes]
    assert [out["ok"] for out in outs] == [value is not None for value in values]
    assert [out["result"].get("result") for out in outs] == values


@pytest.mark.parametrize("numbers", [(3, 4), (10, 20)])
def test_runs_at_the_same_time_do_not_count_as_each_others_threads(numbers):
    """The server has many threads; the one-thread rule is about the run's own."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(numbers)) as pool:
        outs = list(pool.map(lambda n: run(f"result = {n} * 2"), numbers))
    assert [out["result"].get("result") for out in outs] == [n * 2 for n in numbers]


@_LINUX
@_OLD_AND_OWN
@pytest.mark.parametrize("start", ["threading.Thread(target=print).start()",
                                   "concurrent.futures.ThreadPoolExecutor(2).submit(int)"])
def test_a_thread_started_inside_a_run_is_refused_in_words(abi, start):
    from app.core import sandbox_child
    got = _plain_child("import concurrent.futures, threading\ntry:\n"
                       f"    {start}; told = 'IT RAN'\n"
                       "except RuntimeError as exc:\n    told = str(exc)\n"
                       "print(json.dumps({'told': told}))", abi)["told"]
    assert "refused a new thread" in (sandbox_child._refused(got, "RuntimeError") or got)


@_LINUX
@_OLD_AND_OWN
@pytest.mark.parametrize("what, call, number", [
    # 13: the file lock (Landlock). 2000 and more: the call lock, plus the call's own number.
    ("a TCP connection", "socket.create_connection(('127.0.0.1', 80), timeout=2)", 2041),
    ("a UDP message", "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', 53))", 2041),
    ("an IPv6 socket", "socket.socket(socket.AF_INET6)", 2041),
    ("a local socket", "socket.socket(socket.AF_UNIX)", 2041),
    ("a pair of sockets", "socket.socketpair()", 2053),
    ("a signal to the server", "os.kill(os.getppid(), 0)", 2062),
    ("a signal to a thread", "signal.pthread_kill(threading.get_ident(), 0)", 2234),
    ("the app's folder", "os.listdir(ROOT)", 13),
    ("a system file", "open('/etc/hostname').read()", 13),
    ("a file written outside", "open(OUTSIDE, 'w')", 13),
    ("a file outside emptied", "os.truncate(OUTSIDE, 0)", 2076),
    ("a file outside emptied by an open with no access mode", "os.open(OUTSIDE, 3 | os.O_TRUNC)", 2257),
    ("its own file emptied by an open to read", "(open('own.txt', 'w').close(), os.open('own.txt', os.O_TRUNC))", 2257),
    ("a file's mode", "os.chmod(OUTSIDE, 0o600)", 2090),
    ("a file's times", "os.utime(OUTSIDE, (0, 0))", 2280),
    ("the server's limits", "resource.prlimit(os.getppid(), resource.RLIMIT_CORE)", 2302),
    ("the server's priority", "os.setpriority(os.PRIO_PROCESS, os.getppid(), 1)", 2141),
    ("a signal sent by a pipe", "fcntl.fcntl(1, fcntl.F_SETOWN, os.getppid())", 2072),
    ("a second process", "os.fork() or os._exit(0)", 2056),
    ("another program", "os.execv(sys.executable, [sys.executable, '-c', 'print(chr(123) + chr(125))'])", 2059),
])
def test_the_kernel_refuses_what_reaches_out_on_the_live_servers_lock(tmp_path, abi, what, call, number):
    from app.core import sandbox_process
    outside = tmp_path / "kept.txt"
    outside.write_text("keep me")
    script = ("import fcntl, resource, signal, socket, threading\n"
              f"ROOT, OUTSIDE = {sandbox_process._ROOT!r}, {str(outside)!r}\n"
              "try:\n"
              f"    {call}; got = 'IT RAN'\n"
              "except OSError as exc:\n    got = exc.errno\n"
              "print(json.dumps({'got': got}))")
    got = _plain_child(script, abi).get("got", "IT RAN")
    assert (got, outside.read_text()) == (number, "keep me"), what


@_LINUX
@pytest.mark.parametrize("name, number, args", [
    ("io_uring_setup", 425, "1, None"), ("ptrace", 101, "0, 0, 0, 0"), ("clone3", 435, "None, 0"),
    ("process_vm_readv", 310, "1, None, 0, None, 0, 0"), ("pidfd_send_signal", 424, "-1, 0, None, 0"),
    ("mkdir", 83, "b'deep', 0o700"), ("rename", 82, "b'a', b'b'"), ("shmget", 29, "0, 4096, 0o1600"), ("memfd_create", 319, "b'x', 0"), ("openat2", 437, "-100, b'x', None, 0"),
])
def test_the_ways_round_the_plain_calls_are_refused_too(name, number, args):
    script = ("import ctypes\nlibc = ctypes.CDLL(None, use_errno=True)\n"
              f"back = libc.syscall({number}, {args})\n"
              "print(json.dumps({'back': back, 'why': ctypes.get_errno()}))")
    assert _plain_child(script, 2) == {"back": -1, "why": 2000 + number}, name


@_LINUX
@_OLD_AND_OWN
@pytest.mark.parametrize("what, script", [
    ("numpy keeps an array", "import numpy as np\nnp.save('a.npy', np.arange(5))\ngot = int(np.load('a.npy').sum()) == 10"),
    ("numpy keeps several", "import numpy as np\nnp.savez('b.npz', x=np.ones(3))\ngot = float(np.load('b.npz')['x'].sum()) == 3.0"),
    ("a temporary file", "import tempfile\nwith tempfile.NamedTemporaryFile('w+', dir='.') as f:\n"
                         "    f.write('12.5'); f.seek(0); got = float(f.read()) == 12.5"),
    ("a file removed", "open('x', 'w').write('1'); os.remove('x'); got = os.listdir('.') == []"),
    ("a file rewritten", "open('t', 'w').write('long'); open('t', 'w').write('s'); got = open('t').read() == 's'"),
    ("the locale", "import locale, time\nlocale.setlocale(locale.LC_ALL, 'C')\n"
                   "got = time.strftime('%B', time.gmtime(0)) == 'January' and bool(locale.localeconv())"),
    ("the clock and chance", "import datetime, random, time\ntime.sleep(0.01)\n"
                             "got = datetime.datetime.now().year > 2000 and 0 <= random.SystemRandom().random() < 1"),
])
def test_the_two_locks_leave_honest_work_alone(abi, what, script):
    assert _plain_child(script + "\nprint(json.dumps({'got': got}))", abi) == {"got": True}, what


@_LINUX
@pytest.mark.parametrize("call", ["socket.socket()", "os.kill(os.getppid(), 0)"])
def test_the_call_lock_holds_a_thread_that_was_already_running(call):
    import subprocess
    import sys
    from app.core import sandbox_process
    script = ("import ctypes, os, socket, threading\nfrom app.core import sandbox_child as c\n"
              "go, answer = threading.Event(), []\n"
              "def late():\n    go.wait()\n    try:\n"
              f"        {call}; answer.append('ran')\n"
              "    except OSError:\n        answer.append('refused')\n"
              "worker = threading.Thread(target=late); worker.start()\n"
              "libc = ctypes.CDLL(None, use_errno=True); libc.prctl(c._PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)\n"
              "c._refuse_calls(libc); go.set(); worker.join(); print(answer[0])")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                         env={**__import__("os").environ, "PYTHONPATH": sandbox_process._ROOT})
    assert out.stdout.strip() == "refused", out.stderr


@_LINUX
@pytest.mark.parametrize("threads, held", [(0, True), (1, False), (2, False)])
def test_the_file_lock_is_refused_while_another_thread_is_running(threads, held):
    import subprocess
    import sys
    import tempfile
    from app.core import sandbox_process
    with tempfile.TemporaryDirectory() as folder:
        script = ("import threading\nfrom app.core import sandbox_child as c\nend = threading.Event()\n"
                  f"for _ in range({threads}): threading.Thread(target=end.wait).start()\n"
                  f"try:\n    c._jail_self({folder!r}, {sandbox_process._ROOT!r}); print('locked')\n"
                  "except c.JailError as exc:\n    print(exc)\nend.set()\n")
        out = subprocess.run([sys.executable, "-c", script], cwd=folder, env=sandbox_process.child_env(),
                             capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == ("locked" if held else
                                  f"{threads + 1} threads were running before the file lock, which holds only one")


@pytest.mark.parametrize("have, kept", [({0, 1, 5}, {5}), ({2}, {2})])
def test_a_run_is_held_to_one_processor(monkeypatch, have, kept):
    from app.core import sandbox_child
    told = []
    monkeypatch.setattr(sandbox_child.os, "sched_getaffinity", lambda pid: have, raising=False)
    monkeypatch.setattr(sandbox_child.os, "sched_setaffinity", lambda pid, to: told.append((pid, to)), raising=False)
    sandbox_child._one_processor()
    assert told == [(0, kept)]


@_LINUX
@pytest.mark.parametrize("step", ["_limit_self", "_one_processor", "preload", "no_text_as_code", "_jail_self"])
def test_a_fault_while_locking_in_is_told_and_nothing_is_run(tmp_path, step):
    from app.core import sandbox_child
    exit_code, reply = _child_reply("result = 1 + 1", str(tmp_path), None, f"c.{step} = lambda *a: 1 / 0\n")
    assert exit_code == sandbox_child.REFUSED_EXIT
    assert reply["error_type"] == "SandboxUnavailable" and "division by zero" in reply["error"]
    assert reply["success"] is False and reply["result"] is None


@_LINUX
@pytest.mark.parametrize("abi", [0, 1])
def test_a_run_the_kernel_cannot_hold_is_refused_with_its_own_exit_code(tmp_path, abi):
    from app.core import sandbox_child
    exit_code, reply = _child_reply("result = 1 + 1", str(tmp_path), abi)
    assert exit_code == sandbox_child.REFUSED_EXIT != 0
    assert reply["success"] is False and reply["error_type"] == "SandboxUnavailable" and reply["result"] is None
    assert f"Landlock ABI {abi}, 2 or later needed" in reply["error"]


@pytest.mark.parametrize("machine", ["aarch64", "AMD64"])
def test_a_processor_the_call_lock_is_not_written_for_is_refused(monkeypatch, machine):
    import platform
    from app.core import sandbox_child
    monkeypatch.setattr(platform, "machine", lambda: machine)
    with pytest.raises(sandbox_child.JailError, match=f"no system-call lock is written for this processor .{machine}"):
        sandbox_child._refuse_calls(None)


@pytest.mark.parametrize("answer, refused", [(-1, True), (4321, True), (0, False)])
def test_a_call_lock_that_did_not_go_on_every_thread_is_a_refusal(monkeypatch, answer, refused):
    import platform
    import types
    from app.core import sandbox_child
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    asked = []
    libc = types.SimpleNamespace(syscall=lambda *a: asked.append(a[:3]) or answer)
    if refused:
        with pytest.raises(sandbox_child.JailError, match="system-call lock"):
            sandbox_child._refuse_calls(libc)
    else:
        sandbox_child._refuse_calls(libc)
    assert asked == [(317, 1, 1)]


_LET, _KILL, _PLAIN_NO = 0x7FFF0000, 0x80000000, 0x00050001
_NO = "refused, by its number"


def _filter_answer(number: int, arch: int = 0xC000003E, args: tuple = (0, 0, 0)) -> int:
    """What the kernel answers for one system call, worked by stepping through
    the filter as the kernel does."""
    import struct
    from app.core import sandbox_child
    steps, at, held = list(struct.iter_unpack("=HBBI", sandbox_child._call_filter())), 0, 0
    told = {0: number, 4: arch, **{16 + 8 * i: value for i, value in enumerate(args)}}
    while True:
        code, yes, no, k = steps[at]
        at += 1
        if code == 0x06:
            return k
        if code == 0x16:
            return held
        if code == 0x20:
            held = told[k]
        elif code == 0x04:
            held += k
        elif code == 0x35:
            at += yes if held >= k else no
        elif code == 0x54:
            held &= k
        else:
            assert code == 0x15
            at += yes if held == k else no


@pytest.mark.parametrize("what, number, arch, args, answer", [
    ("read", 0, 0xC000003E, (0, 0, 0), _LET), ("mmap", 9, 0xC000003E, (0, 0, 0), _LET),
    ("read in the 32-bit numbering", 0x40000000, 0xC000003E, (0, 0, 0), _PLAIN_NO),
    ("no call's number", 0xFFFFFFFF, 0xC000003E, (0, 0, 0), _PLAIN_NO), ("nor this", 2000, 0xC000003E, (0, 0, 0), _PLAIN_NO),
    ("a call newer than the list", 470, 0xC000003E, (0, 0, 0), _NO), ("the last", 1999, 0xC000003E, (0, 0, 0), _NO),
    ("read on an i386", 3, 0x40000003, (0, 0, 0), _KILL), ("read on an arm64", 63, 0xC00000B7, (0, 0, 0), _KILL),
    ("open to read", 257, 0xC000003E, (0, 0, 0o2000000), _LET),
    ("open to write, emptied", 257, 0xC000003E, (0, 0, 0o1101), _LET),
    ("open to read and write, emptied", 257, 0xC000003E, (0, 0, 0o1102), _LET),
    ("open to read, emptied", 257, 0xC000003E, (0, 0, 0o1000), _NO),
    ("open with access mode 3", 257, 0xC000003E, (0, 0, 3), _NO),
    ("open with access mode 3, emptied", 257, 0xC000003E, (0, 0, 0o1003), _NO),
    ("old open to read", 2, 0xC000003E, (0, 0, 0), _LET), ("old open to read, emptied", 2, 0xC000003E, (0, 0o1000, 0), _NO),
    ("fcntl, close-on-exec", 72, 0xC000003E, (1, 2, 0), _LET), ("fcntl, whose signals", 72, 0xC000003E, (1, 8, 0), _NO),
    ("fcntl, which signal", 72, 0xC000003E, (1, 10, 0), _NO), ("ioctl, a terminal", 16, 0xC000003E, (1, 0x5401, 0), _LET),
    ("ioctl, whose signals", 16, 0xC000003E, (1, 0x8901, 0), _NO),
    ("limits of itself", 302, 0xC000003E, (0, 0, 0), _LET), ("limits of another", 302, 0xC000003E, (1, 0, 0), _NO),
])
def test_the_filter_answers_each_call(what, number, arch, args, answer):
    assert _filter_answer(number, arch, args) == (0x00050000 + 2000 + number if answer is _NO else answer), what


@pytest.mark.parametrize("error, kind, says", [
    ("[Errno 2041] Unknown error 2041", "OSError", "refused system call 41 (socket)"),
    ("[Errno 2470] Unknown error 2470", "OSError", "refused system call 470:"),
    ("Unknown error 2435", "RuntimeError", "refused system call 435 (clone3)"),
    ("can't start new thread", "RuntimeError", "refused a new thread: a run has one processor and one thread"),
    ("[Errno 13] Permission denied: '/dev/shm/x'", "PermissionError", "refused a file outside its own folder"),
    ("[Errno 2] No such file or directory: 'x'", "FileNotFoundError", None),
    ("[Errno 4000] past the last", "OSError", None), ("division by zero", "ZeroDivisionError", None), ("", None, None),
])
def test_a_refusal_is_told_in_words_and_another_error_is_left_alone(error, kind, says):
    from app.core import sandbox_child
    got = sandbox_child._refused(error, kind)
    assert got is None if says is None else (says in got and "will be refused again" in got and "Errno" not in got)


_TWO_WORKERS = ("from scipy.optimize import brute\n"
                "result = float(brute(lambda x: (x - 1) ** 2, ((0, 2),), Ns=5, finish=None, workers=2))")


@_LINUX
@pytest.mark.parametrize("code, call", [
    (_TWO_WORKERS, "refused system call 293 (pipe2)"),
    (_TWO_WORKERS.replace("workers=2", "workers=-1"), "refused system call 293 (pipe2)"),
])
def test_a_blocked_call_is_named_to_the_model_and_in_the_log(caplog, code, call):
    with caplog.at_level("WARNING", logger=cr.__name__):
        out = run(code)
    assert out["ok"] is False and out["result"]["error_type"] == "SandboxRefused"
    assert call in out["result"]["error"] and "will be refused again" in out["result"]["error"]
    line, = [r.getMessage() for r in caplog.records if r.name == cr.__name__]
    assert line.startswith("run_code failed: SandboxRefused, exit code 0: ") and call in line


@pytest.mark.parametrize("numbers", [range(0, 300), range(300, 600)])
def test_the_filter_allows_no_call_that_reaches_out(numbers):
    """Counted from the filter, not from the list: what is allowed with every
    argument 0 is the list, the two opens, and the limits of itself."""
    from app.core import sandbox_child
    let = {n for n in numbers if _filter_answer(n) == _LET}
    assert let == {*sandbox_child._ALLOWED_CALLS.values(), 2, 257, 302} & set(numbers)
    reaching = {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 53, 54, 288, 299, 307, 425, 426, 427,      # network
                62, 129, 200, 234, 297, 424, 101, 310, 311, 438, 434,                               # other processes
                56, 57, 58, 59, 322, 435, 319,                                                      # new processes
                76, 85, 86, 88, 90, 91, 92, 93, 94, 132, 188, 235, 260, 261, 265, 266, 268, 280, 285, 437,  # files
                29, 30, 31, 64, 68, 240, 141, 144, 157, 203, 251, 314, 317, 321, 165, 161}          # the machine
    assert not let & reaching


# -- what the parent and the log do with a run that did not end well -------------

def _parent_reads(monkeypatch, wrote: bytes, exit_code: int) -> dict:
    """What the parent makes of a child that wrote ``wrote`` and ended so."""
    import io
    import types
    from app.core import sandbox_process
    child = types.SimpleNamespace(_handle=5, stdin=io.BytesIO(), stdout=io.BytesIO(wrote), kill=lambda: None,
                                  poll=lambda: exit_code, wait=lambda timeout=None: exit_code)
    monkeypatch.setattr(sandbox_process.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(sandbox_process, "_cap_on_windows", lambda process, memory_mb: 7)
    monkeypatch.setattr(sandbox_process, "_close_job", lambda job: None)
    return sandbox_process.run_in_process("result = 1", {}, 5)


@pytest.mark.parametrize("exit_code, used", [(0, True), (3, False), (-9, False)])
def test_a_result_from_a_run_that_ended_badly_is_not_used(monkeypatch, exit_code, used):
    got = _parent_reads(monkeypatch, b'{"success": true, "result": 7, "error": null, "error_type": null, "stdout": ""}',
                        exit_code)
    assert got["success"] is used and got["result"] == (7 if used else None)
    assert used or f"exit code {exit_code}" in got["error"]
    assert got["exit_code"] == exit_code


@pytest.mark.parametrize("wrote, exit_code, kind", [
    (b"", -9, "MemoryError"), (b"", 1, "SandboxUnavailable"), (b"[" * 100_000, 0, "MemoryError"),
    (b"x" * 250_001, 0, "ResultTooLarge"), (b"[1]", 0, "RuntimeError"),
], ids=["stopped", "never began", "nested past reading", "too long", "no reply's shape"])
def test_a_run_that_left_no_fit_reply_keeps_its_kind_and_exit_code_for_the_log(
        monkeypatch, caplog, wrote, exit_code, kind):
    from app.core import sandbox_process
    got = _parent_reads(monkeypatch, wrote, exit_code)
    assert (got["success"], got["error_type"], got["exit_code"]) == (False, kind, exit_code)
    monkeypatch.setattr(sandbox_process, "run_in_process", lambda *a, **k: got)
    with caplog.at_level("WARNING", logger=cr.__name__):
        run("result = 1")
    line, = [r.getMessage() for r in caplog.records if r.name == cr.__name__]
    assert line.startswith(f"run_code failed: {kind}, exit code {exit_code}")


@pytest.mark.parametrize("wrote_mb, limit_s", [(400, 20), (100, 20)])
def test_what_a_run_writes_is_not_held_in_the_servers_memory(monkeypatch, wrote_mb, limit_s):
    """A child that writes far more than a reply, on its own output."""
    import subprocess
    import sys
    import tracemalloc
    from app.core import sandbox_process
    real = subprocess.Popen
    script = f"import sys\nfor _ in range({wrote_mb}): sys.stdout.buffer.write(b'x' * 1048576)"
    monkeypatch.setattr(sandbox_process.subprocess, "Popen",
                        lambda args, **kwargs: real([sys.executable, "-c", script], **kwargs))
    tracemalloc.start()
    try:
        got = sandbox_process.run_in_process("result = 1", {}, limit_s)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got["error_type"] == "ResultTooLarge" and peak < 5 * 1048576


@pytest.mark.parametrize("script", ["import sys, time; sys.stdout.close(); time.sleep(60)", "import time; time.sleep(60)"])
def test_a_child_that_closes_its_output_and_stays_is_still_ended_in_time(monkeypatch, script):
    import subprocess
    import sys
    import time
    from app.core import sandbox_process
    real, started = subprocess.Popen, []

    def child(args, **kwargs):
        started.append(real([sys.executable, "-c", "import os\n" + script.replace("sys.stdout.close()", "os.close(1)")],
                            **kwargs))
        return started[-1]

    monkeypatch.setattr(sandbox_process.subprocess, "Popen", child)
    began = time.monotonic()
    got = sandbox_process.run_in_process("result = 1", {}, 2)
    assert got["error_type"] == "TimeoutError" and time.monotonic() - began < 15
    assert started[0].poll() is not None


@pytest.mark.parametrize("limit_s", [1, 2])
def test_a_run_stopped_at_its_time_limit_keeps_its_exit_code(limit_s):
    from app.core import sandbox_process
    got = sandbox_process.run_in_process("while True:\n    pass", {}, limit_s)
    assert got["error_type"] == "TimeoutError" and got["exit_code"] not in (None, 0)


@pytest.mark.parametrize("code, kind, says", [
    ("import math\nresult = math.factorial(2000)", "ValueError", "4300 digits"),
    ("x = []\nx.append(x)\nresult = x", "RecursionError", "recursion"),
    ("x = []\nfor i in range(5000):\n    x = [x]\nresult = x", "RecursionError", "recursion"),
    ("raise BaseException('own words')", "BaseException", "own words"),
])
def test_a_result_that_cannot_be_written_is_not_called_a_memory_problem(code, kind, says):
    out = run(code)
    assert out["ok"] is False and out["result"]["error_type"] == kind
    assert says in out["result"]["error"] and "bind a plain number" in out["result"]["error"]


@pytest.mark.parametrize("code, kind", [("raise SystemExit(3)", "SystemExit"), ("raise SystemExit", "SystemExit"),
                                        ("raise KeyboardInterrupt", "KeyboardInterrupt")])
def test_code_that_ends_itself_is_told_so_and_not_taken_for_a_refusal(code, kind):
    out = run(code)
    assert out["ok"] is False and out["result"]["error_type"] == kind
    assert "bind a plain number" in out["result"]["error"]


@pytest.mark.parametrize("kind, words, logged", [
    ("SandboxUnavailable", "the sandbox did not run the code: no lock", True),
    ("SandboxRefused", "the sandbox refused system call 41 (socket)", True),
    ("NameError", "name 'price_4417' is not defined", False),
])
def test_the_log_keeps_why_a_run_failed_and_not_the_codes_own_words(monkeypatch, caplog, kind, words, logged):
    from app.core import sandbox_process
    monkeypatch.setattr(sandbox_process, "run_in_process", lambda *a, **k: {
        "success": False, "error": words, "error_type": kind, "stdout": "", "result": None, "exit_code": 3})
    with caplog.at_level("WARNING", logger=cr.__name__):
        out = run("result = 1")
    assert out["ok"] is False and out["result"]["error"] == words and out["result"]["error_type"] == kind
    line, = [r.getMessage() for r in caplog.records if r.name == cr.__name__]
    assert line.startswith(f"run_code failed: {kind}, exit code 3") and (words in line) is logged


class _FakeKernel:
    """kernel32 as far as the job object needs it: what was called, and what
    each call answers."""
    def __init__(self, job, set_ok=1, assign_ok=1):
        self.job, self.set_ok, self.assign_ok, self.calls = job, set_ok, assign_ok, []
        for name in ("CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject",
                     "CloseHandle"):
            setattr(self, name, self._fn(name))

    def _fn(self, name):
        answers = {"CreateJobObjectW": lambda: self.job, "SetInformationJobObject": lambda: self.set_ok,
                   "AssignProcessToJobObject": lambda: self.assign_ok, "CloseHandle": lambda: 1}

        class Fn:
            restype = None
            argtypes = None

            def __call__(fn_self, *args):
                self.calls.append((name, args))
                return answers[name]()
        return Fn()


@pytest.mark.parametrize("job, set_ok, assign_ok, held", [
    (77, 1, 1, 77),        # capped: the job is handed back
    (0, 1, 1, None),       # no job object: not run
    (77, 0, 1, None),      # the cap refused: the job is closed, not run
    (77, 1, 0, None),      # the process not put in it: closed, not run
])
def test_cap_on_windows_holds_the_run_in_a_capped_job(monkeypatch, job, set_ok, assign_ok, held):
    import ctypes
    import types
    from app.core import sandbox_process
    kernel = _FakeKernel(job, set_ok, assign_ok)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: kernel, raising=False)
    got = sandbox_process._cap_on_windows(types.SimpleNamespace(_handle=5), 256)
    assert got == held
    names = [n for n, _ in kernel.calls]
    assert names[0] == "CreateJobObjectW"
    assert ("SetInformationJobObject" in names) is bool(job)
    assert ("CloseHandle" in names) is (bool(job) and held is None)


@pytest.mark.parametrize("job, closed", [(91, True), (None, False)])
def test_close_job_closes_only_a_job_it_was_given(monkeypatch, job, closed):
    import ctypes
    from app.core import sandbox_process
    kernel = _FakeKernel(0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: kernel, raising=False)
    sandbox_process._close_job(job)
    assert [a for n, a in kernel.calls if n == "CloseHandle"] == ([(91,)] if closed else [])


@pytest.mark.parametrize("code", ["result = 1", "result = 2 + 2"])
def test_run_refuses_where_the_windows_memory_cap_cannot_be_set(monkeypatch, code):
    import subprocess
    from app.core import sandbox_process
    started = []
    real = subprocess.Popen

    def spy(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(sandbox_process.subprocess, "Popen", spy)
    monkeypatch.setattr(sandbox_process, "_cap_on_windows", lambda process, memory_mb: None)
    monkeypatch.setattr(sandbox_process.os, "name", "nt")
    out = sandbox_process.run_in_process(code, {}, 10)
    assert out["success"] is False and out["error_type"] == "SandboxUnavailable"
    assert len(started) == 1 and started[0].poll() is not None


@pytest.mark.parametrize("module, name", [
    ("sympy.parsing.sympy_parser", "eval"),
    ("sympy.utilities.lambdify", "exec"),
    ("sympy.utilities.lambdify", "eval"),
])
def test_the_child_swaps_sympys_text_runners_for_a_refusal(monkeypatch, module, name):
    # The swap itself, on stand-in modules so this process's sympy is untouched:
    # what the child puts in place of each runner refuses any text, in words.
    import sys
    import types

    from app.core import sandbox_child

    stand_ins = {m: types.ModuleType(m) for m in ("sympy.parsing.sympy_parser", "sympy.utilities.lambdify")}
    for m, mod in stand_ins.items():
        monkeypatch.setitem(sys.modules, m, mod)
    sandbox_child.no_text_as_code()
    with pytest.raises(ValueError, match="runs no text as code"):
        getattr(stand_ins[module], name)("__import__('os').getpid()")
