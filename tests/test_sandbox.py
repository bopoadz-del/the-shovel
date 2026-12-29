"""Tests for the RestrictedPython sandbox — Reasoning Engine Plan 3."""

import threading

import pytest

from app.core.sandbox import (
    ALLOWED_MODULES,
    BLOCKED_BUILTINS,
    SandboxError,
    SandboxResult,
    run_sandboxed,
)


# --- Task 2: SandboxResult model + successful exec ------------------------

def test_successful_exec_returns_structured_result():
    r = run_sandboxed("result = 2 + 3")
    assert isinstance(r, SandboxResult)
    assert r.success is True
    assert r.result == 5
    assert r.error is None and r.error_type is None


def test_allowed_module_import_works():
    r = run_sandboxed("import math\nresult = math.sqrt(144)")
    assert r.success is True
    assert r.result == 12.0


def test_pm_computations_is_importable():
    code = (
        "from app.lib.pm_computations import compute_cpm\n"
        "result = compute_cpm is not None"
    )
    r = run_sandboxed(code)
    assert r.success is True and r.result is True


# --- Task 3: Import whitelist enforcement ---------------------------------

@pytest.mark.parametrize("module", ["os", "sys", "subprocess", "socket", "shutil"])
def test_dangerous_module_imports_are_blocked(module):
    r = run_sandboxed(f"import {module}")
    assert r.success is False
    assert r.error_type in ("ImportError", "SyntaxError")
    if r.error_type == "ImportError":
        assert module in r.error


def test_from_import_of_blocked_module_is_blocked():
    r = run_sandboxed("from os import getcwd\nresult = getcwd()")
    assert r.success is False


def test_whitelisted_modules_are_the_safe_set():
    assert "os" not in ALLOWED_MODULES and "sys" not in ALLOWED_MODULES
    assert {"math", "statistics", "datetime", "json"} <= ALLOWED_MODULES
    assert "app.lib.pm_computations" in ALLOWED_MODULES


# --- Task 4: Blocked builtins ---------------------------------------------

def test_open_is_not_available():
    r = run_sandboxed("result = open('secret.txt')")
    assert r.success is False
    assert r.error_type in ("NameError", "SyntaxError")


def test_eval_is_blocked():
    # RestrictedPython rejects eval() at compile time.
    r = run_sandboxed("result = eval('1 + 1')")
    assert r.success is False
    assert r.error_type in ("SyntaxError", "NameError")


def test_exec_is_blocked():
    r = run_sandboxed("exec('x = 1')")
    assert r.success is False


def test_dunder_import_is_blocked():
    r = run_sandboxed("result = __import__('os')")
    assert r.success is False


def test_blocked_builtins_constant_lists_the_dangerous_names():
    assert {"open", "eval", "exec", "__import__"} <= BLOCKED_BUILTINS


# --- Task 5: State injection + output capture -----------------------------

def test_state_is_injected_as_variables():
    r = run_sandboxed("result = activities + bonus", {"activities": 10, "bonus": 5})
    assert r.success is True and r.result == 15


def test_state_round_trip_through_namespace():
    state = {"crew": [4, 6, 2]}
    r = run_sandboxed("total = sum(crew)\nresult = total", state)
    assert r.success is True
    assert r.result == 12
    # namespace values are coerced to repr() strings for JSON-safety.
    assert r.namespace["total"] == "12"


def test_injected_state_is_copied_not_mutated_in_caller():
    state = {"items": [1, 2, 3]}
    run_sandboxed("items.append(99)", state)
    assert state == {"items": [1, 2, 3]}  # caller's dict untouched


def test_stdout_is_captured():
    r = run_sandboxed("print('hello'); print('world')")
    assert r.success is True
    assert "hello" in r.stdout and "world" in r.stdout


def test_result_variable_is_configurable():
    r = run_sandboxed("answer = 7 * 6", result_var="answer")
    assert r.success is True and r.result == 42


def test_missing_result_variable_yields_none():
    r = run_sandboxed("x = 1")
    assert r.success is True and r.result is None


# --- Task 6: Error handling — syntax & runtime ----------------------------

def test_syntax_error_is_captured_not_raised():
    r = run_sandboxed("def broken(:\n    pass")
    assert r.success is False
    assert r.error_type == "SyntaxError"
    assert r.error and "yntax" in r.error


def test_runtime_error_is_captured():
    r = run_sandboxed("result = 1 / 0")
    assert r.success is False
    assert r.error_type == "ZeroDivisionError"


def test_name_error_is_captured():
    r = run_sandboxed("result = undefined_name + 1")
    assert r.success is False
    assert r.error_type == "NameError"


def test_stdout_before_a_crash_is_still_returned():
    r = run_sandboxed("print('made it')\nresult = 1 / 0")
    assert r.success is False
    assert "made it" in r.stdout


def test_sandbox_never_raises_for_bad_code():
    # Whatever the input, run_sandboxed returns a SandboxResult.
    for bad in ["@@@", "raise Exception('boom')", "1/0", "import os"]:
        assert isinstance(run_sandboxed(bad), SandboxResult)


# --- Code-review fixes: isolation downgrade + JSON round-trip -------------

def test_uncopyable_state_does_not_mutate_callers_dict():
    # A threading.Lock cannot be deep-copied. Isolation is downgraded for
    # that key (with a warning), but the caller's *dict* must stay intact.
    lock = threading.Lock()
    state = {"lock": lock, "items": [1, 2, 3]}
    with pytest.warns(UserWarning, match="isolation downgraded"):
        run_sandboxed("items.append(99)", state)
    # Caller's dict identity/contents untouched: copyable keys still isolated.
    assert state == {"lock": lock, "items": [1, 2, 3]}
    assert state["lock"] is lock


def test_copyable_keys_stay_isolated_even_with_an_uncopyable_sibling():
    # The un-copyable Lock must not drag copyable siblings into shared state.
    state = {"lock": threading.Lock(), "items": [1, 2, 3]}
    with pytest.warns(UserWarning):
        run_sandboxed("items.append(99)", state)
    assert state["items"] == [1, 2, 3]


def test_sandbox_result_json_round_trips_with_a_defined_function():
    # Code that defines a function leaves a function object in the namespace;
    # model_dump_json() must not crash on it (namespace is repr-coerced).
    code = "def helper(x):\n    return x * 2\nresult = helper(21)"
    r = run_sandboxed(code)
    assert r.success is True and r.result == 42
    payload = r.model_dump_json()  # must not raise
    assert isinstance(payload, str)
    # The function survives in the namespace as a repr string.
    assert "helper" in r.namespace
    assert isinstance(r.namespace["helper"], str)


@pytest.mark.parametrize("base, expected", [(3.0, 3.0 * 2 + 1), (-4.5, -4.5 * 2 + 1)])
def test_functions_see_the_snippets_other_top_level_names(base, expected):
    # Module semantics: a helper (and a lambda) may call another helper and
    # read a top-level name the snippet bound. With a separate locals dict
    # this raised NameError.
    code = (
        "offset = 1\n"
        "def double(x):\n    return 2 * x\n"
        "def step(x):\n    return double(x) + offset\n"
        "f = lambda x: step(x)\n"
        "result = f(base)"
    )
    r = run_sandboxed(code, {"base": base})
    assert r.success is True, r.error
    assert r.result == expected


def test_injected_result_is_not_read_back_unless_reassigned():
    r = run_sandboxed("x = result", {"result": 5})
    assert r.success is True and r.result is None
    r = run_sandboxed("result = result + 1", {"result": 5})
    assert r.success is True and r.result == 6


@pytest.mark.parametrize(
    "code, state, bound",
    [
        ("items.append(1)\ntotal = len(items)", {"items": [7], "unused": 3}, {"total"}),
        ("rate = base * 2\nbase = rate", {"base": 4, "other": "x"}, {"rate", "base"}),
    ],
)
def test_namespace_holds_only_the_codes_own_bindings(code, state, bound):
    r = run_sandboxed(code, state)
    assert r.success is True, r.error
    assert set(r.namespace) == bound


def test_invalid_result_var_raises_sandbox_error():
    with pytest.raises(SandboxError):
        run_sandboxed("result = 1", result_var="not an identifier")


# --- Calls written with a star -------------------------------------------

@pytest.mark.parametrize("code, expected", [
    ("def f(a, b):\n    return a + b\nw = (1, 2)\nresult = f(*w)", 3),
    ("def f(a, b):\n    return a - b\nresult = f(**{'b': 1, 'a': 9})", 8),
    ("def f(a, b, c=0):\n    return a * b + c\nresult = f(*[2, 3], **{'c': 4})", 10),
    ("result = max(*[1, 2, 3])", 3),
    ("result = sorted(*[[2, 1]], **{'reverse': True})", [2, 1]),
    # A function whose own argument is called func is still called by name.
    ("def f(func, x):\n    return func(x)\nresult = f(**{'func': abs, 'x': -7})", 7),
])
def test_a_call_written_with_a_star_runs(code, expected):
    r = run_sandboxed(code)
    assert r.success is True, r.error
    assert r.result == expected


@pytest.mark.parametrize("func, args, kwargs", [
    (divmod, (17, 5), {}), (dict, (), {"func": 1, "args": 2})])
def test_guarded_apply_is_the_plain_call(func, args, kwargs):
    from app.core.sandbox import _guarded_apply

    assert _guarded_apply(func, *args, **kwargs) == func(*args, **kwargs)


#: Every refusal above (and each denied reader of tests/test_run_code_tool.py
#: and tests/test_run_code_holds_nothing.py) that calls something, written
#: plainly and with a star.
_REFUSED_CALLS = [
    ("from os import getcwd\nresult = getcwd()", "from os import getcwd\nresult = getcwd(*[])", "ImportError"),
    ("result = open('secret.txt')", "result = open(*['secret.txt'])", "NameError"),
    ("result = eval('1 + 1')", "result = eval(*['1 + 1'])", "SyntaxError"),
    ("exec('x = 1')", "exec(*['x = 1'])", "SyntaxError"),
    ("result = __import__('os')", "result = __import__(*['os'])", "SyntaxError"),
    ("result = compile('1', 'f', 'eval')", "result = compile(*['1', 'f', 'eval'])", "NameError"),
    ("result = input('x')", "result = input(**{'prompt': 'x'})", "NameError"),
    ("result = breakpoint()", "result = breakpoint(**{})", "SyntaxError"),
    ("result = getattr(1, '__class__')", "result = getattr(*[1, '__class__'])", "NameError"),
    ("result = '{0.__class__}'.format(1)", "result = '{0.__class__}'.format(*[1])", "NotImplementedError"),
    ("result = (1).__class__()", "result = (1).__class__(*[])", "SyntaxError"),
    ("result = _apply_(max, [1])", "result = _apply_(*[max, [1]])", "SyntaxError"),
    ("import numpy\nresult = numpy.loadtxt('f')", "import numpy\nresult = numpy.loadtxt(*['f'])", "AttributeError"),
    ("import numpy\nresult = numpy.genfromtxt('f', dtype=str)",
     "import numpy\nresult = numpy.genfromtxt(*['f'], **{'dtype': str})", "AttributeError"),
    ("import numpy\nnumpy.save('f', 1)", "import numpy\nnumpy.save(*['f', 1])", "AttributeError"),
    ("import numpy\nresult = numpy.lib.npyio.DataSource(None)",
     "import numpy\nresult = numpy.lib.npyio.DataSource(*[None])", "AttributeError"),
    ("from numpy import genfromtxt\nresult = genfromtxt('f')",
     "from numpy import genfromtxt\nresult = genfromtxt(*['f'])", "ImportError"),
    ("import scipy\nresult = scipy.io.loadmat('f')", "import scipy\nresult = scipy.io.loadmat(*['f'])", "ImportError"),
    ("raise Exception('boom')", "raise Exception(*['boom'])", "Exception"),
]


@pytest.mark.parametrize("plain, star, error_type", _REFUSED_CALLS, ids=[p for p, _s, _e in _REFUSED_CALLS])
def test_a_refused_call_is_refused_in_the_same_words_with_a_star(plain, star, error_type):
    """The star reaches nothing the plain call does not: the same exception
    class and the same message, word for word."""
    one, other = run_sandboxed(plain), run_sandboxed(star)
    assert (one.success, one.error_type) == (False, error_type), one.error
    assert (other.success, other.error_type, other.error) == (False, one.error_type, one.error)


@pytest.mark.parametrize("code, says", [
    ("def f(a):\n    return a\nresult = f(a=1, **{'a': 2})", "call() got multiple values for keyword argument 'a'"),
    ("result = dict(b=3, **{'b': 4})", "call() got multiple values for keyword argument 'b'"),
    ("result = max(*5)", "after * must be an iterable, not int"),
    ("result = dict(**[1])", "call() argument after ** must be a mapping, not list"),
])
def test_a_star_call_written_wrong_names_no_part_of_the_platform(code, says):
    r = run_sandboxed(code)
    assert (r.success, r.error_type) == (False, "TypeError") and r.error.endswith(says), r.error
    assert "guarded" not in r.error and "app." not in r.error
