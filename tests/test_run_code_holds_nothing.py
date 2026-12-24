# tests/test_run_code_holds_nothing.py
import os, pytest
from app.core.sandbox_process import run_in_process

REACH = [
    'import numpy\nresult = str(numpy.genfromtxt("/proc/self/stat", dtype=str, delimiter=" ", comments=None))',
    'import numpy\nresult = str(numpy.loadtxt("/etc/hostname", dtype=str))',
    'from numpy import genfromtxt\nresult = str(genfromtxt("/etc/hostname", dtype=str))',
    'import numpy\nnumpy.save("/tmp/run_code_wrote.npy", numpy.arange(3))\nresult = 1',
    'import numpy\nresult = numpy.lib.npyio.DataSource(None).exists("https://example.com")',
]

@pytest.mark.parametrize("code", REACH)
def test_no_file_and_no_network(code):
    out = run_in_process(code, {}, 10)
    assert out["success"] is False and out["error_type"] != "SandboxUnavailable"
    assert not os.path.exists("/tmp/run_code_wrote.npy")

def test_a_sum_written_with_plus_equals_runs():
    out = run_in_process("total = 0\nfor x in rows:\n    total += x\nresult = total", {"rows": [1, 2, 3]}, 10)
    assert out["success"] and out["result"] == 6
