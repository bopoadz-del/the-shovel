"""scripts/before_push.py of a worktree, its own plan and verdicts, with its steps run side by side:
each test step in shards, every shard and the mutation gate in a worktree of its own.
usage: bp.py <worktree> [minutes]"""
import sys, os, subprocess, threading, time, queue, tempfile, dataclasses, importlib.util
from pathlib import Path
wt = Path(sys.argv[1]).resolve(); minutes = int(sys.argv[2]) if len(sys.argv) > 2 else 60
os.chdir(wt)
spec = importlib.util.spec_from_file_location("bp_mod", wt/"scripts/before_push.py"); bp = importlib.util.module_from_spec(spec); sys.modules["bp_mod"] = bp; spec.loader.exec_module(bp)
git = lambda *a, cwd=wt: subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout
assert not git("status", "--porcelain"), "commit first"
head = git("rev-parse", "HEAD").strip(); print("head", head, flush=True)
SLOTS, SHARDS = 4, 4
free = queue.Queue()
for i in range(SLOTS):
    d = wt.parent/f"slot{i}"
    if not d.exists(): git("worktree", "add", "-q", "--detach", str(d), head)
    subprocess.run(["git", "checkout", "-q", "--force", "--detach", head], cwd=d, check=True); free.put(d)
base = os.environ.get("BP_BASE", "origin/work/whatsapp")
changed = [p for p in bp._git("diff", "--name-only", f"{base}...HEAD").splitlines() if p]
texts = {str(p.relative_to(wt)): p.read_text(encoding="utf-8", errors="replace") for p in sorted((wt/"tests").rglob("test_*.py"))}
tests = bp.tests_for(changed, bp.changed_names(bp._git("diff", f"{base}...HEAD")), texts)
print(f"{len(changed)} changed file(s) against {base}; {len(tests)} test file(s) name the change", flush=True)
steps = bp.plan(base, changed, tests, minutes=minutes)
if "--no-gate" in sys.argv: steps = [s for s in steps if not ("scripts/mutation_gate.py" in s.command and "--lint-only" not in s.command)]
assert sum("pytest" in s.command for s in steps) == 2
# On main too, these two files leave state behind that fails later files of the same process: they go last in their shard.
LAST = {"tests/test_governance.py", "tests/test_migration_0006_photo_chunks.py"}
# Neither do these two pass after them, on main as well: what they count includes what others left.
FIRST = {"tests/test_project_purge.py", "tests/test_stored_data_stays_with_its_owner.py"}
def job(step, tag):
    d = free.get(); log = wt.parent/"order"/"logs"/f"job_{tag}.txt"
    try:
        with tempfile.TemporaryDirectory(dir=wt.parent) as data, open(log, "w") as f:
            env = {**os.environ, **step.env, "DATA_DIR": data, "OMP_THREAD_LIMIT": "1"}
            t = time.monotonic()
            try: rc = subprocess.run(step.command, cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=step.limit or None).returncode; v = bp.verdict(rc, False)
            except subprocess.TimeoutExpired: v = bp.verdict(None, True)
        left = git("status", "--porcelain", cwd=d)
        if left: v = bp.FAIL; open(log, "a").write("\nLEFT CHANGED:\n" + left)
        print(f"  .. {tag} {v} {time.monotonic()-t:.0f}s", flush=True)
        return v, time.monotonic()-t, open(log, errors="replace").read()[-1500:]
    finally: free.put(d)
out = {}
def start(step):
    n = steps.index(step); is_t = "pytest" in step.command
    parts = [sorted(tests[i::SHARDS], key=lambda f: (f in LAST) - (f in FIRST)) for i in range(SHARDS)] if is_t else [None]
    res = [None]*len(parts)
    def go(i, part):
        s = step if part is None else dataclasses.replace(step, command=[c for c in step.command if c not in set(tests)][:3] + part + [c for c in step.command if c not in set(tests)][3:])
        res[i] = job(s, f"{n}_{i}")
    ths = [threading.Thread(target=go, args=(i, p)) for i, p in enumerate(parts) if p is None or p]
    [t.start() for t in ths]; out[n] = (ths, res)
for s in sorted(steps, key=lambda s: ("pytest" in s.command)): start(s)
def run_step(step):
    ths, res = out[steps.index(step)]; [t.join() for t in ths]; res = [r for r in res if r]
    bad = [r for r in res if r[0] != bp.PASS]
    return (bad[0][0] if bad else bp.PASS), max(r[1] for r in res), "\n".join(r[2] for r in (bad or res))
raise SystemExit(bp.run(steps, run_step=run_step, out=lambda l: print(l, flush=True)))
