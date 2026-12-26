"""The user's Stop ends the turn whatever arrives in the same instant.

``asyncio.wait_for`` on Python 3.11 forgets a cancel that lands while the thing
it waited for has just come in. The Stop said "stopped" and the turn went on
(seen in ``test_stop_ends_the_turns_work`` when a heartbeat met the Stop).

An event is let in, then the turn is stopped ``ticks`` turns of the event loop
later, for each count from none to well past the event's arrival. With
``wait_for`` put back, at least one of those counts leaves the turn running.
"""
import ast
import asyncio
import pathlib

import pytest

from app.core.bounded_wait import within

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
TICKS = range(12)


# First in the file: a wait that gives nothing back would make the turns below spin for ever.
@pytest.mark.parametrize("value, seconds", [(7, 5), ("text", 0.5)])
def test_a_bounded_wait_gives_the_result_or_says_time_is_up(value, seconds):
    async def later():
        await asyncio.sleep(0)
        return value

    async def never():
        await asyncio.Future()

    assert asyncio.run(within(later(), seconds)) == value
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(within(never(), 0.01))


async def _runs_on_after_a_stop(turn, let_in, waits, ticks):
    """Whether ``turn`` still runs once it was cancelled ``ticks`` turns of the
    loop after ``let_in``. ``waits`` says the turn has come to its wait."""
    task = asyncio.create_task(turn())
    while not waits() and not task.done():
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.02)
    assert not task.done()
    let_in()
    for _ in range(ticks):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.05)
    runs_on = not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return runs_on


def _still_running(make):
    """The counts of ticks at which the Stop was lost."""
    async def each():
        return [n for n in TICKS if await _runs_on_after_a_stop(*make(), n)]
    return asyncio.run(each())


@pytest.mark.parametrize("item, seconds", [("event", 5), ({"type": "heartbeat"}, 60)])
def test_a_bounded_wait_never_loses_a_cancel(item, seconds):
    def make():
        queue = asyncio.Queue()

        async def turn():
            while True:
                await within(queue.get(), seconds)
        return turn, lambda: queue.put_nowait(item), lambda: True
    assert _still_running(make) == []


@pytest.mark.parametrize("frame", ['data: {"type": "heartbeat"}\n\n', 'data: {"type": "token", "content": "a"}\n\n'])
def test_the_watchdog_never_loses_the_stop(frame):
    from app.routers.chat_watchdog import guarantee_terminal

    def make():
        come_in = asyncio.Event()

        async def frames():
            yield 'data: {"type": "start"}\n\n'
            await come_in.wait()
            yield frame
            await asyncio.Future()

        async def turn():
            async for _ in guarantee_terminal(frames(), timeout_s=60):
                pass
        return turn, come_in.set, lambda: True
    assert _still_running(make) == []


@pytest.mark.parametrize("event", [{"type": "heartbeat"}, {"type": "token", "content": "a"}])
def test_the_agents_stream_never_loses_the_stop(monkeypatch, event):
    from app.agents.driver import loop as driver_loop
    from app.agents.runtime import Agent

    monkeypatch.setenv("DRIVER_MODE", "on")
    monkeypatch.setenv("CHAT_STREAM_HEARTBEAT_SECONDS", "60")
    agent = Agent(name="stop-test", description="d", system_prompt="x", allowed_blocks=[])
    waiting = {}

    async def held(*_args, **_kwargs):
        waiting["on"] = asyncio.Event()
        yield {"type": "start"}
        await waiting["on"].wait()
        yield event
        await asyncio.Future()

    monkeypatch.setattr(driver_loop, "stream", held)

    def make():
        waiting.clear()

        async def turn():
            async for _ in agent.chat_stream(user_message="q", conversation_id="ws-p-1", api_key="k"):
                pass
        return turn, lambda: waiting["on"].set(), lambda: "on" in waiting
    assert _still_running(make) == []


@pytest.mark.parametrize("written", ["asyncio.wait_for", "asyncio.tasks.wait_for"])
def test_no_wait_in_the_app_can_lose_a_cancel(written):
    """Every bounded wait of the app goes through ``within``."""
    found = [f"{path.relative_to(APP)}:{node.lineno}" for path in APP.rglob("*.py")
             for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(node, ast.Attribute) and ast.unparse(node) == written]
    assert found == []


# ── what each of these waits does when its time runs out ───────────────────

class _Stalled:
    """A started program that never answers."""
    returncode = None

    def __init__(self):
        self.killed = 0

    async def communicate(self):
        await asyncio.Future()

    def kill(self):
        self.killed += 1


@pytest.mark.parametrize("run, starts", [("_execute_javascript", "create_subprocess_exec"),
                                         ("_execute_bash", "create_subprocess_shell")])
@pytest.mark.parametrize("stalls_at", ["the start", "the answer"])
def test_a_program_that_stalls_ends_as_a_time_out(monkeypatch, run, starts, stalls_at):
    import shutil

    from app.blocks import sandbox

    program = _Stalled()

    async def start(*_args, **_kwargs):
        if stalls_at == "the start":
            await asyncio.Future()
        return program

    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(asyncio, starts, start)
    # The outer limit is this and five seconds more.
    monkeypatch.setattr(sandbox, "_subprocess_wall_s", lambda _p: -4.9 if stalls_at == "the start" else 0.05)
    with pytest.raises(sandbox.TimeoutException):
        asyncio.run(getattr(sandbox.SandboxBlock(), run)("echo 1", sandbox.SandboxPolicy()))
    assert program.killed == (0 if stalls_at == "the start" else 1)


@pytest.mark.parametrize("code", ["console.log(1)", "let a = 2"])
def test_javascript_without_its_program_says_so(monkeypatch, code):
    import shutil

    from app.blocks import sandbox

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    out = asyncio.run(sandbox.SandboxBlock()._execute_javascript(code, sandbox.SandboxPolicy()))
    assert out == {"error": "node is not installed", "success": False}


@pytest.mark.parametrize("given", [{"tool": "list"}, {"server": "own-server"}])
def test_an_outside_tool_call_needs_its_server_and_its_tool(given):
    from app.blocks.mcp_consumer import MCPConsumerBlock

    out = asyncio.run(MCPConsumerBlock().process({**given, "command": "no-such-program"}))
    assert out == {"status": "error", "error": "Provide 'server' and 'tool'."}


@pytest.mark.parametrize("chunks, late", [(["a", "b", "c"], {"b"}), (["a", "b"], {"a", "b"})])
def test_a_training_job_counts_the_chunks_that_ran_out_of_time(monkeypatch, tmp_path, chunks, late):
    from app.routers import admin
    from scripts import generate_training_scenarios as gen

    async def one(chunk, _count, _hint):
        if chunk in late:
            raise asyncio.TimeoutError
        return [{"chunk": chunk}]

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(gen, "iter_chunks_for_project", lambda *_a, **_k: iter(chunks))
    monkeypatch.setattr(gen, "_generate_for_chunk", one)
    monkeypatch.setattr(gen, "_validate_scenarios", lambda rows: (rows, {"read": len(rows)}))
    monkeypatch.setitem(admin._TRAINING_JOBS, "j", {})
    asyncio.run(admin._training_job_runner("j", "p-1", 1, 50, 9, "any"))
    job = admin._TRAINING_JOBS["j"]
    kept = len(chunks) - len(late)
    assert (job["status"], job["chunks_done"], job["chunks_skipped"], job["rows_kept"]) == (
        "done", len(chunks), len(late), kept)
    assert job["skip_reasons"] == {"timeout": len(late)}
    assert len(pathlib.Path(job["output_path"]).read_text(encoding="utf-8").splitlines()) == kept


@pytest.mark.parametrize("project", ["p-1", "another"])
def test_a_training_job_with_nothing_to_read_fails_and_names_its_project(monkeypatch, project):
    from app.routers import admin
    from scripts import generate_training_scenarios as gen

    monkeypatch.setattr(gen, "iter_chunks_for_project", lambda *_a, **_k: iter(()))
    monkeypatch.setitem(admin._TRAINING_JOBS, "j", {})
    asyncio.run(admin._training_job_runner("j", project, 1, 50, 9, "any"))
    job = admin._TRAINING_JOBS["j"]
    assert job["status"] == "failed" and project in job["error"] and job["finished_at"]
