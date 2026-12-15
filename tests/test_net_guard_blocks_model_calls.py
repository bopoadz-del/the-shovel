"""The permanent model/network block holds — including with a provider key set.

No model or network call leaves this machine in a test: ``complete``,
``complete_json`` and the streaming egress all stop at httpx's real connection
backend (tests/_net_guard.py), and the attempt is recorded so a swallowed
block still shows. A dummy key is set to prove the block is not merely "no key
configured".
"""
import pytest

from tests import _net_guard


@pytest.fixture(autouse=True)
def _provider_key_is_set(monkeypatch):
    # The block must hold with a key in the environment, not only without one.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-not-a-real-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-not-a-real-key")


@pytest.mark.asyncio
async def test_complete_is_blocked_before_it_leaves():
    from app.core import llm_client

    with pytest.raises(Exception):
        await llm_client.complete([{"role": "user", "content": "hello"}])
    assert _net_guard.pop_attempts(), "complete() opened a connection off this machine"


@pytest.mark.asyncio
async def test_complete_json_is_blocked_before_it_leaves():
    from app.core import llm_client

    with pytest.raises(Exception):
        await llm_client.complete_json("system", "user")
    assert _net_guard.pop_attempts(), "complete_json() opened a connection off this machine"


@pytest.mark.asyncio
async def test_streaming_is_blocked_before_it_leaves():
    from app.core import llm_client

    with pytest.raises(Exception):
        async for _chunk in llm_client.provider_stream(
            "https://api.example-provider.com/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            {"Authorization": "Bearer dummy-not-a-real-key"},
        ):
            pass
    assert _net_guard.pop_attempts(), "the streaming call opened a connection off this machine"


@pytest.mark.asyncio
async def test_the_block_raises_a_named_error_at_the_connection():
    # At the connection point the error is the named NetworkBlockedError (a
    # higher layer may wrap it, but the block itself is explicit).
    from httpcore._backends.anyio import AnyIOBackend

    with pytest.raises(_net_guard.NetworkBlockedError):
        await AnyIOBackend().connect_tcp("api.example-provider.com", 443)
    assert _net_guard.pop_attempts()


def test_a_local_connection_is_not_blocked():
    # A connection to this machine is allowed through the guard — so the
    # in-process client and local services keep working. Nothing listens on
    # port 9 here, so the real connect fails, but NOT as a NetworkBlockedError.
    from httpcore._backends.sync import SyncBackend

    with pytest.raises(Exception) as ei:
        SyncBackend().connect_tcp("127.0.0.1", 9, timeout=0.5)
    assert not isinstance(ei.value, _net_guard.NetworkBlockedError)
    assert not _net_guard.pop_attempts(), "a local connection was wrongly recorded as blocked"
