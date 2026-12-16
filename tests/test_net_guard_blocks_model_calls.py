"""The permanent block holds for MODEL/PROVIDER calls — and only for those.

Scoped to the provider egress (owner ruling, 16 Dec, option a): ``complete``,
``complete_json`` and the streaming call are refused at httpx's real connection
backend before a byte leaves, with a provider key set, and the attempt is
recorded so a swallowed block still shows. General external HTTP (a web fetch,
OneDrive, a search, a model download) is NOT a provider host and is never
blocked.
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
async def test_a_provider_host_is_refused_with_a_named_error_at_the_connection():
    # A host reached through the provider egress is refused at the connection
    # with the named NetworkBlockedError (a higher layer may wrap it).
    from httpcore._backends.anyio import AnyIOBackend

    _net_guard.register_provider_url("https://api.some-provider.test/v1/chat/completions")
    with pytest.raises(_net_guard.NetworkBlockedError):
        await AnyIOBackend().connect_tcp("api.some-provider.test", 443)
    assert _net_guard.pop_attempts()


@pytest.mark.asyncio
async def test_a_direct_call_to_the_configured_provider_host_is_blocked():
    # A connection straight to the configured provider host — NOT through
    # provider_post / provider_stream — is refused too, because install() seeds
    # that host from runtime._llm_config(). (The single-egress invariant means
    # the product makes no such direct call, but the boundary is closed anyway.)
    from urllib.parse import urlsplit

    from httpcore._backends.anyio import AnyIOBackend
    from app.agents.runtime import _llm_config

    _net_guard._seed_configured_provider_hosts()  # idempotent; also run at install
    host = (urlsplit(_llm_config()["url"]).hostname or "")
    assert host, "no configured provider host"
    assert _net_guard.is_provider_host(host)
    with pytest.raises(_net_guard.NetworkBlockedError):
        await AnyIOBackend().connect_tcp(host, 443)
    assert _net_guard.pop_attempts()


def test_general_external_http_is_not_a_provider_host():
    # A web fetch / OneDrive / search / model-download host never goes through
    # the provider egress, so it is not a provider host and is never blocked.
    for host in ("example.com", "api.example.com", "graph.microsoft.com",
                 "html.duckduckgo.com", "huggingface.co"):
        assert not _net_guard.is_provider_host(host), host
    assert not _net_guard.pop_attempts()


def test_a_local_connection_is_not_a_provider_host():
    # A connection to this machine (the in-process client, DB, Redis) is never
    # a provider host, so it is never blocked.
    for host in ("127.0.0.1", "localhost", "::1"):
        assert not _net_guard.is_provider_host(host), host
