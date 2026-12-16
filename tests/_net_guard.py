"""A permanent block on MODEL / PROVIDER network calls in the tests.

Scoped to the provider egress (owner ruling, 16 Dec, option a): a connection to
a *provider host* is refused at httpx's real connection backend before a byte
leaves, with a named error, and every attempt is recorded. A provider host is
one a model call is dispatched to through the single provider egress
(``llm_client.provider_post`` / ``provider_stream``); the guard learns it by
wrapping those two functions. GENERAL external HTTP — a web fetch, OneDrive, a
search, a model download — is NOT blocked: it never goes through the provider
egress, so its host is never a provider host here.

Installed for every test by ``tests/conftest.py`` (and reused by
``scripts/workflow_trial.py``). The record is what makes the block hold even
when a broad ``except`` swallows the error (the workflow's closing text step,
``app/core/predefined_reasoning.py``, is one such place): the test fails at
teardown if any attempt was left unhandled.

It holds with a provider key set, because the block is at the connection, not
keyed on configuration. It is at httpx's backend only, so:
  * raw DB / Redis sockets (psycopg, redis-py) are untouched, and
  * a test that swaps in its own transport or network backend — a mock, an
    ASGI app, or the provider-client tests' fake socket backend — bypasses it,
    because its backend is not the real one patched here.
"""
from __future__ import annotations

import logging
from typing import List, Set, Tuple
from urllib.parse import urlsplit

from httpcore._backends.anyio import AnyIOBackend
from httpcore._backends.sync import SyncBackend

logger = logging.getLogger(__name__)

#: Hosts that count as "this machine" — a connection to one of these is allowed.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"})

#: Hosts a model call has been dispatched to through the provider egress. Only
#: a connection to one of these is refused; everything else goes through.
_PROVIDER_HOSTS: Set[str] = set()


class NetworkBlockedError(RuntimeError):
    """A test tried to open a model/provider connection to another machine."""


#: Every blocked attempt this test made: (host, port). ``pop_attempts`` reads
#: and clears it; the conftest fixture fails the test if any are left.
_attempts: List[Tuple[str, int]] = []


def pop_attempts() -> List[Tuple[str, int]]:
    out = list(_attempts)
    _attempts.clear()
    return out


def _host_of(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except Exception:  # noqa: BLE001 — a malformed URL registers nothing
        return ""


def register_provider_url(url: str) -> None:
    """Mark the host of a provider endpoint so a real connection to it is
    refused. Called by the provider-egress wrappers; exposed for the block's
    own test, which registers a throwaway host to drive the connection guard."""
    host = _host_of(url)
    if host:
        _PROVIDER_HOSTS.add(host)


def is_provider_host(host: str | None) -> bool:
    """Whether a connection to ``host`` is a model/provider call to block.
    Local hosts are never provider hosts, so DB / Redis / ASGI stay open."""
    h = (host or "").lower()
    return h in _PROVIDER_HOSTS and h not in LOCAL_HOSTS


def _refuse(host: str, port: int) -> None:
    _attempts.append((host, port))
    raise NetworkBlockedError(
        f"blocked an outgoing model/provider connection to {host}:{port}: no "
        f"model call may leave this machine in a test. Replace the client with a "
        f"fake (a mock/ASGI transport or a fake socket backend) instead of "
        f"calling out. (General external HTTP is not blocked — only provider "
        f"hosts reached through llm_client.provider_post / provider_stream.)"
    )


_real_anyio = AnyIOBackend.connect_tcp
_real_sync = SyncBackend.connect_tcp


async def _guarded_anyio(self, host, port, *args, **kwargs):  # type: ignore[no-untyped-def]
    if is_provider_host(host):
        _refuse(host, port)
    return await _real_anyio(self, host, port, *args, **kwargs)


def _guarded_sync(self, host, port, *args, **kwargs):  # type: ignore[no-untyped-def]
    if is_provider_host(host):
        _refuse(host, port)
    return _real_sync(self, host, port, *args, **kwargs)


# ── the provider egress: learn the host, then delegate unchanged ────────────
# Wrapping these (rather than blocking them) keeps the provider-client tests,
# which call the real functions with a fake backend, working: they register
# their provider host but never reach the real connection backend.
_real_provider_post = None
_real_provider_stream = None


async def _guarded_provider_post(url, *args, **kwargs):  # type: ignore[no-untyped-def]
    register_provider_url(url)
    assert _real_provider_post is not None
    return await _real_provider_post(url, *args, **kwargs)


async def _guarded_provider_stream(url, *args, **kwargs):  # type: ignore[no-untyped-def]
    register_provider_url(url)
    assert _real_provider_stream is not None
    async for line in _real_provider_stream(url, *args, **kwargs):
        yield line


def _seed_configured_provider_hosts() -> None:
    """Register the configured provider host(s) up front, so a direct call to
    the provider (one that does not go through provider_post / provider_stream)
    is blocked too — not only calls learned through the egress wrappers. The
    single-egress invariant (tests/test_provider_egress_is_single.py) means the
    product has no such direct call, but this closes the boundary either way."""
    try:
        from app.agents.runtime import _llm_config, _llm_fallback_config

        cfg = _llm_config()
        register_provider_url((cfg or {}).get("url", ""))
        register_provider_url((_llm_fallback_config(cfg) or {}).get("url", ""))
    except Exception:  # noqa: BLE001 — best-effort; the egress wrappers also register
        logger.debug("net guard: could not seed configured provider host", exc_info=True)


def install() -> None:
    """Refuse non-local TCP to a provider host at httpx's real backends, and
    wrap the provider egress so provider hosts are learned. Idempotent."""
    global _real_provider_post, _real_provider_stream
    AnyIOBackend.connect_tcp = _guarded_anyio
    SyncBackend.connect_tcp = _guarded_sync

    _seed_configured_provider_hosts()

    from app.core import llm_client

    if getattr(llm_client.provider_post, "_net_guard_wrapped", False) is False:
        _real_provider_post = llm_client.provider_post
        _guarded_provider_post._net_guard_wrapped = True  # type: ignore[attr-defined]
        llm_client.provider_post = _guarded_provider_post  # type: ignore[assignment]
    if getattr(llm_client.provider_stream, "_net_guard_wrapped", False) is False:
        _real_provider_stream = llm_client.provider_stream
        _guarded_provider_stream._net_guard_wrapped = True  # type: ignore[attr-defined]
        llm_client.provider_stream = _guarded_provider_stream  # type: ignore[assignment]


def uninstall() -> None:
    AnyIOBackend.connect_tcp = _real_anyio
    SyncBackend.connect_tcp = _real_sync
    if _real_provider_post is not None:
        from app.core import llm_client

        llm_client.provider_post = _real_provider_post
        llm_client.provider_stream = _real_provider_stream
