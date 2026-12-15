"""A permanent block on model and network calls in the tests.

Installed for every test by ``tests/conftest.py`` (and reused by
``scripts/workflow_trial.py``). A TCP connection to a host that is not this
machine is refused at httpx's real connection backend — before the socket
opens — with a named error (``NetworkBlockedError``), and every attempt is
recorded. The record is what makes the block hold even when a broad
``except`` swallows the error (the workflow's closing text step,
``app/core/predefined_reasoning.py``, is one such place): the test fails at
teardown if any attempt was left unhandled.

It holds with a provider key set, because the block is at the connection, not
keyed on configuration. It is at httpx's backend only, so:
  * raw DB / Redis sockets (psycopg, redis-py) are untouched, and
  * a test that swaps in its own transport or network backend — a mock, an
    ASGI app, or a fake socket backend — bypasses it and keeps working,
    because its backend is not the real one patched here.
"""
from __future__ import annotations

from typing import List, Tuple

from httpcore._backends.anyio import AnyIOBackend
from httpcore._backends.sync import SyncBackend

#: Hosts that count as "this machine" — a connection to one of these is allowed.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"})


class NetworkBlockedError(RuntimeError):
    """A test tried to open a model or network connection to another machine."""


#: Every blocked attempt this test made: (host, port). ``pop_attempts`` reads
#: and clears it; the conftest fixture fails the test if any are left.
_attempts: List[Tuple[str, int]] = []


def pop_attempts() -> List[Tuple[str, int]]:
    out = list(_attempts)
    _attempts.clear()
    return out


def _is_local(host: str | None) -> bool:
    return (host or "").lower() in LOCAL_HOSTS


def _refuse(host: str, port: int) -> None:
    _attempts.append((host, port))
    raise NetworkBlockedError(
        f"blocked an outgoing connection to {host}:{port}: no model or network "
        f"call may leave this machine in a test. Replace the client with a fake "
        f"(a mock/ASGI transport or a fake socket backend) instead of calling out."
    )


_real_anyio = AnyIOBackend.connect_tcp
_real_sync = SyncBackend.connect_tcp


async def _guarded_anyio(self, host, port, *args, **kwargs):  # type: ignore[no-untyped-def]
    if not _is_local(host):
        _refuse(host, port)
    return await _real_anyio(self, host, port, *args, **kwargs)


def _guarded_sync(self, host, port, *args, **kwargs):  # type: ignore[no-untyped-def]
    if not _is_local(host):
        _refuse(host, port)
    return _real_sync(self, host, port, *args, **kwargs)


def install() -> None:
    """Refuse non-local TCP at httpx's real backends. Idempotent."""
    AnyIOBackend.connect_tcp = _guarded_anyio
    SyncBackend.connect_tcp = _guarded_sync


def uninstall() -> None:
    AnyIOBackend.connect_tcp = _real_anyio
    SyncBackend.connect_tcp = _real_sync
