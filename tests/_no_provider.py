"""Shared "no provider configured" stand-in for the model egresses.

The permanent net guard (tests/conftest.py) refuses a connection to a provider
host and records it, failing the test at teardown even when a broad ``except``
swallows the error (an agent turn's or a workflow deliverable's closing text
step). A test that drives such a turn but does not itself fake the final model
egress would leak that call. ``install`` puts back the offline behaviour the
suite ran with before (no provider key in CI): the non-streaming egresses raise,
and the streaming egress raises ``ProviderStreamError`` before its first line —
exactly what the real ``provider_stream`` raises on a non-200 — so the turn's
own error handling is unchanged and no socket opens.

Use it in a test that reaches the model only to drive a path whose *result* it
does not assert (the deterministic render / fallback / error line). A test that
asserts real model output should fake the client to RETURN that output instead.
This does NOT touch ``provider_post`` beyond raising, so the provider-client
tests (which call the real egress with a fake backend) must not use it.
"""
from __future__ import annotations


def install(monkeypatch) -> None:
    from app.core import llm_client
    from app.core.llm_client import ProviderStreamError

    def _no_provider(*_a, **_k):
        raise RuntimeError("model disabled in tests (no provider configured)")

    async def _no_stream(*_a, **_k):
        raise ProviderStreamError(0, "model disabled in tests (no provider configured)")
        yield  # pragma: no cover - makes this an (unreached) async generator

    for name in ("complete", "complete_json", "provider_post"):
        monkeypatch.setattr(llm_client, name, _no_provider, raising=False)
    monkeypatch.setattr(llm_client, "provider_stream", _no_stream, raising=False)
