"""What the tests of connecting a phone share: Meta, the page, and the loop's looks."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.core import jwt_auth
from app.core.whatsapp import client, service
from tests.meta_on_this_machine import Meta


@pytest.fixture
def on(kept, monkeypatch):
    monkeypatch.setattr(client, "_BASE", "http://127.0.0.1:9")  # never the real one, whatever a test forgets
    monkeypatch.setattr(service, "PAIR_S", 0.01)


@pytest.fixture(scope="module")
def web():
    from app.main import app

    with TestClient(app) as held:
        yield held


@pytest.fixture
def meta(on, monkeypatch):
    held = Meta()
    monkeypatch.setattr(client, "_BASE", held.url)
    yield held
    held.close()


def signed_in(user):
    return {"Authorization": f"Bearer {jwt_auth.create_token(user['id'], pw_version=user['pw_version'])}"}


def work(clock=None, looks=1):
    """``looks`` looks, each to the end of what it started."""
    clock = clock or (lambda: datetime.now(timezone.utc))

    async def go():
        for _ in range(looks):
            await service.look(clock)
            while running := [*service._serving.values(), *service._replying.values()]:
                await asyncio.wait(running)
                await asyncio.sleep(0)
    asyncio.run(asyncio.wait_for(go(), 30))  # work that starts itself again without end is a fault, not a wait
