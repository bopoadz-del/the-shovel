"""Regression tests for recently hardened API behavior."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests._dev_key import DEV_KEY


client = TestClient(app, headers={"Authorization": "Bearer " + DEV_KEY})


def _dev_key_opens(monkeypatch, environment) -> tuple:
    """Whether each door takes the development key in ``environment``: the
    API-key check, the auth block and the key list a fresh process loads."""
    from app.core.auth import APIKeyAuth, dev_key
    from app.infra.auth import AuthBlock

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    if environment is None:
        monkeypatch.delenv("ENV", raising=False)
    else:
        monkeypatch.setenv("ENV", environment)
    block = AuthBlock.__new__(AuthBlock)
    block.memory_block = None
    return (dev_key() == DEV_KEY, asyncio.run(block._validate_key(DEV_KEY))["valid"],
            DEV_KEY in APIKeyAuth()._keys)


@pytest.mark.parametrize("environment", ["production", "Production", "staging", "", None])
def test_dev_key_is_rejected_in_production(monkeypatch, environment):
    """Development auth bypass must never work in production mode, nor where
    the environment is not named."""
    assert _dev_key_opens(monkeypatch, environment)[:2] == (False, False)


@pytest.mark.parametrize("environment", ["development", "testing"])
def test_dev_key_is_allowed_only_in_development(monkeypatch, environment):
    """Development auth shortcut should stay available for local development."""
    assert _dev_key_opens(monkeypatch, environment)[:2] == (True, True)
    monkeypatch.delenv("CEREBRUM_DEV_KEY")  # no key configured: none is accepted
    assert _dev_key_opens(monkeypatch, environment)[:2] == (False, False)


def test_v1_block_detail_route_uses_block_info_handler():
    """The v1 block detail route should resolve through the same handler as /blocks/{name}."""
    response = client.get("/v1/blocks/chat")

    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "chat"
    assert data["config"]["version"] == "3.0.0"
