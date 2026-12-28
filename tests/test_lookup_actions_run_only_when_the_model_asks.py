"""The four lookup and document actions run only when the model asks for one
by name (run_workflow with ``read_by_model``); the chat route's own dispatch
never picks one, so a question about a document stays a question (owner, 27 Dec)."""
from __future__ import annotations

import asyncio

import pytest

import app.core.predefined_reasoning as pr
from app.schemas.project_session import ProjectSession

FOUR = ["benchmark_lookup", "process_contract", "process_specification_full", "spec_analyze"]


class _Container:
    ran: list = []

    def get_actions(self):
        return {name: object() for name in FOUR + ["estimate_costs", "chat"]}

    async def execute(self, envelope, params=None):
        self.ran.append(envelope.get("action"))
        return {"status": "success", "action": envelope.get("action"), "rows": [{"item": "concrete"}]}


@pytest.fixture
def container(monkeypatch):
    _Container.ran = []
    monkeypatch.setattr("app.dependencies.get_block_instance", lambda name: _Container())

    async def _complete(messages, **kw):
        return "the answer"
    import app.core.llm_client as lc
    monkeypatch.setattr(lc, "complete", _complete)
    return _Container


@pytest.mark.parametrize("action", FOUR)
def test_the_model_asking_for_one_by_name_runs_it(container, action):
    out = asyncio.run(pr.run_workflow(action, {"message": "x", "read_by_model": True},
                                      ProjectSession.new("t", "system")))
    assert out["handled"] is True and out["plan_steps"] == [action]
    assert container.ran == [action]


@pytest.mark.parametrize("action", FOUR)
@pytest.mark.parametrize("context", [{"message": "what does the contract say?"},
                                     {"message": "x", "read_by_model": False}])
def test_without_the_model_asking_it_is_not_dispatched(container, action, context):
    out = asyncio.run(pr.run_workflow(action, context, ProjectSession.new("t", "system")))
    assert out == {"handled": False}
    assert container.ran == []


@pytest.mark.parametrize("action", FOUR)
def test_the_models_catalogue_holds_it_and_the_chat_routes_dispatch_does_not(container, action):
    from app.agents.driver import routes
    from app.routers.chat import _predefined_workflows

    assert action in routes.catalogue()
    assert action in pr.container_action_names(for_model=True)
    assert action not in pr.container_action_names()
    assert action not in _predefined_workflows()
    assert "estimate_costs" in _predefined_workflows() and "chat" not in routes.catalogue()


@pytest.mark.parametrize("for_model, count", [(False, 1), (True, 5)])
def test_the_models_count_of_reachable_workflows_holds_the_four(container, for_model, count):
    assert len(pr.container_action_names(for_model=for_model)) == count
    assert pr.workflows_reachable() == len(pr.WORKFLOW_REGISTRY) + 5


class _TwoNames:
    """A container that lists one method under a second name."""

    def __init__(self, own: str, second: str):
        self.own, self.second = own, second

    async def estimate_costs(self, input_data, params):
        return {}

    async def spec_analyze(self, input_data, params):
        return {}

    def get_actions(self):
        return {name: getattr(self, self.own) for name in (self.own, self.second)}


@pytest.mark.parametrize("own, second", [("estimate_costs", "progress_tracker"),
                                         ("spec_analyze", "process_contract")])
def test_two_names_for_one_method_are_one_workflow(monkeypatch, own, second):
    from app.agents.driver import routes

    monkeypatch.setattr("app.dependencies.get_block_instance", lambda name: _TwoNames(own, second))
    assert {own, second} <= pr.container_action_names(for_model=True)
    names = routes.catalogue()
    assert own in names and second not in names


@pytest.mark.parametrize("value, on", [(None, False), ("false", False), ("true", True)])
def test_progress_by_photo_runs_only_while_its_switch_is_on(container, monkeypatch, value, on):
    """Owner, 27 Dec: keep it, turned off. Off, it is refused even when named."""
    monkeypatch.delenv("PHOTO_PROGRESS_ENABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("PHOTO_PROGRESS_ENABLED", value)
    monkeypatch.setattr(container, "get_actions", lambda self: {"track_progress": object()})
    assert pr.model_asked_only() == pr.MODEL_ASKED_ONLY | ({"track_progress"} if on else set())
    assert ("track_progress" in pr.container_action_names(for_model=True)) is on
    assert pr.container_action_names() == set()      # the chat route's own dispatch never holds it
    out = asyncio.run(pr.run_workflow("track_progress", {"message": "x", "read_by_model": True},
                                      ProjectSession.new("t", "system")))
    assert out["handled"] is on and container.ran == (["track_progress"] if on else [])
