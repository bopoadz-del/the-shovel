"""One brief, part 4.6 (D4): the user's pick reaches the model as one line
under one heading, read from the picked hat's own manifest; the hat's
guidance text is not sent. No pick, an unknown name, or a hat without a line:
no heading at all. Every input here is built by the test."""
from __future__ import annotations

import pytest

import app.agents.driver.context as ctx
from app.agents import catalog

_HATS = sorted({h["discipline"] for h in ctx.hats()})


def _manifest(discipline):
    return next(h for h in catalog.list_hats() if h.discipline.value == discipline)


def test_every_hat_declares_one_line():
    # The line is the whole hat as the model hears it: one line, never empty.
    assert len(_HATS) >= 2
    for d in _HATS:
        line = ctx.point_of_view(d)
        assert line and "\n" not in line, d


@pytest.mark.parametrize("pick", _HATS[:2] + _HATS[-1:])
def test_the_pick_is_one_line_under_the_heading(pick):
    content = ctx.system_message("proj-pov", None, pick)["content"]
    line = _manifest(pick).point_of_view.strip()
    assert f"{ctx.POINT_OF_VIEW_HEAD}\n{line}" in content
    assert content.count(ctx.POINT_OF_VIEW_HEAD) == 1
    # Only the picked hat's line: no other hat's line rides with it.
    for other in _HATS:
        if other != pick:
            assert ctx.point_of_view(other) not in content


@pytest.mark.parametrize("pick", _HATS[:2])
def test_the_guidance_text_is_not_sent(pick):
    guidance = (_manifest(pick).system_prompt_guidance or "").strip()
    content = ctx.system_message("proj-pov", None, pick)["content"]
    assert guidance.split("\n")[0][:40] not in content
    assert "You are wearing the" not in content


@pytest.mark.parametrize("pick", [None, "", "no-such-view"])
def test_no_pick_no_line(pick):
    content = ctx.system_message("proj-pov", None, pick)["content"]
    assert ctx.POINT_OF_VIEW_HEAD not in content
    assert ctx.point_of_view(pick) is None


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_hat_without_a_line_gives_none(monkeypatch, blank):
    d = _HATS[0]
    monkeypatch.setattr(_manifest(d), "point_of_view", blank)
    assert ctx.point_of_view(d) is None
    assert ctx.POINT_OF_VIEW_HEAD not in ctx.system_message("proj-pov", None, d)["content"]

