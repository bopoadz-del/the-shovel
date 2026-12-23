"""The real page (built React UI, real server, stubbed model held open):
the Stop control a user presses while an answer runs stops that answer.

The press is made the way a person makes it: a pointer press at the centre
of the control as drawn on screen (``page.mouse``, so the browser's own hit
test decides what receives it), and a keyboard press on the focused
control. A Playwright ``locator.click()`` or a jsdom ``fireEvent.click`` is
not enough: both deliver the event to the element they were handed, even
when what is on screen at that point is something else.

Each press must (1) send ``POST /v1/chat/stop`` for the running
conversation, (2) end the page's own stream, and (3) leave the page saying
the answer was stopped. The control carries the visible word Stop.

Requires ``frontend/dist`` and Playwright browsers; regular CI ignores this
directory (``--ignore=tests/browser``).
"""
from __future__ import annotations

import re

import pytest
pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Page, expect  # noqa: E402

from tests.browser.test_ui_phys_nightly import _create_project, _login

pytestmark = pytest.mark.browser

# Any text: the stand-in model is held open before it answers, whatever is asked.
_QUESTION = "A question whose answer takes a while."


def _start_answer(page: Page, base: str, project: str):
    _login(page, base)
    _create_project(page, project)
    box = page.locator(".chat-composer__textarea")
    expect(box).to_be_enabled(timeout=15_000)
    box.fill(_QUESTION)
    box.press("Enter")
    stop = page.locator(".chat-composer__send--stop")
    expect(stop).to_be_visible(timeout=15_000)
    # Let the answer get under way, as a user would before pressing Stop.
    page.wait_for_timeout(1_500)
    return stop


def _assert_stopped(page: Page, stop_requests: list[str]) -> None:
    deadline_ms = 5_000
    page.wait_for_timeout(250)
    waited = 250
    while not stop_requests and waited < deadline_ms:
        page.wait_for_timeout(250)
        waited += 250
    assert stop_requests, "no POST /v1/chat/stop left the page after the press"
    expect(page.locator(".chat-composer__send--stop")).to_have_count(0, timeout=5_000)
    expect(page.get_by_text(re.compile(r"stopped", re.I)).first).to_be_visible(timeout=5_000)


def _watch_stop_requests(page: Page) -> list[str]:
    seen: list[str] = []
    page.on(
        "request",
        lambda req: seen.append(req.url)
        if req.method == "POST" and req.url.endswith("/v1/chat/stop")
        else None,
    )
    return seen


@pytest.mark.timeout(180)
def test_stop_control_shows_the_word_stop(page: Page, held_app):
    stop = _start_answer(page, held_app["base"], "Stop Word UI")
    expect(stop).to_have_text(re.compile(r"\bStop\b"))


@pytest.mark.timeout(180)
def test_pointer_press_on_stop_stops_the_answer(page: Page, held_app):
    seen = _watch_stop_requests(page)
    stop = _start_answer(page, held_app["base"], "Stop Pointer UI")
    box = stop.bounding_box()
    assert box, "the Stop control has no box on screen"
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    _assert_stopped(page, seen)


@pytest.mark.timeout(180)
def test_keyboard_press_on_stop_stops_the_answer(page: Page, held_app):
    seen = _watch_stop_requests(page)
    stop = _start_answer(page, held_app["base"], "Stop Keyboard UI")
    stop.focus()
    page.keyboard.press("Enter")
    _assert_stopped(page, seen)
