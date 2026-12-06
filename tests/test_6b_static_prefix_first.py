"""6b latency lever (i): static-prefix-first ordering (ORDERS_31OCT_1525Z).

The driver system message leads with the STATIC block (intro, standing rules,
the catalogue index; the user's point-of-view line after it) -- identical across projects and
turns -- and ends with the per-project profile. Two different projects therefore
share that whole static lead as a common prefix, which is what the provider's
prefix cache keys on. A regression that moves the per-project profile back to
the front would shorten the shared prefix (it would diverge before the static
block), reddening these tests.
"""
from __future__ import annotations

import os

import pytest

# Dotted import so CI-M selects this for app.agents.driver.context::system_message.
import app.agents.driver.context as ctx

_HATS = sorted({h["discipline"] for h in ctx.hats()})


@pytest.mark.parametrize("proj_a, proj_b", [
    ("proj-aaaa", "proj-bbbb"),
    ("proj-cccc", "proj-dddd"),
])
def test_static_lead_is_the_shared_prefix_profile_is_last(proj_a, proj_b):
    a = ctx.system_message(proj_a, None, None)["content"]
    b = ctx.system_message(proj_b, None, None)["content"]
    common = os.path.commonprefix([a, b])
    # The static lead is shared verbatim between two different projects -- this
    # is the prefix the cache reuses. If the profile were first, the strings
    # would diverge before this block and the asserts would fail.
    assert "Standing rules" in common, common[-80:]
    assert "\nYour notes\n" in common, common[-80:]
    # The per-project profile is past the shared lead (project-specific).
    assert proj_a in a and proj_a not in common


@pytest.mark.parametrize("proj", ["proj-eeee", "proj-ffff"])
def test_point_of_view_line_precedes_the_profile(proj):
    pick = next((h for h in _HATS if ctx.point_of_view(h)), None)
    if pick is None:
        pytest.skip("no hat declares a point_of_view line")
    content = ctx.system_message(proj, None, pick)["content"]
    line = ctx.point_of_view(pick)
    # the line is present (kills the `if line:` drop_rule) and sits after the
    # shared lead, before the per-project profile at the end.
    assert line in content
    assert content.index("Standing rules") < content.index(line) < content.rindex(proj)
