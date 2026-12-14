"""Every hat and every pack that carries a hat's guidance holds the one
general pointer for figures, in the guidance (what the model reads with the
hat; the hat's rules are stamped into every skill line, so a rule edit is the
owner's re-stamp, not this file's).

A figure is found where the project keeps it (the source map), the general
norms are the declared fallback, more than one figure found means the user
chooses, and the user's figure wins. The rules and guidance name where a
figure is found, never the figure, and nothing of one project.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted(p.stem for p in (ROOT / "catalogue_packs").glob("*.json") if p.stem != "schema")
HATS = sorted(p.name for p in (ROOT / "app" / "agents" / "manifests").glob("fork.*.json"))

SOURCE_MAP = "knowledge:where_to_find_it"
CHOOSE = "list each with its source and let the user choose"
USER_WINS = "the user's figure wins"
# Retired from the guidance. The same words still in a hat's rules wait for
# the owner's re-stamp of that hat's skill lines.
RETIRED = ("never assume a value",)
# General shapes of a project's own words: a document code, a segment or a
# chainage by number. Never one project's name.
PROJECT_WORDS = (r"[A-Z]{2}-[A-Z]{3}-\d{3}-", r"DD-\d{4}-\d{3}", r"(?i)\bsegment\s+\d+",
                 r"(?i)\bchainage\s+\d+")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pack(name):
    return _load(ROOT / "catalogue_packs" / f"{name}.json")


def _hat(name):
    return _load(ROOT / "app" / "agents" / "manifests" / name)


def _pack_texts(name):
    pack = _pack(name)
    return [("guidance", pack.get("guidance") or "")] + [("rule", r) for r in pack.get("rules") or []]


def _hat_rules(name):
    return (_hat(name).get("playbook") or {}).get("rules") or ""


def _is_pointer(text):
    return SOURCE_MAP in text and CHOOSE in text and USER_WINS in text


def test_there_are_nine_packs_and_nine_hat_files():
    assert len(PACKS) == 9 and len(HATS) == 9, (PACKS, HATS)


GUIDED = [name for name in PACKS if "guidance" in _pack(name)]


@pytest.mark.parametrize("name", PACKS)
def test_the_packs_that_carry_guidance_are_three(name):
    """Exactly the three packs that mirror a hat's guidance carry one."""
    assert len(GUIDED) == 3, GUIDED
    assert (name in GUIDED) == (name in ("commercial", "planning", "quantities")), name


@pytest.mark.parametrize("name", GUIDED)
def test_every_pack_guidance_has_the_pointer_with_the_choose_rule(name):
    assert _is_pointer(_pack(name)["guidance"]), name


@pytest.mark.parametrize("name", HATS)
def test_every_hat_guidance_carries_the_pointer_to_the_model(name):
    assert _is_pointer(_hat(name).get("system_prompt_guidance") or ""), name


@pytest.mark.parametrize("name", PACKS)
def test_no_digit_in_a_pack_rule_or_guidance(name):
    hits = [(where, t) for where, t in _pack_texts(name) if re.search(r"\d", t)]
    assert hits == []


@pytest.mark.parametrize("name", HATS)
def test_no_digit_in_a_hat_rule(name):
    assert not re.search(r"\d", _hat_rules(name)), _hat_rules(name)


@pytest.mark.parametrize("name", PACKS)
def test_no_project_words_in_a_pack_rule_or_guidance(name):
    hits = [(where, pat) for where, t in _pack_texts(name) for pat in PROJECT_WORDS if re.search(pat, t)]
    assert hits == []


@pytest.mark.parametrize("name", HATS)
def test_no_project_words_in_a_hat_rule_or_guidance(name):
    texts = [_hat_rules(name), _hat(name).get("system_prompt_guidance") or ""]
    assert [pat for t in texts for pat in PROJECT_WORDS if re.search(pat, t)] == []


@pytest.mark.parametrize("name", GUIDED)
def test_no_retired_line_is_left_in_a_pack_guidance(name):
    assert [p for p in RETIRED if p in _pack(name)["guidance"]] == []


@pytest.mark.parametrize("name", HATS)
def test_no_retired_line_is_left_in_a_hat_guidance(name):
    assert [p for p in RETIRED if p in (_hat(name).get("system_prompt_guidance") or "")] == []


@pytest.mark.parametrize("ident", sorted({m for name in HATS for m in re.findall(
    r"knowledge:(\w+)", _hat(name).get("system_prompt_guidance") or "")}))
def test_a_knowledge_file_a_rule_names_exists(ident):
    assert (ROOT / "docs" / "knowledge" / f"{ident}.md").is_file(), ident
