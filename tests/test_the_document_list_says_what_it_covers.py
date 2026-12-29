"""The document list says what it covers: every document this chat can reach,
so a file name or a type it does not show is not here to be opened or
searched. One sentence, the same words wherever the model reads of the tool."""
import json
import os

import pytest

from app.agents.driver import catalogue, kernel_packs
from app.agents.driver import catalogue_files as cf

TOOL = "tool:list_project_documents"
SAID = ("The list is every project and Master Corpus document this chat can reach: a file name or "
        "type it does not show cannot be opened or searched here.")


def _offered():
    from app.agents.runtime import Agent

    agent = Agent(name="a", description="d", system_prompt="s", allowed_blocks=[])
    return {t["function"]["name"]: t["function"]["description"] for t in agent.tool_definitions(project_id="p1")}


def _pack_lines():
    return {line["id"]: line for pack in kernel_packs.load(kernel_packs.packs_dir()).values()
            for part in kernel_packs.LINE_PARTS for line in pack.get(part) or []}


@pytest.mark.parametrize("where", ["offered description", "catalogue hint", "pack line", "lookup"])
def test_the_same_sentence_is_in_every_place_once(where):
    text = {"offered description": lambda: _offered()["list_project_documents"],
            "catalogue hint": lambda: cf.load(cf.files_dir())[TOOL]["hints"]["purpose"],
            "pack line": lambda: _pack_lines()[TOOL]["purpose"],
            "lookup": lambda: catalogue.lookup([TOOL])["entries"][0]["when_to_use"]}[where]()
    assert text.encode("utf-8").count(SAID.encode("utf-8")) == 1
    assert text.count("The list is every") == 1


@pytest.mark.parametrize("where", ["offered descriptions", "catalogue files", "pack lines"])
def test_no_other_tool_says_it(where):
    texts = {"offered descriptions": lambda: _offered(),
             "catalogue files": lambda: {i: json.dumps(d, ensure_ascii=False) for i, d in cf.load(cf.files_dir()).items()},
             "pack lines": lambda: {i: json.dumps(d, ensure_ascii=False) for i, d in _pack_lines().items()}}[where]()
    assert [i for i, text in texts.items() if "The list is every" in text] in ([TOOL], ["list_project_documents"])


@pytest.mark.parametrize("check", [cf.drift, kernel_packs.check])
def test_the_files_and_the_packs_agree_with_the_code(check):
    assert os.path.isdir(cf.files_dir()) and check() == []
