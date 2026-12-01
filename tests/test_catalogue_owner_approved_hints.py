"""The owner's approval of formula hints: the files pinned below say
``approved: true`` and nothing else in them changed.

* exactly the pinned files are approved; every other shipped file is not;
* each approved hint reaches its formula's entry (``when_to_use`` /
  ``when_not``) through the catalogue the model reads (``catalogue.entries``
  and ``catalogue.lookup``), and is no longer a gap there;
* an unapproved file's written purpose reaches nothing;
* an approved file whose facts no longer agree with the code is not applied;
* the hint text of each is the text the owner read: each file's hint
  (everything but ``approved``) hashes to the value computed from main before
  the approval, so a changed character makes the file unapproved work again.

Every broken file here is a private copy built by the test.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil

import pytest

from app.agents.driver import catalogue
from app.agents.driver import catalogue_files as cf
from app.agents.core import tool_registry
from app.lib import formula_registry

#: id -> sha256 of the file's hint without ``approved`` (json, sorted keys).
#: The first seven are the owner's approval of c826083 (unchanged). The eleven
#: stage 1 formulas after them are PENDING the owner's approval in the draft PR
#: that added them (their pack words and a worked example); the PR body lists them.
#: The fifteen stage 1 knowledge items after those are PENDING the same way
#: (their purpose from the knowledge entry's own statement or document lede).
#: The four stage 1 retrieval tools after those are PENDING the same way.
#: The links (``hints.links``) added to the eleven formulas and fifteen knowledge
#: items are PENDING the same way: their pins were recomputed with the links in.
APPROVED_HINT_SHA256 = {
    "formula:rebar_weight": "347ed3e0891157f33f72ffefd4accc57ebf476d94ebd201d66149272ecd5fffc",
    "formula:rebar_by_area": "c4ad75bf74bfddc6908d2f3a05b2a544a11696105797e5c0435214997430cbeb",
    "formula:cpm_network": "6c11e2e07af0fee94d6f1ec9a8ae237dd6da4aa27b77d5229db8dfc6eafde159",
    "formula:critical_path_float": "0393ef16fe0bbfab28015bc20a1f4ae8e05e350b348ec239edb6563a5e1c750c",
    "formula:concrete_volume": "9b78eea37c1842d7b8f7e53bbe023204a3fae6556968f64d08cb319b39c5d5bf",
    "formula:excavation_volume": "a7b1313e280bb860090a334096e27fed547524635069b6f9293d1daa2ac3def7",
    "formula:backfill_volume": "8fbf52d91cb8644a9f25232ca98f99d419957e7da6d23c7f71a111a6cdc5774f",
    "formula:delay_damages_daily": "2c55d927548196ead7a788c668b64d5db590b277bee0017824b93f987ac584ba",
    "formula:unit_cost_total": "e466d8c98b6042415b247ca7f959bd9e562a1594c3884343c021cc4de56ea495",
    "formula:calculate_evm": "d76aba9b1ba9d602df0f0085e629b13804b79dc2cd89c333939549829e85aeb6",
    "formula:progress_kpi": "a9595dc92161f2d1c33156ce0bb8987c900c0f447bb308c182f47983b999e4fc",
    "formula:interim_payment_to_date": "3923ff6e6c3cd90e8ab87706b8a2e3deb1364bfe1813d5aec0052bc97b17bf20",
    "formula:calculate_payment": "9dec56385bfaac643ec5f83788d8e83df14a9d7541f747f0f4cdfa41426684ce",
    "formula:calculate_interim_payment": "c1dc5bf63aa4cb6eb3563d2571ba8b2079be3cc0676823ebdab77af6f66d4b79",
    "formula:progress_quantity": "39a48a927c0a8dffb7ab694d8c4fded6a995ca505294cd9da7c694c6490ac6e1",
    "formula:productivity_manpower_duration": "61071fa8e523396c66165cbe0c37a6a0c950b2a8344ec1ff183c7aa66de0f527",
    "formula:crew_sizing": "0fd4bb0a132e9cf172f1d06b04629be0be54de4b81978552d0d46b9cff11c413",
    "formula:arithmetic_step": "fdf7e0578eb99b6ce0b88579b6350f1cab822206fa7a49e6c16f676b27d688a4",
    "knowledge:equipment.required_daily_rate": "451ead8d6b23a0c8301badbd8c7957c77a057199c339e450907b56d3a6b24045",
    "knowledge:equipment.required_hourly_rate": "cc93996ddd3353b8ab1a69758ce424b9cfb39454a23fa29b260c878a28aaef13",
    "knowledge:equipment.shift_quantity": "e85a624b5940bf65ffabce686282676a8f794ec8f7890b09870169d163b9dc34",
    "knowledge:equipment.machines_required": "7f49067bbbad956d3ef2ce4981b9c40df25fd939b2003301d9e4899f32ac5132",
    "knowledge:equipment.cycle_production": "26fccc3f356c699f67d1f94194f2b1450b9b4c57f97fb175b3c9f7090aeb535d",
    "knowledge:equipment.truck_cycle_time": "da6d502b15273898a9f3d0e7d056eb1dd3bb85165602a11e1144bac6993e1b16",
    "knowledge:earthworks.equipment_by_haul": "872dc84eab62ad6757d36b41459f3b0a7300021046f07ef1f0746f58826788a7",
    "knowledge:earthworks.production_rates": "a0a08b378a2c945aabfdfcfce98e1a12174b4cf804cc07ac976bd0316d2b3c09",
    "knowledge:thermal.core_temp_limit": "a5698176764ec2cafa0e6181cbe43c71b43ce753d71e3657bca4d9faf57ead32",
    "knowledge:thermal.monitoring_protocol": "f70941312e8f4f874812d7346f4eef9d8c13bd8f6780c9f4f8b9de5e646b98f0",
    "knowledge:fidic_2017_administration": "a59e6bb3aeea3b36f62af52bb58b183d8ef155b5cc79a78e59df7b673ab4d381",
    "knowledge:fidic_contracts_red_white": "120840fa47b38829f271f78cefeea4b4e83ffb67b427bfd73c6007cc380c20c0",
    "knowledge:procurement.interim_payment_flow": "ef7f02cf1f663d1dc321b27761a6ac2045844e816a63a16051a43d2fd01bff05",
    "knowledge:boq_units_of_measurement": "519265d3179c15b3f1411e95d323b9730538a5411e42fbf717db88a77833534a",
    "knowledge:cesmm4_classification_guide": "c47a988881c65b0a7df6b5ceaaa0cbf80072e952d8ee263050b6913d5c51da69",
    "tool:search_project_documents": "7c12bfaf7be45cfda60729f385f0c64400ba18ebb8a738d5c1d4ed6fde7b4e35",
    "tool:search_general_knowledge": "80e484afec4d277e2dfd0320cea461fedb5e281f559a9bd5c1cf11ecfd39a798",
    "tool:bill_rows_read": "baffc224eee986f97c2751c403b11f7b3a5f65c99e5130886d43cc707b8f2fe2",
    "tool:bill_rows_aggregate": "50e78d0eec033ad436d14114b7c680b51d6ef6588e85cf8b7cbd13bce460b0bf",
}
APPROVED = sorted(APPROVED_HINT_SHA256)


def _hint_sha256(doc):
    hint = {k: v for k, v in doc["hints"].items() if k != "approved"}
    return hashlib.sha256(json.dumps(hint, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def shipped():
    return cf.load()


@pytest.fixture(scope="module")
def entries():
    return {e["id"]: e for e in catalogue.entries()}


@pytest.mark.parametrize("flag", [True, False])
def test_exactly_the_pinned_files_are_approved(shipped, flag):
    having = sorted(i for i, doc in shipped.items() if doc["hints"]["approved"] is flag)
    wanted = APPROVED if flag else sorted(i for i in shipped if i not in APPROVED_HINT_SHA256)
    assert having == wanted
    assert len(having) == (len(APPROVED) if flag else len(shipped) - len(APPROVED)) and having


@pytest.mark.parametrize("unapprove", [None, "formula:concrete_volume"])
def test_the_files_agree_with_the_code(tmp_path, unapprove):
    # An approved file is applied only while its facts are the code's; the
    # approval flag is a hint, so taking it back moves no fact.
    root = tmp_path / "catalogue"
    shutil.copytree(cf.files_dir(), root)
    if unapprove:
        path = root / cf.path_of("formula", unapprove)
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["hints"]["approved"] = False
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert cf.load(str(root))[unapprove]["hints"]["approved"] is False
    assert cf.drift(str(root)) == []


@pytest.mark.parametrize("entry_id", APPROVED)
def test_the_hint_text_is_the_text_the_owner_read(shipped, entry_id):
    assert _hint_sha256(shipped[entry_id]) == APPROVED_HINT_SHA256[entry_id]


@pytest.mark.parametrize("entry_id, field", [
    ("formula:excavation_volume", "purpose"),
    ("formula:interim_payment_to_date", "difference"),
    ("tool:bill_rows_read", "how"),
    ("tool:search_general_knowledge", "how"),
])
def test_one_changed_character_breaks_the_pin(shipped, entry_id, field):
    doc = copy.deepcopy(shipped[entry_id])
    if field == "purpose":
        doc["hints"]["purpose"] = doc["hints"]["purpose"][:-1] + "!"
    elif field == "difference":
        doc["hints"]["not_to_be_confused_with"][0]["difference"] += " "
    else:
        doc["hints"]["question_kinds"][-1]["how"] += " "
    assert _hint_sha256(doc) != APPROVED_HINT_SHA256[entry_id]
    # The approval flag alone is outside the pin.
    doc = copy.deepcopy(shipped[entry_id])
    doc["hints"]["approved"] = not doc["hints"]["approved"]
    assert _hint_sha256(doc) == APPROVED_HINT_SHA256[entry_id]


def _declared(entry_id):
    """The entry's own registry declaration (when_to_use, when_not,
    examples): a formula's in the formula registry, a tool's in the tool
    registry; a knowledge entry declares none."""
    kind, name = entry_id.split(":", 1)
    spec = (formula_registry.get(name) if kind == "formula"
            else tool_registry.get(name) if kind == "tool" else None)
    if spec is None:
        return "", "", []
    return spec.when_to_use, spec.when_not, [dict(e) for e in spec.examples]


@pytest.mark.parametrize("entry_id", APPROVED)
def test_each_approved_hint_reaches_its_entry(shipped, entries, entry_id):
    use, avoid = cf.hint_text(shipped[entry_id])
    entry = entries[entry_id]
    assert use and use.startswith(shipped[entry_id]["hints"]["purpose"].strip())
    # A registry's own declaration is never replaced (``enrich``): the file's
    # text fills only what the registry leaves empty.
    declared_use, declared_not, declared_examples = _declared(entry_id)
    assert entry["when_to_use"] == (declared_use or use)
    # Each neighbour the owner read is named in when_not with its difference.
    if not declared_not:
        for neighbour in shipped[entry_id]["hints"]["not_to_be_confused_with"]:
            assert f"{neighbour['id']} ({neighbour['difference']})" in entry["when_not"]
    assert entry["when_not"] == (declared_not or avoid)
    assert "when_to_use" not in entry["gaps"]
    assert ("when_not" in entry["gaps"]) is (not entry["when_not"])
    # The worked example reaches the entry where the registry declares none.
    assert entry["examples"] == (declared_examples or cf.example_shown(shipped[entry_id]))
    assert ("examples" in entry["gaps"]) is (not entry["examples"])


@pytest.mark.parametrize("ids", [
    ["formula:excavation_volume", "formula:backfill_volume"],
    ["formula:calculate_interim_payment", "formula:interim_payment_to_date"],
    ["knowledge:equipment.cycle_production", "knowledge:equipment.machines_required"],
    ["formula:interim_payment_to_date", "knowledge:procurement.interim_payment_flow"],
    ["tool:bill_rows_read", "tool:bill_rows_aggregate"],
    ["tool:search_project_documents", "tool:search_general_knowledge"],
])
def test_a_lookup_hands_the_model_the_approved_hints(shipped, ids):
    found = {e["id"]: e for e in catalogue.lookup(ids)["entries"]}
    assert sorted(found) == sorted(ids)
    for entry_id in ids:
        use, avoid = cf.hint_text(shipped[entry_id])
        declared_use, declared_not, _ = _declared(entry_id)
        assert found[entry_id]["when_to_use"] == (declared_use or use)
        assert found[entry_id]["when_not"] == (declared_not or avoid)
        # The approved purpose is the line the index shows.
        assert found[entry_id]["for"] == catalogue._one_line(shipped[entry_id]["hints"]["purpose"])


def _unapproved_with_a_purpose(shipped, count):
    picked = sorted(i for i, d in shipped.items()
                    if not d["hints"]["approved"] and d["hints"]["purpose"].strip())
    assert len(picked) >= count
    return picked[:count]


def test_an_unapproved_purpose_reaches_nothing(shipped, entries):
    for entry_id in _unapproved_with_a_purpose(shipped, 2):
        entry = entries[entry_id]
        purpose = shipped[entry_id]["hints"]["purpose"].strip()
        assert purpose not in (entry["when_to_use"] or "")
        assert purpose not in (entry["when_not"] or "")


@pytest.mark.parametrize("entry_id", ["formula:rebar_weight", "formula:cpm_network"])
def test_an_approved_file_whose_facts_changed_is_not_applied(shipped, entries, entry_id):
    files = copy.deepcopy(shipped)
    files[entry_id]["facts"]["name"] += " (changed in code)"
    # What enrich is given: the entry as the registries declare it.
    bare = {e["id"]: e for e in catalogue.registry_entries()}[entry_id]
    bare["when_to_use"], bare["when_not"] = "", ""
    bare["gaps"] = sorted(set(bare["gaps"]) | {"when_to_use", "when_not"})
    (out,) = cf.enrich([bare], files)
    assert out["when_to_use"] == "" and out["when_not"] == ""
    assert {"when_to_use", "when_not"} <= set(out["gaps"])
    # The same entry with the file as shipped takes the hint.
    (out,) = cf.enrich([bare], shipped)
    assert out["when_to_use"] == cf.hint_text(shipped[entry_id])[0]
