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
APPROVED_HINT_SHA256 = {
    "formula:rebar_weight": "347ed3e0891157f33f72ffefd4accc57ebf476d94ebd201d66149272ecd5fffc",
    "formula:rebar_by_area": "c4ad75bf74bfddc6908d2f3a05b2a544a11696105797e5c0435214997430cbeb",
    "formula:cpm_network": "6c11e2e07af0fee94d6f1ec9a8ae237dd6da4aa27b77d5229db8dfc6eafde159",
    "formula:critical_path_float": "0393ef16fe0bbfab28015bc20a1f4ae8e05e350b348ec239edb6563a5e1c750c",
    "formula:concrete_volume": "9b78eea37c1842d7b8f7e53bbe023204a3fae6556968f64d08cb319b39c5d5bf",
    "formula:excavation_volume": "a7b1313e280bb860090a334096e27fed547524635069b6f9293d1daa2ac3def7",
    "formula:backfill_volume": "8fbf52d91cb8644a9f25232ca98f99d419957e7da6d23c7f71a111a6cdc5774f",
    "formula:delay_damages_daily": "32b083898293ce39d3952cf5f6dc8c03aed7f6c22c8240311d8e3cc026092cf6",
    "formula:unit_cost_total": "ffc7e4039eaca7b52dcabe2a0232ce78849a76bd48d07a20b504e766d3fe50b5",
    "formula:calculate_evm": "b76b307e8669b1a10f3a240590962b35ef2ee5bd443a40ac8dd3a69e04fd27d2",
    "formula:progress_kpi": "4b7bbe53f8ccab23cd97f52436cbbfa2a87a76d8f5d0ddcc126c25b20a3cf833",
    "formula:interim_payment_to_date": "2da01f737b9fa818c62cc1e3e1365e38dbf58577fa3bd3ef51defd04b05c04b9",
    "formula:calculate_payment": "f3d75636ab00f0b378c30b2e628d44b6fbf73878e51ac29a8451b13525946ec3",
    "formula:calculate_interim_payment": "9d96ea1a9002a45feca8670b783360521c15f60bfc9e82dbb011d650f21d3a36",
    "formula:progress_quantity": "90004b5729eaff97788252de0165b04b77d8aa0a501202bde852027aeb15bf24",
    "formula:productivity_manpower_duration": "1bb5772845eb21f207db550689ae3c51182cc06483bc12e192890713512b2bef",
    "formula:crew_sizing": "868dbf8d901af289ea4c6bf063bc1c9cd95f5afaeeedfc725ea75030a013ad67",
    "formula:arithmetic_step": "7105c8c2d097b30edce319d46062014a9f44f0e47744d6000eb6c55a37358f2f",
    "knowledge:equipment.required_daily_rate": "3362fcbcc407f5010d510ce529db45647dea586aa96028cd6c634c972aae9271",
    "knowledge:equipment.required_hourly_rate": "a4da88eace141db8fa98e825e071588fd440f942dd61df12b3a1fcd5ea9906b5",
    "knowledge:equipment.shift_quantity": "43a2326a800c8386a135cb5653fee69a698ca56d9c7f126329ad9c7c0706517f",
    "knowledge:equipment.machines_required": "fc6be9a59b7982be27eaeca6742a84b810d242585f4984f99e49f28585e2dc23",
    "knowledge:equipment.cycle_production": "5f07d13cc2459f7235e4beefb51e0d46b3b121309baa2bbb3be7c06ac5b5b462",
    "knowledge:equipment.truck_cycle_time": "7bc5ab0c5d7b878bfda7bab1f4b776f03e48bb3aa20df22dcc76319c1f16a5c6",
    "knowledge:earthworks.equipment_by_haul": "8c05c10e9f4d9e6026546fd5b9da7852ed7e40a3850f2fb965e72faa4057f7f8",
    "knowledge:earthworks.production_rates": "d56404b23d1b7bccae2aac56401c99b39ec3a016d0ef96feb80edadc57815937",
    "knowledge:thermal.core_temp_limit": "05cfb49fea588c4327166e05571e2145d3241807de815818c1c7ba8f8961dc46",
    "knowledge:thermal.monitoring_protocol": "d0024ad102158f6cedb45952ed3601c7c87247bf04ba0ac719964a573694b7fd",
    "knowledge:fidic_2017_administration": "e772b8107fe04c98e88c9e1557faa198afb0b92c501a8af998ce010849f2f4e4",
    "knowledge:fidic_contracts_red_white": "a949145c881d9bc25996cf1c454d066bcec8cc3c395256492a38a0b07e09a104",
    "knowledge:procurement.interim_payment_flow": "16a4acaabc981b1831d7c8549f443f716ad1f465c9104a9a155dbdb5664b1412",
    "knowledge:boq_units_of_measurement": "b8ecb4a92d063ebc64c675c4322ef3de0362692eb847553be4323c72bab5d9cd",
    "knowledge:cesmm4_classification_guide": "1ea8f7f6db39d3c60253a7663d45e3168926df3c54df56020abf1ea16c396029",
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
    bare = copy.deepcopy(entries[entry_id])
    bare["when_to_use"], bare["when_not"] = "", ""
    bare["gaps"] = sorted(set(bare["gaps"]) | {"when_to_use", "when_not"})
    (out,) = cf.enrich([bare], files)
    assert out["when_to_use"] == "" and out["when_not"] == ""
    assert {"when_to_use", "when_not"} <= set(out["gaps"])
    # The same entry with the file as shipped takes the hint.
    (out,) = cf.enrich([bare], shipped)
    assert out["when_to_use"] == cf.hint_text(shipped[entry_id])[0]
