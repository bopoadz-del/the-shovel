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
from app.agents.driver import context
from app.agents.core import tool_registry
from app.lib import formula_registry

#: id -> sha256 of the file's hint without ``approved`` (json, sorted keys).
#: The first seven are the owner's approval of c826083 (unchanged). The eleven
#: stage 1 formulas after them are PENDING the owner's approval in the draft PR
#: that added them (their pack words and a worked example); the PR body lists them.
#: The fifteen stage 1 knowledge items after those are PENDING the same way
#: (their purpose from the knowledge entry's own statement or document lede).
#: The four stage 1 retrieval tools after those are PENDING the same way.
#: The document reader and the document list after them are PENDING the same way.
#: The links (``hints.links``) added to the eleven formulas and fifteen knowledge
#: items are PENDING the same way: their pins were recomputed with the links in.
#: The worked examples (``hints.example``) added to the fifteen knowledge items are
#: PENDING the same way: their pins were recomputed with the examples in.
#: The workbook row reader after them is PENDING the same way; the links to the
#: workbook row aggregate added to four progress and payment formulas, and the
#: document reader's workbook line, are PENDING the same way (pins recomputed).
#: The document reader's partial-read rule (a truncated window or partial_read
#: means NOT YET READ; never a claim of absence from a partial read) is
#: PENDING the same way: its pin was recomputed with the new words in.
#: calendar_date_step was approved by the owner on 5 Dec (as it stands:
#: elapsed difference, start day not counted); its pin is added below. Its words
#: gained the step in working days on the owner's order of 24 Dec ("date tool
#: forward in working days"); its pin was recomputed with them in.
#: The last eight below are the stage 1 set the owner approved on 5 Dec
#: (owner approved, 5 Dec, stage 1): the five formulas whose scope sentences
#: and contract-figure rule were pending, and the two FIDIC contract notes
#: and the interim payment flow whose words carry that rule. Their examples
#: are invented figures; no project or document is named.
#: The document reader's name rule and the document list's id (one name for a
#: document) are PENDING the same way: both pins were recomputed with the new words in.
#: The four reading tools (project search, document reader, bill rows, workbook
#: rows) were re-worded on 9 Dec to say what the code does (one search result per
#: document; a long document read from its start only; a bill or sheet row found
#: by a word its own cell prints). Their pins were recomputed with the new words
#: in and are PENDING the owner's read-back, listed in the PR body.
#: concrete_volume, excavation_volume and backfill_volume were re-worded on
#: 12 Dec under the owner's standing policy (call C3: waste_percent, bulking_factor
#: and swell_factor, none assumed when not given); their pins were recomputed with
#: the new purposes in, which match the base pack lines word for word.
#: concrete_volume was re-worded again on 12 Dec (P3, P6, P7: each shape's own
#: sizes required, the rectangular shape and count of 1 taken when not given
#: stated); its pin was recomputed with that purpose in.
#: backfill_volume was re-worded again on 12 Dec (P6, P7: a structure larger
#: than the excavation is refused by name); its pin was recomputed with that
#: purpose in.
#: search_project_documents gained the sentence on a search by document type on the
#: owner's order of 29 Dec, in the owner's words; its pin was recomputed with it in.
#: list_project_documents gained the sentence on what the list covers on the owner's
#: order of 29 Dec, in the owner's words; its pin was recomputed with it in.
APPROVED_HINT_SHA256 = {
    "formula:rebar_weight": "347ed3e0891157f33f72ffefd4accc57ebf476d94ebd201d66149272ecd5fffc",
    "formula:rebar_by_area": "c4ad75bf74bfddc6908d2f3a05b2a544a11696105797e5c0435214997430cbeb",
    "formula:cpm_network": "6c11e2e07af0fee94d6f1ec9a8ae237dd6da4aa27b77d5229db8dfc6eafde159",
    "formula:critical_path_float": "0393ef16fe0bbfab28015bc20a1f4ae8e05e350b348ec239edb6563a5e1c750c",
    "formula:concrete_volume": "adabbce7e7ec091c5f151cbcd0c706360e67e5bdce78a7f95842699194079c07",
    "formula:excavation_volume": "0499d6a457fb956932890f52cd61a2064852ceb79a8185755284816e9d682b42",
    "formula:backfill_volume": "4f1471ac28478bdb17f1e267fa9d465f4ff688fadce88f04f0297f464432beae",
    "formula:unit_cost_total": "e466d8c98b6042415b247ca7f959bd9e562a1594c3884343c021cc4de56ea495",
    "formula:calculate_payment": "0821e6a5527cbd615641f99f1828a88b08cbc58ff6630f1b7a8fc6b83383ef03",
    "formula:progress_quantity": "e2fdbe7c0323e614775496be10522a9ccbc49a2339e7c02255aee147f26a9bb1",
    "formula:productivity_manpower_duration": "61071fa8e523396c66165cbe0c37a6a0c950b2a8344ec1ff183c7aa66de0f527",
    "formula:crew_sizing": "0fd4bb0a132e9cf172f1d06b04629be0be54de4b81978552d0d46b9cff11c413",
    "formula:arithmetic_step": "fdf7e0578eb99b6ce0b88579b6350f1cab822206fa7a49e6c16f676b27d688a4",
    "formula:calendar_date_step": "eeb922a04b7bddf1ac3c10bc338f7ea1b3714cb2ba60c821efdf350a58f885eb",
    "knowledge:equipment.required_daily_rate": "3fa70c6b1efd4f03d08e33d8a44cad77dfd21fee036123a2dcae8a8fd14182da",
    "knowledge:equipment.required_hourly_rate": "66022bac1e51a547d9a616ed04ece27b352414b273069ad51db30fb33f3efc19",
    "knowledge:equipment.shift_quantity": "4607a7dc974a5d71c1b039c68eefe2d53cb5c160c2d21619fb1efd09b1457134",
    "knowledge:equipment.machines_required": "28e234615be4f87dee3e52d35ac08951d8f58e47726d701d785f0e4b6724ae20",
    "knowledge:equipment.cycle_production": "f1364b8ce268cb7eb537b5f3bf0086124ac93f0baabf005dce3ae0144d2cd009",
    "knowledge:equipment.truck_cycle_time": "e6fcda625aff8a017ff8b548400d90d6c2406cad14c8b18fae80d851921cf6cd",
    "knowledge:earthworks.equipment_by_haul": "51370f62ebb6e6853a1a7c382816a5f0dababf2f69aced75ec90ce9896a0860c",
    "knowledge:earthworks.production_rates": "9ed797006e44274c8ebc5fb0d97f6e7155b256f7146f491eee31fe2788334736",
    "knowledge:thermal.core_temp_limit": "ccdee2bdedfc0c7b98f9940e32d8e8fa95b72a47f6702b7cf1265dd7b4096d1c",
    "knowledge:thermal.monitoring_protocol": "398720e18695a2f13a330a59ebb82ad7c12406f26ed5b449aedf0edf862e0524",
    "knowledge:boq_units_of_measurement": "704e49c7194e3f2355ec12596ed4d560d4d9e35e6b0905a0b5d47f4162abfa41",
    "knowledge:cesmm4_classification_guide": "9f5a28ea038d22031f2f9990a24387f5a7f18e20914635bef1dd528928dcc0d5",
    "tool:search_project_documents": "0fab1db1858e7d4733d4a0c9770d094bb57f31ea2d1584e6ff8dd715e16054b6",
    "tool:search_general_knowledge": "80e484afec4d277e2dfd0320cea461fedb5e281f559a9bd5c1cf11ecfd39a798",
    "tool:bill_rows_read": "a85ad4e918cb6a2b843f4490f1f809e1e6c9cb9fd3653d4755eee4f87c88a4bd",
    "tool:bill_rows_aggregate": "50e78d0eec033ad436d14114b7c680b51d6ef6588e85cf8b7cbd13bce460b0bf",
    "tool:fetch_document": "c9b12572b6b41b9086ccf130d131b22057a96c74b06d5b780e31a8fd2edb0396",
    "tool:list_project_documents": "d0ccef84408448847bcd5c2ed7d947e71a88e3a07f58f3c26956b59e2e0f2a5c",
    "tool:table_rows_read": "f7bfdae39b2204f4f634ef72e10558c0d0fcf96f9a5e2291c9c26d5df5b9ea11",
    # owner approved, 5 Dec, stage 1
    "formula:delay_damages_daily": "e8586a61f08d33df2550b413aa44b518ee37903a924789fcbf8b6a9cea8f2fd5",
    "formula:calculate_evm": "85c9b4814caf5249f7c543053bb7b15d01c0fc81923f9a8306b27ee306c25b82",
    "formula:progress_kpi": "35565c736f1fd15d26781d19e123e193806c789439123b67cd316b6d37ff1f5c",
    "formula:interim_payment_to_date": "a606e4ef30db5f40014d429f273c1542e7a0233448c653f77c9f38d8a6f87507",
    "formula:calculate_interim_payment": "32a114118cc40c5d91bf336d8c0701f9072f1d4ee75452af9362e75e67b8285d",
    "knowledge:fidic_2017_administration": "30ec7188ea6a28195a5894a6ac6d10e4bb969d3ea433254296f2e1d112758596",
    "knowledge:fidic_contracts_red_white": "7fb4bb802f61893d22e7473fc0ef650275cc90b67bae87819c3fbb2e7b56dd50",
    "knowledge:procurement.interim_payment_flow": "a3442ae1ff69d3d2c8213ff70a523c2399f208f190e98d0066e7a87b7cd59689",
    # The planning rule in the general knowledge, whatever hat is on (owner,
    # 10 Dec: "the planning rules, they are approved"): a rate or duration from
    # a document or an encoded item first, else a stated ASSUMPTION the user may change.
    "knowledge:productivity_norms_planning_defaults": "fbc4ee9dd0f0443c994c079b91d902ed7fe79607c551191fce5adec7f150559a",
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


@pytest.fixture(scope="module")
def hinted():
    return {e["id"]: e for e in catalogue.hinted_entries()}


def _packed_ids():
    """Ids with an approved, non-stale kernel pack line: the model reads the
    line's words on top of the file's hint (``catalogue_files.apply_pack_lines``)."""
    from app.agents.driver import kernel_packs

    basis = kernel_packs._entries()
    return {key.split("/", 1)[1] for pack in kernel_packs.load().values()
            for key in kernel_packs.approved_lines(pack, basis)}


def _pack_purpose(entry_id):
    """The purpose of the switched-on pack line stamped against ``entry_id``,
    or None when no such line is on."""
    from app.agents.driver import kernel_packs

    basis = kernel_packs._entries()
    for pack in kernel_packs.load().values():
        on = set(kernel_packs.approved_lines(pack, basis))
        for part in kernel_packs.LINE_PARTS:
            for line in pack.get(part) or []:
                if line["id"] == entry_id and f"{part}/{entry_id}" in on:
                    return line["purpose"]
    return None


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
    ("formula:calculate_payment", "difference"),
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
def test_each_approved_hint_reaches_its_entry(shipped, entries, hinted, entry_id):
    use, avoid = cf.hint_text(shipped[entry_id])
    # An entry whose pack line is switched on reads that line on top of the
    # hint; the hint itself reaches the entry the line is stamped against.
    entry = (hinted if entry_id in _packed_ids() else entries)[entry_id]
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
    # The file's own when-not words the owner read are in it too.
    if not declared_not and shipped[entry_id]["hints"].get("when_not"):
        assert shipped[entry_id]["hints"]["when_not"].strip() in entry["when_not"]
    assert "when_to_use" not in entry["gaps"]
    assert ("when_not" in entry["gaps"]) is (not entry["when_not"])
    # The worked example reaches the entry where the registry declares none.
    assert entry["examples"] == (declared_examples or cf.example_shown(shipped[entry_id]))
    assert ("examples" in entry["gaps"]) is (not entry["examples"])


@pytest.mark.parametrize("ids", [
    ["formula:excavation_volume", "formula:backfill_volume"],
    ["formula:calculate_payment", "formula:unit_cost_total"],
    ["knowledge:equipment.cycle_production", "knowledge:equipment.machines_required"],
    ["formula:concrete_volume", "knowledge:boq_units_of_measurement"],
    ["formula:progress_quantity", "knowledge:earthworks.production_rates"],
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
        # The approved purpose is the line the index shows; an entry whose
        # pack line is switched on shows that line's purpose instead
        # (``catalogue_files.apply_pack_lines``).
        purpose = _pack_purpose(entry_id) or shipped[entry_id]["hints"]["purpose"]
        assert found[entry_id]["for"] == catalogue._one_line(purpose)


def _unapproved_with_a_purpose(shipped):
    picked = sorted(i for i, d in shipped.items()
                    if not d["hints"]["approved"] and d["hints"]["purpose"].strip())
    assert picked
    return picked


def test_an_unapproved_purpose_reaches_nothing(shipped, entries):
    # Every unapproved purpose, of every kind of file. Not every file is a
    # catalogue entry (a kernel's hints ride the hat), so the assembled
    # system message -- no hat and each hat -- is read too.
    systems = [_flat(context.system_message(None, None, h)["content"])
               for h in [None] + [x["discipline"] for x in context.hats()]]
    for entry_id in _unapproved_with_a_purpose(shipped):
        purpose = _flat(shipped[entry_id]["hints"]["purpose"])
        entry = entries.get(entry_id)
        if entry is not None:
            assert purpose not in _flat(entry["when_to_use"])
            assert purpose not in _flat(entry["when_not"])
        for system in systems:
            assert purpose not in system, entry_id


@pytest.mark.parametrize("entry_id", ["formula:rebar_weight", "formula:cpm_network"])
def test_an_approved_file_whose_facts_changed_is_not_applied(shipped, entries, entry_id):
    files = copy.deepcopy(shipped)
    files[entry_id]["facts"]["name"] += " (changed in code)"
    # What enrich is given: the entry as the registries declare it.
    bare = copy.deepcopy({e["id"]: e for e in catalogue.registry_entries()}[entry_id])
    bare["when_to_use"], bare["when_not"] = "", ""
    bare["gaps"] = sorted(set(bare["gaps"]) | {"when_to_use", "when_not"})
    (out,) = cf.enrich([bare], files)
    assert out["when_to_use"] == "" and out["when_not"] == ""
    assert {"when_to_use", "when_not"} <= set(out["gaps"])
    # The same entry with the file as shipped takes the hint.
    (out,) = cf.enrich([bare], shipped)
    assert out["when_to_use"] == cf.hint_text(shipped[entry_id])[0]


# -- the owner's planning rule in the general knowledge (owner, 10 Dec) --------------------

def _flat(text):
    return " ".join(str(text or "").split())


@pytest.mark.parametrize("hat", [None, "planning", "commercial"])
@pytest.mark.parametrize("words", ["from a document or an encoded item first",
                                   "it is estimated, stated as an ASSUMPTION with its reason, and the user may change it"])
def test_the_planning_rule_reaches_every_turn_hat_or_no_hat(hat, words):
    # The rule rides the general knowledge (an approved catalogue file's
    # hints), so a scheduling turn carries it whatever hat is on, or none.
    assert words in _flat(context.system_message(None, None, hat)["content"])


@pytest.mark.parametrize("words", ["from a document or an encoded item first",
                                   "stated as an ASSUMPTION with its reason, and the user may change it"])
def test_the_planning_rule_is_sent_only_while_its_file_is_approved(shipped, words):
    entry_id = "knowledge:productivity_norms_planning_defaults"
    assert words in _flat(cf.teaching_block(shipped))
    assert words not in _flat(context.standing_rules())
    off = copy.deepcopy(shipped)
    off[entry_id]["hints"]["approved"] = False
    assert words not in _flat(cf.teaching_block(off))


# -- the kernels' drafted hints -----------------------------------------------------------

_KERNEL_IDS = sorted(i for i, d in cf.load().items() if d["kind"] == "kernel")


@pytest.mark.parametrize("entry_id", _KERNEL_IDS)
def test_a_kernel_hint_is_written_neighbourly_and_unapproved(shipped, entry_id):
    # Every kernel file's drafted hint, whatever its words: the hint is no
    # longer a gap, the purpose is written, it is kept apart from at least
    # two other shipped kernels, and none of it reaches the model -- every
    # line enters approved false.
    doc = shipped[entry_id]
    assert entry_id not in cf.hint_gaps()
    assert doc["hints"]["purpose"].strip()
    neighbours = [n["id"] for n in doc["hints"]["not_to_be_confused_with"]]
    assert len(neighbours) >= 2
    for neighbour in neighbours:
        assert neighbour in _KERNEL_IDS and neighbour != entry_id
    assert doc["hints"]["approved"] is False
