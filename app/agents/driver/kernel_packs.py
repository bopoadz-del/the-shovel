"""One pack per discipline kernel (``catalogue_packs/<kernel>.json``): what the
model reads when it takes that kernel. One more pack,
``kernel:<formula_registry.BASE>``, holds a line for each formula the
registry offers every kernel and no kernel owns (``owned_ids``).

A pack is hand-written data in four parts, each line carrying ``approved``:

* ``formulas``: one line per formula the kernel owns (what it is for, the
  neighbours it must not be confused with and the one difference);
* ``knowledge``: knowledge entries to read alongside the kernel's formulas,
  one line each;
* ``skills``: one line per procedure the kernel's manifest declares;
* ``chains``: worked chains, each two or more formula steps, which output
  feeds which input, and one worked example's figures.

Code checks a pack, it never writes a line's words (``problems``):
every formula and skill the kernel owns has its line and nothing else does;
every line and chain-step id is a catalogue entry of the kind its place
takes (``KIND_OF``), and every neighbour a line names is a catalogue entry
of any kind other than the line itself; a chain's linked output and input carry the same declared
unit, unless the receiving formula declares a companion unit input for that
input (``a`` / ``a_unit``) and the chain hands that companion the very unit
the linked output carries (``_states_source_unit``), in which case the
calculator is told the linked value's unit and converts; and the example's
figures are what the formulas give when the chain is run (``run_chain``).
Each line also carries a fingerprint of what it was
approved as (``line_fingerprint``): its own words and the code facts of
every id it names (its own, its neighbours', its chain's formulas). A line
whose words or named facts have changed since is ``stale`` and counts as
not approved (``approved_lines``) until it is read again and re-stamped
(``stamp``, which also clears its ``approved``). Nothing here reads a
question or picks a formula.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Set, Tuple

SCHEMA_NAME = "kernel-pack/1"
SCHEMA_FILE = "schema.json"
DIR_NAME = "catalogue_packs"

#: The fields every line of a line-holding part carries, by the schema.
LINE_REQUIRES = ("id", "fingerprint", "approved", "purpose")


def schema_line_parts(schema: Dict[str, Any]) -> Tuple[str, ...]:
    """The pack's parts that hold one line per catalogue id, read from the
    schema, in its declared order: every top-level array whose items are
    required to carry ``LINE_REQUIRES`` and whose ``id`` is a catalogue id
    (``#/definitions/id``). A chain's id is its own name, not a catalogue
    id, so chains are not a line part (a chain's fingerprint covers every
    formula among its steps); a part whose items carry no fingerprint (craft)
    is not one either. A line part the schema declares later is one without
    a code edit."""
    out = []
    for name, prop in (schema.get("properties") or {}).items():
        if prop.get("type") != "array":
            continue
        items = prop.get("items") or {}
        ref = items.get("$ref", "")
        if ref.startswith("#/definitions/"):
            items = schema["definitions"][ref.split("/")[-1]]
        id_prop = (items.get("properties") or {}).get("id") or {}
        if set(LINE_REQUIRES) <= set(items.get("required") or ()) \
                and id_prop.get("$ref") == "#/definitions/id":
            out.append(name)
    return tuple(out)


def _shipped_schema() -> Dict[str, Any]:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    with open(os.path.join(root, DIR_NAME, SCHEMA_FILE), encoding="utf-8") as f:
        return json.load(f)


#: The pack's parts that hold one line per catalogue id (``schema_line_parts``
#: of the shipped schema).
LINE_PARTS = schema_line_parts(_shipped_schema())

#: The catalogue kind each part's lines are about; a line part not named
#: here takes a catalogue entry of any kind. A line's neighbours
#: ("not to be confused with") may be of any kind: a formula can be confused
#: with a skill that does the same job by procedure, so a neighbour need only
#: be a catalogue entry that exists and is not the line itself.
KIND_OF = {"formulas": "formula", "knowledge": "knowledge", "skills": "skill"}

#: The fields of a line that are not its words: the stamp itself and the
#: owner's flag. Every other field is part of what was approved.
NOT_WORDS = ("fingerprint", "approved")

#: The fields of a line ``line_text`` does not render as a row: the id and
#: purpose (they make the line's head row), the stamp, the owner's flag and
#: the stage the line is switched on at. Every other field the schema
#: declares for a line is rendered under its ``x-label``.
NOT_SENT = ("id", "purpose", "fingerprint", "approved", "stage")

#: The fields of a pack's ``craft`` entry (``definitions/craft_entry``) that
#: ``craft_text`` does not render as a row: the id (it makes the head row),
#: where the entry was taken from and when, who validated it, the stage and
#: the owner's flag. Every other field the schema declares for an entry is
#: rendered under its ``x-label``, by the same rule as a line's.
CRAFT_NOT_SENT = ("id", "source", "date", "validated", "validated_by", "validated_on",
                  "stage", "approved")

#: How close a computed example figure must be to the written one: the
#: written figure may be rounded to this many significant digits.
SIGNIFICANT_DIGITS = 4


class KernelPackError(ValueError):
    """A pack, or the set of them, is not what the schema and the code say."""


def packs_dir() -> str:
    """The directory the shipped packs live in."""
    from app.agents.driver import catalogue

    return os.path.join(catalogue._ROOT, DIR_NAME)


# -- what the code says ------------------------------------------------------------

def _entries() -> Dict[str, Dict[str, Any]]:
    """Every catalogue entry and every kernel entry, by id. The catalogue
    entries are the hint-enriched ones WITHOUT the pack lines
    (``catalogue.hinted_entries``): a line's fingerprint is written against
    what the registries and the approved catalogue-file hints say, never
    against what an approved pack line itself put on an entry -- else an
    approved line would change the facts it is stamped by and unapprove
    itself."""
    from app.agents.driver import catalogue, catalogue_files

    out = {e["id"]: e for e in catalogue.hinted_entries()}
    out.update({e["id"]: e for e in catalogue_files.kernel_entries()})
    return out


#: The fields of a catalogue entry that are not what its id is or does: the
#: stamps and the gap list kept ABOUT the entry, and the approved teaching
#: put on it for lookup (the files' and packs' own words, re-told whole; a
#: pack line is not stamped against another line's words).
NOT_FACTS = ("stamps", "gaps", "teaching")


def procedure_behind(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The procedure an entry stands for, whole, as its hat's manifest holds
    it (steps, refusals and every other field but ``runs_on`` and
    ``example``, which the catalogue shows as the entry's own ``fed_by`` and
    ``examples``); None for an entry whose
    code names no procedure. A named procedure the hats do not have raises
    ``KernelPackError``."""
    code = entry.get("code") or {}
    if "procedure" not in code:
        return None
    from app.agents import catalog

    for hat in catalog.list_hats():
        if hat.discipline.value != code.get("hat") or not hat.playbook:
            continue
        for proc in hat.playbook.procedures or []:
            if proc.id == code["procedure"]:
                return proc.model_dump(mode="json", exclude={"runs_on", "example"})
    raise KernelPackError(f"{entry['id']}: the hats hold no procedure {code['procedure']!r} "
                          f"of {code.get('hat')!r}")


def code_facts(entry: Dict[str, Any]) -> Dict[str, Any]:
    """What a line about ``entry`` is written against, so that nothing a line
    can restate is left out: for a formula, knowledge entry or kernel the
    facts of its catalogue file, for anything else the entry's name, purpose,
    inputs, outputs, call and source; and for every kind, under
    ``catalogue``, the whole entry the catalogue shows for the id (when to
    use it, when not, its standard, its examples; all but ``NOT_FACTS``)
    and, under ``procedure``, the procedure behind it where its code names
    one."""
    from app.agents.driver import catalogue_files

    kind = entry["kind"]
    if kind in ("formula", "knowledge", "kernel"):
        out = catalogue_files.facts(kind, entry)
    else:
        out = {k: entry.get(k) for k in ("name", "for", "inputs", "outputs", "code", "source")}
    out["catalogue"] = {k: v for k, v in entry.items() if k not in NOT_FACTS}
    behind = procedure_behind(entry)
    if behind is not None:
        out["procedure"] = behind
    return json.loads(json.dumps(out, allow_nan=False))


def fingerprint(entries: Dict[str, Dict[str, Any]], ids: List[str],
                words: Optional[Dict[str, Any]] = None) -> str:
    """The fingerprint of the code facts of ``ids`` (in the order given)
    and of ``words`` (a line's own fields): ``sha256:`` and the first 16
    hex digits of the hash of their canonical JSON. An id with no entry
    raises ``KernelPackError``."""
    missing = [i for i in ids if i not in entries]
    if missing:
        raise KernelPackError(f"no catalogue entry for {', '.join(missing)}")
    blob = json.dumps([[[i, code_facts(entries[i])] for i in ids], words], sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _line_ids(part: str, line: Dict[str, Any]) -> List[str]:
    """The ids whose facts a line is written against: a chain's formulas;
    for any other line its own id and each neighbour it names (the
    neighbour's ``difference`` states a fact about that neighbour)."""
    if part == "chains":
        named = [step["formula"] for step in line["steps"]]
    else:
        named = [line["id"]] + [n["id"] for n in line.get("not_to_be_confused_with") or []]
    seen: List[str] = []
    for i in named:
        if i not in seen:
            seen.append(i)
    return seen


def _words(line: Dict[str, Any]) -> Dict[str, Any]:
    """A line's own words: every field but ``NOT_WORDS``."""
    return {k: v for k, v in line.items() if k not in NOT_WORDS}


def line_fingerprint(entries: Dict[str, Dict[str, Any]], part: str, line: Dict[str, Any]) -> str:
    """What a line is stamped with: its words and the facts of the ids it names."""
    return fingerprint(entries, _line_ids(part, line), _words(line))


def _lines(pack: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    return [(part, line) for part in LINE_PARTS + ("chains",) for line in pack.get(part) or []]


# -- reading a pack -----------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _validator() -> Any:
    import jsonschema

    with open(os.path.join(packs_dir(), SCHEMA_FILE), encoding="utf-8") as f:
        return jsonschema.Draft7Validator(json.load(f))


def schema_problems(pack: Any) -> List[str]:
    """Why ``pack`` is not of the pack schema, each as ``where: what``."""
    return [f"{'/'.join(str(p) for p in e.absolute_path) or 'pack'}: {e.message[:200]}"
            for e in sorted(_validator().iter_errors(pack),
                            key=lambda e: [str(p) for p in e.absolute_path])]


def _unit_of(facts: Dict[str, Any], side: str, name: str) -> Optional[str]:
    for item in facts[side]:
        if item["name"] == name:
            return str(item.get("unit") or "")
    return None


def _states_source_unit(card: Dict[str, Any], inputs: Dict[str, Any], name: str,
                        unit_out: str) -> bool:
    """True when the receiving formula declares a companion unit input for
    ``name`` (``<name>_unit``) and the step hands that companion the very
    unit the linked output carries, so the calculator is told what unit the
    linked value is in. A formula with no such companion, a companion the
    step does not give, gives as a link, or gives another unit, is no
    statement of the source unit."""
    companion = f"{name}_unit"
    if _unit_of(card, "inputs", companion) is None:
        return False
    value = inputs.get(companion)
    return isinstance(value, str) and value.strip().lower() == unit_out.strip().lower()


def _chain_problems(chain: Dict[str, Any], entries: Dict[str, Dict[str, Any]]) -> List[str]:
    """A chain's links against the formulas' call cards: each step a
    formula; each input one the formula takes; each link from an earlier
    step's output that formula gives, with the same declared unit on both
    sides; and the example's figures named by step and output."""
    where = f"chains/{chain['id']}"
    out: List[str] = []
    cards: List[Optional[Dict[str, Any]]] = []
    for n, step in enumerate(chain["steps"]):
        entry = entries.get(step["formula"])
        if entry is None or entry["kind"] != "formula":
            out.append(f"{where}/steps/{n}: {step['formula']!r} is not a catalogue formula")
            cards.append(None)
            continue
        card = code_facts(entry)
        cards.append(card)
        for name, value in step["inputs"].items():
            unit_in = _unit_of(card, "inputs", name)
            if unit_in is None:
                out.append(f"{where}/steps/{n}: {step['formula']} takes no input {name!r}")
                continue
            if not (isinstance(value, dict) and isinstance(value.get("from"), dict)):
                continue
            src, output = value["from"]["step"], value["from"]["output"]
            if not 0 <= src < n:
                out.append(f"{where}/steps/{n}/{name}: fed from step {src}, which is not an earlier step")
                continue
            if cards[src] is None:
                continue
            unit_out = _unit_of(cards[src], "outputs", output)
            if unit_out is None:
                out.append(f"{where}/steps/{n}/{name}: step {src} "
                           f"({chain['steps'][src]['formula']}) gives no output {output!r}")
            elif not unit_out or not unit_in:
                out.append(f"{where}/steps/{n}/{name}: the unit is not declared on both sides "
                           f"({output} {unit_out!r} -> {name} {unit_in!r}), so it cannot be checked")
            elif unit_out != unit_in and not _states_source_unit(
                    card, step["inputs"], name, unit_out):
                out.append(f"{where}/steps/{n}/{name}: unit {unit_out!r} of {output} does not "
                           f"agree with unit {unit_in!r} of {name}")
    for figure in chain["example"]:
        n = figure["step"]
        if not 0 <= n < len(cards):
            out.append(f"{where}/example: names step {n}, which the chain does not have")
        elif cards[n] is not None and _unit_of(cards[n], "outputs", figure["output"]) is None:
            out.append(f"{where}/example: step {n} gives no output {figure['output']!r}")
    return out


def owned_ids(kernel_id: str, entries: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, List[str]]]:
    """The formulas and skills a pack of ``kernel_id`` holds exactly one
    line each for, by catalogue id: a discipline kernel's own (its entry's
    ``source``); for ``kernel:<formula_registry.BASE>``, which is no
    kernel's entry, every formula the registry gives that owner (the ones
    every kernel is offered, ``formula_registry.specs_for``) and no skill
    (skills are a kernel manifest's procedures, and that owner has no
    manifest). None for any other id."""
    from app.lib import formula_registry

    kernel = entries.get(kernel_id)
    if kernel is not None:
        if kernel["kind"] != "kernel":
            return None
        return {"formulas": list(kernel["source"]["formulas"]),
                "skills": list(kernel["source"]["skills"])}
    if kernel_id != f"kernel:{formula_registry.BASE}":
        return None
    return {"formulas": [f"formula:{s.name}" for s in formula_registry.all_specs()
                         if s.owner == formula_registry.BASE],
            "skills": []}


def declared_ids(entries: Dict[str, Dict[str, Any]]) -> set:
    """Every id a line may name: every catalogue entry this profile loads,
    and every workflow the workflow catalogue declares
    (``routes.cards()``, config/workflow_cards.yaml). A workflow runs on a
    domain kit; a profile that does not load the kit does not list it among
    its entries, yet it is still a workflow of the platform (the card test
    holds every card to a workflow that exists). Its line is valid in every
    profile; where the kit is not loaded its facts are not there, so the
    line is stale there and does not reach."""
    from app.agents.driver import catalogue, routes

    declared = {catalogue._entry("workflow", name)["id"] for name in routes.cards()}
    return set(entries) | declared


def problems(pack: Any, entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """Why ``pack`` is not a valid pack of its kernel, each as ``where:
    what``; empty when it is valid. The schema first; then: the kernel is a
    kernel or the base pack (``owned_ids``); its formulas and skills each have exactly one line and no
    other formula or skill has one; every line and chain step is a catalogue
    entry of the part's kind; every neighbour is a catalogue entry (of any
    kind) and not the line itself; a chain's links
    agree in unit (see ``_chain_problems``). Whether a chain's example
    figures are what the formulas give is ``example_problems``."""
    found = schema_problems(pack)
    if found:
        return found
    entries = entries if entries is not None else _entries()
    owned = owned_ids(pack["kernel"], entries)
    if owned is None:
        return [f"kernel: {pack['kernel']!r} is not a discipline kernel"]
    kind_of = KIND_OF
    declared = declared_ids(entries)
    for part in LINE_PARTS:
        lines = pack.get(part) or []
        ids = [line["id"] for line in lines]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            found.append(f"{part}: more than one line for {', '.join(dupes)}")
        for i in ids:
            entry = entries.get(i)
            kind = kind_of.get(part)
            if (entry is None and (kind is not None or i not in declared)) \
                    or (entry is not None and kind is not None and entry["kind"] != kind):
                found.append(f"{part}/{i}: not a catalogue {kind or 'entry'}")
        if part in owned:
            missing = [i for i in owned[part] if i not in ids]
            extra = [i for i in ids if i not in owned[part]]
            if missing:
                found.append(f"{part}: no line for {', '.join(missing)}, which the kernel owns")
            if extra:
                found.append(f"{part}: a line for {', '.join(extra)}, which the kernel does not own")
        for line in lines:
            for neighbour in line.get("not_to_be_confused_with") or []:
                if neighbour["id"] == line["id"]:
                    found.append(f"{part}/{line['id']}: names itself as a neighbour")
                elif neighbour["id"] not in declared:
                    found.append(f"{part}/{line['id']}: neighbour {neighbour['id']!r} "
                                 f"is not a catalogue entry")
    chain_ids = [c["id"] for c in pack["chains"]]
    if len(set(chain_ids)) != len(chain_ids):
        found.append("chains: two chains share an id")
    for chain in pack["chains"]:
        found.extend(_chain_problems(chain, entries))
    return found


def stale(pack: Dict[str, Any], entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """The lines whose fingerprint is not that of their words and named
    code facts now (the line was edited, or an id it names changed its
    facts in code, since it was stamped), each as ``part/id``. A line
    naming an id the code no longer has is stale. A line ``not_loaded``
    here is not judged here (its facts are not here) and is not listed. A
    stale line counts as not approved."""
    entries = entries if entries is not None else _entries()
    away = set(not_loaded(pack, entries))
    out = []
    for part, line in _lines(pack):
        if f"{part}/{line['id']}" in away:
            continue
        ids = _line_ids(part, line)
        if any(i not in entries for i in ids) or line["fingerprint"] != line_fingerprint(entries, part, line):
            out.append(f"{part}/{line['id']}")
    return out


def not_loaded(pack: Dict[str, Any], entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """``part/id`` of the lines that name an id a registry declares but this
    profile does not load (``declared_ids``: a workflow whose domain kit is
    off), and no id the code does not have at all. Its facts are not here,
    so it is neither stamped nor judged stale here, and it never reaches
    the model here; the profile that loads the kit judges it."""
    entries = entries if entries is not None else _entries()
    declared = declared_ids(entries)
    out = []
    for part, line in _lines(pack):
        absent = [i for i in _line_ids(part, line) if i not in entries]
        if absent and all(i in declared for i in absent):
            out.append(f"{part}/{line['id']}")
    return out


def approved_lines(pack: Dict[str, Any],
                   entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """``part/id`` of every line that is approved, not stale and, for a
    chain, whose example figures are still what the formulas give (a
    chain's fingerprint covers the formulas' facts, not what their
    calculations return, so a changed calculation is caught here)."""
    entries = entries if entries is not None else _entries()
    gone = set(stale(pack, entries)) | set(not_loaded(pack, entries))
    gone.update(f"chains/{chain['id']}" for chain in pack.get("chains") or []
                if example_problems(chain, entries))
    return [f"{part}/{line['id']}" for part, line in _lines(pack)
            if line["approved"] and f"{part}/{line['id']}" not in gone]


def chains_off_steps(packs: Dict[str, Dict[str, Any]],
                     entries: Optional[Dict[str, Dict[str, Any]]] = None
                     ) -> Dict[Tuple[str, str], List[str]]:
    """Every switched-on chain (approved, not stale, its example figures
    still what the formulas give) that has a step whose formula line is
    not switched on in the pack that holds it, as ``(kernel, chain id)``
    to the off steps (``step N formula:id``). A chain is on only when
    every step is on: such a chain is held, not taught, and ``check``
    reports it."""
    entries = entries if entries is not None else _entries()
    let = {kid: set(approved_lines(pack, entries)) for kid, pack in packs.items()}
    # The packs that hold each formula line; a step is on when any of them
    # switches it on (a shipped formula has one home pack).
    home: Dict[str, List[str]] = {}
    for kid, pack in packs.items():
        for line in pack.get("formulas") or []:
            home.setdefault(line["id"], []).append(kid)
    out: Dict[Tuple[str, str], List[str]] = {}
    for kid, pack in packs.items():
        for chain in pack.get("chains") or []:
            if f"chains/{chain['id']}" not in let[kid]:
                continue
            # A step whose formula no loaded pack holds is not judged here (a
            # root with some packs only); every shipped formula has a pack line.
            off = [f"step {n} {step['formula']}" for n, step in enumerate(chain["steps"])
                   if step["formula"] in home
                   and not any(f"formulas/{step['formula']}" in let[h] for h in home[step["formula"]])]
            if off:
                out[(kid, chain["id"])] = off
    return out


# -- running a chain ----------------------------------------------------------------

def run_chain(chain: Dict[str, Any],
              entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Run a chain's steps in order with the calculator every formula call
    goes through, by the calculation each formula's catalogue entry names,
    each linked input taking the earlier step's output. Returns each step's
    result (the calculator's ``result``). A step that is not a formula, or
    that the calculator refuses, raises ``KernelPackError`` naming it."""
    from app.lib.construction_formulas import run_calculation

    entries = entries if entries is not None else _entries()
    results: List[Dict[str, Any]] = []
    for n, step in enumerate(chain["steps"]):
        entry = entries.get(step["formula"])
        if entry is None or entry["kind"] != "formula":
            raise KernelPackError(f"chains/{chain['id']}/steps/{n}: {step['formula']!r} is not a catalogue formula")
        params = {}
        for name, value in step["inputs"].items():
            if isinstance(value, dict) and isinstance(value.get("from"), dict):
                src = value["from"]
                if not 0 <= src["step"] < n or src["output"] not in results[src["step"]]:
                    raise KernelPackError(f"chains/{chain['id']}/steps/{n}/{name}: "
                                          f"step {src['step']} gave no {src['output']!r}")
                value = results[src["step"]][src["output"]]
            params[name] = value
        envelope = run_calculation(entry["code"]["calculation"], copy.deepcopy(params))
        if envelope.get("status") != "success" or not isinstance(envelope.get("result"), dict):
            raise KernelPackError(f"chains/{chain['id']}/steps/{n}: {step['formula']} did not run: "
                                  f"{envelope.get('error') or envelope.get('status')}")
        results.append(envelope["result"])
    return results


def _agrees(written: float, computed: Any) -> bool:
    if not isinstance(computed, (int, float)) or isinstance(computed, bool):
        return False
    if not math.isfinite(written):
        return False
    if written == computed:
        return True
    if computed == 0 or not math.isfinite(computed):
        return False
    scale = 10 ** (math.floor(math.log10(abs(computed))) - SIGNIFICANT_DIGITS + 1)
    return abs(written - computed) <= scale / 2


def example_problems(chain: Dict[str, Any],
                     entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """Where a chain's written example figures are not what running the
    chain gives (to ``SIGNIFICANT_DIGITS``); a chain that does not run is
    one problem naming the step."""
    where = f"chains/{chain['id']}/example"
    try:
        results = run_chain(chain, entries)
    except KernelPackError as exc:
        return [str(exc)]
    out = []
    for figure in chain["example"]:
        n, name = figure["step"], figure["output"]
        computed = results[n].get(name) if 0 <= n < len(results) else None
        if not _agrees(figure["value"], computed):
            out.append(f"{where}: step {n} {name} is written {figure['value']!r}, the formulas give {computed!r}")
    return out


# -- the shipped packs --------------------------------------------------------------

def load(root: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Every pack under ``root`` by kernel id, each checked against the
    shipped schema (the one in ``packs_dir()``, whatever ``root`` holds)
    and its file name (``<kernel name>.json``). Raises
    ``KernelPackError`` naming every fault; nothing is dropped quietly."""
    root = root or packs_dir()
    if not os.path.isdir(root):
        raise KernelPackError(f"no kernel packs directory at {root}")
    out: Dict[str, Dict[str, Any]] = {}
    faults: List[str] = []
    for name in sorted(os.listdir(root)):
        if name == SCHEMA_FILE:
            continue
        if not name.endswith(".json"):
            faults.append(f"{name}: not a pack (a pack is <kernel name>.json)")
            continue
        try:
            with open(os.path.join(root, name), encoding="utf-8") as f:
                pack = json.load(f)
        except (OSError, ValueError) as exc:
            faults.append(f"{name}: unreadable: {exc}")
            continue
        found = schema_problems(pack)
        if not found and f"kernel:{name[:-5]}" != pack["kernel"]:
            found = [f"kernel {pack['kernel']!r} does not belong in this file"]
        faults.extend(f"{name}: {p}" for p in found)
        if not found:
            out[pack["kernel"]] = pack
    if faults:
        raise KernelPackError("\n".join(faults))
    return out


def identity(root: Optional[str] = None) -> Tuple[Tuple[str, int, int], ...]:
    """What a ``load`` would read now: each pack file's name, mtime and
    size; empty when there is no packs directory. A pack added, removed or
    rewritten is a new identity, so the catalogue's build state
    (``catalogue._state_key``) never serves entries built from an older
    pack."""
    root = root or packs_dir()
    if not os.path.isdir(root):
        return ()
    state = []
    for name in sorted(os.listdir(root)):
        st = os.stat(os.path.join(root, name))
        state.append((name, st.st_mtime_ns, st.st_size))
    return tuple(state)


def faults(pack: Any, entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """Every fault of one pack: its ``problems``; when it has none, every
    chain's ``example_problems``. Staleness is not a fault here (``stamp``
    is what clears it). ``check``, ``stamp`` and the script's ``--stamp``
    all read this one list."""
    entries = entries if entries is not None else _entries()
    found = problems(pack, entries)
    if not found:
        found = [p for chain in pack["chains"] for p in example_problems(chain, entries)]
    return found


def check(root: Optional[str] = None) -> List[str]:
    """Every fault of every shipped pack and every stale line, each as
    ``<kernel>: ...``; empty when all agree with the code. A packs
    directory that cannot be loaded, or holds no pack, is reported as a
    fault (``packs: ...``), never raised and never passed."""
    try:
        packs = load(root)
    except KernelPackError as exc:
        return [f"packs: {p}" for p in str(exc).splitlines()]
    if not packs:
        return [f"packs: no kernel pack in {root or packs_dir()}"]
    entries = _entries()
    out: List[str] = []
    for kernel, pack in packs.items():
        found = faults(pack, entries)
        if not found:
            found += [f"{line}: stale (its words or the code facts it names changed since it was stamped; read it again and re-stamp)"
                      for line in stale(pack, entries)]
        out.extend(f"{kernel}: {p}" for p in found)
    out.extend(f"{kernel}: chains/{cid}: switched on with a step that is off ({', '.join(off)}); "
               f"a chain is on only when every step is on"
               for (kernel, cid), off in sorted(chains_off_steps(packs, entries).items()))
    return out


def stamp(pack: Dict[str, Any], entries: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    """Give every line the fingerprint of its words and named code facts
    now, in place. A line whose fingerprint changes loses its
    ``approved``: what was approved is no longer what the line says or
    what the code says. Returns ``part/id`` of the lines changed. A pack
    with any ``faults`` (a problem, or an example figure the formulas do
    not give) is not stamped: ``KernelPackError`` names every one and the
    pack is left as it was."""
    entries = entries if entries is not None else _entries()
    found = faults(pack, entries)
    if found:
        raise KernelPackError("\n".join(found))
    changed = []
    away = set(not_loaded(pack, entries))
    for part, line in _lines(pack):
        if f"{part}/{line['id']}" in away:
            continue
        now = line_fingerprint(entries, part, line)
        if line["fingerprint"] != now:
            line["fingerprint"] = now
            line["approved"] = False
            changed.append(f"{part}/{line['id']}")
    return changed


# -- what a turn is told ------------------------------------------------------------

def _input_text(value: Any) -> str:
    if isinstance(value, dict) and isinstance(value.get("from"), dict):
        src = value["from"]
        return f"step {src.get('step')}'s {src.get('output')}"
    return json.dumps(value, default=str)


def chain_text(chain: Dict[str, Any]) -> str:
    """One approved chain as the model reads it: its id and purpose, each
    step's formula and inputs (a linked input names the step and output it
    takes), and the figures the formulas give for the example."""
    lines = [f"- {chain['id']}: {chain['purpose']}"]
    if chain.get("when_not"):
        lines.append(f"  not for: {chain['when_not']}")
    for n, step in enumerate(chain["steps"]):
        inputs = ", ".join(f"{k}={_input_text(v)}" for k, v in step["inputs"].items())
        lines.append(f"  step {n}: {step['formula']}({inputs})")
    if chain.get("example"):
        lines.append("  gives: " + "; ".join(
            f"step {f['step']} {f['output']} = {f['value']}" for f in chain["example"]))
    if chain.get("verified_by"):
        lines.append(f"  verified by: {chain['verified_by']}")
    return "\n".join(lines)


@functools.lru_cache(maxsize=1)
def _line_schema() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The pack schema and its ``line`` properties, in declared order."""
    with open(os.path.join(packs_dir(), SCHEMA_FILE), encoding="utf-8") as f:
        schema = json.load(f)
    return schema, schema["definitions"]["line"]["properties"]


def _resolved(schema: Dict[str, Any], prop: Dict[str, Any]) -> Dict[str, Any]:
    """``prop`` with a local ``$ref`` followed (its own keys kept over it)."""
    ref = prop.get("$ref")
    if not ref:
        return prop
    target = schema
    for key in ref.lstrip("#/").split("/"):
        target = target[key]
    return {**_resolved(schema, target), **{k: v for k, v in prop.items() if k != "$ref"}}


def _labelled(schema: Dict[str, Any], props: Dict[str, Any], not_sent: Tuple[str, ...],
              where: str) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Each field of ``props`` not in ``not_sent``, in the schema's order:
    (name, its ``x-label``, its schema with references followed). A field
    with no label that is not named in ``not_sent`` raises
    ``KernelPackError``: a word field is sent or is named as kept out."""
    out = []
    for name, prop in props.items():
        if name in not_sent:
            continue
        if "x-label" not in prop:
            raise KernelPackError(f"schema {where} field {name} has no x-label and is not in the not-sent list")
        out.append((name, prop["x-label"], _resolved(schema, prop)))
    return out


def line_fields() -> List[Tuple[str, str, Dict[str, Any]]]:
    """Each field of a line the model is handed, in the order the pack
    schema declares it: (name, the schema's ``x-label``, the field's
    schema with references followed). Every field not in ``NOT_SENT``
    must carry a label; one that does not raises ``KernelPackError``."""
    schema, props = _line_schema()
    return _labelled(schema, props, NOT_SENT, "line")


def craft_fields() -> List[Tuple[str, str, Dict[str, Any]]]:
    """``line_fields`` for a pack's craft entry: every field of
    ``definitions/craft_entry`` not in ``CRAFT_NOT_SENT``, under its label."""
    schema = _line_schema()[0]
    return _labelled(schema, schema["definitions"]["craft_entry"]["properties"], CRAFT_NOT_SENT,
                     "craft_entry")


def _field_rows(schema: Dict[str, Any], label: str, value: Any, prop: Dict[str, Any]) -> List[str]:
    """One field's rows, shaped by its schema: words as one row; a list one
    row per item, an item of id and words as ``label id: words``; an object
    one row per declared property (``label property: words``)."""
    if isinstance(value, list):
        items = _resolved(schema, prop.get("items") or {})
        rows = []
        for item in value:
            if isinstance(item, dict):
                words = " ".join(str(item[k]) for k in (items.get("properties") or item) if k != "id" and k in item)
                head = f"{label} {item['id']}" if "id" in item else label
                rows.append(f"  {head}: {words}")
            else:
                rows.append(f"  {label}: {item}")
        return rows
    if isinstance(value, dict):
        return [f"  {label} {key}: {value[key]}" for key in (prop.get("properties") or value) if key in value]
    return [f"  {label}: {value}"]


def sent_words(line: Dict[str, Any]) -> List[str]:
    """Every piece of words ``line_text`` renders for ``line``: its purpose,
    then each string held in a field of ``line_fields``, in that order."""
    out: List[str] = [line.get("purpose") or ""]
    stack: List[Any] = [line.get(name) for name, _, _ in line_fields()]
    while stack:
        value = stack.pop(0)
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            stack[:0] = [v for k, v in value.items() if k != "id"]
        elif isinstance(value, list):
            stack[:0] = list(value)
    return [w for w in out if w]


def line_text(line: Dict[str, Any]) -> str:
    """One approved formula / knowledge / skill line as the model reads it:
    its id and purpose, then every other field it holds (``line_fields``:
    each neighbour and the difference, when it is not for the job, what
    feeds it and what it feeds, its question kinds, steps, when it is done,
    refusals and worked example), in the schema's order under the schema's
    label, word for word from the pack. An empty field adds nothing."""
    schema = _line_schema()[0]
    out = [f"- {line['id']}: {line['purpose']}"]
    for name, label, prop in line_fields():
        value = line.get(name)
        if value in (None, "", [], {}):
            continue
        out += _field_rows(schema, label, value, prop)
    return "\n".join(out)


def craft_text(entry: Dict[str, Any]) -> str:
    """One approved craft entry as the model reads it: its id, then every
    field ``craft_fields`` names that it holds, under the schema's label,
    word for word from the pack. An empty field adds nothing."""
    schema = _line_schema()[0]
    out = [f"- {entry['id']}"]
    for name, label, prop in craft_fields():
        value = entry.get(name)
        if value in (None, "", [], {}):
            continue
        out += _field_rows(schema, label, value, prop)
    return "\n".join(out)


def kernel_teaching(pack: Dict[str, Any],
                    entries: Optional[Dict[str, Dict[str, Any]]] = None,
                    only: Optional[str] = None,
                    layout: Optional[Dict[str, Any]] = None,
                    held: Optional[Set[str]] = None) -> List[str]:
    """One pack's switched-on teaching, item by item, as a turn carries it
    under the pack's kernel id: each approved, non-stale formula / knowledge
    / skill line (``line_text``), then each approved chain (``chain_text``),
    then each approved craft entry (``craft_text``; an entry has no
    fingerprint, so its flag alone lets it through). Empty when the pack
    lets nothing through.

    ``only`` splits it by the sheet layout (``app.agents.driver.sheets``):
    ``"every_turn"`` keeps the items every turn carries, ``"sheet"`` the
    items that reach on the kernel's sheet; ``None`` keeps both (what a
    lookup of the kernel id returns). ``held`` names chains of this pack
    that are not taught because a step is off (``chains_off_steps``)."""
    from app.agents.driver import sheets

    entries = entries if entries is not None else _entries()
    let = set(approved_lines(pack, entries)) - {f"chains/{c}" for c in held or ()}
    layout = layout if layout is not None else sheets.load()

    def keep(item: Dict[str, Any]) -> bool:
        if only is None:
            return True
        return sheets.every_turn(pack["kernel"], item, layout) == (only == "every_turn")

    body = [line_text(line) for part, line in _lines(pack)
            if part != "chains" and f"{part}/{line['id']}" in let and keep(line)]
    body += [chain_text(c) for c in pack.get("chains") or [] if f"chains/{c['id']}" in let and keep(c)]
    body += [craft_text(e) for e in pack.get("craft") or [] if e.get("approved") is True and keep(e)]
    return body


def _held(packs: Dict[str, Dict[str, Any]],
          entries: Dict[str, Dict[str, Any]]) -> Dict[str, Set[str]]:
    """Chain ids held back per kernel: on, but with a step that is off."""
    out: Dict[str, Set[str]] = {}
    for kid, cid in chains_off_steps(packs, entries):
        out.setdefault(kid, set()).add(cid)
    return out


def sheet_contents(sheet: Dict[str, Any],
                   packs: Dict[str, Dict[str, Any]],
                   entries: Dict[str, Dict[str, Any]],
                   layout: Dict[str, Any],
                   held: Dict[str, Set[str]]) -> List[str]:
    """The list of contents of a sheet: for each of its kernels, the ids of
    the switched-on items the sheet holds, kind by kind in the pack's own
    order, one line per kind (a skill with its name beside its id). What a turn reads to see what a sheet holds
    before it opens it; the ids are the ones ``catalogue_lookup`` takes.
    Empty when the sheet holds nothing switched on."""
    from app.agents.driver import sheets

    out: List[str] = []
    for kid in sheet["kernels"]:
        pack = packs.get(kid)
        if pack is None:
            continue
        let = set(approved_lines(pack, entries)) - {f"chains/{c}" for c in held.get(kid) or ()}
        kinds: Dict[str, List[str]] = {}
        for part, line in _lines(pack):
            if f"{part}/{line['id']}" in let and not sheets.every_turn(kid, line, layout):
                kinds.setdefault(part, []).append(line["id"])
        craft = [e["id"] for e in pack.get("craft") or []
                 if e.get("approved") is True and not sheets.every_turn(kid, e, layout)]
        if craft:
            kinds["craft"] = craft
        for part, ids in kinds.items():
            # an id that is only a number in a series says nothing: such an item is listed with its name
            named = [f"{i} ({(entries.get(i) or {}).get('facts', {}).get('name')})"
                     if (entries.get(i) or {}).get("kind") == "skill" and (entries[i].get("facts") or {}).get("name")
                     else i for i in ids]
            out.append(f"  {kid} {part}: {', '.join(named)}")
    return out


def sheet_teaching(sheet: Dict[str, Any],
                   packs: Optional[Dict[str, Dict[str, Any]]] = None,
                   entries: Optional[Dict[str, Dict[str, Any]]] = None,
                   layout: Optional[Dict[str, Any]] = None) -> List[str]:
    """A sheet's switched-on items, kernel by kernel in the sheet's order,
    each kernel's group headed by its id: what reaches whole when the
    sheet's point of view is picked or the sheet id is looked up. Empty
    when none of its kernels lets a sheet line through."""
    from app.agents.driver import sheets

    packs = packs if packs is not None else load()
    entries = entries if entries is not None else _entries()
    layout = layout if layout is not None else sheets.load()
    held = _held(packs, entries)
    out: List[str] = []
    for kid in sheet["kernels"]:
        if kid not in packs:
            continue
        body = kernel_teaching(packs[kid], entries, "sheet", layout, held.get(kid))
        if body:
            out.append(f"{kid}\n" + "\n".join(body))
    return out


def sheet_block(sheet: Dict[str, Any],
                packs: Optional[Dict[str, Dict[str, Any]]] = None,
                entries: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """The sheet as a turn with its point of view picked carries it, or ""
    when it holds nothing switched on."""
    groups = sheet_teaching(sheet, packs, entries)
    if not groups:
        return ""
    return (f"Teaching sheet {sheet['id']} ({sheet['title']}), whole, for the point of view picked: "
            "the same kinds of items as the kernel teaching above, for the kernels on this sheet.\n\n"
            + "\n\n".join(groups))


def teaching_block(packs: Optional[Dict[str, Dict[str, Any]]] = None,
                   entries: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """The text every turn carries, hat or no hat: every pack's approved,
    non-stale lines and approved chains (``approved_lines``) and approved
    craft entries (``kernel_teaching``) that reach every turn by the sheet
    layout (``sheets.every_turn``), grouped under the pack's kernel id, the
    base pack first and the rest in id order; a pack that lets nothing
    through adds nothing. Then one line per sheet that holds switched-on
    items: its id, title, kernels and item count. "" when nothing is let
    through. Raises ``KernelPackError`` when the packs cannot be loaded."""
    from app.agents.driver import sheets

    packs = packs if packs is not None else load()
    entries = entries if entries is not None else _entries()
    layout = sheets.load()
    base = base_kernel_id()
    held = _held(packs, entries)
    groups = []
    for kid in sorted(packs, key=lambda k: (k != base, k)):
        body = kernel_teaching(packs[kid], entries, "every_turn", layout, held.get(kid))
        if body:
            groups.append(f"{kid}\n" + "\n".join(body))
    named = []
    for sheet in layout.get("sheets") or []:
        count = sum(len(kernel_teaching(packs[k], entries, "sheet", layout, held.get(k)))
                    for k in sheet["kernels"] if k in packs)
        if count:
            named.append(f"- {sheet['id']} ({sheet['title']}): {', '.join(sheet['kernels'])}; "
                         f"{count} item{'s' if count != 1 else ''}")
            named.extend(sheet_contents(sheet, packs, entries, layout, held))
    text = ""
    if groups:
        text = ("Approved kernel teaching, every kernel: what each formula, knowledge file and "
                "skill is for, what it must not be confused with, when it is not for the job, what "
                "feeds it and what it feeds, its steps, when it is done, what it refuses and a worked "
                "example whose figures are example figures, not this project's; then worked chains, formula "
                "steps run in this order, each linked input taking the earlier step's output, the "
                "figures being what the formulas give for the example inputs, not this project's; then "
                "the kernel's craft (worked cases, tricks, rules of thumb, notes), whose figures are "
                "example figures, not this project's.\n\n"
                + "\n\n".join(groups))
    if named:
        text += ("\n\n" if text else "") + (
            "Teaching sheets by subject: more switched-on teaching of the same kinds, kept on a sheet "
            "per subject. Under each sheet is its list of contents, kind by kind: find the item the "
            "job needs there first. The sheet of the point of view picked for this conversation comes whole "
            "below; read any sheet whole with catalogue_lookup and its id.\n" + "\n".join(named))
    return text


def base_kernel_id() -> str:
    """The pack listed first in ``teaching_block``: the owner whose formulas
    every kernel is offered (``formula_registry.BASE``)."""
    from app.lib import formula_registry

    return f"kernel:{formula_registry.BASE}"
