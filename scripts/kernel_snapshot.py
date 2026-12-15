"""Kernel snapshot: every teaching item the model is served, whole, in one file.

The items are the ones ``scripts/reach_table.py`` lists as approved
(``approved_items``), read through the product's own loaders, and kept only
where the product serves them:

* a catalogue file (``catalogue/<formulas|kernels|knowledge|rag>/*.json``)
  whose hints are approved and whose facts are what the code says now
  (``catalogue_files.enrich`` applies no other);
* a kernel pack line (``catalogue_packs/*.json``: a formula, knowledge,
  skill or chain line) that is approved and not stale
  (``kernel_packs.approved_lines``);
* a pack's craft entry that is approved (``kernel_packs.kernel_teaching``).

Each item is written with its id, kind, source, pack part and stage; its
fingerprint; its words (every field but the stamp and the owner's flag); the
text the model reads for it (``catalogue_files.teaching_text``,
``kernel_packs.line_text`` / ``chain_text`` / ``craft_text``); the ids it
names; and whether it reaches every turn or only its kernel's sheet. A pack
line's fingerprint is its own stamp. A catalogue file's is made by the rule
a pack line is stamped by (``kernel_packs.fingerprint`` over the code facts
of its id and its neighbours, and its hint words), and a craft entry's from
its words, so an edit to any item gives it a new fingerprint.

The snapshot also holds the code facts of every id an item names, once each
(``kernel_packs.code_facts``); the tool schemas offered with no hat and with
each hat worn, no project open (``tools.offered``); the hats; the sheet
layout; the head commit; the counts per kind and source; a digest of the
items; and every approved item left out, with the reason.

An approved item is in ``items`` or in ``left_out``, never neither and never
both (``check``, run on every snapshot). Nothing is approved, stamped or
written in the repository: the snapshot goes where ``--out`` says.

Run: ``python scripts/kernel_snapshot.py [--out FILE]``
(``CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`` for the
production block profile; ``RAG_EMBEDDING_MODEL=fake`` needs no download).
Without ``--out`` only the counts and the items left out are printed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_reach_table() -> Any:
    """``scripts/reach_table.py``, loaded by its path (the scripts directory
    is not put on the import path): the item list and kinds kept to here."""
    spec = importlib.util.spec_from_file_location(
        "reach_table", os.path.join(os.path.dirname(os.path.abspath(__file__)), "reach_table.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reach_table = _load_reach_table()
FILE_KIND, PACK_KIND, STAGED_ONLY = reach_table.FILE_KIND, reach_table.PACK_KIND, reach_table.STAGED_ONLY

SCHEMA = "kernel-snapshot/1"

#: The fields of an item's words that hold links to other ids, each link an
#: object with an ``id``. ``informs`` holds bare ids; a chain's steps name
#: the formula each runs.
LINK_FIELDS = ("not_to_be_confused_with", "fed_by", "feeds", "links")

STALE = "stale: its fingerprint is not that of its words and the code facts it names now"
EXAMPLE = "its worked example's figures are not what the formulas give now"
UNREGISTERED = "the code registers nothing for this id"
DRIFTED = "its facts are not what the code says now"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def words_fingerprint(words: dict[str, Any]) -> str:
    """The stamp of an item that names no code facts (a craft entry):
    ``sha256:`` and the first 16 hex digits of the hash of its words'
    canonical JSON, the form every pack stamp takes."""
    return "sha256:" + hashlib.sha256(canonical(words).encode("utf-8")).hexdigest()[:16]


def named_ids(own: str | None, words: dict[str, Any]) -> list[str]:
    """Every catalogue id an item names, once each, in order: its own (a
    chain or a craft entry has none), each id in a link field, each id it
    informs, and the formula of each chain step."""
    named = [own] if own else []
    for field in LINK_FIELDS:
        named += [link["id"] for link in words.get(field) or []]
    named += list(words.get("informs") or [])
    named += [step["formula"] for step in words.get("steps") or [] if isinstance(step, dict)]
    return list(dict.fromkeys(i for i in named if i))


def file_items(files: dict[str, dict[str, Any]], held: dict[str, dict[str, Any]],
               entries: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The approved catalogue files as items, and the approved ones left out
    with the reason. ``held`` is every registered entry by id as the
    registries alone declare it (what a file's facts are checked against);
    ``entries`` the basis a fingerprint is made against."""
    from app.agents.driver import catalogue_files, kernel_packs

    items: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for entry_id in sorted(files):
        doc = files[entry_id]
        if not doc["hints"].get("approved"):
            continue
        head = {"key": f"catalogue file|{entry_id}", "id": entry_id,
                "kind": FILE_KIND.get(doc["kind"], doc["kind"]), "source": "catalogue file",
                "kernel": None, "part": None}
        entry = held.get(entry_id)
        if entry is None or doc["facts"] != catalogue_files.facts(doc["kind"], entry):
            left.append({**head, "why": UNREGISTERED if entry is None else DRIFTED})
            continue
        words = {k: v for k, v in doc["hints"].items() if k != "approved"}
        against = list(dict.fromkeys([entry_id] + [n["id"] for n in words.get("not_to_be_confused_with") or []]))
        try:
            stamp = kernel_packs.fingerprint(entries, against, words)
        except kernel_packs.KernelPackError as exc:
            left.append({**head, "why": str(exc)})
            continue
        items.append({**head, "stage": None, "fingerprint": stamp, "every_turn": True, "words": words,
                      "text": catalogue_files.teaching_text(doc), "names": named_ids(entry_id, words)})
    return items, left


def pack_items(packs: dict[str, dict[str, Any]], entries: dict[str, dict[str, Any]],
               layout: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every pack's approved, non-stale lines and approved craft entries as
    items, and the approved lines left out with the reason, packs in id
    order and lines in pack order."""
    from app.agents.driver import kernel_packs, sheets

    items: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for kernel_id in sorted(packs):
        pack = packs[kernel_id]
        let = set(kernel_packs.approved_lines(pack, entries))
        stale = set(kernel_packs.stale(pack, entries))
        for part in kernel_packs.LINE_PARTS + ("chains",):
            for line in pack.get(part) or []:
                if not line.get("approved"):
                    continue
                key = f"{part}/{line['id']}"
                head = {"key": f"pack {kernel_id}|{key}", "id": line["id"],
                        "kind": PACK_KIND.get(part) or STAGED_ONLY[part],
                        "source": f"pack {kernel_id}", "kernel": kernel_id, "part": part}
                if key not in let:
                    left.append({**head, "why": STALE if key in stale else EXAMPLE})
                    continue
                words = {k: v for k, v in line.items() if k not in kernel_packs.NOT_WORDS}
                text = kernel_packs.chain_text(line) if part == "chains" else kernel_packs.line_text(line)
                items.append({**head, "stage": line.get("stage"), "fingerprint": line["fingerprint"],
                              "every_turn": sheets.every_turn(kernel_id, line, layout), "words": words,
                              "text": text, "names": named_ids(None if part == "chains" else line["id"], words)})
        for entry in pack.get("craft") or []:
            if entry.get("approved") is not True:
                continue
            words = {k: v for k, v in entry.items() if k != "approved"}
            items.append({"key": f"pack {kernel_id}|craft/{entry['id']}", "id": entry["id"], "kind": "craft",
                          "source": f"pack {kernel_id}", "kernel": kernel_id, "part": "craft",
                          "stage": entry.get("stage"), "fingerprint": words_fingerprint(words),
                          "every_turn": sheets.every_turn(kernel_id, entry, layout), "words": words,
                          "text": kernel_packs.craft_text(entry), "names": []})
    return items, left


def named_facts(items: list[dict[str, Any]], entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The code facts of every id the items name, by id, once each; None for
    an id the code holds no entry for."""
    from app.agents.driver import kernel_packs

    out: dict[str, Any] = {}
    for item in items:
        for i in item["names"]:
            if i not in out:
                out[i] = kernel_packs.code_facts(entries[i]) if i in entries else None
    return dict(sorted(out.items()))


def offered_tools(agent: Any, hats: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Each distinct tool schema offered with no hat and with each hat worn,
    no project open (``tools.offered``): its name, the schema and the turns
    it is offered on."""
    from app.agents.driver import tools

    disciplines = [h["discipline"] for h in hats]
    seen: dict[str, dict[str, Any]] = {}
    for hat in [None] + disciplines:
        for schema in tools.offered(agent, None, hat, disciplines):
            schema = json.loads(json.dumps(schema, default=str))
            name = (schema.get("function") or {}).get("name", "?")
            row = seen.setdefault(f"{name}|{canonical(schema)}", {"name": name, "schema": schema, "turns": []})
            row["turns"].append(hat or "no hat")
    return sorted(seen.values(), key=lambda row: (row["name"], row["turns"]))


def counts(items: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Items per kind and per source (``catalogue file`` or ``pack``)."""
    out: dict[str, dict[str, int]] = {}
    for item in items:
        by_source = out.setdefault(item["kind"], {})
        source = "catalogue file" if item["source"] == "catalogue file" else "pack"
        by_source[source] = by_source.get(source, 0) + 1
    return dict(sorted(out.items()))


def snapshot(files: dict[str, dict[str, Any]], packs: dict[str, dict[str, Any]],
             entries: dict[str, dict[str, Any]], held: dict[str, dict[str, Any]],
             layout: dict[str, Any], tools: list[dict[str, Any]], hats: list[dict[str, str]],
             head: str) -> dict[str, Any]:
    """The snapshot of the given catalogue files and packs."""
    served_files, left_files = file_items(files, held, entries)
    served_lines, left_lines = pack_items(packs, entries, layout)
    items = served_files + served_lines
    return {"schema": SCHEMA, "head": head, "counts": counts(items),
            "items_digest": words_fingerprint(items), "items": items, "left_out": left_files + left_lines,
            "facts": named_facts(items, entries), "tools": tools, "hats": hats, "sheets": layout}


def check(snap: dict[str, Any], approved: list[dict[str, Any]]) -> list[str]:
    """Where the snapshot and the reach table's approved items
    (``approved_items``) disagree: an approved item neither served nor left
    out, an item the reach table does not list, an item listed twice, or an
    item served that the reach table marks stale. Craft entries are not
    compared (the reach table lists them only as if a stage were on).
    Empty when they agree."""
    want = {f"{i['source']}|{i['id']}": i["state"] for i in approved}
    got = [x["key"] for x in snap["items"] + snap["left_out"] if x["kind"] != "craft"]
    found = [f"listed twice: {k}" for k in sorted({k for k in got if got.count(k) > 1})]
    found += [f"approved but neither served nor left out: {k}" for k in sorted(set(want) - set(got))]
    found += [f"not an approved item of the reach table: {k}" for k in sorted(set(got) - set(want))]
    found += [f"served, but the reach table marks it stale: {x['key']}" for x in snap["items"]
              if want.get(x["key"]) == "stale"]
    return found


def summary(snap: dict[str, Any], found: list[str]) -> str:
    out = [(f"Kernel snapshot of head {snap['head']}: {len(snap['items'])} items served, "
            f"{len(snap['left_out'])} approved items left out; items digest {snap['items_digest']}."), "",
           "| kind | catalogue file | pack |", "|---|---|---|"]
    out += [f"| {kind} | {by.get('catalogue file', 0)} | {by.get('pack', 0)} |"
            for kind, by in snap["counts"].items()]
    out += [f"- left out: {x['key']}: {x['why']}" for x in snap["left_out"]]
    out += [f"- check: {f}" for f in found]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="write the snapshot as JSON here (default: print the counts only)")
    args = ap.parse_args(argv)
    from app.agents.driver import catalogue_files, context, kernel_packs, sheets
    from app.agents.runtime import Agent

    files = catalogue_files.load()
    packs = kernel_packs.load()
    entries = kernel_packs._entries()
    held = {entry["id"]: entry for _, entry in catalogue_files.capabilities()}
    hats = context.hats()
    agent = Agent(name="kernel-snapshot", description="kernel snapshot", system_prompt="", allowed_blocks=[])
    head = os.environ.get("GITHUB_SHA") or os.popen("git rev-parse HEAD").read().strip() or "?"
    snap = snapshot(files, packs, entries, held, sheets.load(), offered_tools(agent, hats), hats, head)
    found = check(snap, reach_table.approved_items(files=files, packs=packs, basis=entries))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(snap, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    sys.stdout.write(summary(snap, found))
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
