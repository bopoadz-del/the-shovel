#!/usr/bin/env python3
"""Render-side RAG cleanup: remove unsupported zero-chunk document rows.

Reads a JSON list of target doc_ids from a local path, deletes the matching
documents of the given project with their stored files, and reports counts.

Usage (on Render worker):
    python scripts/rag_cleanup_unsupported.py \
        --project-id example_infra_pack \
        --targets rag_cleanup_targets.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.core import projects  # noqa: E402


def load_targets(path: str) -> List[Dict[str, Any]]:
    """Target doc_ids from a local JSON file (there is no object store)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read())


def cleanup(project_id: str, targets: List[Dict[str, Any]], dry_run: bool = False) -> Dict[str, Any]:
    """Delete the target documents of ``project_id`` the way the app deletes a
    document: row, chunks, index entry, stored file and copies, and the
    documents the platform made out of it, which ``derived_deleted`` names (in
    a dry run too). A target that is not in the project is left alone."""
    out: Dict[str, Any] = {"documents_deleted": 0, "files_removed": 0, "files_not_removed": [],
                           "files_kept_in_use": 0, "derived_deleted": [], "not_in_project": []}
    for target in targets:
        if target["doc_id"] in out["derived_deleted"]:
            continue
        doc = projects.get_document(target["doc_id"])
        if not doc or doc.get("project_id") != project_id:
            out["not_in_project"].append(target["doc_id"])
            continue
        if dry_run:
            made = [d["id"] for d in projects.documents_derived_from(doc["id"])]
            purged = {"file_removed": False, "derived_deleted": made}
        else:
            purged = projects.purge_document(doc["id"])
        out["documents_deleted"] += 1
        out["files_removed"] += int(purged["file_removed"])
        out["files_kept_in_use"] += purged.get("files_kept_in_use", 0)
        for key in ("files_not_removed", "derived_deleted"):
            out[key] += purged.get(key, [])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove unsupported zero-chunk documents from RAG")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--targets", required=True, help="Local path to cleanup_targets.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    targets = load_targets(args.targets)
    print(f"[cleanup] loaded {len(targets)} target doc_ids")
    print(f"[cleanup] dry_run={args.dry_run}")

    results = cleanup(args.project_id, targets, dry_run=args.dry_run)
    for name, value in results.items():
        print(f"[cleanup] {name.replace('_', ' ')}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
