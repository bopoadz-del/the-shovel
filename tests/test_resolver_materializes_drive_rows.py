"""File resolvers find a document's file on this disk and never ask its source.

A Drive-ingested row keeps no stored file (docs/INGEST_EXCLUSION_RULE.md):
its ``file_path`` names a file that is not on this disk. The agent's file
resolver and boq_processor's resolver go through
``projects.materialize_document_path``, which looks on this disk only: the
stored file, the copy kept from an earlier fetch, the same file uploaded.
Nothing is read from Google Drive when a question is answered (owner, 27
Dec). A job an admin starts fetches from the source by name,
``projects.source_document_path``; that fetch is asserted there.

Every test builds its own project, rows and fake Drive downloader.
"""
from __future__ import annotations

import os
import uuid

import pytest


@pytest.fixture()
def store(tmp_path, monkeypatch):
    from app.core import projects

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    downloads: list[str] = []
    drive: dict[str, bytes] = {}

    def _download(fid):
        downloads.append(fid)
        if fid in drive:
            return drive[fid], None
        return None, f"no Drive file {fid}"

    monkeypatch.setattr("app.core.gdrive_service.download_file_bytes", _download)
    monkeypatch.setattr(
        "app.core.gdrive_service.get_file_metadata", lambda fid: ({}, None),
    )
    monkeypatch.setattr(
        "app.core.gdrive_service.download_public_file_bytes",
        lambda fid: (None, f"no public Drive file {fid}"),
    )
    monkeypatch.setattr(
        "app.core.gdrive_service.find_file_id_by_exact_name",
        lambda name: (None, f"no Drive file named {name}"),
    )
    projects._test_drive = drive  # type: ignore[attr-defined]
    projects._test_downloads = downloads  # type: ignore[attr-defined]
    yield projects
    for attr in ("_test_drive", "_test_downloads"):
        if hasattr(projects, attr):
            delattr(projects, attr)


def _project(store) -> str:
    return store.create_project(f"resolver-{uuid.uuid4().hex[:8]}")["id"]


def _names(tag: str) -> dict[str, str]:
    """Three distinct file names built per test, so no name repeats across runs."""
    return {
        "local": f"{tag}-local-bill.csv",
        "drive": f"{tag}-drive-bill.csv",
        "none": f"{tag}-orphan-bill.csv",
    }


def _seed(store, tmp_path, pid: str, names: dict[str, str]) -> dict[str, bytes]:
    from app.core import file_crypto

    local_bytes = f"item,qty\n{uuid.uuid4().hex},3\n".encode()
    drive_bytes = f"item,qty\n{uuid.uuid4().hex},7\n".encode()
    drive_id = f"drive-{uuid.uuid4().hex[:10]}"

    local_path = str(tmp_path / f"stored-{uuid.uuid4().hex[:6]}.csv")
    file_crypto.write_document(local_path, local_bytes)
    store.add_document(pid, names["local"], file_path=local_path, size=len(local_bytes))
    # Drive-ingested: stale local path, bytes only on Drive.
    store.add_document(
        pid, names["drive"], file_path=str(tmp_path / "gone" / "transient.csv"), size=0,
        metadata={"source": "p1b_server_drive_reingestion", "drive_file_id": drive_id},
    )
    # Neither local bytes nor a Drive pointer.
    store.add_document(pid, names["none"], file_path=str(tmp_path / "gone" / "lost.csv"), size=0)
    store._test_drive[drive_id] = drive_bytes
    return {"local": local_bytes, "drive": drive_bytes}


def _read_plain(path: str) -> bytes:
    from app.core import file_crypto

    return file_crypto.read_document(path)


RESOLVERS = ["runtime", "boq"]


def _resolver(kind):
    if kind == "runtime":
        from app.agents.runtime import _resolve_file_path

        return _resolve_file_path
    from app.blocks.boq_processor import _resolve_via_project

    return _resolve_via_project


@pytest.mark.parametrize("kind", RESOLVERS)
def test_a_stored_document_resolves_and_a_drive_only_one_is_not_fetched(store, tmp_path, kind):
    pid = _project(store)
    names = _names(uuid.uuid4().hex[:6])
    expected = _seed(store, tmp_path, pid, names)
    resolve = _resolver(kind)

    local = resolve(pid, names["local"])
    drive = resolve(pid, names["drive"])

    assert local != names["local"] and os.path.isabs(local)
    assert _read_plain(local) == expected["local"]
    # A document whose file is only at its source is not found, and the
    # source is not asked.
    assert drive == names["drive"]
    assert store._test_downloads == []


@pytest.mark.parametrize("kind", RESOLVERS)
def test_a_drive_only_document_resolves_from_the_copy_kept_on_this_disk(store, tmp_path, kind):
    from app.core import file_crypto

    pid = _project(store)
    names = _names(uuid.uuid4().hex[:6])
    expected = _seed(store, tmp_path, pid, names)
    row = next(d for d in store.list_documents(pid) if d["original_name"] == names["drive"])
    file_crypto.write_document(store._preview_cache_path(row), expected["drive"])

    drive = _resolver(kind)(pid, names["drive"])

    assert drive != names["drive"] and os.path.isabs(drive) and "gone" not in drive
    assert _read_plain(drive) == expected["drive"]
    assert store._test_downloads == []


@pytest.mark.parametrize("which", ["drive", "local"])
def test_a_job_an_admin_starts_fetches_from_the_source_by_name(store, tmp_path, which):
    """The fetch the resolvers no longer make is the named function's."""
    pid = _project(store)
    names = _names(uuid.uuid4().hex[:6])
    expected = _seed(store, tmp_path, pid, names)
    row = next(d for d in store.list_documents(pid) if d["original_name"] == names[which])

    path = store.source_document_path({"id": row["id"], "original_name": row["original_name"]})

    assert path and os.path.exists(path) and "gone" not in path
    assert _read_plain(path) == expected[which]
    assert (len(store._test_downloads) == 1) is (which == "drive")
    assert store.source_document_path(None) is None and store.source_document_path("a-name.csv") is None


@pytest.mark.parametrize("kind", RESOLVERS)
def test_a_document_with_neither_bytes_nor_drive_id_is_still_not_found(store, tmp_path, kind):
    pid = _project(store)
    names = _names(uuid.uuid4().hex[:6])
    _seed(store, tmp_path, pid, names)

    assert _resolver(kind)(pid, names["none"]) == names["none"]


def test_boq_processor_reports_file_not_found_for_an_unmaterialisable_row(store, tmp_path):
    """Nothing is hidden: the block's own not-found error still reaches the user."""
    import asyncio

    from app.blocks.boq_processor import BOQProcessorBlock

    pid = _project(store)
    names = _names(uuid.uuid4().hex[:6])
    _seed(store, tmp_path, pid, names)

    out = asyncio.run(BOQProcessorBlock().execute(
        {"file_path": names["none"]}, {"project_id": pid},
    ))
    text = str(out)
    assert "not found" in text.lower(), text


@pytest.mark.parametrize("tag", ["north", "south"])
def test_boq_processor_reads_a_drive_only_bill_from_the_copy_kept_on_this_disk(store, tmp_path, tag):
    import asyncio

    from app.blocks.boq_processor import BOQProcessorBlock
    from app.core import file_crypto

    pid = _project(store)
    names = _names(f"{tag}-{uuid.uuid4().hex[:6]}")
    expected = _seed(store, tmp_path, pid, names)
    row = next(d for d in store.list_documents(pid) if d["original_name"] == names["drive"])
    file_crypto.write_document(store._preview_cache_path(row), expected["drive"])

    out = asyncio.run(BOQProcessorBlock().execute(
        {"file_path": names["drive"]}, {"project_id": pid},
    ))
    text = str(out).lower()
    assert "file not found" not in text, out
    assert store._test_downloads == []


@pytest.mark.parametrize("kind", RESOLVERS)
def test_the_source_is_never_asked_by_a_resolve(store, tmp_path, kind):
    """Not for an exact match whose file is not on this disk, and not by the
    substring pass after it."""
    resolve = _resolver(kind)
    pid = _project(store)
    tag = uuid.uuid4().hex[:6]
    fid = f"drive-missing-{tag}"
    name = f"{tag}-absent-on-drive.csv"
    store.add_document(
        pid, name, file_path=str(tmp_path / "gone" / "x.csv"), size=0,
        metadata={"drive_file_id": fid},
    )

    assert resolve(pid, name) == name
    assert store._test_downloads == []


@pytest.mark.parametrize("kind,listing", [("runtime", "list_document_names"), ("boq", "list_documents")])
def test_an_empty_name_never_reads_the_document_store(store, monkeypatch, kind, listing):
    """No name, no lookup: an empty reference returns as-is without a store query."""
    pid = _project(store)
    reads: list[str] = []
    monkeypatch.setattr(store, listing, lambda pid, **_kw: reads.append(pid) or [])

    assert _resolver(kind)(pid, "") == ""
    assert reads == []


@pytest.mark.parametrize("bad", [None, "a-bare-name.csv"])
def test_materialize_document_path_refuses_a_non_row(store, bad):
    assert store.materialize_document_path(bad) is None


@pytest.mark.parametrize("project_id", ["", None])
def test_schedule_picker_without_a_project_never_reads_the_store(store, monkeypatch, project_id):
    from app.agents.runtime import _resolve_histogram_schedule_file

    reads: list = []
    monkeypatch.setattr(store, "list_document_names", lambda pid, **_kw: reads.append(pid) or [])

    assert _resolve_histogram_schedule_file(project_id, "histogram please") == (None, "")
    assert reads == []


@pytest.mark.parametrize("where", ["local", "kept"])
def test_schedule_picker_returns_a_readable_xer(store, tmp_path, where):
    """The .xer picker reads a schedule whose file is stored, or kept on this
    disk from an earlier fetch, and asks the source for neither."""
    from app.agents.runtime import _resolve_histogram_schedule_file
    from app.core import file_crypto

    pid = _project(store)
    tag = uuid.uuid4().hex[:6]
    name = f"{tag}-programme.xer"
    body = f"ERMHDR\t{uuid.uuid4().hex}\n".encode()
    if where == "local":
        path = str(tmp_path / f"{tag}.xer")
        file_crypto.write_document(path, body)
        store.add_document(pid, name, file_path=path, size=len(body))
    else:
        row = store.add_document(
            pid, name, file_path=str(tmp_path / "gone" / f"{tag}.xer"), size=0,
            metadata={"drive_file_id": f"drive-{tag}"},
        )
        file_crypto.write_document(store._preview_cache_path(row), body)

    fp, label = _resolve_histogram_schedule_file(pid, "histogram from the schedule")

    assert label == name
    assert fp and os.path.exists(fp) and "gone" not in fp
    assert _read_plain(fp) == body
    assert store._test_downloads == []


@pytest.mark.parametrize("tag", ["a", "b"])
def test_schedule_picker_does_not_fetch_a_schedule_that_is_only_at_its_source(store, tmp_path, tag):
    from app.agents.runtime import _resolve_histogram_schedule_file

    pid = _project(store)
    fid = f"drive-{tag}-{uuid.uuid4().hex[:6]}"
    store._test_drive[fid] = b"ERMHDR\tonly at the source\n"
    store.add_document(
        pid, f"{tag}-programme.xer", file_path=str(tmp_path / "gone" / f"{tag}.xer"), size=0,
        metadata={"drive_file_id": fid},
    )

    fp, _label = _resolve_histogram_schedule_file(pid, "histogram from the schedule")

    assert not fp
    assert store._test_downloads == []
