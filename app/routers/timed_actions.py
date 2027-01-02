"""The user's own Scheduler (app/core/timed_actions.py), for the page.

Save in the panel is the user's own press, so it needs no second card. Every
route answers 404 while the block is off, and for another user's item.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core import deliveries, features, projects, timed_actions as store
from app.core.offload import off_loop
from app.dependencies import require_user


async def _person(auth: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
    if not features.on(store.FEATURE.name):
        raise HTTPException(404, "Not found")
    if auth.get("auth_method") == "api_key":
        raise HTTPException(403, "Only a signed-in user can do this.")
    return auth


router = APIRouter(prefix="/v1/timed-actions")


class Item(BaseModel):
    title: str = ""
    question: str = ""
    first_local: str = ""
    repeat_rule: str = ""
    time_zone: str = ""
    #: The kinds of places each result also goes to; left out, an item keeps its own.
    deliver_to: Optional[List[str]] = None


class NewItem(Item):
    project_id: str


class Preview(Item):
    #: The item being edited, whose first time may have passed.
    id: Optional[str] = None


async def _done(work, *args: Any) -> Any:
    try:
        found = await off_loop(work, *args)
    except store.NotPossible as exc:
        raise HTTPException(422, str(exc)) from exc
    if found is None or found is False:
        raise HTTPException(404, "Not found")
    return found


async def _open(project_id: str, user_id: str) -> None:
    if not await off_loop(projects.can_access_project, project_id, user_id, True):
        raise HTTPException(404, "Not found")


async def _save(user_id: str, project_id: str, item: Item, item_id: Optional[str]) -> Dict[str, Any]:
    def save() -> Optional[Dict[str, Any]]:
        # None named leaves the item's own as they are, also one not connected now.
        places = None if item.deliver_to is None else store.places_for(user_id, item.deliver_to)
        return store.save(user_id, project_id, item.model_dump(exclude={"project_id", "deliver_to"}), item_id,
                          None, places)

    return await _done(save)


@router.get("")
async def list_items(project_id: Optional[str] = Query(None), auth: dict = Depends(_person)):
    places = await off_loop(deliveries.places, auth["user_id"])
    return {"items": await off_loop(store.listing, auth["user_id"], project_id),
            **({"places": [{"kind": p.kind, "target": p.target, "shown": p.shown} for p in places]} if places else {})}


@router.post("")
async def add_item(item: NewItem, auth: dict = Depends(_person)):
    await _open(item.project_id, auth["user_id"])
    return await _save(auth["user_id"], item.project_id, item, None)


@router.post("/preview")
async def preview(item: Preview, auth: dict = Depends(_person)):
    """The next three times, as the panel shows them before Save."""
    before = await _done(store.get, item.id, auth["user_id"]) if item.id else None
    fields = item.model_dump(exclude={"id", "deliver_to"})
    fields.update(title=fields["title"] or "-", question=fields["question"] or "-")
    good = await _done(store.checked, fields, None, before)
    return {"next": [store.utc(t) for t in good["next"]],
            "shown": [store.in_zone(t, good["time_zone"]) for t in good["next"]]}


@router.put("/{item_id}")
async def change_item(item_id: str, item: Item, auth: dict = Depends(_person)):
    held = await _done(store.get, item_id, auth["user_id"])
    await _open(held["project_id"], auth["user_id"])
    return await _save(auth["user_id"], held["project_id"], item, item_id)


@router.delete("/{item_id}")
async def remove_item(item_id: str, auth: dict = Depends(_person)):
    await _done(store.remove, item_id, auth["user_id"])
    return {"status": "ok"}


@router.post("/{item_id}/pause")
async def pause_item(item_id: str, auth: dict = Depends(_person)):
    return await _done(store.pause, item_id, auth["user_id"])


@router.post("/{item_id}/start")
async def start_item(item_id: str, auth: dict = Depends(_person)):
    return await _done(store.start, item_id, auth["user_id"])


@router.post("/{item_id}/run")
async def run_item(item_id: str, auth: dict = Depends(_person)):
    """Run it now; the open run when there is one."""
    return store.shown_run(await _done(store.run_now, item_id, auth["user_id"]))


@router.post("/{item_id}/seen")
async def mark_seen(item_id: str, auth: dict = Depends(_person)):
    await _done(store.seen, item_id, auth["user_id"])
    return {"status": "ok"}


@router.get("/{item_id}/runs")
async def list_runs(item_id: str, auth: dict = Depends(_person)):
    runs = await off_loop(store.runs, item_id, auth["user_id"])
    if runs is None:
        raise HTTPException(404, "Not found")
    for sent in (d for run in runs for d in run.get("deliveries", []) if d["again"]):
        row = await off_loop(deliveries.get, sent["id"], auth["user_id"])
        sent["again"] = row is not None and (await deliveries.shown_to(row, auth))["again"]
    return {"runs": runs}
