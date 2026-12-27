"""Everything the platform holds is within the model's reach, or says why not.

What the platform holds: every public action of a loaded container (the
methods its own classes define) and every loaded block. What the model is
offered: the tools the driver path offers and the workflows ``run_workflow``
runs (the registry's and the route catalogue's own answers, less what the
packs switch off). Whatever is held and not offered is named, with its
reason, in config/not_offered.yaml; ``out_of_reach`` is what is neither."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any, Callable, Dict, List, Set

#: Why something held is not offered (config/not_offered.yaml, ``because``).
BECAUSE = ("owner_dropped", "plumbing", "infrastructure", "read_by",
           "same_as", "switched_off", "model_does_it")

_ROOT = Path(__file__).resolve().parents[3]
_PATH = _ROOT / "config" / "not_offered.yaml"


class ReachError(ValueError):
    """config/not_offered.yaml says something that is not so."""


def offered() -> Dict[str, Set[str]]:
    """``{"tools": ..., "workflows": ...}`` the model is offered: the driver
    path's tools (``tool_registry.driver_tools``) and the route catalogue's
    workflows, less what the packs switch off; a tool named like a workflow
    is offered once, as the workflow (as ``tools.offered`` does)."""
    from app.agents.core import tool_registry
    from app.agents.driver import catalogue, routes

    off = catalogue.switched_off()
    workflows = {w for w in routes.catalogue() if f"workflow:{w}" not in off}
    tools = {t for t in tool_registry.driver_tools() if f"tool:{t}" not in off}
    return {"tools": tools - workflows, "workflows": workflows}


def _containers() -> List[Any]:
    """Every loaded block that is a container, as the platform holds it."""
    from app.blocks import BLOCK_REGISTRY
    from app.core.universal_base import UniversalContainer
    from app.dependencies import get_block_instance

    return [get_block_instance(name) for name, cls in sorted(BLOCK_REGISTRY.items())
            if isinstance(cls, type) and issubclass(cls, UniversalContainer)]


def _own_actions(container: Any) -> Dict[str, Callable]:
    """The public methods a container's own classes define, by name: not the
    ones every block and container shares (``UniversalContainer`` and up)."""
    from app.core.universal_base import UniversalContainer

    shared = {n for k in UniversalContainer.__mro__ for n in vars(k)}
    mro = type(container).__mro__
    own: Dict[str, Callable] = {}
    for k in mro[:mro.index(UniversalContainer)]:
        for name, value in vars(k).items():
            if not name.startswith("_") and name not in shared and inspect.isfunction(value):
                own.setdefault(name, value)
    return own


def held() -> Dict[str, Any]:
    """``{"actions": {name: offered?}, "blocks": {name: offered?}}``: every
    container action and every loaded block, and whether the model is
    offered it. An action is offered when its method runs under an offered
    workflow, or its name is an offered tool or workflow. A block is offered
    when it is a container with an offered action, or an offered tool is
    defined in its module."""
    from app.agents.core import tool_registry
    from app.blocks import BLOCK_REGISTRY

    names = offered()
    doors = names["tools"] | names["workflows"]
    actions: Dict[str, bool] = {}
    with_offer: Set[str] = set()
    for container in _containers():
        table = container.get_actions() if hasattr(container, "get_actions") else {}
        running = {getattr(table[w], "__func__", table[w]) for w in names["workflows"] if w in table}
        mine = {name: fn in running or name in doors for name, fn in _own_actions(container).items()}
        actions.update(mine)
        if any(mine.values()):
            with_offer.add(type(container).__module__)
    tool_modules = {getattr(spec.handler, "__module__", "") for spec in
                    (tool_registry.get(t) for t in names["tools"]) if spec is not None}
    blocks = {name: cls.__module__ in with_offer | tool_modules
              for name, cls in BLOCK_REGISTRY.items()}
    return {"actions": actions, "blocks": blocks}


def _load() -> Dict[str, Dict[str, Dict[str, Any]]]:
    import yaml

    with open(_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {kind: dict(raw.get(kind) or {}) for kind in ("actions", "blocks")}


def _a_feature_switch(switch: Any) -> bool:
    """``switch`` is the switch of a feature the platform registers
    (``app.core.features``)."""
    from app.core import features

    return bool(switch) and any(features.get(n).switch == switch for n in features.names())


def _switched_on(switch: Any) -> bool:
    """A registered feature with this switch is on now."""
    from app.core import features

    return any(features.on(n) for n in features.names() if features.get(n).switch == switch)


def _names_the_block(at: Any, block: str) -> bool:
    """``at`` is a place in the repository whose code names ``block``:
    ``path:name``, a function or a module's own value, wherever it stands in
    the file; or ``path:line``."""
    path, _, place = str(at or "").rpartition(":")
    if not path or not place or not (_ROOT / path).is_file():
        return False
    source = (_ROOT / path).read_text(encoding="utf-8")
    lines = source.splitlines()
    if place.isdigit():
        return 0 < int(place) <= len(lines) and block in lines[int(place) - 1]
    tree = ast.parse(source)
    spans = [n for n in ast.walk(tree) if getattr(n, "name", None) == place
             and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    spans += [n for n in tree.body if isinstance(n, ast.Assign)
              and any(getattr(t, "id", None) == place for t in n.targets)]
    return any(isinstance(c, ast.Constant) and c.value == block for n in spans for c in ast.walk(n))


def not_offered() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """config/not_offered.yaml, checked against what is held and offered now.
    Raises ``ReachError`` for a reason not in ``BECAUSE``, a name the model
    is offered, a drop that does not say when, a read_by whose target is not
    offered, a same_as whose target is neither offered nor named read_by (an
    offered ``tool`` or ``workflow`` may be its target too), a block's
    read_by line that does not name it, a switched_off entry whose switch no
    registered feature has, or a model_does_it entry that does not say why.
    A name the platform does not hold here is not checked (``unknown``); an
    entry whose tool or workflow the platform declares but this profile does
    not load does not hold here, and is left out of what is returned. A
    switched_off entry that names the ``tool`` or ``workflow`` its switch
    turns on is held to read_by's rule while the switch is on; one that is
    itself offered then is left out of what is returned."""
    named = _load()
    now = held()
    doors = offered()
    absent = _declared_doors()
    problems: List[str] = []
    away: List[tuple] = []
    for kind, entries in named.items():
        for name, entry in entries.items():
            if name not in now[kind]:
                continue
            entry = entry or {}
            door_name = entry.get("tool") or entry.get("workflow")
            door = "tools" if entry.get("tool") else "workflows"
            why = entry.get("because")
            if why != "switched_off" and door_name in absent[door]:
                away.append((kind, name))
                continue
            where = f"{kind}.{name}"
            if why not in BECAUSE:
                problems.append(f"{where}: reason {why!r} is not one of {', '.join(BECAUSE)}")
                continue
            if why == "switched_off" and now[kind].get(name) and _switched_on(entry.get("switch")):
                away.append((kind, name))  # its switch is on: offered, so not named here
                continue
            if now[kind].get(name):
                problems.append(f"{where}: the model is offered it")
            if why == "owner_dropped" and not entry.get("said"):
                problems.append(f"{where}: a drop says when the owner said it")
            if why == "switched_off" and not _a_feature_switch(entry.get("switch")):
                problems.append(f"{where}: switch {entry.get('switch')!r} is no registered feature's")
            if why == "model_does_it" and not entry.get("said"):
                problems.append(f"{where}: says why the model does it")
            if why == "read_by" or (why == "switched_off" and door_name and _switched_on(entry.get("switch"))):
                target = entry.get("tool") or entry.get("workflow")
                door = "tools" if entry.get("tool") else "workflows"
                if target not in doors[door]:
                    problems.append(f"{where}: read by {target!r}, which is not offered")
                if kind == "blocks" and not _names_the_block(entry.get("at"), name):
                    problems.append(f"{where}: {entry.get('at')!r} is no line that names it")
            if why == "same_as" and (entry.get("tool") or entry.get("workflow")):
                target = entry.get("tool") or entry.get("workflow")
                if target not in doors["tools" if entry.get("tool") else "workflows"]:
                    problems.append(f"{where}: the same as {target!r}, which is not offered")
            elif why == "same_as":
                other = entry.get("action") if kind == "actions" else entry.get("block")
                read = (entries.get(other) or {}).get("because") == "read_by"
                if not (now[kind].get(other) or read):
                    problems.append(f"{where}: the same as {other!r}, which is not offered or read by one")
    if problems:
        raise ReachError("; ".join(problems))
    for kind, name in away:
        named[kind].pop(name, None)
    return named


def _declared_doors() -> Dict[str, Set[str]]:
    """The tools and workflows the platform declares that this profile does
    not load: a registered tool whose block is switched off, a workflow a
    card declares that the catalogue does not list."""
    from app.agents.core import tool_registry
    from app.agents.driver import routes

    return {"tools": set(tool_registry.unavailable()),
            "workflows": set(routes.cards()) - set(routes.catalogue())}


def unknown() -> Dict[str, List[str]]:
    """Names config/not_offered.yaml gives that the platform does not hold now."""
    named, now = _load(), held()
    return {kind: sorted(set(named[kind]) - set(now[kind])) for kind in named}


def out_of_reach() -> Dict[str, List[str]]:
    """{"actions": [...], "blocks": [...]}: what the container and the block
    registry hold that the model is not offered and the file does not name."""
    named, now = not_offered(), held()
    return {kind: sorted(n for n, is_offered in now[kind].items()
                         if not is_offered and n not in named[kind])
            for kind in ("actions", "blocks")}
