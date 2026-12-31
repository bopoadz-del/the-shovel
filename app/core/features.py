"""One switch for each block that can be turned on or off as a whole.

A feature is off unless its switch is set. One that reaches an outside service
is also off while a setting it needs is missing, and always off on premise,
where nothing may leave the building. Everything that depends on a feature asks
``on(name)``: the tools it offers (``ToolSpec.available``), its routes, and the
page (``GET /v1/features``). So a feature that is off changes nothing for
anyone, and there is one place to ask.

The switch is an environment name; the live service is given it through
``scripts/service_env_flag.py``. Keys and secrets are never switches: they are
listed under ``needs`` by name, and only the names are ever reported.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

_ON_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Feature:
    name: str
    #: The environment name that turns it on; unset or anything else is off.
    switch: str
    #: Environment names that must be set, for an outside service.
    needs: Tuple[str, ...] = ()
    #: It sends something off the platform, so it is never on on premise.
    outside: bool = False
    #: The features it is built on: it is off while one of them is.
    requires: Tuple[str, ...] = ()


_FEATURES: Dict[str, Feature] = {}


def register(feature: Feature) -> Feature:
    """Declare a feature where it is built. The same declaration twice is one
    feature; two different ones under one name is a fault."""
    existing = _FEATURES.get(feature.name)
    if existing is not None and existing != feature:
        raise ValueError(f"feature {feature.name!r} is declared twice")
    _FEATURES[feature.name] = feature
    return feature


def get(name: str) -> Feature:
    try:
        return _FEATURES[name]
    except KeyError:
        raise KeyError(f"no feature named {name!r}; declared: {sorted(_FEATURES)}") from None


def names() -> List[str]:
    return sorted(_FEATURES)


def switch_is_off(switch: object) -> bool:
    """``switch`` is a declared feature's, and no feature with it is on now."""
    mine = [f.name for f in _FEATURES.values() if switch and f.switch == switch]
    return bool(mine) and not any(on(name) for name in mine)


def switched(name: str) -> bool:
    """The switch alone, whatever else the feature needs."""
    return (os.environ.get(get(name).switch) or "").strip().lower() in _ON_VALUES


def missing(name: str) -> List[str]:
    """The needed settings that are not set: names only, never a value."""
    return [n for n in get(name).needs if not (os.environ.get(n) or "").strip()]


def on_premise() -> bool:
    """True on premise, and when the profile cannot be read: a deployment
    that does not say where it runs sends nothing out."""
    from app.core import deployment_profile

    try:
        return deployment_profile.deployment_profile() == deployment_profile.ONPREM
    except deployment_profile.DeploymentProfileError:
        return True


def on(name: str) -> bool:
    feature = get(name)
    if not switched(name) or missing(name):
        return False
    if feature.outside and on_premise():
        return False
    return all(on(other) for other in feature.requires)


def all_on() -> List[str]:
    return [n for n in names() if on(n)]


def report() -> List[Dict[str, object]]:
    """Every feature for an admin: its switch, whether it is on, and what is
    still missing, by name."""
    return [{"name": n, "switch": get(n).switch, "switched": switched(n), "on": on(n),
             "missing": missing(n), "outside": get(n).outside,
             "on_premise": bool(get(n).outside and on_premise())}
            for n in names()]
