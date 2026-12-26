"""The support condition as a declared input: the supports a calculator holds,
how they are declared to the model, and the one reader of the value a call
gives. The user's message is never read for it: which support applies is the
model's judgment, passed in the calculator's own input, and a call that gives
none is asked for it.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, FrozenSet, NamedTuple, Optional, Tuple

from app.lib.formula_registry import Param


class _Held(NamedTuple):
    meaning: str
    needs: Tuple[FrozenSet[str], ...]        # one word of each group is written
    may: FrozenSet[str] = frozenset()        # what else describes the same support


_ENDS = frozenset({"end", "ends", "side", "sides", "edge", "edges", "support", "supports"})
_BOTH = frozenset({"both", "two"})
_FIXED = frozenset({"fixed", "built", "encastre", "restrained", "clamped"})
_CANTILEVER = frozenset({"cantilever", "cantilevers", "cantilevered"})
_JOINTS = frozenset({"pinned", "hinged", "roller", "rollers", "bearings"})
# Words that say nothing about which support it is.
_PLAIN = frozenset({"a", "an", "the", "its", "is", "are", "at", "on", "over", "of", "with", "and", "in", "condition",
                    "slab", "beam", "span"}) | _ENDS

_HELD: Dict[str, _Held] = {
    "simply_supported": _Held(
        "simply supported at both ends", (frozenset({"simply", "simple", "freely"}), frozenset({"supported", "support", "supports", "span"})),
        _BOTH | _JOINTS),
    "one_end_continuous": _Held(
        "continuous at one end, simply supported at the other", (frozenset({"continuous"}), frozenset({"one"}), _ENDS),
        frozenset({"other", "simply", "supported", "discontinuous"})),
    "both_ends_continuous": _Held("continuous at both ends", (frozenset({"continuous"}), _BOTH, _ENDS)),
    "cantilever": _Held("fixed at one end and free at the other", (_CANTILEVER,), _FIXED | {"one", "other", "free", "root"}),
    "fixed_fixed": _Held("fixed at both ends", (_FIXED, _BOTH)),
    "propped_cantilever": _Held("fixed at one end, simply supported at the other", (frozenset({"propped"}), _CANTILEVER),
                                _FIXED | _JOINTS | {"one", "other", "simply", "supported"}),
    "overhang": _Held("two supports inside the length, one or both ends free", (frozenset({"overhang", "overhanging"}),),
                      _BOTH | {"one", "free", "simply", "supported"}),
}


def support_param(keys: Tuple[str, ...]) -> Param:
    """The declared input of a calculator that holds the supports ``keys``."""
    return Param("-", label="support condition", required=True, choices=tuple((k, _HELD[k].meaning) for k in keys))


def read_support(value: Any, keys: Tuple[str, ...], name: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """``(support, refusal)`` for the support a call gives the input ``name``.

    A held support is known however it is spelled; a value with a word that is
    not of that support ("propped cantilever" where only a cantilever is held)
    is refused by its own name with what is held. No value is asked for.
    """
    takes = "; ".join(f"{k} ({_HELD[k].meaning})" for k in keys)
    text = unicodedata.normalize("NFKD", str("" if value is None else value)).casefold()
    if text.strip() in ("", "-"):
        return None, {"error": f"{name} is needed: no support condition was given and none is assumed. It is one of: {takes}.",
                      "needs_input": [name]}
    words = re.findall(r"[^\W\d_]+|\d+", "".join(c for c in text if not unicodedata.combining(c)))
    if "_".join(words) in keys:
        return "_".join(words), None
    # "one-way" is the kind of slab, not a count of its ends.
    spoken = set(re.sub(r"\bone way\b", " ", " ".join(words)).split())
    for key in keys:  # a held support in the words its own line uses
        if words == re.findall(r"[^\W\d_]+|\d+", _HELD[key].meaning):
            return key, None
    if {"one", "other", "continuous"} <= spoken and not spoken & {"simply", "discontinuous"}:
        # "one end continuous, the other end continuous": each end is named,
        # and only the continuous kind is, so which support it is stays open.
        spoken.add("each end continuous")
    matched = [k for k in keys if all(spoken & group for group in _HELD[k].needs)
               and spoken <= _PLAIN | _HELD[k].may | frozenset().union(*_HELD[k].needs)]
    if len(matched) == 1:
        return matched[0], None
    return None, {"error": f"{name} {str(value)!r} is not a support this formula is worked for. It is one of: {takes}."}
