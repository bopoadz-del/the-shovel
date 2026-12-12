"""Formulas from app.core.construction_knowledge owned by the procurement hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
import math
import re
from decimal import Decimal, localcontext
from app.lib.formula_registry import Param, formula, written_in_full, percent_from_fraction
from typing import Dict, List, Optional


_NO_CRITERION_SCORES = (
    "Which scores does each tenderer have (technical, commercial, HSE out of 100)?"
)

# A plain number, after thousands separators are removed. Rejects anything
# float() would also reject, without catching the exception.
_PLAIN_NUMBER = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)


def _score_number(value: object) -> Optional[float]:
    """A criterion cell as a float, or None when it is not a score."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not _PLAIN_NUMBER.match(text):
            return None
        return float(text)
    return None


# Words that make a criterion name a tender sum (an amount, lower is better)
# rather than a 0-100 score. "commercial" is not one: in this house it names
# a score (``commercial_score``).
_AMOUNT_WORDS = frozenset({"price", "cost", "sum", "amount"})

_PRICE_SCORE_RULE = "lowest amount / tenderer's amount x 100"


def _names_an_amount(criterion: str) -> bool:
    """True when the criterion's own name says its value is a tender sum."""
    words = re.split(r"[^a-z]+", criterion.lower())
    return any(word in _AMOUNT_WORDS for word in words)


def _amount_scores(tenderers: List[Dict], criterion: str) -> Optional[Dict[int, float]]:
    """Score an amount criterion as lowest / amount x 100, per tenderer index.

    Only when no tenderer already carries ``<criterion>_score`` and the bare
    ``criterion`` value of every tenderer that has one is a positive amount.
    Otherwise None: the bare values are left to be read as scores, as before.
    """
    if any(
        isinstance(t, dict) and _score_number(t.get(f"{criterion}_score")) is not None
        for t in tenderers
    ):
        return None
    amounts: Dict[int, float] = {}
    for index, tenderer in enumerate(tenderers):
        if not isinstance(tenderer, dict) or criterion not in tenderer:
            continue
        number = _score_number(tenderer[criterion])
        if number is None or number <= 0:
            return None
        amounts[index] = number
    if not amounts:
        return None
    lowest = min(amounts.values())
    return {index: lowest / amount * 100.0 for index, amount in amounts.items()}


def _fraction_weights(weights: Dict) -> tuple:
    """Weights as fractions, with how they were written.

    Returns (weights, read_as_percent, refusal). The weights are in percent
    (45 for 45 percent) and add to 100; they are divided by 100. Weights
    adding to 1 read as fractions and are refused with the percent form
    named (owner's policy 12 Dec, P4); any other sum is refused, and no
    weight is rescaled.
    """
    numbers = {}
    for name, value in weights.items():
        if not isinstance(name, str):
            continue
        number = _score_number(value)
        if number is None or number < 0:
            return weights, False, f"weight for {name} is not a number of 0 or more: {value!r}"
        numbers[name] = number
    if not numbers:
        return weights, False, "no criterion weights given"
    total = sum(numbers.values())
    with localcontext() as context:
        # Wide enough that the sum of any finite floats typed is exact.
        context.prec = 1300
        exact_total = sum(Decimal(repr(float(n))) for n in numbers.values()).normalize()
    if math.isclose(total, 100.0, rel_tol=1e-9):
        return {name: n / 100.0 for name, n in numbers.items()}, True, None
    if math.isclose(total, 1.0, rel_tol=1e-9):
        as_percent = ", ".join(f"{name} {percent_from_fraction(n)}" for name, n in numbers.items())
        return weights, False, (
            f"the weights add to 1, so they read as fractions; the weights are in percent "
            f"and add to 100: write {as_percent}")
    return weights, False, (
        f"the weights add to {format(exact_total, 'f')}: give weights in percent that add to 100; "
        f"none is rescaled")


def _repeated_names_refusal(names: List[str]) -> Optional[str]:
    """The refusal when two bidders carry the same name, else None. Totals,
    ranks and any per-bidder check are read by name, so two bidders under one
    name could not be told apart in the answer (owner's policy 12 Dec, P6)."""
    seen: Dict[str, int] = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
    repeated = [name for name, count in seen.items() if count > 1]
    if not repeated:
        return None
    listed = ", ".join(f"{name} ({seen[name]} times)" for name in repeated)
    return f"two or more bidders have the same name: {listed}. Give each bidder its own name."


def _fraction_scores_refusal(given: List[tuple]) -> Optional[str]:
    """The refusal when given scores read as fractions, else None.

    ``given``: (name, criterion, score) for every score the caller gave.
    Scores are out of 100 (owner's policy 12 Dec, P4: one convention per
    quantity). When every given score is between 0 and 1 and at least one
    is above 0, they read as fractions (0.8 for 80) and are refused with
    the out-of-100 form named. A bidder whose every score is between 0 and
    1, at least one above 0, next to bidders scored out of 100 is the
    fraction convention too, and is refused by name: ranked, it would come
    last without a word. A single low score among a bidder's own scores
    out of 100 (0.7 next to 80) is a score, and stands.
    """
    by_name: Dict[str, List[float]] = {}
    for name, _, score in given:
        by_name.setdefault(name, []).append(score)
    fractional = [name for name, scores in by_name.items()
                  if all(0 <= score <= 1 for score in scores) and any(score > 0 for score in scores)]
    if not fractional:
        return None
    rows = [(name, criterion, score) for name, criterion, score in given if name in fractional]
    as_given = ", ".join(f"{name} {criterion} {written_in_full(score)}" for name, criterion, score in rows)
    as_percent = ", ".join(f"{name} {criterion} {percent_from_fraction(score)}"
                           for name, criterion, score in rows)
    if all(0 <= score <= 1 for _, _, score in given):
        return (f"the scores read as fractions: every score given is between 0 and 1 ({as_given}). "
                f"Scores are out of 100: write {as_percent}.")
    names = fractional[0] if len(fractional) == 1 else ", ".join(fractional[:-1]) + " and " + fractional[-1]
    return (f"the scores of {names} read as fractions: each is between 0 and 1 ({as_given}), "
            f"while the others are scored out of 100. Scores are out of 100: write {as_percent}.")


def _criterion_score(tenderer: Dict, criterion: str) -> Optional[float]:
    """Read weighted criterion ``c`` from ``<c>_score`` or bare ``<c>``.

    The suffixed key wins when both are present. The same pair is used for
    every name in ``weights``, including names the caller supplies.
    """
    if not isinstance(tenderer, dict):
        return None
    for key in (f"{criterion}_score", criterion):
        if key not in tenderer:
            continue
        number = _score_number(tenderer[key])
        if number is not None:
            return number
    return None


@formula(
    owner='procurement',
    display_name='Tender evaluation',
    description='Scores and ranks tender submissions on the weighted criteria the user or the tender gives.',
    inputs={
        'tenderers': Param(label='tender submissions'),
        'weights': Param(label='criterion weights'),
    },
    outputs={'ranked_tenderers': '-', 'recommended': '-', 'weights_applied': '-', 'procedure': '-'},
)
def evaluate_tender(
    tenderers: List[Dict],
    weights: Dict,
) -> Dict:
    """
    Score and rank tender submissions per the tender analysis procedure.

    tenderers: list of dicts. Each weighted criterion ``c`` is read from
    ``<c>_score`` or, when that key is absent, from ``c``; a score is 0 to
    100. A score outside 0 to 100 is refused by name; scores that are all
    between 0 and 1 (at least one above 0) read as fractions and are
    refused with the out-of-100 form named (0.8 is written 80), for every
    tenderer or for one tenderer next to tenderers scored out of 100 (that
    tenderer is named). One low score among a tenderer's scores out of 100
    stands.

    weights: required, the user's or the tender's, by criterion name, in
    percent adding to 100. No weights are built in. Weights adding to 1
    (fractions) are refused with the percent form named; any other sum is
    refused. A tender amount of 0 or less is refused, naming the tenderer.

    A weighted criterion whose name says it is a tender sum (price, cost,
    sum, amount) and whose tenderers all carry the amount itself, not a
    ``<c>_score``, is scored lowest / amount x 100. The rule and the
    derived scores are returned in ``derived_scores``. Every tenderer
    gives the amount, or every tenderer gives the score: a mix is refused.

    A tenderer with no score for a weighted criterion is refused by name:
    a missing score is never counted as 0. Equal totals share a rank, and
    when the top total is shared no tenderer is recommended.
    """
    if not tenderers:
        return {"error": "evaluate_tender requires at least one tenderer."}
    if not isinstance(weights, dict) or not weights:
        return {"error": "evaluate_tender needs the criterion weights the user or the tender gives; "
                         "none are assumed.", "needs_input": ["weights"]}
    weights, read_as_percent, refusal = _fraction_weights(weights)
    if refusal:
        return {"error": refusal}

    criteria = [name for name in weights if isinstance(name, str)]
    derived: Dict[str, Dict] = {}
    amount_scores: Dict[str, Dict[int, float]] = {}
    rows = [dict(t) if isinstance(t, dict) else t for t in tenderers]
    for criterion in criteria:
        if not _names_an_amount(criterion):
            continue
        with_score = [i for i, t in enumerate(rows)
                      if isinstance(t, dict) and _score_number(t.get(f"{criterion}_score")) is not None]
        with_amount = [i for i, t in enumerate(rows)
                       if isinstance(t, dict) and criterion in t and i not in with_score]
        if with_score and with_amount:
            return {"error": (f"{criterion} is given as a score for some tenderers and as an amount for "
                              f"others: give every tenderer its amount, or every tenderer a "
                              f"{criterion}_score.")}
        if with_amount and not with_score:
            bad = []
            for i in with_amount:
                number = _score_number(rows[i][criterion])
                if number is not None and number <= 0:
                    bad.append(f"{rows[i].get('name', i + 1)}'s {criterion} is {written_in_full(number)}")
            if bad:
                return {"error": ("; ".join(bad) + f": a {criterion} must be an amount of more than 0, "
                                  f"or give every tenderer a {criterion}_score.")}
        scores = _amount_scores(rows, criterion)
        if scores is None:
            continue
        amount_scores[criterion] = scores
        for index, score in scores.items():
            rows[index][f"{criterion}_score"] = round(score, 2)
        derived[criterion] = {
            "rule": _PRICE_SCORE_RULE,
            "scores": {
                str(rows[i].get("name", i + 1)): round(sc, 2) for i, sc in scores.items()
            },
        }
    tenderers = rows
    if not any(
        _criterion_score(tenderer, criterion) is not None
        for tenderer in tenderers
        for criterion in criteria
    ):
        return {"error": _NO_CRITERION_SCORES}

    missing = []
    out_of_range = []
    given = []
    for index, t in enumerate(tenderers):
        name = str(t.get("name", index + 1)) if isinstance(t, dict) else str(index + 1)
        for criterion in criteria:
            score = amount_scores.get(criterion, {}).get(index)
            if score is None:
                score = _criterion_score(t, criterion)
                if score is not None:
                    given.append((name, criterion, score))
            if score is None:
                missing.append(f"{name} has no score for {criterion}")
            elif not 0 <= score <= 100:
                out_of_range.append(f"{name}'s {criterion} score {written_in_full(score)} is outside 0 to 100")
    if missing or out_of_range:
        return {"error": "; ".join(missing + out_of_range)
                + ("; a missing score is not counted as 0" if missing else ""),
                "needs_input": bool(missing)}
    repeated = _repeated_names_refusal(
        [str(t.get("name", index + 1)) if isinstance(t, dict) else str(index + 1)
         for index, t in enumerate(tenderers)]
    )
    if repeated:
        return {"error": repeated}
    fractions = _fraction_scores_refusal(given)
    if fractions:
        return {"error": fractions}

    scored = []
    for index, t in enumerate(tenderers):
        total = 0.0
        for criterion in criteria:
            score = amount_scores.get(criterion, {}).get(index)
            if score is None:
                score = _criterion_score(t, criterion)
            total += score * float(weights[criterion])
        scored.append({**t, "weighted_total": round(total, 2)})

    ranked = sorted(scored, key=lambda x: x["weighted_total"], reverse=True)
    for i, r in enumerate(ranked):
        r["rank"] = 1 + sum(1 for o in ranked if o["weighted_total"] > r["weighted_total"])

    top = [r for r in ranked if r["rank"] == 1]
    result = {
        "ranked_tenderers": ranked,
        "recommended": top[0] if len(top) == 1 else None,
        "weights_applied": weights,
        "procedure": "tender_analysis",
    }
    if len(top) > 1:
        result["tie_at_top"] = [str(r.get("name", "")) for r in top]
        result["note"] = "The top total is shared, so no tenderer is recommended."
    if read_as_percent:
        result["weights_read_as_percent"] = True
    if derived:
        result["derived_scores"] = derived
    return result
