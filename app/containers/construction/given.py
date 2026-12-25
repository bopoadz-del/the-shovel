"""What a drafted document prints: the facts it was given, and by name the ones
it was not. No document here fills a gap: a number, date, party, status, score
or rule nobody gave is "not given"."""
from typing import Any, Dict, Iterable, List

NOT_GIVEN = "not given"


def is_given(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def first_given(names: Iterable[str], *sources: Any) -> Any:
    """The first value given under any of ``names``, source by source; else None."""
    for source in sources:
        if isinstance(source, dict):
            for name in names:
                if is_given(source.get(name)):
                    return source[name]
    return None


def printed(fields: Dict[str, Iterable[str]], *sources: Any) -> Dict[str, Any]:
    """Each printed field with its given value, or "not given"."""
    found = {label: first_given(names, *sources) for label, names in fields.items()}
    return {label: NOT_GIVEN if value is None else value for label, value in found.items()}


def the_rest(row: Dict[str, Any], *fields: Dict[str, Iterable[str]]) -> Dict[str, Any]:
    """Everything else the row was given: a fact is printed even when the
    document has no place of its own for it."""
    used = {name for group in fields for names in group.values() for name in names}
    return {key: value for key, value in row.items() if key not in used and is_given(value)}


def as_list(value: Any) -> List[Any]:
    if not is_given(value):
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]
