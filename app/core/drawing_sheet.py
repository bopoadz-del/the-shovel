"""What one page of a .pdf drawing holds, as facts: its text with where each
text sits, and a check of the drawing's stated scale against its own
dimension strings.

Code reads and checks; it judges nothing. A scale is only ever the one the
sheet prints (``1:N`` in its text layer) and the unit of the dimension
strings is only ever the one the caller gives (read from the sheet's notes):
with either missing the check is not made and the reply says which is
missing. The shapes are the drawing reader's own (``drawing_qto``); this
module does not read geometry a second time.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

#: The order's tolerance for a scale check: a dimension string and the edge it
#: sits on, measured at the stated scale, agree when they are this many
#: percent apart or fewer.
SCALE_AGREE_PCT = 2.0
#: Millimetres in one page point (1/72 inch).
MM_PER_PT = 25.4 / 72.0
#: Millimetres in one of each unit a dimension string may be written in.
MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0}

_SCALE = re.compile(r"(?<![\d.])1\s*:\s*(\d+(?:\.\d+)?)(?![\d.])")
_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")


def text_layer(file_path: str, page: int) -> dict[str, Any]:
    """``{page_size_pt, texts: [{text, bbox}]}`` for one page (1-based) of a
    stored PDF: every text span as the page holds it, nothing merged or
    dropped, with its box in page points."""
    import fitz  # PyMuPDF

    from app.core import file_crypto

    with file_crypto.open_plaintext(file_path) as readable:
        doc = fitz.open(readable)
        try:
            sheet = doc[page - 1]
            texts = [{"text": span["text"].strip(), "bbox": [round(v, 2) for v in span["bbox"]]}
                     for block in sheet.get_text("dict").get("blocks", [])
                     for line in block.get("lines", [])
                     for span in line.get("spans", []) if span.get("text", "").strip()]
            return {"page_size_pt": [round(sheet.rect.width, 2), round(sheet.rect.height, 2)],
                    "texts": texts}
        finally:
            doc.close()


def stated_scales(texts: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every ``1:N`` the sheet prints, with the text it stands in."""
    return [{"scale": f"1:{match.group(1)}", "denominator": float(match.group(1)),
             "text": item["text"], "bbox": item["bbox"]}
            for item in texts for match in _SCALE.finditer(str(item.get("text", "")))]


def _centre(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _edges(shape: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The four edges of a rectangle: their length in points and midpoint."""
    x0, y0, x1, y1 = shape["bbox_pt"]
    return [{"edge": "top", "length_pt": x1 - x0, "mid": ((x0 + x1) / 2, y0)},
            {"edge": "bottom", "length_pt": x1 - x0, "mid": ((x0 + x1) / 2, y1)},
            {"edge": "left", "length_pt": y1 - y0, "mid": (x0, (y0 + y1) / 2)},
            {"edge": "right", "length_pt": y1 - y0, "mid": (x1, (y0 + y1) / 2)}]


def scale_check(shapes: Iterable[Mapping[str, Any]], texts: Sequence[Mapping[str, Any]],
                dimension_unit: str | None) -> dict[str, Any]:
    """The sheet's stated scale checked against its dimension strings.

    Each number standing alone in the text layer is paired with the shape edge
    whose midpoint is nearest to it; the edge measured at the stated scale and
    the number in ``dimension_unit`` are compared. ``confirmed`` only when
    every pair is within :data:`SCALE_AGREE_PCT`; ``unconfirmed`` when any pair
    is not; ``not checked`` with the reason when there is no text layer, no
    single stated scale, no unit, no shape or no dimension string."""
    scales = stated_scales(texts)
    stated = sorted({s["scale"] for s in scales})
    base = {"stated": stated, "agree_within_pct": SCALE_AGREE_PCT}
    if len(stated) != 1:
        why = ("the page has no text layer, so no printed scale can be read from it"
               if not texts else "the sheet prints no scale" if not stated
               else "the sheet prints more than one scale")
        return {**base, "status": "not checked", "reason": why}
    unit = str(dimension_unit or "").strip().lower()
    if unit not in MM_PER_UNIT:
        return {**base, "status": "not checked",
                "reason": "the unit of the dimension strings is not given (one of "
                          + ", ".join(MM_PER_UNIT) + ")"}
    edges = [edge for shape in shapes if shape.get("bbox_pt") for edge in _edges(shape)]
    numbers = [t for t in texts if _NUMBER.match(str(t.get("text", "")))]
    if not edges or not numbers:
        return {**base, "status": "not checked",
                "reason": "no shape with its position" if not edges else "no dimension string"}
    denominator = scales[0]["denominator"]
    pairs = []
    for item in numbers:
        cx, cy = _centre(item["bbox"])
        edge = min(edges, key=lambda e: (e["mid"][0] - cx) ** 2 + (e["mid"][1] - cy) ** 2)
        stated_mm = float(item["text"]) * MM_PER_UNIT[unit]
        measured_mm = edge["length_pt"] * MM_PER_PT * denominator
        diff = abs(measured_mm - stated_mm) / stated_mm * 100.0 if stated_mm else None
        pairs.append({"dimension_text": item["text"], "edge": edge["edge"],
                      "stated_mm": round(stated_mm, 1), "measured_mm": round(measured_mm, 1),
                      "diff_pct": None if diff is None else round(diff, 2)})
    agree = all(p["diff_pct"] is not None and p["diff_pct"] <= SCALE_AGREE_PCT for p in pairs)
    if not agree:
        return {**base, "status": "unconfirmed", "pairs": pairs}
    return {**base, "status": "confirmed", "pairs": pairs,
            "metres_per_pt": MM_PER_PT * denominator / 1000.0}


def areas_m2(shapes: Iterable[Mapping[str, Any]], scale: Mapping[str, Any]) -> dict[str, Any]:
    """Each closed shape's area in square metres, worked from the drawing
    reader's own area in square points (``area_pt2``, the ``drawing_qto``
    geometry kernel) times the square of the metres in one point at the
    sheet's stated scale, as ``drawing_qto`` scales an area by its
    ``pdf_scale_factor``. Given only when :func:`scale_check` confirmed the
    scale; otherwise no area is worked and the reply says why."""
    if scale.get("status") != "confirmed":
        why = scale.get("reason") or "a dimension string does not agree with its edge"
        return {"worked": False,
                "reason": f"the scale is {scale.get('status')} ({why}), so no area in "
                          "square metres is worked"}
    factor = float(scale["metres_per_pt"])
    return {"worked": True, "metres_per_pt": factor,
            "shapes": [{"bbox_pt": shape.get("bbox_pt"), "area_pt2": shape["area_pt2"],
                        "area_m2": round(float(shape["area_pt2"]) * factor * factor, 4)}
                       for shape in shapes if isinstance(shape.get("area_pt2"), (int, float))]}


_NUMBER_IN_TEXT = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: Any) -> list[str]:
    """The numbers written in a text, as written (a comma as decimal mark read as a point)."""
    return [n.replace(",", ".") for n in _NUMBER_IN_TEXT.findall(str(text or ""))]


def in_zone(texts: Iterable[Mapping[str, Any]], zone: Sequence[float] | None) -> list[dict[str, Any]]:
    """The texts whose centre lies inside ``zone`` ([x0, y0, x1, y1] in page
    points); every text when no zone is given."""
    if not zone:
        return [dict(t) for t in texts]
    x0, y0, x1, y1 = zone
    return [dict(t) for t in texts
            if x0 <= _centre(t["bbox"])[0] <= x1 and y0 <= _centre(t["bbox"])[1] <= y1]


def confirm_numbers(items: Iterable[Mapping[str, Any]],
                    texts: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each item a vision read returned, with every number in it marked
    ``confirmed`` (the same number is in the page's text layer within the
    zone read) or ``unconfirmed`` (it is not: the image is the only source).
    An item the read marks unreadable, or gives no text for, is ``unread``
    and carries no value. An item with no number in it is a word only and
    has nothing to confirm."""
    layer = {n for t in texts for n in _numbers(t.get("text"))}
    out = []
    for item in items:
        text = str(item.get("text") or "").strip()
        kind = str(item.get("type") or "")
        if item.get("unreadable") or not text:
            out.append({"type": kind, "status": "unread"})
            continue
        numbers = [{"number": n, "status": "confirmed" if n in layer else "unconfirmed"}
                   for n in _numbers(text)]
        out.append({"text": text, "type": kind, "numbers": numbers,
                    "status": "words only" if not numbers
                    else "confirmed" if all(n["status"] == "confirmed" for n in numbers)
                    else "unconfirmed"})
    return out
