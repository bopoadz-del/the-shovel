"""Formulas from app.lib.construction_formulas_quantities owned by the base package (every hat).

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from typing import Optional
from app.lib.formula_registry import Param, formula, written_in_full, percent_from_fraction
import logging
import math


logger = logging.getLogger(__name__)

def _concrete_quantity(quantity: float) -> float | None:
    """Element count. None when the value is not a positive number."""
    if quantity in (None, ""):
        return 1.0
    try:
        qty = float(quantity)
    except (TypeError, ValueError):
        logger.debug("concrete quantity %r is not numeric", quantity)
        return None
    if qty <= 0:
        return None
    return qty

# Each shape's own dimensions, in the order the refusal names them.
_CONCRETE_SHAPE_DIMENSIONS = {
    "rectangular": ("length_m", "width_m", "thickness_m"),
    "cylinder": ("diameter_m", "height_m"),
    "trapezoidal": ("top_width_m", "bottom_width_m", "depth_m", "length_m"),
}

_CONCRETE_SHAPE_WORDS = {
    "rectangular": "a rectangular element",
    "cylinder": "a cylinder",
    "trapezoidal": "a trapezoidal section",
}


# Other names for a shape, mapped only where the meaning is one shape: a
# circular, cylindrical or round element is a cylinder, a rectangle is
# rectangular and a trapezoid is a trapezoidal section. A name such as
# "column" or "pile" says the element, not its section, and is refused.
_CONCRETE_SHAPE_NAMES = {
    "rectangular": "rectangular", "rectangle": "rectangular",
    "cylinder": "cylinder", "cylindrical": "cylinder", "circular": "cylinder",
    "circle": "cylinder", "round": "cylinder",
    "trapezoidal": "trapezoidal", "trapezoid": "trapezoidal",
}


class _ShapeNotNamed(str):
    """The default of ``shape``: equal to "rectangular", so a reader of the
    signature sees that default, but a different object from any shape a
    caller names, so the sizes pick the shape only when none was named."""


_SHAPE_NOT_NAMED = _ShapeNotNamed("rectangular")


def _concrete_shape(shape, given: dict) -> tuple[Optional[str], Optional[str]]:
    """(shape, None) or (None, refusal). A named shape is obeyed; an unknown
    name is refused, naming the shapes taken. With no shape named and no
    width (every rectangular element has one), a diameter says cylinder and
    a top or bottom width says trapezoidal section; otherwise rectangular.
    A thickness is not looked at: a height or depth may be copied into it."""
    if shape is _SHAPE_NOT_NAMED or shape in (None, ""):
        if given["width_m"] is not None:
            return "rectangular", None
        if given["diameter_m"] is not None:
            return "cylinder", None
        if given["top_width_m"] is not None or given["bottom_width_m"] is not None:
            return "trapezoidal", None
        return "rectangular", None
    named = _CONCRETE_SHAPE_NAMES.get(str(shape).strip().lower())
    if named is None:
        return None, (f"shape {str(shape).strip()!r} is not a shape concrete_volume takes: give "
                      f"rectangular (length_m, width_m, thickness_m), cylinder (diameter_m, "
                      f"height_m) or trapezoidal (top_width_m, bottom_width_m, depth_m, length_m).")
    return named, None


def _and(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _concrete_dimension_refusal(shape: str, needs, given: dict) -> Optional[str]:
    """The named refusal when one of the shape's own dimensions is missing
    or 0, else None. A trapezoidal section may have one width of 0 (a
    triangle), not both."""
    missing = [key for key in needs if given[key] is None]
    widths = ("top_width_m", "bottom_width_m")
    zero = [key for key in needs if given[key] == 0
            and not (shape == "trapezoidal" and key in widths
                     and any(given[w] for w in widths))]
    what = f"{_CONCRETE_SHAPE_WORDS[shape]} needs {_and(needs)}"
    if missing:
        return f"{_and(missing)} not given: {what}."
    if zero:
        verb = "is" if len(zero) == 1 else "are"
        return f"{_and(zero)} {verb} 0: {what}, each more than 0."
    return None


@formula(
    owner='base',
    display_name='Concrete volume',
    description='Concrete volume of a rectangular element, a cylinder or a trapezoidal section, with a waste percent and element count.',
    inputs={
        'length_m': Param('m', 0, 10000, label='length'),
        'width_m': Param('m', 0, 10000, label='width'),
        'thickness_m': Param('m', 0, 50, label='thickness'),
        'shape': Param('-', label='shape'),
        'diameter_m': Param('m', 0, 100, label='diameter'),
        'height_m': Param('m', 0, 1000, label='height'),
        'top_width_m': Param('m', 0, 10000, label='top width'),
        'bottom_width_m': Param('m', 0, 10000, label='bottom width'),
        'depth_m': Param('m', 0, 500, label='depth'),
        'waste_percent': Param('%', 0, 100, label='waste, percent'),
        'quantity': Param('nr', 1, 100000, label='number of elements'),
    },
    outputs={'shape': '-', 'quantity': '-', 'volume_m3': 'm3', 'net_volume_m3': 'm3', 'volume_with_waste_m3': 'm3', 'value': 'm3', 'waste_percent': '%', 'waste_not_given': '-'},
    required_groups=(('length_m', 'diameter_m', 'top_width_m'),),
    refuses={
        'waste_factor': ('waste_factor is not taken: waste is a percent, give waste_percent '
                         '(5 for 5 percent).'),
    },
)
def concrete_volume(
    length_m: Optional[float] = None,
    width_m: Optional[float] = None,
    thickness_m: Optional[float] = None,
    shape: str = _SHAPE_NOT_NAMED,
    diameter_m: Optional[float] = None,
    height_m: Optional[float] = None,
    top_width_m: Optional[float] = None,
    bottom_width_m: Optional[float] = None,
    depth_m: Optional[float] = None,
    *,
    waste_percent: Optional[float] = None,
    quantity: float = 1,
) -> dict:
    """Concrete volume for a rectangular slab/element, a cylinder (column/pile),
    or a trapezoidal section (channel/footing), plus a waste allowance.

    rectangular: L*W*T. cylinder: pi*(D/2)^2*H.
    trapezoidal: ((top+bottom)/2 * depth) * length.
    ``quantity`` is how many such elements (24 pile caps). It used to be
    dropped on bind, so a follow-up priced one cap.

    Headline ``volume_m3`` is the with-waste figure (net volume x (1 +
    waste_percent/100)) when a waste percent is given (5 for 5 percent; 0
    for none). Waste is never assumed: without it the headline is the net
    volume, no with-waste volume is given, and the result says the waste
    percent is needed for it. A figure between 0 and 1 is refused as a
    fraction, and waste_factor is refused by name (owner's policy 12 Dec,
    P1 and C3). A shape named is obeyed, and an unknown shape name is
    refused, naming the three shapes taken (circular, cylindrical, circle
    and round are cylinder; rectangle is rectangular; trapezoid is
    trapezoidal). With no shape named the shape is rectangular, unless no
    width is given and a diameter (cylinder) or a top or bottom width
    (trapezoidal section) is;
    quantity is 1 when not given. The shape's own dimensions are required:
    one missing or 0 is refused by name, never computed as 0 m3 (a
    trapezoidal section may have one width of 0). A dimension of another
    shape is not used and is not a default.
    """
    given = {key: (None if value in (None, "") else float(value)) for key, value in (
        ("length_m", length_m), ("width_m", width_m), ("thickness_m", thickness_m),
        ("diameter_m", diameter_m), ("height_m", height_m), ("top_width_m", top_width_m),
        ("bottom_width_m", bottom_width_m), ("depth_m", depth_m))}
    negative = [key for key, value in given.items() if value is not None and value < 0]
    if negative:
        return {"error": f"concrete_volume dimensions must be >= 0: {', '.join(negative)} below 0."}
    qty = _concrete_quantity(quantity)
    if qty is None:
        return {"error": "concrete_volume quantity must be > 0."}
    waste = None if waste_percent in (None, "") else float(waste_percent)
    if waste is not None and waste < 0:
        return {"error": "waste_percent must be 0 or more."}
    if waste is not None and 0 < waste < 1:
        return {"error": (f"waste_percent {written_in_full(waste)} reads as a fraction, and waste_percent is "
                          f"in percent: write {percent_from_fraction(waste)} for {percent_from_fraction(waste)} percent.")}
    s, refusal = _concrete_shape(shape, given)
    if refusal:
        return {"error": refusal}
    # The shape's own dimensions are required: a missing or 0 one is refused
    # by name, never computed as 0 m3 (owner's policy 12 Dec, P6 and P7).
    needs = _CONCRETE_SHAPE_DIMENSIONS[s]
    refusal = _concrete_dimension_refusal(s, needs, given)
    if refusal:
        return {"error": refusal}
    if s == "cylinder":
        unit = math.pi * (given["diameter_m"] / 2.0) ** 2 * given["height_m"]
        expr = f"pi*({diameter_m}/2)^2*{height_m}"
    elif s == "trapezoidal":
        area = (given["top_width_m"] + given["bottom_width_m"]) / 2.0 * given["depth_m"]
        unit = area * given["length_m"]
        expr = f"(({top_width_m}+{bottom_width_m})/2*{depth_m})*{length_m}"
    else:
        unit = given["length_m"] * given["width_m"] * given["thickness_m"]
        expr = f"{length_m}*{width_m}*{thickness_m}"
    if qty != 1:
        expr = f"{qty:g}*({expr})"
    net = unit * qty
    if waste is None:
        net_r = round(net, 3)
        return {
            "shape": s,
            "quantity": qty,
            "volume_m3": net_r,
            "net_volume_m3": net_r,
            "value": net_r,
            "waste_not_given": "waste_percent not given: give it (5 for 5 percent) for the volume with waste",
            "standard": "geometry",
            "note": (f"Net = {expr} = {net:.3f} m3; no waste percent was given and none is "
                     f"assumed, so no volume with waste is given."),
        }
    with_waste = net * (1.0 + waste / 100.0)
    headline = round(with_waste, 3)
    net_r = round(net, 3)
    return {
        "shape": s,
        "quantity": qty,
        "volume_m3": headline,
        "net_volume_m3": net_r,
        "volume_with_waste_m3": headline,
        "value": headline,
        "waste_percent": waste,
        "standard": "geometry",
        "note": (f"Net = {expr} = {net:.3f} m3; "
                 f"+{written_in_full(waste)}% waste = {with_waste:.3f} m3."),
    }
