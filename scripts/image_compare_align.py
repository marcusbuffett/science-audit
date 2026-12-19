"""Schema check for ``reader_brief.image_compare.align`` (standard library only).

``align`` lets the web app, animated explainer and link previews show panel B transformed onto
panel A. Shape (``web/src/components/imageTransform.ts`` ``parseImageCompareAlign`` mirrors this):

    {
      "a_w": 948, "a_h": 768, "b_w": 954, "b_h": 768,      # native pixel sizes, > 0
      "matrix": [a, b, c, d, e, f],                         # SVG affine, panel B px -> panel A px
      "note": "Aligned for overlay (...)",                  # optional
      "color_match": {                                      # optional photometric correction of B
        "fe_color_matrix": [20 floats],                     # 4x5 SVG feColorMatrix, sRGB, offsets on 0-1
        "note": "brightness/contrast matched"               # optional
      }
    }

Rows written before ``color_match`` existed carry only the first six keys and stay valid.
"""

from __future__ import annotations

import math
from typing import Any

MAX_COLOR_COEFFICIENT = 16.0
MAX_COLOR_NOTE = 160


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_image_compare_align(align: Any) -> list[str]:
    """Return error strings for an ``align`` object; an empty list means it is valid."""
    if not isinstance(align, dict):
        return ["align: must be an object"]
    errors: list[str] = []
    for key in ("a_w", "a_h", "b_w", "b_h"):
        v = align.get(key)
        if not _num(v) or v <= 0:
            errors.append(f"align.{key}: must be a positive number")
    m = align.get("matrix")
    if not isinstance(m, list) or len(m) != 6 or not all(_num(v) for v in m):
        errors.append("align.matrix: must be 6 finite numbers [a, b, c, d, e, f]")
    elif abs(m[0] * m[3] - m[1] * m[2]) < 1e-6:
        errors.append("align.matrix: singular (zero determinant)")
    if "note" in align and not isinstance(align["note"], str):
        errors.append("align.note: must be a string")
    if "color_match" in align:
        errors.extend(_validate_color_match(align["color_match"]))
    return errors


def _validate_color_match(cm: Any) -> list[str]:
    if not isinstance(cm, dict):
        return ["align.color_match: must be an object"]
    errors: list[str] = []
    fe = cm.get("fe_color_matrix")
    if not isinstance(fe, list) or len(fe) != 20:
        errors.append("align.color_match.fe_color_matrix: must be 20 numbers (4x5 feColorMatrix)")
    elif not all(_num(v) and abs(v) <= MAX_COLOR_COEFFICIENT for v in fe):
        errors.append(f"align.color_match.fe_color_matrix: values must be finite with |v| <= {MAX_COLOR_COEFFICIENT:g}")
    note = cm.get("note")
    if "note" in cm and (not isinstance(note, str) or len(note) > MAX_COLOR_NOTE):
        errors.append(f"align.color_match.note: must be a string of at most {MAX_COLOR_NOTE} characters")
    return errors
