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


def valid_homography(values, width, height):
    if not isinstance(values, list) or len(values) != 9 or not all(map(_num, values)):
        return False
    a, b, c, d, e, f, g, h, i = values
    det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)
    return (math.isfinite(det) and abs(det) >= 1e-6 and abs(i-1) < 1e-6
            and 1 + min(0, g*width) + min(0, h*height) > 0.1)


def validate_image_compare_align(align: Any) -> list[str]:
    """Return error strings for an ``align`` object; an empty list means it is valid."""
    if not isinstance(align, dict):
        return ["align: must be an object"]
    errors: list[str] = []
    for key in ("a_w", "a_h", "b_w", "b_h"):
        v = align.get(key)
        if not _num(v) or v <= 0:
            errors.append(f"align.{key}: must be a positive number")
    if not errors:
        if "homography" in align and not valid_homography(align["homography"], align["b_w"], align["b_h"]):
            errors.append("align.homography: invalid projective map")
        if "diff_boxes" in align:
            boxes = align["diff_boxes"]
            if not isinstance(boxes, list) or not 1 <= len(boxes) <= 8:
                errors.append("align.diff_boxes: expected 1 to 8 boxes")
            else:
                for box in boxes:
                    if not (isinstance(box, dict) and all(_num(box.get(k)) for k in "xywh")
                            and box["w"] > 0 and box["h"] > 0
                            and 0 <= box["x"] <= align["a_w"] - box["w"]
                            and 0 <= box["y"] <= align["a_h"] - box["h"]
                            and isinstance(box.get("label", ""), str) and len(box.get("label", "")) <= 40):
                        errors.append("align.diff_boxes: invalid panel A box")
    for key in ("blur_match", "local_warp"):
        if key not in align:
            continue
        step = align[key]
        if not isinstance(step, dict):
            errors.append(f"align.{key}: expected object")
            continue
        note = step.get("note", "")
        if not isinstance(note, str) or len(note) > 160:
            errors.append(f"align.{key}: invalid note")
        if key == "blur_match":
            sigma = step.get("sigma")
            if step.get("target") not in ("a", "b") or not _num(sigma) or not 0.3 <= sigma <= 8:
                errors.append("align.blur_match: invalid target or sigma")
        else:
            w, h, peak = (step.get(k) for k in ("grid_w", "grid_h", "peak_px"))
            if not (all(isinstance(n, int) and 2 <= n <= 24 for n in (w, h))
                    and _num(peak) and 1.5 <= peak <= 40
                    and all(isinstance(v, list) and len(v) == w * h and all(_num(x) and abs(x) <= 40 for x in v)
                            for v in (step.get("dx"), step.get("dy")))):
                errors.append("align.local_warp: invalid grid or displacement")
    m = align.get("matrix")
    if not isinstance(m, list) or len(m) != 6 or not all(_num(v) for v in m):
        errors.append("align.matrix: must be 6 finite numbers [a, b, c, d, e, f]")
    elif abs(m[0] * m[3] - m[1] * m[2]) < 1e-6:
        errors.append("align.matrix: singular (zero determinant)")
    if "note" in align and not isinstance(align["note"], str):
        errors.append("align.note: must be a string")
    for key in ("shared_channels", "color_match"):
        if key not in align:
            continue
        step = align[key]
        if not isinstance(step, dict):
            errors.append(f"align.{key}: must be an object")
            continue
        matrices = ("fe_color_matrix_a", "fe_color_matrix_b") if key == "shared_channels" else ("fe_color_matrix",)
        for field in matrices:
            fe = step.get(field)
            if (
                not isinstance(fe, list)
                or len(fe) != 20
                or not all(_num(v) and abs(v) <= MAX_COLOR_COEFFICIENT for v in fe)
            ):
                errors.append(f"align.{key}.{field}: must be 20 finite numbers with |v| <= {MAX_COLOR_COEFFICIENT:g}")
        note = step.get("note")
        if (key == "shared_channels" or "note" in step) and (not isinstance(note, str) or len(note) > MAX_COLOR_NOTE):
            errors.append(f"align.{key}.note: must be a string of at most {MAX_COLOR_NOTE} characters")
        if key == "color_match" and "table" in step:
            table = step["table"]
            for channel in "rgb":
                knots = table.get(channel) if isinstance(table, dict) else None
                if not (isinstance(knots, list) and 2 <= len(knots) <= 32
                        and all(_num(v) and 0 <= v <= 1 for v in knots)):
                    errors.append(f"align.color_match.table.{channel}: invalid knots")
        if key == "color_match" and "gamma" in step:
            gamma = step["gamma"]
            for channel in "rgb":
                curve = gamma.get(channel) if isinstance(gamma, dict) else None
                if not (
                    isinstance(curve, list)
                    and len(curve) == 3
                    and all(map(_num, curve))
                    and 0.05 <= curve[0] <= 6
                    and 0.25 <= curve[1] <= 4
                    and -0.5 <= curve[2] <= 0.5
                ):
                    errors.append(f"align.color_match.gamma.{channel}: invalid amplitude, exponent or offset")
    return errors
