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

import base64
import binascii
import math
import re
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
        if "diff_boxes" in align and "edit_mask" in align:
            errors.append("align: diff_boxes and edit_mask are mutually exclusive")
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
        if "edit_mask" in align:
            em = align["edit_mask"]
            if not isinstance(em, dict):
                errors.append("align.edit_mask: expected object")
            else:
                gw, gh = em.get("grid_w"), em.get("grid_h")
                bits = em.get("bits")
                frac = em.get("edited_frac")
                note = em.get("note", "")
                dims_ok = all(isinstance(n, int) and not isinstance(n, bool) and 16 <= n <= 128 for n in (gw, gh))
                frac_ok = _num(frac) and 0.20 <= frac <= 0.90
                note_ok = isinstance(note, str) and len(note) <= MAX_COLOR_NOTE
                bits_ok = False
                if dims_ok and isinstance(bits, str) and len(bits) > 0 and len(bits) % 4 == 0:
                    try:
                        decoded = base64.b64decode(bits.encode("ascii"), validate=True)
                        bits_ok = len(decoded) == (gw * gh + 7) // 8
                    except (binascii.Error, UnicodeEncodeError, ValueError):
                        bits_ok = False
                if not (dims_ok and frac_ok and note_ok and bits_ok):
                    errors.append("align.edit_mask: invalid grid, bitmask, edited_frac, or note")
    for key in ("blur_match", "local_warp", "shading_match"):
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
        elif key == "shading_match":
            w, h, gain = (step.get(k) for k in ("grid_w", "grid_h", "gain"))
            if not (all(isinstance(n, int) and not isinstance(n, bool) and 2 <= n <= 9 for n in (w, h))
                    and isinstance(gain, list) and len(gain) == w * h
                    and all(_num(x) and 0.25 <= x <= 4.0 for x in gain)):
                errors.append("align.shading_match: invalid grid or gain")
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


def validate_image_compare(ic: Any) -> list[str]:
    if not isinstance(ic, dict):
        return ["image_compare: must be an object"]
    errors: list[str] = []

    def text(value):
        return isinstance(value, str) and bool(value.strip())

    def positive(value):
        return _num(value) and value > 0

    def box_valid(box, width, height):
        return (isinstance(box, dict) and all(_num(box.get(k)) and box[k] >= 0 for k in ("x", "y"))
                and positive(box.get("w")) and positive(box.get("h"))
                and ("label" not in box or text(box["label"]))
                and (width is None or (positive(width) and box["x"] + box["w"] <= width))
                and (height is None or (positive(height) and box["y"] + box["h"] <= height)))

    def panel(p, path):
        if not isinstance(p, dict):
            errors.append(f"{path}must be an object")
            return
        for key in ("panel_b_url", "panel_b_label"):
            if not text(p.get(key)):
                errors.append(f"{path}{key}: expected nonempty string")
        for key in ("metric", "panel_b_note"):
            if key in p and not isinstance(p[key], str):
                errors.append(f"{path}{key}: expected string")
        if "align" in p:
            errors.extend(path + e for e in validate_image_compare_align(p["align"]))
        if "context_url" in p and not text(p["context_url"]):
            errors.append(f"{path}context_url: expected nonempty string")
        for key in ("context_w", "context_h"):
            if key in p and not positive(p[key]):
                errors.append(f"{path}{key}: expected positive dimension")
        if "source_box" in p and not box_valid(p["source_box"], p.get("context_w"), p.get("context_h")):
            errors.append(f"{path}source_box: invalid bounds")
        scores = p.get("channel_scores", [])
        if "channel_scores" in p and (not isinstance(scores, list) or not scores):
            errors.append(f"{path}channel_scores: expected nonempty list")
            return
        for i, score in enumerate(scores):
            if not (isinstance(score, dict) and text(score.get("label"))
                    and _num(score.get("r")) and abs(score["r"]) <= 1
                    and ("matched" not in score or isinstance(score["matched"], bool))
                    and ("color" not in score or (isinstance(score["color"], str)
                         and re.fullmatch(r"#[0-9a-fA-F]{6}", score["color"])))):
                errors.append(f"{path}channel_scores[{i}]: invalid correlation")

    for key in ("panel_a_url", "panel_a_label"):
        if not text(ic.get(key)):
            errors.append(f"{key}: expected nonempty string")
    panel(ic, "")
    count = 1
    if "derived" in ic:
        items = ic["derived"]
        if not isinstance(items, list) or not 1 <= len(items) <= 20:
            errors.append("derived: expected 1 to 20 panels")
        else:
            count = max(2, len(items))
            for i, item in enumerate(items):
                panel(item, f"derived[{i}].")
    if "context_markers" in ic:
        m = ic["context_markers"]
        if not (isinstance(m, dict) and text(m.get("image_url"))
                and positive(m.get("image_w")) and positive(m.get("image_h"))
                and isinstance(m.get("boxes"), list) and m["boxes"]):
            errors.append("context_markers: expected image, dimensions and boxes")
        else:
            for i, box in enumerate(m["boxes"]):
                if not box_valid(box, m["image_w"], m["image_h"]) or not text(box.get("label")):
                    errors.append(f"context_markers.boxes[{i}]: invalid bounds or label")
                else:
                    index = box.get("derived_index", i)
                    if not _num(index) or index != int(index) or not 0 <= index < count:
                        errors.append(f"context_markers.boxes[{i}].derived_index: invalid match")
    return errors
