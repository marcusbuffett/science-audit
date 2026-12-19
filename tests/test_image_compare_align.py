"""Schema checks for reader_brief.image_compare.align (including the optional color_match)."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from image_compare_align import validate_image_compare_align as validate  # noqa: E402

# Real production payloads written before color_match existed (findings #10111, #10246, #10245, #10248, #10240).
REAL = [
    {"a_h": 768, "a_w": 948, "b_h": 768, "b_w": 954, "matrix": [0.98791, 0.1554, -0.1554, 0.98791, 137.74, -313.27],
     "note": "Aligned for overlay (rot +9° · shift (+138, -313 px)) — original unaltered PNGs"},
    {"a_h": 154, "a_w": 227, "b_h": 154, "b_w": 227, "matrix": [0.01222, -0.98194, 0.95746, 0.0132, 14.66, 142.65],
     "note": "Aligned for overlay (rot -89° · scale 0.97× · shift (+15, +143 px)) — original unaltered PNGs"},
    {"a_h": 160, "a_w": 189, "b_h": 161, "b_w": 193, "matrix": [-0.9697, -0.00043, -0.00043, 0.9697, 188.82, 0.5],
     "note": "Aligned for overlay (mirrored · scale 0.97× · shift (+189, +0 px)) — original unaltered PNGs"},
    {"a_h": 355, "a_w": 540, "b_h": 355, "b_w": 534, "matrix": [0.97544, -7e-05, 0.00024, 1.10829, 34.21, -25.63],
     "note": "Aligned for overlay (scale 1.04× · shift (+34, -26 px)) — original unaltered PNGs"},
    {"a_h": 739, "a_w": 742, "b_h": 741, "b_w": 742, "matrix": [0.99996, -2e-05, 2e-05, 0.99996, -1.81, -0.82],
     "note": "Aligned for overlay (exact framing) — original unaltered PNGs"},
]
IDENTITY = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]


def test_every_existing_payload_still_validates():
    for align in REAL:
        assert validate(align) == []


def test_color_match_is_optional_and_validates():
    align = copy.deepcopy(REAL[0])
    align["color_match"] = {"fe_color_matrix": IDENTITY, "note": "inverted polarity"}
    assert validate(align) == []
    align["color_match"] = {"fe_color_matrix": [float(v) for v in IDENTITY]}
    assert validate(align) == []


def test_malformed_color_match_is_rejected():
    for bad in (
        [],
        {},
        {"fe_color_matrix": IDENTITY[:19]},
        {"fe_color_matrix": IDENTITY + [0]},
        {"fe_color_matrix": ["1"] * 20},
        {"fe_color_matrix": IDENTITY[:3] + [float("nan")] + IDENTITY[4:]},
        {"fe_color_matrix": IDENTITY[:3] + [99.0] + IDENTITY[4:]},
        {"fe_color_matrix": IDENTITY[:3] + [True] + IDENTITY[4:]},
        {"fe_color_matrix": IDENTITY, "note": 3},
        {"fe_color_matrix": IDENTITY, "note": "x" * 161},
    ):
        align = copy.deepcopy(REAL[0])
        align["color_match"] = bad
        assert validate(align), bad


def test_malformed_geometry_is_rejected():
    assert validate(None)
    assert validate([])
    for mutate in (
        lambda a: a.update(a_w=0),
        lambda a: a.update(b_h=-3),
        lambda a: a.update(a_h="768"),
        lambda a: a.update(matrix=[1, 0, 0, 1, 0]),
        lambda a: a.update(matrix=[1, 0, 0, 1, 0, float("inf")]),
        lambda a: a.update(matrix=[1, 1, 1, 1, 0, 0]),
        lambda a: a.update(note=7),
        lambda a: a.pop("matrix"),
    ):
        align = copy.deepcopy(REAL[0])
        mutate(align)
        assert validate(align), align
