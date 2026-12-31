"""Tests for major organic / clone-stamp edit_mask detection and schema validation."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.image_compare_align import validate_image_compare_align
from scripts.image_compare_color import _warp, estimate_edit_mask, estimate_photometric_steps

IDENTITY_M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def textured_micrograph(h: int = 240, w: int = 320, seed: int = 11) -> np.ndarray:
    """High-contrast multi-scale synthetic micrograph texture."""
    rng = np.random.default_rng(seed)
    coarse = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 9.0)
    fine = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 1.8)
    raw = 0.65 * coarse + 0.35 * fine
    lo, hi = float(raw.min()), float(raw.max())
    norm = (raw - lo) / max(hi - lo, 1e-6)
    return (norm * 255.0).round().astype(np.uint8)


def test_heavy_clone_stamp_emits_valid_edit_mask():
    a = textured_micrograph(240, 320, seed=11)
    donor = textured_micrograph(240, 320, seed=99)
    b = a.copy()
    # Replace ~68% of the panel with organic-shaped clone-stamped regions while leaving coherent untouched islands.
    y, x = np.indices((240, 320))
    edited_region = (
        ((x - 195) ** 2) / (125.0 ** 2) + ((y - 125) ** 2) / (95.0 ** 2) <= 1.0
    ) | ((x < 120) & (y > 125))
    b[edited_region] = 255 - donor[edited_region]
    # Add light JPEG round-trip to mimic real published micrographs.
    ok, enc = cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    b_jpg = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    steps = estimate_photometric_steps(a, b_jpg, IDENTITY_M)
    assert "diff_boxes" not in steps
    assert "edit_mask" in steps

    em = steps["edit_mask"]
    align = {
        "a_w": 320, "a_h": 240, "b_w": 320, "b_h": 240,
        "matrix": [1, 0, 0, 1, 0, 0],
        **steps,
    }
    assert validate_image_compare_align(align) == []
    assert em["grid_w"] == 64
    assert em["grid_h"] == 48
    gt_frac = float(edited_region.mean())
    assert abs(em["edited_frac"] - gt_frac) <= 0.08, f"{em['edited_frac']} vs gt {gt_frac:.4f}"

    raw_bytes = base64.b64decode(em["bits"], validate=True)
    assert len(raw_bytes) == (em["grid_w"] * em["grid_h"] + 7) // 8
    bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8), bitorder="big")[: em["grid_w"] * em["grid_h"]]
    grid = bits.reshape(em["grid_h"], em["grid_w"]).astype(bool)
    gt_grid = cv2.resize(edited_region.astype(np.uint8) * 255, (em["grid_w"], em["grid_h"]), interpolation=cv2.INTER_AREA) >= 128
    iou = float((grid & gt_grid).sum()) / float((grid | gt_grid).sum())
    assert iou >= 0.82, f"mask IoU too low: {iou:.3f}"


def test_clean_duplicate_returns_none():
    a = textured_micrograph(240, 320, seed=5)
    warped, mask = _warp(a, a.copy(), IDENTITY_M)
    assert estimate_edit_mask(a, warped, mask, {}, matrix=IDENTITY_M, b_shape=a.shape[:2]) is None
    assert "edit_mask" not in estimate_photometric_steps(a, a.copy(), IDENTITY_M)


def test_global_noise_and_global_shift_return_none():
    a = textured_micrograph(240, 320, seed=7)
    rng = np.random.default_rng(42)
    for sigma in (18, 45):
        noisy = np.clip(a.astype(np.float64) + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8)
        warped, mask = _warp(a, noisy, IDENTITY_M)
        assert estimate_edit_mask(a, warped, mask, {}, matrix=IDENTITY_M, b_shape=a.shape[:2]) is None

    for shift in (2, 6, 18):
        shifted = np.roll(a, shift, axis=1)
        warped, mask = _warp(a, shifted, IDENTITY_M)
        assert estimate_edit_mask(a, warped, mask, {}, matrix=IDENTITY_M, b_shape=a.shape[:2]) is None


def test_unrelated_panels_return_none():
    a = textured_micrograph(240, 320, seed=1)
    b = textured_micrograph(240, 320, seed=2)
    warped, mask = _warp(a, b, IDENTITY_M)
    assert estimate_edit_mask(a, warped, mask, {}, matrix=IDENTITY_M, b_shape=b.shape[:2]) is None


def test_small_localized_patch_uses_diff_boxes_not_edit_mask():
    a = textured_micrograph(240, 320, seed=13)
    b = a.copy()
    # Replace an 8% localized high-contrast patch.
    b[70:145, 110:195] = 255 - a[70:145, 110:195]
    steps = estimate_photometric_steps(a, b, IDENTITY_M)
    assert "diff_boxes" in steps
    assert "edit_mask" not in steps
    warped, mask = _warp(a, b, IDENTITY_M)
    assert estimate_edit_mask(a, warped, mask, {}, matrix=IDENTITY_M, b_shape=b.shape[:2]) is None


def test_edit_mask_schema_validation_and_mutual_exclusion():
    bits = base64.b64encode(bytes([0xAA] * 32)).decode("ascii")
    base = {
        "a_w": 320, "a_h": 240, "b_w": 320, "b_h": 240,
        "matrix": [1, 0, 0, 1, 0, 0],
        "edit_mask": {
            "grid_w": 16,
            "grid_h": 16,
            "bits": bits,
            "edited_frac": 0.5,
            "note": "50% of the image was painted over; 50% stays pixel-identical",
        },
    }
    assert validate_image_compare_align(base) == []

    # Mutually exclusive with diff_boxes.
    both = dict(base, diff_boxes=[{"x": 0, "y": 0, "w": 20, "h": 20}])
    assert validate_image_compare_align(both)

    for bad in (
        {"grid_w": 15, "grid_h": 16, "bits": bits, "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 129, "bits": bits, "edited_frac": 0.5},
        {"grid_w": True, "grid_h": 16, "bits": bits, "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 16, "bits": bits, "edited_frac": 0.19},
        {"grid_w": 16, "grid_h": 16, "bits": bits, "edited_frac": 0.91},
        {"grid_w": 16, "grid_h": 16, "bits": bits, "edited_frac": float("nan")},
        {"grid_w": 16, "grid_h": 16, "bits": "", "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 16, "bits": "not-base64!", "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 16, "bits": base64.b64encode(bytes(31)).decode("ascii"), "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 16, "bits": base64.b64encode(bytes(33)).decode("ascii"), "edited_frac": 0.5},
        {"grid_w": 16, "grid_h": 16, "bits": bits, "edited_frac": 0.5, "note": "x" * 161},
        "not-a-dict",
    ):
        assert validate_image_compare_align(dict(base, edit_mask=bad)), bad
