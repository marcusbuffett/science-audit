"""color_match estimation: brightness/contrast, inversion, channel swap, tint, and the no-op cases."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.backfill_image_compare_align import attach_color_match
from scripts.image_compare_color import (
    estimate_color_match,
    refine_subpixel_translation,
)

SIZE = 160
IDENTITY_M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def panel(seed: int = 1) -> np.ndarray:
    """Smooth, structured BGR panel with independent patterns per channel."""
    rng = np.random.default_rng(seed)
    chans = []
    for _ in range(3):
        noise = cv2.GaussianBlur(rng.random((SIZE, SIZE)).astype(np.float32), (0, 0), 5)
        noise = (noise - noise.min()) / (noise.max() - noise.min())
        chans.append(noise)
    return (np.stack(chans, axis=2) * 255).astype(np.uint8)


def apply_fe(match: dict, img_bgr: np.ndarray) -> np.ndarray:
    """What an SVG feColorMatrix (sRGB) does to panel B, in BGR uint8."""
    fe = np.array(match["fe_color_matrix"]).reshape(4, 5)
    rgb = img_bgr[:, :, ::-1].astype(np.float64) / 255.0
    out = np.clip(rgb @ fe[:3, :3].T + fe[:3, 4], 0, 1)
    return (out[:, :, ::-1] * 255).round().astype(np.uint8)


def rms(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x.astype(np.float64) / 255 - y.astype(np.float64) / 255) ** 2)))


def check_matches(a: np.ndarray, b: np.ndarray, match: dict) -> None:
    assert len(match["fe_color_matrix"]) == 20
    assert match["fe_color_matrix"][15:] == [0.0, 0.0, 0.0, 1.0, 0.0], "alpha row untouched"
    assert rms(a, apply_fe(match, b)) < 0.04, "applying the matrix to B reproduces A"


def test_brightness_contrast_shift():
    a = panel()
    b = np.clip(a.astype(np.float64) * 0.55 + 0.30 * 255, 0, 255).astype(np.uint8)
    match = estimate_color_match(a, b, IDENTITY_M)
    assert match is not None and match["note"] == "brightness/contrast matched"
    fe = match["fe_color_matrix"]
    assert fe[0] == fe[6] == fe[12] and fe[0] > 1.5, "one shared gain restoring contrast"
    check_matches(a, b, match)


def test_inverted_polarity():
    a = panel()
    b = 255 - a
    match = estimate_color_match(a, b, IDENTITY_M)
    assert match is not None and match["note"] == "inverted polarity"
    assert match["fe_color_matrix"][0] < 0
    check_matches(a, b, match)


def test_channel_swap():
    a = panel()
    b = a[:, :, ::-1].copy()  # B and R swapped
    match = estimate_color_match(a, b, IDENTITY_M)
    assert match is not None and match["note"] == "color channels remapped"
    check_matches(a, b, match)


def test_false_color_tint():
    a = panel()
    b = (a.astype(np.float64) * np.array([1.0, 0.55, 0.3])).astype(np.uint8)
    match = estimate_color_match(a, b, IDENTITY_M)
    assert match is not None and match["note"] == "color tone matched"
    check_matches(a, b, match)


def test_uses_the_aligned_overlap_not_the_raw_frames():
    a = panel()
    shifted = np.roll(a, (6, 11), axis=(0, 1))  # B content sits 11 px right / 6 px down relative to A
    b = np.clip(shifted.astype(np.float64) * 0.6 + 60, 0, 255).astype(np.uint8)
    # M maps B pixels back to A pixels: undo the roll.
    M = np.array([[1.0, 0.0, -11.0], [0.0, 1.0, -6.0]])
    match = estimate_color_match(a, b, M)
    assert match is not None and match["note"] == "brightness/contrast matched"
    warped = cv2.warpAffine(b, M, (SIZE, SIZE))
    inner = (slice(20, SIZE - 20), slice(20, SIZE - 20))
    assert rms(a[inner], apply_fe(match, warped)[inner]) < 0.04


def test_identical_panels_need_no_correction():
    a = panel()
    assert estimate_color_match(a, a.copy(), IDENTITY_M) is None


def test_jpeg_noise_is_not_a_color_difference():
    a = panel()
    rng = np.random.default_rng(3)
    noisy = np.clip(a.astype(np.float64) + rng.normal(0, 4, a.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 55])
    assert ok
    b = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    assert estimate_color_match(a, b, IDENTITY_M) is None


def test_small_brightness_drift_is_ignored():
    a = panel()
    b = np.clip(a.astype(np.float64) + 6, 0, 255).astype(np.uint8)  # ~2% brighter
    assert estimate_color_match(a, b, IDENTITY_M) is None


def test_unrelated_content_is_not_forced_to_match():
    a = panel(1)
    b = panel(2)
    assert estimate_color_match(a, b, IDENTITY_M) is None


def test_flat_panel_is_rejected():
    a = panel()
    b = np.full_like(a, 128)
    assert estimate_color_match(a, b, IDENTITY_M) is None


def test_never_erases_a_channel_that_carries_signal():
    a = np.zeros((SIZE, SIZE, 3), np.uint8)
    a[:, :, 0] = panel()[:, :, 0]  # A: blue only
    b = np.zeros_like(a)
    b[:, :, 0] = a[:, :, 0]  # B: same blue plus a bright, unrelated green structure
    b[:, :, 1] = panel(9)[:, :, 1]
    assert estimate_color_match(a, b, IDENTITY_M) is None, "would hide B's green content"


def test_no_overlap_returns_none():
    a = panel()
    far = np.array([[1.0, 0.0, 5000.0], [0.0, 1.0, 5000.0]])
    assert estimate_color_match(a, a, far) is None


def test_refine_only_accepts_small_improving_translations():
    a = panel()
    m = IDENTITY_M.copy()
    m[:, 2] = [1.25, -0.75]
    refined, shift = refine_subpixel_translation(a, a, m)
    np.testing.assert_allclose(shift, [-1.25, 0.75], atol=0.1)
    np.testing.assert_allclose(refined, IDENTITY_M, atol=0.1)
    for options in ({"max_shift": 1.0}, {"min_rms_gain": 0.5}):
        original, shift = refine_subpixel_translation(a, a, m, **options)
        assert original is m and shift == (0, 0)


def test_refine_uses_only_shared_stain():
    a = panel()
    a[:, :, 1] = 0
    a[:, :, 0] //= 2
    b = a.copy()
    b[:, :, 2] = panel(9)[:, :, 2]
    m = IDENTITY_M.copy()
    m[:, 2] = [1.25, -0.75]
    refined, _ = refine_subpixel_translation(a, b, m)
    np.testing.assert_allclose(refined, IDENTITY_M, atol=0.1)


def test_refresh_preserves_geometry_and_removes_stale_filters():
    a = panel()
    geometry = dict.fromkeys(["a_w", "a_h", "b_w", "b_h"], SIZE)
    geometry.update(matrix=[1, 0, 0, 1, 0, 0], note="same framing", overlay_aligned=True)
    old = dict(geometry, shared_channels={"note": "old"}, color_match={"note": "old"})
    result = {"ok": True, "align": old}
    attach_color_match(result, a, a)
    assert result["align"] == geometry
    assert "shared_channels" in old and "color_match" in old
