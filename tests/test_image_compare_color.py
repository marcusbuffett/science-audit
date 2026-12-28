"""color_match estimation: brightness/contrast, inversion, channel swap, tint, and the no-op cases."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.backfill_image_compare_align import attach_color_match, estimate_alignment
from scripts.image_compare_align import validate_image_compare_align
from scripts.image_compare_color import (
    estimate_color_match,
    estimate_photometric_steps,
    overlap_rms_change,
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


def texture():
    noise = np.random.default_rng(4).integers(0, 256, (320, 320, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 1.5)


def test_stretched_and_blurred_panel():
    a = texture()
    stretched = estimate_alignment(a, cv2.resize(a, (704, 320))[:, 44:660])
    assert stretched["ok"] and stretched["zncc"] >= 0.72
    np.testing.assert_allclose(stretched["align"]["matrix"], [1/2.2, 0, 0, 1, 20, 0], atol=0.6)
    blurred = estimate_alignment(a, cv2.GaussianBlur(a, (0, 0), 3))
    assert blurred["ok"] and "homography" not in blurred["align"]
    np.testing.assert_allclose(blurred["align"]["matrix"], [1, 0, 0, 1, 0, 0], atol=0.3)


def test_projective_alignment():
    a = texture()
    tilt = np.array([[1., 0, 0], [0, 1, 0], [0.0008, 0, 1]])
    b = cv2.warpPerspective(a, tilt, (320, 320))
    result = estimate_alignment(a, b)
    assert result["ok"] and result["zncc"] > 0.95
    attach_color_match(result, a, b)
    align = result["align"]
    assert not validate_image_compare_align(align)
    corners = np.float32([[[0, 0], [319, 0], [0, 319], [319, 319]]])
    recovered = np.reshape(align["homography"], (3, 3))
    np.testing.assert_allclose(cv2.perspectiveTransform(corners, recovered @ tilt), corners, atol=0.6)


def test_false_color_transfer():
    gray = cv2.normalize(texture()[:, :, 0], None, 0, 255, cv2.NORM_MINMAX)
    a, b = (cv2.applyColorMap(gray, c) for c in (cv2.COLORMAP_JET, cv2.COLORMAP_VIRIDIS))
    result = estimate_alignment(a, b)
    assert result["ok"]
    align = result["align"]
    steps = estimate_photometric_steps(a, b, np.reshape(align["matrix"], (3, 2)).T)
    table = steps["color_match"]["table"]
    assert all(len(table[c]) == 16 for c in "rgb")
    assert max(table["g"]) > max(table["g"][0], table["g"][-1])
    assert not validate_image_compare_align(align | steps)
    before, after = overlap_rms_change(a, b, align, align | steps)
    assert after < 0.08 and after < before * 0.4


def test_invalid_alignment_extensions():
    row = {"a_w": 100, "a_h": 100, "b_w": 100, "b_h": 100, "matrix": [1, 0, 0, 1, 0, 0]}
    box = {"x": 0, "y": 10, "w": 20, "h": 30}
    assert not validate_image_compare_align(row | {"diff_boxes": [box]})
    for boxes in ([], [box]*9, [box | {"label": "a"*41}], [box | {"h": 91}]):
        assert validate_image_compare_align(row | {"diff_boxes": boxes})
    assert validate_image_compare_align(row | {"homography": [1, 0, 0, 0, 1, 0, -0.01, 0, 1]})
    color = {"fe_color_matrix": [0]*20, "table": {"r": [0, 1], "g": [1, 0], "b": [-1, 2]}}
    assert validate_image_compare_align(row | {"color_match": color})


def test_blur_is_symmetric_and_warp_grid_is_validated():
    sharp = np.random.default_rng(42).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
    soft = cv2.GaussianBlur(sharp, (0, 0), 2.5)
    for a, b, target in [(sharp, soft, "a"), (soft, sharp, "b")]:
        blur = estimate_photometric_steps(a, b, IDENTITY_M)["blur_match"]
        assert blur["target"] == target and blur["sigma"] == 2.5
    assert not estimate_photometric_steps(sharp, sharp, IDENTITY_M)
    grid = {"grid_w": 2, "grid_h": 2, "dx": [0, 2, 0, 0], "dy": [0]*4, "peak_px": 2}
    row = {"a_w": SIZE, "a_h": SIZE, "b_w": SIZE, "b_h": SIZE, "matrix": [1, 0, 0, 1, 0, 0],
               "local_warp": grid, "blur_match": blur}
    assert not validate_image_compare_align(row)
    for change in ({"grid_w": 1}, {"dx": [0]}, {"peak_px": 41}, {"dy": [float("nan")]*4}):
        assert validate_image_compare_align(dict(row, local_warp=grid | change))
    for change in ({"target": "c"}, {"sigma": 0.2}, {"note": "a"*161}):
        assert validate_image_compare_align(dict(row, blur_match=blur | change))


def test_local_warp_recovers_direction_on_a_locked_background():
    y, x = np.indices((200, 200), dtype=np.float32)
    noise = np.random.default_rng(1).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    a = cv2.GaussianBlur(noise, (0, 0), 1.2)
    dx = 6 * np.exp(-((x-95)**2 + (y-100)**2) / (2 * 24**2))
    b = cv2.remap(a, x-dx, y, cv2.INTER_LINEAR)
    grid = estimate_photometric_steps(a, b, IDENTITY_M)["local_warp"]
    assert grid["grid_w"] == grid["grid_h"] == 10
    assert max(grid["dx"]) > 4 and max(map(abs, grid["dy"])) < 1
    assert "local_warp" not in estimate_photometric_steps(a, np.roll(a, 4, axis=1), IDENTITY_M)


def test_validate_comparison_targets_and_marker_bounds():
    from scripts.image_compare_align import validate_image_compare

    target = {"panel_b_url": "/b", "panel_b_label": "B", "channel_scores": [{"label": "Green", "r": .95}]}
    box = {"x": 0, "y": 0, "w": 10, "h": 10, "label": "2", "derived_index": 1}
    data = dict(panel_a_url="/a", panel_a_label="A", **target, derived=[target, target.copy()],
                context_markers={"image_url": "/map", "image_w": 10, "image_h": 10, "boxes": [box]})
    assert not validate_image_compare(data)
    data["derived"][1]["align"] = {}
    box["derived_index"] = 2
    target["channel_scores"][0]["r"] = float("nan")
    errors = " ".join(validate_image_compare(data))
    for field in ("derived[1].align", "derived_index", "channel_scores[0]"):
        assert field in errors
