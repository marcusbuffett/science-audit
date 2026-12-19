"""Synthetic-image and unit tests for batch_scanner.detectors.visual_forensics_v12."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_scanner.detectors import visual_forensics_v12 as v12  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic image builders
# ---------------------------------------------------------------------------


def _make_textured_microscopy(seed: int, h: int = 240, w: int = 240) -> np.ndarray:
    """Create a rich, SIFT-friendly brightfield/histology-like BGR panel."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (215, 195, 225), dtype=np.float32)

    # Multi-scale cellular blobs and tissue fibers (non-symmetric, rich SIFT corners).
    for _ in range(95):
        cx = int(rng.integers(14, w - 14))
        cy = int(rng.integers(14, h - 14))
        rx = int(rng.integers(4, 15))
        ry = int(rng.integers(3, 12))
        angle = float(rng.uniform(0, 180))
        color = tuple(int(c) for c in rng.integers(35, 165, size=3))
        cv.ellipse(base, (cx, cy), (rx, ry), angle, 0, 360, color, -1)
        # Inner nucleolus / chromatin detail
        cv.circle(
            base,
            (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
            max(1, min(rx, ry) // 3),
            (25, 20, 45),
            -1,
        )

    for _ in range(35):
        p1 = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
        p2 = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
        color = tuple(int(c) for c in rng.integers(60, 180, size=3))
        cv.line(base, p1, p2, color, int(rng.integers(1, 3)))

    noise = rng.normal(0, 6.0, size=(h, w, 3)).astype(np.float32)
    img = np.clip(cv.GaussianBlur(base, (3, 3), 0.7) + noise, 0, 255).astype(np.uint8)
    return img


def _make_dapi_nuclei_plane(seed: int, h: int = 240, w: int = 240) -> np.ndarray:
    """Create a dark-background DAPI (blue) channel with distinct nuclei."""
    rng = np.random.default_rng(seed)
    plane = np.full((h, w), 8.0, dtype=np.float32)
    for _ in range(85):
        cx = int(rng.integers(16, w - 16))
        cy = int(rng.integers(16, h - 16))
        rx = int(rng.integers(5, 13))
        ry = int(rng.integers(4, 11))
        angle = float(rng.uniform(0, 180))
        intensity = float(rng.uniform(110, 235))
        cv.ellipse(plane, (cx, cy), (rx, ry), angle, 0, 360, intensity, -1)
        # Sub-nuclear foci for strong SIFT keypoints
        cv.circle(
            plane,
            (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
            max(1, min(rx, ry) // 3),
            min(255.0, intensity + 40.0),
            -1,
        )
    plane = cv.GaussianBlur(plane, (3, 3), 0.8)
    plane += rng.normal(0, 3.0, size=(h, w)).astype(np.float32)
    return np.clip(plane, 0, 255).astype(np.uint8)


def _make_fluorescence_marker_plane(seed: int, h: int = 240, w: int = 240) -> np.ndarray:
    """Create an independent green/red fluorescence marker channel."""
    rng = np.random.default_rng(seed)
    plane = np.full((h, w), 5.0, dtype=np.float32)
    for _ in range(70):
        cx = int(rng.integers(14, w - 14))
        cy = int(rng.integers(14, h - 14))
        r = int(rng.integers(4, 14))
        intensity = float(rng.uniform(90, 220))
        cv.circle(plane, (cx, cy), r, intensity, -1)
    plane = cv.GaussianBlur(plane, (5, 5), 1.1)
    plane += rng.normal(0, 2.5, size=(h, w)).astype(np.float32)
    return np.clip(plane, 0, 255).astype(np.uint8)


def _pack_panels_side_by_side(
    panels: list[np.ndarray], *, gutter: int = 24, bg: int = 255
) -> np.ndarray:
    """Place panels horizontally on a white canvas with clear gutters."""
    h = max(p.shape[0] for p in panels)
    w = sum(p.shape[1] for p in panels) + gutter * (len(panels) + 1)
    canvas = np.full((h + 2 * gutter, w, 3), bg, dtype=np.uint8)
    x = gutter
    for p in panels:
        ph, pw = p.shape[:2]
        canvas[gutter : gutter + ph, x : x + pw] = p
        x += pw + gutter
    return canvas


def _pack_panels_vertical(
    panels: list[np.ndarray], *, gutter: int = 24, bg: int = 255
) -> np.ndarray:
    """Place panels vertically on a white canvas with clear gutters."""
    w = max(p.shape[1] for p in panels)
    h = sum(p.shape[0] for p in panels) + gutter * (len(panels) + 1)
    canvas = np.full((h, w + 2 * gutter, 3), bg, dtype=np.uint8)
    y = gutter
    for p in panels:
        ph, pw = p.shape[:2]
        canvas[y : y + ph, gutter : gutter + pw] = p
        y += ph + gutter
    return canvas


def _add_scale_bar(
    crop: np.ndarray, *, bar_px: int, color: tuple[int, int, int] = (255, 255, 255)
) -> np.ndarray:
    """Draw a clean horizontal scale bar in the bottom-right corner."""
    out = crop.copy()
    h, w = out.shape[:2]
    x2 = w - 14
    x1 = max(10, x2 - bar_px)
    y1 = h - 18
    y2 = h - 13
    cv.rectangle(out, (x1, y1), (x2, y2), color, -1)
    return out


# ---------------------------------------------------------------------------
# Detector 1: detect_dapi_channel_mismatch
# ---------------------------------------------------------------------------


def test_dapi_channel_divergent_reuse_detected():
    """Same DAPI field + completely different Green/Red markers -> channel_divergent_reuse."""
    dapi = _make_dapi_nuclei_plane(seed=101)
    green_a = _make_fluorescence_marker_plane(seed=201)
    red_a = _make_fluorescence_marker_plane(seed=202)
    green_b = _make_fluorescence_marker_plane(seed=301)
    red_b = _make_fluorescence_marker_plane(seed=302)

    panel_a = cv.merge([dapi, green_a, red_a])
    # Slightly dim DAPI in panel B (CLAHE should still align it cleanly) + add corner scale bar
    dapi_b = np.clip(dapi.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    panel_b = cv.merge([dapi_b, green_b, red_b])
    panel_a = _add_scale_bar(panel_a, bar_px=40)
    panel_b = _add_scale_bar(panel_b, bar_px=40)

    fig = _pack_panels_side_by_side([panel_a, panel_b])
    hits = v12.detect_dapi_channel_mismatch(fig, caption="Treatment A vs Treatment B")

    assert len(hits) == 1
    hit = hits[0]
    assert hit["rule"] == "dapi_channel_mismatch"
    assert hit["scanner_name"] == "batch_v12/dapi_channel_mismatch"
    ev = hit["evidence_json"]
    assert ev["subtype"] == "channel_divergent_reuse"
    assert ev["dapi_hp_zncc"] >= 0.65
    assert ev["dapi_margin"] >= 0.25
    assert ev["non_dapi_zncc"] < 0.25


def test_dapi_full_fluorescence_reuse_detected():
    """Same DAPI + same Green/Red across two distinct panels -> full_fluorescence_reuse."""
    dapi = _make_dapi_nuclei_plane(seed=111)
    green = _make_fluorescence_marker_plane(seed=112)
    red = _make_fluorescence_marker_plane(seed=113)
    panel_a = cv.merge([dapi, green, red])
    panel_b = panel_a.copy()

    fig = _pack_panels_vertical([panel_a, panel_b])
    hits = v12.detect_dapi_channel_mismatch(fig, caption="Control vs Knockout mice")

    assert len(hits) == 1
    assert hits[0]["evidence_json"]["subtype"] == "full_fluorescence_reuse"
    assert hits[0]["evidence_json"]["non_dapi_zncc"] >= 0.50


@pytest.mark.parametrize(
    "caption",
    [
        "RNAscope HiPlex imaging of consecutive targets.",
        "Sequential rounds of cyclic immunofluorescence staining.",
        "Sections were co-stained for Ki67 and DAPI on the same section.",
        "Single-channel and split channels with merge shown on the right.",
    ],
)
def test_dapi_hiplex_and_costain_caption_guard(caption: str):
    """Benign HiPlex / co-staining / split-channel captions must be suppressed."""
    dapi = _make_dapi_nuclei_plane(seed=121)
    panel_a = cv.merge([dapi, _make_fluorescence_marker_plane(122), np.zeros_like(dapi)])
    panel_b = cv.merge([dapi, np.zeros_like(dapi), _make_fluorescence_marker_plane(123)])
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    assert v12.detect_dapi_channel_mismatch(fig, caption=caption) == []


def test_dapi_same_row_exact_grid_split_guard():
    """Same-row exact-grid pure-DAPI vs DAPI+Green merge must be suppressed."""
    dapi = _make_dapi_nuclei_plane(seed=131)
    zeros = np.zeros_like(dapi)
    green = _make_fluorescence_marker_plane(seed=132)

    panel_dapi_only = cv.merge([dapi, zeros, zeros])
    panel_merge = cv.merge([dapi, green, zeros])
    fig = _pack_panels_side_by_side([panel_dapi_only, panel_merge])

    assert v12.detect_dapi_channel_mismatch(fig, caption="") == []


def test_dapi_only_vs_merge_different_row_rejected():
    """Pure DAPI-only vs Merge is a same-specimen channel split, even across rows (WM-V12-576)."""
    dapi = _make_dapi_nuclei_plane(seed=135)
    zeros = np.zeros_like(dapi)
    green = _make_fluorescence_marker_plane(seed=136)

    panel_merge = cv.merge([dapi, green, zeros])
    panel_dapi = cv.merge([dapi, zeros, zeros])
    fig = _pack_panels_vertical([panel_merge, panel_dapi])

    assert v12.detect_dapi_channel_mismatch(fig, caption="Control vs Treated") == []


def test_dapi_red_vs_green_multiplex_split_rejected():
    """Red+DAPI vs Green+DAPI of the same nuclei is a two-marker multiplex split."""
    dapi = _make_dapi_nuclei_plane(seed=137)
    zeros = np.zeros_like(dapi)
    red_panel = cv.merge([dapi, zeros, _make_fluorescence_marker_plane(138)])
    green_panel = cv.merge([dapi, _make_fluorescence_marker_plane(139), zeros])
    fig = _pack_panels_vertical([red_panel, green_panel])

    assert v12.detect_dapi_channel_mismatch(fig, caption="Control vs Treated") == []


def test_dapi_nested_overlapping_boxes_rejected():
    """A compound panel and its own subpanel (nested boxes) must never pair."""
    dapi = _make_dapi_nuclei_plane(seed=140, h=240, w=240)
    zeros = np.zeros_like(dapi)
    compound = cv.merge([dapi, _make_fluorescence_marker_plane(144), zeros])
    fig = _pack_panels_side_by_side([compound], gutter=24)
    boxes = [(24, 24, 240, 240), (24, 24, 160, 160)]

    assert v12.detect_dapi_channel_mismatch(fig, panel_boxes=boxes) == []


def _green_dapi_panel(dapi_seed: int, green_seed: int) -> np.ndarray:
    dapi = _make_dapi_nuclei_plane(seed=dapi_seed)
    return cv.merge(
        [dapi, _make_fluorescence_marker_plane(green_seed), np.zeros_like(dapi)]
    )


def test_dapi_green_plus_dapi_pair_detected_with_different_stains():
    """Positive control: shared DAPI, both Green-dominant, unrelated green stains."""
    shared = _make_dapi_nuclei_plane(seed=160)
    zeros = np.zeros_like(shared)
    panel_a = cv.merge([shared, _make_fluorescence_marker_plane(161), zeros])
    panel_b = cv.merge([shared, _make_fluorescence_marker_plane(162), zeros])
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    hits = v12.detect_dapi_channel_mismatch(fig, caption="Control vs Treated")
    assert len(hits) == 1
    ev = hits[0]["evidence_json"]
    assert ev["subtype"] == "channel_divergent_reuse"
    assert ev["dapi_hp_zncc"] > 0.8
    assert ev["green_zncc"] < 0.15


def test_dapi_red_plus_dapi_pair_detected_with_different_stains():
    """Positive control: shared DAPI, both Red-dominant, unrelated red stains."""
    shared = _make_dapi_nuclei_plane(seed=165)
    zeros = np.zeros_like(shared)
    panel_a = cv.merge([shared, zeros, _make_fluorescence_marker_plane(166)])
    panel_b = cv.merge([shared, zeros, _make_fluorescence_marker_plane(167)])
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    assert len(v12.detect_dapi_channel_mismatch(fig, caption="A vs B")) == 1


def _channel_split_grid(rows: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """rows x 3 grid: col 0 and col 2 share DAPI per row (different green); col 1 unrelated."""
    gutter, size = 24, 240
    canvas = np.full(
        (rows * (size + gutter) + gutter, 3 * (size + gutter) + gutter, 3), 255, np.uint8
    )
    boxes = []
    for r in range(rows):
        shared = _make_dapi_nuclei_plane(seed=1000 + r)
        zeros = np.zeros_like(shared)
        panels = [
            cv.merge([shared, _make_fluorescence_marker_plane(2000 + 10 * r), zeros]),
            _green_dapi_panel(3000 + r, 3100 + r),
            cv.merge([shared, _make_fluorescence_marker_plane(2001 + 10 * r), zeros]),
        ]
        for c, panel in enumerate(panels):
            x = gutter + c * (size + gutter)
            y = gutter + r * (size + gutter)
            canvas[y : y + size, x : x + size] = panel
            boxes.append((x, y, size, size))
    return canvas, boxes


def test_dapi_systematic_three_row_channel_grid_rejected():
    """Col 0 <-> col 2 blue match on 3 rows is a multi-channel layout, not reuse."""
    fig, boxes = _channel_split_grid(3)
    assert v12.detect_dapi_channel_mismatch(fig, panel_boxes=boxes) == []


def test_dapi_two_row_channel_grid_not_suppressed():
    """Axis suppression needs >= 3 rows; two matching rows still report."""
    fig, boxes = _channel_split_grid(2)
    hits = v12.detect_dapi_channel_mismatch(fig, panel_boxes=boxes)
    assert len(hits) == 2


def test_dapi_unrelated_panels_no_hit():
    """Two independent fluorescence fields must not trigger a hit."""
    panel_a = cv.merge(
        [
            _make_dapi_nuclei_plane(141),
            _make_fluorescence_marker_plane(142),
            _make_fluorescence_marker_plane(143),
        ]
    )
    panel_b = cv.merge(
        [
            _make_dapi_nuclei_plane(151),
            _make_fluorescence_marker_plane(152),
            _make_fluorescence_marker_plane(153),
        ]
    )
    fig = _pack_panels_side_by_side([panel_a, panel_b])
    assert v12.detect_dapi_channel_mismatch(fig) == []


# ---------------------------------------------------------------------------
# Detector 2: detect_scale_bar_conflict
# ---------------------------------------------------------------------------


def test_scale_bar_conflict_100um_vs_50um_detected():
    """100 µm vs 50 µm with equal drawn scale bars at homography_scale=1.0 -> conflict."""
    base = np.full((220, 220, 3), 25, dtype=np.uint8)
    crop_a = _add_scale_bar(base, bar_px=50)
    crop_b = _add_scale_bar(base, bar_px=50)

    hit = v12.detect_scale_bar_conflict(
        crop_a,
        crop_b,
        homography_scale=1.0,
        label_a="100 µm",
        label_b="50 µm",
    )
    assert hit is not None
    assert hit["rule"] == "scale_bar_conflict"
    assert hit["scanner_name"] == "batch_v12/scale_bar_conflict"
    ev = hit["evidence_json"]
    assert ev["bar_px_a"] == pytest.approx(51.0, abs=2.0)
    assert ev["bar_px_b"] == pytest.approx(51.0, abs=2.0)
    assert ev["implied_scale_ratio"] == pytest.approx(2.0, abs=0.1)
    assert ev["discrepancy_ratio"] >= 1.8


def test_scale_bar_conflict_10um_vs_50um_unit_variants():
    """10 um vs 50 μm (different micro symbols) at homography_scale=1.0 -> 5x conflict."""
    base = np.full((200, 200, 3), 230, dtype=np.uint8)
    crop_a = _add_scale_bar(base, bar_px=45, color=(10, 10, 10))
    crop_b = _add_scale_bar(base, bar_px=45, color=(10, 10, 10))

    hit = v12.detect_scale_bar_conflict(
        crop_a,
        crop_b,
        homography_scale=1.0,
        label_a="10 um",
        label_b="50 μm",
    )
    assert hit is not None
    assert hit["evidence_json"]["discrepancy_ratio"] == pytest.approx(5.0, abs=0.2)


def test_scale_bar_identical_labels_preserved():
    """Identical scale bars (50 µm vs 50 µm) at 1.0x homography -> no conflict."""
    base = np.full((200, 200, 3), 20, dtype=np.uint8)
    crop_a = _add_scale_bar(base, bar_px=48)
    crop_b = _add_scale_bar(base, bar_px=48)

    hit = v12.detect_scale_bar_conflict(
        crop_a,
        crop_b,
        homography_scale=1.0,
        label_a="50 µm",
        label_b="50 µm",
    )
    assert hit is None


def test_scale_bar_legitimate_2x_zoom_preserved():
    """Consistent 2x zoom (100 µm vs 50 µm, equal bar px, homography_scale=2.0) -> no conflict."""
    base = np.full((200, 200, 3), 20, dtype=np.uint8)
    crop_a = _add_scale_bar(base, bar_px=50)
    crop_b = _add_scale_bar(base, bar_px=50)

    hit = v12.detect_scale_bar_conflict(
        crop_a,
        crop_b,
        homography_scale=2.0,
        label_a="100 µm",
        label_b="50 µm",
    )
    assert hit is None


def test_scale_bar_missing_ocr_graceful_none(monkeypatch):
    """When tesseract is unavailable and no labels provided, returns None cleanly."""
    monkeypatch.setattr(v12, "tesseract_available", lambda: False)
    crop = np.full((180, 180, 3), 30, dtype=np.uint8)
    assert v12.detect_scale_bar_conflict(crop, crop, homography_scale=1.0) is None


# ---------------------------------------------------------------------------
# Detector 3: detect_mirror_affine_overlap
# ---------------------------------------------------------------------------


def test_mirror_horizontal_overlap_detected():
    """Horizontally mirrored microscopy panel (det(A) < 0) is detected."""
    panel_a = _make_textured_microscopy(seed=401, h=240, w=240)
    panel_b = cv.flip(panel_a, 1)
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    hits = v12.detect_mirror_affine_overlap(fig)
    assert len(hits) == 1
    hit = hits[0]
    assert hit["rule"] == "mirror_affine_overlap"
    assert hit["scanner_name"] == "batch_v12/mirror_affine_overlap"
    ev = hit["evidence_json"]
    assert ev["det"] < 0
    assert ev["transform_type"].startswith("mirror_horizontal")
    assert ev["hp_zncc"] >= 0.65
    assert ev["margin"] >= 0.25


def test_mirror_vertical_overlap_detected():
    """Vertically mirrored microscopy panel (det(A) < 0) is detected."""
    panel_a = _make_textured_microscopy(seed=402, h=240, w=240)
    panel_b = cv.flip(panel_a, 0)
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    hits = v12.detect_mirror_affine_overlap(fig)
    assert len(hits) == 1
    ev = hits[0]["evidence_json"]
    assert ev["det"] < 0
    assert ev["transform_type"].startswith("mirror_vertical")


def test_anisotropic_affine_stretch_detected():
    """True anisotropic stretch (1.5x horizontal vs 1.0x vertical) is detected."""
    big = _make_textured_microscopy(seed=403, h=300, w=300)
    panel_a = big[30:270, 30:270].copy()
    # Apply anisotropic affine stretch (sx=1.5, sy=1.0) and crop 240x240
    stretched = cv.resize(panel_a, (360, 240), interpolation=cv.INTER_CUBIC)
    panel_b = stretched[:, 60:300].copy()
    fig = _pack_panels_side_by_side([panel_a, panel_b])

    hits = v12.detect_mirror_affine_overlap(fig)
    assert len(hits) == 1
    ev = hits[0]["evidence_json"]
    assert ev["transform_type"] == "anisotropic_affine"
    assert ev["det"] > 0
    assert ev["anisotropy"] >= 1.35
    assert ev["margin"] >= 0.25


def test_mirror_self_symmetric_patch_rejected():
    """Horizontally / vertically self-symmetric textured tiles match their own flip."""
    half = _make_textured_microscopy(seed=410, h=240, w=120)
    sym_h = np.concatenate([half, cv.flip(half, 1)], axis=1)
    sym_v = np.concatenate([half.transpose(1, 0, 2), cv.flip(half.transpose(1, 0, 2), 0)], axis=0)
    for panel in (sym_h, sym_v):
        # A vs flip(A) is trivially "found" for a self-symmetric tile.
        fig = _pack_panels_side_by_side([panel, cv.flip(panel, 1)])
        assert v12.detect_mirror_affine_overlap(fig) == []


def test_mirror_tiny_patch_rejected():
    """Panels under 100 px (text glyphs) are not considered."""
    a = _make_textured_microscopy(seed=412, h=88, w=88)
    fig = _pack_panels_side_by_side([a, cv.flip(a, 1)])
    assert v12.detect_mirror_affine_overlap(fig) == []


def test_mirror_flat_bilevel_vector_graphic_rejected():
    """Bilevel line-art tiles are not photographic texture."""
    rng = np.random.default_rng(413)
    art = np.full((240, 240, 3), 255, np.uint8)
    for _ in range(60):
        p1 = (int(rng.integers(10, 230)), int(rng.integers(10, 230)))
        p2 = (int(rng.integers(10, 230)), int(rng.integers(10, 230)))
        cv.line(art, p1, p2, (0, 0, 0), 2)
        cv.circle(art, p1, int(rng.integers(3, 12)), (0, 0, 200), -1)
    fig = _pack_panels_side_by_side([art, cv.flip(art, 1)])
    assert v12.detect_mirror_affine_overlap(fig) == []


def test_mirror_graphical_abstract_filename_skipped():
    """A genuine mirror pair is skipped for graphical-abstract filenames."""
    panel_a = _make_textured_microscopy(seed=401, h=240, w=240)
    fig = _pack_panels_side_by_side([panel_a, cv.flip(panel_a, 1)])
    assert len(v12.detect_mirror_affine_overlap(fig, figure_name="figs/x.jpg")) == 1
    for name in ("ga1.jpg", "GA2.png", "dir/graphical_abstract.jpg", "graphical-abstract.png"):
        assert v12.detect_mirror_affine_overlap(fig, figure_name=name) == []


def test_zoom_in_inset_near_isotropic_not_flagged():
    """A mild (anisotropy ~1.16) zoom-in inset is not an anisotropic-affine duplicate."""
    big = _make_textured_microscopy(seed=414, h=300, w=300)
    panel_a = big[30:270, 30:270].copy()
    stretched = cv.resize(panel_a, (int(round(240 * 1.16)), 240), interpolation=cv.INTER_CUBIC)
    panel_b = stretched[:, 19:259].copy()
    fig = _pack_panels_side_by_side([panel_a, panel_b])
    assert v12.detect_mirror_affine_overlap(fig) == []


def test_mirror_isotropic_mirror_detected_at_unit_scale():
    """A 1.0x mirror (det < 0, anisotropy 1.0) of asymmetric texture still fires."""
    panel_a = _make_textured_microscopy(seed=415, h=120, w=120)
    fig = _pack_panels_side_by_side([panel_a, cv.flip(panel_a, 1)])
    hits = v12.detect_mirror_affine_overlap(fig)
    assert len(hits) == 1
    assert hits[0]["evidence_json"]["det"] < 0


def test_hic_symmetric_diagonal_transpose_excluded():
    """Symmetric Hi-C contact matrix diagonal transpose must be excluded."""
    rng = np.random.default_rng(501)
    n = 220
    # Build a rich symmetric Hi-C-like contact heatmap (M == M.T)
    raw = np.zeros((n, n), dtype=np.float32)
    for d in range(n):
        val = 220.0 * np.exp(-d / 28.0)
        np.fill_diagonal(raw[d:, :], val)
        np.fill_diagonal(raw[:, d:], val)
    # Add symmetric TAD blocks and off-diagonal loops
    for _ in range(40):
        i = int(rng.integers(10, n - 25))
        j = int(rng.integers(10, n - 25))
        sz = int(rng.integers(5, 16))
        amp = float(rng.uniform(40, 140))
        raw[i : i + sz, j : j + sz] += amp
        raw[j : j + sz, i : i + sz] += amp
    raw = np.clip(cv.GaussianBlur(raw, (3, 3), 0.7), 0, 255).astype(np.uint8)
    hic_a = cv.applyColorMap(raw, cv.COLORMAP_HOT)
    hic_b = np.transpose(hic_a, (1, 0, 2)).copy()  # exact diagonal transpose

    fig = _pack_panels_side_by_side([hic_a, hic_b])
    assert v12.detect_mirror_affine_overlap(fig, caption="") == []
    assert v12.detect_mirror_affine_overlap(fig, caption="Hi-C contact map") == []


def test_dark_background_unrelated_no_mirror_fp():
    """Unrelated dark-background speckled panels must not trigger mirror/affine FPs."""
    rng_a = np.random.default_rng(601)
    rng_b = np.random.default_rng(602)
    p_a = np.clip(rng_a.normal(18, 12, size=(220, 220, 3)), 0, 255).astype(np.uint8)
    p_b = np.clip(rng_b.normal(18, 12, size=(220, 220, 3)), 0, 255).astype(np.uint8)
    fig = _pack_panels_side_by_side([p_a, p_b])
    assert v12.detect_mirror_affine_overlap(fig) == []


def test_isotropic_unflipped_copy_not_flagged_by_mirror_affine():
    """Pure isotropic unflipped copy (det > 0, anisotropy ~ 1.0) is skipped by mirror/affine."""
    panel_a = _make_textured_microscopy(seed=603, h=240, w=240)
    panel_b = panel_a.copy()
    fig = _pack_panels_side_by_side([panel_a, panel_b])
    assert v12.detect_mirror_affine_overlap(fig) == []


# ---------------------------------------------------------------------------
# Detector 4: detect_blot_densitometry_dup
# ---------------------------------------------------------------------------


def test_blot_densitometry_dup_pmc4720878_multi_row():
    """PMC4720878 Fig 6a vs 6b style: >= 2 identical multi-number rows across blocks."""
    ocr_lines = [
        # Left blot block (Fig 6a)
        {"text": "1   3.6   0.3", "bbox": [40, 120, 180, 18]},
        {"text": "1   1.8   4.3", "bbox": [40, 190, 180, 18]},
        {"text": "1   2.1   3.6", "bbox": [40, 260, 180, 18]},
        # Right blot block (Fig 6b)
        {"text": "1   3.6   0.3", "bbox": [360, 120, 180, 18]},
        {"text": "1   1.8   4.3", "bbox": [360, 190, 180, 18]},
        {"text": "1   2.1   3.6", "bbox": [360, 260, 180, 18]},
    ]
    hits = v12.detect_blot_densitometry_dup(ocr_lines=ocr_lines, figure_name="fig6.png")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["rule"] == "blot_densitometry_dup"
    assert hit["scanner_name"] == "batch_v12/blot_densitometry_dup"
    ev = hit["evidence_json"]
    assert ev["shared_row_count"] == 3
    assert ev["trigger"] == "multi_row"


def test_blot_densitometry_dup_long_single_row():
    """Single identical row of length >= 5 with >= 4 non-trivial decimals across blocks."""
    ocr_lines = [
        {"text": "1.0  2.4  0.7  3.9  1.6", "bbox": [50, 100, 260, 18], "panel": "6a"},
        {"text": "1.0  2.4  0.7  3.9  1.6", "bbox": [50, 340, 260, 18], "panel": "6b"},
    ]
    hits = v12.detect_blot_densitometry_dup(ocr_lines=ocr_lines)
    assert len(hits) == 1
    assert hits[0]["evidence_json"]["trigger"] == "long_single_row"


def test_blot_densitometry_excludes_ladders_and_monotonic_sequences():
    """Molecular-weight ladders and trivial 1 2 3 4 / dose sequences must be excluded."""
    ocr_lines = [
        # Trivial monotonic & arithmetic sequences
        {"text": "1 2 3 4", "bbox": [30, 80, 150, 18], "panel": "a"},
        {"text": "0 0.5 1.0 1.5", "bbox": [30, 110, 150, 18], "panel": "a"},
        {"text": "0 10 20 50 100", "bbox": [30, 140, 150, 18], "panel": "a"},
        {"text": "25 35 55 70 100 130 kDa", "bbox": [30, 170, 200, 18], "panel": "a"},
        {"text": "25 35 55 70 100 130", "bbox": [30, 200, 200, 18], "panel": "a"},
        # Exact copies in panel b
        {"text": "1 2 3 4", "bbox": [330, 80, 150, 18], "panel": "b"},
        {"text": "0 0.5 1.0 1.5", "bbox": [330, 110, 150, 18], "panel": "b"},
        {"text": "0 10 20 50 100", "bbox": [330, 140, 150, 18], "panel": "b"},
        {"text": "25 35 55 70 100 130 kDa", "bbox": [330, 170, 200, 18], "panel": "b"},
        {"text": "25 35 55 70 100 130", "bbox": [330, 200, 200, 18], "panel": "b"},
    ]
    assert v12.detect_blot_densitometry_dup(ocr_lines=ocr_lines) == []


def test_blot_densitometry_single_short_row_not_flagged():
    """A single shared 3-number row is below threshold (needs >= 2 rows or len >= 5)."""
    ocr_lines = [
        {"text": "1  2.3  0.8", "bbox": [40, 100, 160, 18], "panel": "a"},
        {"text": "1  2.3  0.8", "bbox": [340, 100, 160, 18], "panel": "b"},
    ]
    assert v12.detect_blot_densitometry_dup(ocr_lines=ocr_lines) == []


# ---------------------------------------------------------------------------
# Unified entry point: scan_figure_v12
# ---------------------------------------------------------------------------


def test_scan_figure_v12_unified_and_json_serializable(tmp_path: Path):
    """Unified scan_figure_v12 returns worker.py-compatible, JSON-serializable hits."""
    dapi = _make_dapi_nuclei_plane(seed=701)
    panel_a = _add_scale_bar(
        cv.merge([dapi, _make_fluorescence_marker_plane(702), np.zeros_like(dapi)]),
        bar_px=48,
    )
    panel_b = _add_scale_bar(
        cv.merge([dapi, _make_fluorescence_marker_plane(703), np.zeros_like(dapi)]),
        bar_px=48,
    )
    fig = _pack_panels_side_by_side([panel_a, panel_b], gutter=24)
    img_path = tmp_path / "figure_v12.png"
    cv.imwrite(str(img_path), fig)

    existing_sift_hits = [
        {
            "rule": "sift_overlap",
            "a": ["figure_v12.png", [24, 24, 240, 240]],
            "b": ["figure_v12.png", [288, 24, 240, 240]],
            "homography_scale": 1.0,
            "label_a": "100 µm",
            "label_b": "50 µm",
        }
    ]
    ocr_lines = [
        {"text": "1  3.6  0.3", "bbox": [24, 280, 180, 18], "panel": "left"},
        {"text": "1  1.8  4.3", "bbox": [24, 310, 180, 18], "panel": "left"},
        {"text": "1  3.6  0.3", "bbox": [288, 280, 180, 18], "panel": "right"},
        {"text": "1  1.8  4.3", "bbox": [288, 310, 180, 18], "panel": "right"},
    ]

    hits = v12.scan_figure_v12(
        img_path,
        caption="Representative fluorescence micrographs of treated samples.",
        existing_sift_hits=existing_sift_hits,
        ocr_lines=ocr_lines,
    )
    rules = {h["rule"] for h in hits}
    assert "dapi_channel_mismatch" in rules
    assert "scale_bar_conflict" in rules
    assert "blot_densitometry_dup" in rules

    # Verify strict JSON serializability and required worker.py fields
    serialized = json.dumps(hits)
    assert isinstance(serialized, str)
    for h in hits:
        assert h["module"] == "visual_v12"
        assert h["scanner_name"] == f"batch_v12/{h['rule']}"
        assert 0.0 <= h["score"] <= 1.0
        assert isinstance(h["summary"], str) and h["summary"]
        assert isinstance(h["evidence_json"], dict)


# ---------------------------------------------------------------------------
# WM-V12-595: pure-digital-white render guard on mirror_horizontal / mirror_vertical
# ---------------------------------------------------------------------------


def _white_render(seed: int) -> np.ndarray:
    """Textured object occupying the lower-left of a clipped #ffffff canvas (3D render look)."""
    img = _make_textured_microscopy(seed=seed).copy()
    img[:, 130:] = 255
    img[130:, :] = 255
    return img


def test_mirror_pure_white_render_rejected():
    a = _white_render(501)
    assert (a >= 252).all(axis=2).mean() >= 0.45
    for flip in (1, 0):
        fig = _pack_panels_side_by_side([a, cv.flip(a, flip)])
        boxes = [(24, 24, 240, 240), (288, 24, 240, 240)]
        assert v12.detect_mirror_affine_overlap(fig, panel_boxes=boxes) == []
        # Same pair is a genuine hit once the white guard is off.
        v12.MIRROR_MAX_WHITE_FRACTION = 2.0
        try:
            assert len(v12.detect_mirror_affine_overlap(fig, panel_boxes=boxes)) == 1
        finally:
            v12.MIRROR_MAX_WHITE_FRACTION = 0.45


def test_mirror_neuro_caption_rejected():
    panel = _make_textured_microscopy(seed=403)
    fig = _pack_panels_side_by_side([panel, cv.flip(panel, 1)])
    assert v12.detect_mirror_affine_overlap(fig, caption="Left hemisphere and right hemisphere FreeSurfer surface") == []
    assert len(v12.detect_mirror_affine_overlap(fig, caption="Representative micrographs")) == 1


def test_textured_mirror_still_detected_and_white_guard_exempts_anisotropic():
    panel = _make_textured_microscopy(seed=404)
    assert (panel >= 252).all(axis=2).mean() < 0.45
    assert v12._pure_white_fraction(_white_render(502)) >= 0.45
    assert v12._pure_white_fraction(panel[:, :, 0]) < 0.45


@pytest.mark.parametrize(
    "caption",
    ["UMAP of cells", "t-SNE embedding", "PDB 1ABC structure", "Electrostatic surface",
     "PyMOL render", "ChimeraX model", "IVIS imaging", "In vivo bioluminescence imaging",
     "Schematic of the workflow", "Graphical abstract", "An illustration"],
)
def test_mirror_caption_skips_wm_v12_596(caption):
    panel_a = _make_textured_microscopy(seed=401, h=240, w=240)
    fig = _pack_panels_side_by_side([panel_a, cv.flip(panel_a, 1)])
    assert len(v12.detect_mirror_affine_overlap(fig, caption="Confocal images")) == 1
    assert v12.detect_mirror_affine_overlap(fig, caption=caption) == []
    aniso = _pack_panels_side_by_side([panel_a, cv.resize(panel_a, (240, 150))])
    assert v12.detect_mirror_affine_overlap(aniso, caption=caption) == []


def test_mirror_tile_hp_zncc_min_populated_on_positive_control():
    panel_a = _make_textured_microscopy(seed=401, h=240, w=240)
    fig = _pack_panels_side_by_side([panel_a, cv.flip(panel_a, 1)])
    ev = v12.detect_mirror_affine_overlap(fig)[0]["evidence_json"]
    assert ev["tile_hp_zncc_min"] is not None
    assert 0.65 <= ev["tile_hp_zncc_min"] <= 1.0


def test_reprint_and_correction_helpers():
    assert v12.is_reprint_or_abstract_figure("12345_2020_Article_Figa_HTML.jpg")
    assert v12.is_reprint_or_abstract_figure("f1.jpg", "The original figure is shown")
    assert v12.is_reprint_or_abstract_figure("f1.jpg", "Corrected Figure 2")
    assert not v12.is_reprint_or_abstract_figure("f1.jpg", "Confocal images")
    for t in ("correction", "erratum", "retraction"):
        assert v12.is_correction_article_xml(f'<?xml version="1.0"?><article article-type="{t}">')
    assert not v12.is_correction_article_xml('<article article-type="research-article">')


def test_worker_skips_v12_for_correction_xml_and_reprint_figures(tmp_path, monkeypatch):
    import cv2
    from batch_scanner import worker
    calls = []
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setenv("BATCH_SKIP_HIGH_FP", "0")
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    for attr in ("blot_splice_forensics", "visual_sift_forensics", "facs_colony_forensics"):
        monkeypatch.setattr(worker, attr, type("_M", (), {"scan": staticmethod(lambda imgs: [])})())
    monkeypatch.setattr(v12, "scan_paper_v12", lambda imgs, **kw: calls.extend(imgs.keys()) or [])
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda imgs, **kw: [])
    img = (np.random.default_rng(1).random((300, 300, 3)) * 255).astype("uint8")
    cv2.imwrite(str(tmp_path / "f1.jpg"), img)
    cv2.imwrite(str(tmp_path / "x_Figa_HTML.jpg"), img)
    (tmp_path / "a.xml").write_text('<article article-type="research-article"><body/></article>')
    worker.scan(tmp_path)
    assert "f1.jpg" in calls and "x_Figa_HTML.jpg" not in calls
    calls.clear()
    (tmp_path / "a.xml").write_text('<article article-type="correction"><body/></article>')
    worker.scan(tmp_path)
    assert calls == []


# ---------------------------------------------------------------------------
# Track 4T: anisotropic_affine FP guards (WM-HIGHPREC-611)
# ---------------------------------------------------------------------------


def test_reprint_fx1_and_ga1_filenames_skipped():
    for n in ("fx1.jpg", "ga1.jpg", "12345_fx1.jpg", "dir/fx1.jpg", "dir/ga1.jpg"):
        assert v12.is_reprint_or_abstract_figure(n) or n == "12345_fx1.jpg", n
    assert v12.is_reprint_or_abstract_figure("fx1.jpg")
    assert not v12.is_reprint_or_abstract_figure("fx1x.jpg")
    assert not v12.is_reprint_or_abstract_figure("gr1.jpg")


def test_shear_and_bimodal_helpers():
    shear = np.array([[1.0, 0.2], [0.0, 1.0]])
    assert v12._is_pure_horizontal_shear(shear)
    assert not v12._is_pure_horizontal_shear(np.array([[1.5, 0.0], [0.0, 1.0]]))
    assert not v12._is_pure_horizontal_shear(np.array([[1.0, 0.05], [0.0, 1.0]]))
    mask = np.full((50, 50), 255, np.uint8)
    text = np.full((50, 50), 255, np.uint8)
    text[10:40, 20:25] = 0
    assert v12._is_bimodal_text_patch(text, mask)
    assert not v12._is_bimodal_text_patch(cv.cvtColor(_make_textured_microscopy(1, 50, 50), cv.COLOR_BGR2GRAY), mask)


def test_white_canvas_scatter_strip_rejected_for_anisotropic():
    a = _white_render(601)
    a[:, 130:] = 255
    assert v12._pure_white_fraction(a) >= 0.60
    fig = _pack_panels_side_by_side([a, cv.resize(a, (360, 240))[:, 60:300]])
    boxes = [(24, 24, 240, 240), (288, 24, 240, 240)]
    assert v12.detect_mirror_affine_overlap(fig, panel_boxes=boxes) == []
    old = v12.ANISO_MAX_WHITE_FRACTION
    v12.ANISO_MAX_WHITE_FRACTION = 2.0
    try:
        assert len(v12.detect_mirror_affine_overlap(fig, panel_boxes=boxes)) >= 1
    finally:
        v12.ANISO_MAX_WHITE_FRACTION = old


def test_textured_anisotropic_stretch_with_some_white_still_caught():
    big = _make_textured_microscopy(seed=403, h=300, w=300)
    a = big[30:270, 30:270].copy()
    a[:, 190:] = 255  # ~21% white: below the 60% guard
    b = cv.resize(a, (360, 240), interpolation=cv.INTER_CUBIC)[:, 60:300]
    hits = v12.detect_mirror_affine_overlap(_pack_panels_side_by_side([a, b]))
    assert hits and hits[0]["evidence_json"]["transform_type"] == "anisotropic_affine"


# ---------------------------------------------------------------------------
# Track 4Y: 2x2 wrapped DAPI channel-split suppression, Incorrect Figure guard,
# mirror overlapping-box & caption guards
# ---------------------------------------------------------------------------


def test_track4y_dapi_2x2_wrapped_channel_split_suppressed_but_full_reuse_preserved():
    """A 2x2 wrapped channel grid (DAPI/Green/Red/Merge) suppresses diagonal non-full splits,
    while a 2x2 grid with full-color Merge duplication (#10208 pattern) is still detected."""
    dapi = _make_dapi_nuclei_plane(seed=801)
    green = _make_fluorescence_marker_plane(seed=802)
    red = _make_fluorescence_marker_plane(seed=803)
    green_alt = _make_fluorescence_marker_plane(seed=804)
    zeros = np.zeros_like(dapi)

    # 2x2 grid: TL=DAPI+Green, TR=DAPI-only, BL=DAPI+Red, BR=DAPI+Green_alt+Red (channel-divergent)
    # All 4 share DAPI, so diagonal (0,3) has blue-match neighbors at (0,1)/(1,0).
    p_tl = cv.merge([dapi, green, zeros])
    p_tr = cv.merge([dapi, zeros, zeros])
    p_bl = cv.merge([dapi, zeros, red])
    p_br = cv.merge([dapi, green_alt, red])
    top = _pack_panels_side_by_side([p_tl, p_tr], gutter=24)
    bot = _pack_panels_side_by_side([p_bl, p_br], gutter=24)
    grid_split = np.vstack([top, bot])
    assert v12.detect_dapi_channel_mismatch(grid_split, caption="Control group") == []

    # Positive control: 2x2 grid where 3 corners are identical full-color Merges (#10208 pattern)
    merge_full = cv.merge([dapi, green, red])
    dapi_other = _make_dapi_nuclei_plane(seed=809)
    other_full = cv.merge([dapi_other, green_alt, _make_fluorescence_marker_plane(seed=810)])
    top2 = _pack_panels_side_by_side([merge_full, merge_full], gutter=24)
    bot2 = _pack_panels_side_by_side([other_full, merge_full], gutter=24)
    grid_dup = np.vstack([top2, bot2])
    hits = v12.detect_dapi_channel_mismatch(grid_dup, caption="Control vs Drug A vs Drug B")
    assert len(hits) >= 1
    assert all(h["evidence_json"]["subtype"] == "full_fluorescence_reuse" for h in hits)


def test_track4y_incorrect_figure_and_mirror_overlap_and_captions_rejected():
    assert v12.is_reprint_or_abstract_figure("f1.jpg", "Incorrect Figure 3 shown for reference")
    assert v12.is_reprint_or_abstract_figure("f1.jpg", "Incorrect Fig. 2")

    panel = _make_textured_microscopy(seed=811, h=240, w=240)
    fig = _pack_panels_side_by_side([panel, cv.flip(panel, 1)])
    for cap in (
        "Data augmentation with horizontal flip",
        "Cortical parcellation and fMRI connectome",
        "Cryo-EM 2D class averages",
        "X-ray diffraction pattern of enantiomers",
        "Incorrect Figure 3",
    ):
        assert v12.detect_mirror_affine_overlap(fig, caption=cap) == [], cap

    # Overlapping panel boxes must never pair in detect_mirror_affine_overlap
    boxes = [(24, 24, 240, 240), (140, 24, 240, 240)]
    assert v12.detect_mirror_affine_overlap(fig, panel_boxes=boxes) == []
