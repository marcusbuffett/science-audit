"""Comprehensive unit & synthetic-image tests for Phase 1 Visual Forensics Upgrades (v13)."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_scanner import review, worker  # noqa: E402
from batch_scanner.detectors import (  # noqa: E402
    visual_forensics_v12 as v12,
    visual_forensics_v13 as v13,
    visual_sift_forensics as vsift,
)


# ---------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------


def _make_textured_microscopy(seed: int, h: int = 260, w: int = 260) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (210, 195, 220), dtype=np.float32)
    for _ in range(110):
        cx = int(rng.integers(12, w - 12))
        cy = int(rng.integers(12, h - 12))
        rx = int(rng.integers(4, 14))
        ry = int(rng.integers(3, 12))
        angle = float(rng.uniform(0, 180))
        color = tuple(int(c) for c in rng.integers(30, 170, size=3))
        cv.ellipse(base, (cx, cy), (rx, ry), angle, 0, 360, color, -1)
        cv.circle(
            base,
            (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
            max(1, min(rx, ry) // 3),
            (25, 20, 45),
            -1,
        )
    for _ in range(40):
        p1 = (int(rng.integers(8, w - 8)), int(rng.integers(8, h - 8)))
        p2 = (int(rng.integers(8, w - 8)), int(rng.integers(8, h - 8)))
        color = tuple(int(c) for c in rng.integers(50, 180, size=3))
        cv.line(base, p1, p2, color, int(rng.integers(1, 3)))
    noise = rng.normal(0, 6.0, size=(h, w, 3)).astype(np.float32)
    return np.clip(cv.GaussianBlur(base, (3, 3), 0.7) + noise, 0, 255).astype(np.uint8)


def _make_dapi_plane(seed: int, h: int = 220, w: int = 220, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    plane = np.full((h, w), 8.0, dtype=np.float32)
    for _ in range(85):
        cx = int(rng.integers(14, w - 14))
        cy = int(rng.integers(14, h - 14))
        rx = int(rng.integers(5, 12))
        ry = int(rng.integers(4, 10))
        angle = float(rng.uniform(0, 180))
        intensity = float(rng.uniform(110, 235))
        cv.ellipse(plane, (cx, cy), (rx, ry), angle, 0, 360, intensity, -1)
        cv.circle(
            plane,
            (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
            max(1, min(rx, ry) // 3),
            min(255.0, intensity + 40.0),
            -1,
        )
    plane = cv.GaussianBlur(plane, (3, 3), 0.8)
    plane += rng.normal(0, 3.0, size=(h, w)).astype(np.float32)
    return np.clip(plane * scale, 0, 255).astype(np.uint8)


def _make_marker_plane(seed: int, h: int = 220, w: int = 220, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    plane = np.full((h, w), 5.0, dtype=np.float32)
    for _ in range(75):
        cx = int(rng.integers(12, w - 12))
        cy = int(rng.integers(12, h - 12))
        r = int(rng.integers(4, 13))
        intensity = float(rng.uniform(95, 225))
        cv.circle(plane, (cx, cy), r, intensity, -1)
    plane = cv.GaussianBlur(plane, (5, 5), 1.0)
    plane += rng.normal(0, 2.5, size=(h, w)).astype(np.float32)
    return np.clip(plane * scale, 0, 255).astype(np.uint8)


def _pack_horizontal(panels: list[np.ndarray], *, gutter: int = 24, bg: int = 255) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    w = sum(p.shape[1] for p in panels) + gutter * (len(panels) + 1)
    canvas = np.full((h + 2 * gutter, w, 3), bg, dtype=np.uint8)
    x = gutter
    for p in panels:
        ph, pw = p.shape[:2]
        canvas[gutter : gutter + ph, x : x + pw] = p
        x += pw + gutter
    return canvas


def _add_scale_bar(crop: np.ndarray, *, bar_px: int, color=(255, 255, 255)) -> np.ndarray:
    out = crop.copy()
    h, w = out.shape[:2]
    x2 = w - 14
    x1 = max(10, x2 - bar_px)
    cv.rectangle(out, (x1, h - 18), (x2, h - 13), color, -1)
    return out


def _make_western_blot_strip(
    grain_seed: int,
    *,
    band_seed: int | None = None,
    w: int = 320,
    h: int = 44,
    noise_sigma: float = 8.0,
) -> np.ndarray:
    """Create a realistic grayscale Western blot strip with film grain and multiple lanes."""
    rng_grain = np.random.default_rng(grain_seed)
    rng_band = np.random.default_rng(grain_seed if band_seed is None else band_seed)
    yy, xx = np.indices((h, w), dtype=np.float32)

    # Correlated film grain + fine pixel noise + subtle illumination gradient.
    coarse = cv.GaussianBlur(rng_grain.normal(0, noise_sigma * 1.4, (h, w)).astype(np.float32), (0, 0), 1.6)
    fine = rng_grain.normal(0, noise_sigma * 0.7, (h, w)).astype(np.float32)
    bg = 198.0 + 6.0 * np.sin(xx / max(w, 1) * 3.1) + coarse + fine

    n_lanes = max(4, w // 52)
    xs = np.linspace(w * 0.12, w * 0.88, n_lanes)
    for cx in xs:
        cy = h * 0.50 + float(rng_band.uniform(-2.5, 2.5))
        rx = float(rng_band.uniform(11.0, 17.0))
        ry = float(rng_band.uniform(4.2, 6.8))
        amp = float(rng_band.uniform(75.0, 135.0))
        bg -= amp * np.exp(-(((xx - cx) / rx) ** 4 + ((yy - cy) / ry) ** 2))

    # Add a couple faint dust specks on the film background.
    for _ in range(8):
        sx = int(rng_grain.integers(8, w - 8))
        sy = int(rng_grain.integers(4, h - 4))
        cv.circle(bg, (sx, sy), int(rng_grain.integers(1, 3)), float(rng_grain.uniform(120, 155)), -1)

    gray = np.clip(bg, 0, 255).astype(np.uint8)
    return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# 1. Four Silent Production Bug Fixes
# ---------------------------------------------------------------------------


def test_dockerfile_installs_tesseract_ocr():
    df = (ROOT / "infra" / "Dockerfile.batch-scanner").read_text()
    assert "tesseract-ocr" in df
    assert "tesseract-ocr-eng" in df
    assert "--no-install-recommends" in df
    assert "/var/lib/apt/lists/*" in df


def test_cross_figure_scale_bar_conflict_crops_each_box_from_own_figure():
    """Cross-figure scale_bar_conflict must crop box_a from fig_a and box_b from fig_b."""
    # fig1 has a 50px bar at box_a (left) and BLANK white at box_b (right).
    # fig2 has a 100px bar at box_a (left) and a 50px bar at box_b (right).
    base_dark = np.full((220, 220, 3), 25, dtype=np.uint8)
    fig1 = np.full((268, 560, 3), 255, dtype=np.uint8)
    fig1[24:244, 24:244] = _add_scale_bar(base_dark, bar_px=50)

    fig2 = np.full((268, 560, 3), 255, dtype=np.uint8)
    fig2[24:244, 24:244] = _add_scale_bar(base_dark, bar_px=100)
    fig2[24:244, 300:520] = _add_scale_bar(base_dark, bar_px=50)

    cross_sift_hit = {
        "rule": "sift_overlap",
        "a": ["fig1.png", [24, 24, 220, 220]],
        "b": ["fig2.png", [300, 24, 220, 220]],
        "homography_scale": 1.0,
        "label_a": "100 µm",
        "label_b": "50 µm",
    }
    hits = v12.scan_paper_v12(
        {"fig1.png": fig1, "fig2.png": fig2},
        existing_sift_hits=[cross_sift_hit],
    )
    sb_hits = [h for h in hits if h["rule"] == "scale_bar_conflict"]
    assert len(sb_hits) == 1
    ev = sb_hits[0]["evidence_json"]
    assert ev["cross_figure"] is True
    assert ev["figure_a"] == "fig1.png"
    assert ev["figure_b"] == "fig2.png"
    assert ev["bar_px_a"] == pytest.approx(51.0, abs=2.0)
    assert ev["bar_px_b"] == pytest.approx(51.0, abs=2.0)
    assert ev["discrepancy_ratio"] >= 1.8

    # Negative control: fig2 box_b has a 25px bar for 50 µm (consistent with 50px for 100 µm at 1.0x).
    fig2_consistent = fig2.copy()
    fig2_consistent[24:244, 300:520] = _add_scale_bar(base_dark, bar_px=25)
    hits_ok = v12.scan_paper_v12(
        {"fig1.png": fig1, "fig2.png": fig2_consistent},
        existing_sift_hits=[cross_sift_hit],
    )
    assert not [h for h in hits_ok if h["rule"] == "scale_bar_conflict"]


def test_visual_sift_gfp_to_rfp_recoloring_not_suppressed():
    """Disjoint single-channel GFP (Green) -> RFP (Red) recoloring on same row must NOT be suppressed."""
    from tests.test_multiscale_rotation_sift_microscopy_zoom import tissue

    field = 255 - cv.cvtColor(tissue(17), cv.COLOR_BGR2GRAY)
    zeros = np.zeros_like(field)
    gfp = cv.merge([zeros, field, zeros])
    rfp = cv.merge([zeros, zeros, field])

    # Pure single-channel panel must yield its own active channel in views()
    gfp_view_names = [name for name, _ in vsift.views(gfp)]
    assert "G" in gfp_view_names

    # Placed side-by-side on the exact same row (where old channel_merge killed it!)
    fig = np.hstack([gfp, np.full((320, 18, 3), 255, dtype=np.uint8), rfp])
    hits = vsift.scan({"fig.png": fig})
    assert any(h["rule"] == "sift_overlap" for h in hits)


def test_visual_sift_dim_if_clahe_views():
    """Dim IF panels with plane.std() between 6 and 12 must still yield an active channel view."""
    dim_green = _make_dapi_plane(seed=91, h=220, w=220, scale=0.14)
    assert 6.0 < float(dim_green.std()) < 12.0
    zeros = np.zeros_like(dim_green)
    panel = cv.merge([zeros, dim_green, zeros])
    view_dict = dict(vsift.views(panel))
    assert "G" in view_dict
    assert float(view_dict["G"].std()) > float(dim_green.std())


def test_visual_sift_polarity_inverted_matching():
    """Grayscale micrograph vs polarity-inverted (255 - img) copy is detected by visual_sift."""
    from tests.test_multiscale_rotation_sift_microscopy_zoom import tissue

    gray = cv.cvtColor(tissue(42), cv.COLOR_BGR2GRAY)
    panel_a = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    panel_b = cv.cvtColor(255 - gray, cv.COLOR_GRAY2BGR)

    hits = vsift.scan({"a.png": panel_a, "b.png": panel_b})
    assert len(hits) == 1
    assert hits[0]["rule"] == "sift_overlap"
    assert "inverted" in hits[0]["channels"]

    # Negative control: unrelated inverted grayscale panel
    other_gray = cv.cvtColor(tissue(99), cv.COLOR_BGR2GRAY)
    other_inv = cv.cvtColor(255 - other_gray, cv.COLOR_GRAY2BGR)
    assert vsift.scan({"a.png": panel_a, "b.png": other_inv}) == []


def test_review_broadened_cues_and_no_xml_high_margin_bypass():
    """Broadened sift_overlap cues pass new assays; missing XML allows high-margin hits only."""
    for caption in (
        "Transwell migration and invasion assay",
        "Wound healing scratch assay at 24 h",
        "Matrigel angiogenesis tube formation",
        "TEM electron micrograph of mitochondria",
        "SEM scanning electron microscopy",
        "Brightfield phase-contrast images",
        "IVIS bioluminescence imaging of xenograft mice",
        "Colony formation assay showing colonies",
        "Agarose gel and Western blot analysis",
        "EdU proliferation and TUNEL apoptosis staining",
    ):
        hit = {"rule": "sift_overlap", "a": ["f1.jpg", [0, 0, 100, 100]], "b": ["f2.jpg", [0, 0, 100, 100]]}
        assert review.supported(hit, {"f1.jpg": caption, "f2.jpg": caption}), caption

    # Present non-matching caption still blocks
    bad_cap = {"f1.jpg": "Kaplan-Meier survival curve", "f2.jpg": "Kaplan-Meier survival curve"}
    high_margin_hit = {
        "rule": "sift_overlap",
        "a": ["f1.jpg", [0, 0, 100, 100]],
        "b": ["f2.jpg", [0, 0, 100, 100]],
        "inliers": 40,
        "zncc": 0.92,
        "null": 0.10,
    }
    assert not review.supported(high_margin_hit, bad_cap)

    # Absent XML captions: high-margin passes, low-margin rejected
    assert review.supported(high_margin_hit, {})
    low_margin_hit = dict(high_margin_hit, inliers=20, zncc=0.80, null=0.25)
    assert not review.supported(low_margin_hit, {})


def test_worker_skip_high_fp_keeps_colony_and_tumor_reuse(tmp_path, monkeypatch):
    """BATCH_SKIP_HIGH_FP=1 keeps colony_reuse/tumor_reuse active while suppressing FACS/blot high-FP."""
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    cv.imwrite(str(tmp_path / "f1.jpg"), img)
    (tmp_path / "a.xml").write_text(
        '<article><fig><caption>Colony formation and xenograft tumor specimens</caption>'
        '<graphic href="f1.jpg"/></fig></article>'
    )
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setenv("BATCH_SKIP_HIGH_FP", "1")
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    monkeypatch.setattr(worker.visual_sift_forensics, "scan", lambda imgs: [])
    monkeypatch.setattr(worker.visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [])
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda *a, **kw: [])

    called_polar = []
    monkeypatch.setattr(
        worker.facs_colony_forensics,
        "scan_polar",
        lambda imgs: called_polar.append(1) or [
            {"rule": "colony_reuse", "asset": "f1.jpg", "score": 0.95},
            {"rule": "tumor_reuse", "asset": "f1.jpg", "score": 0.95},
        ],
    )
    monkeypatch.setattr(
        worker.facs_colony_forensics,
        "scan",
        lambda imgs: pytest.fail("full FACS scan should not run when BATCH_SKIP_HIGH_FP=1"),
    )

    result = worker.scan(tmp_path)
    assert called_polar == [1]
    assert {h["rule"] for h in result} == {"colony_reuse", "tumor_reuse"}


def test_worker_rust_skips_image_module(tmp_path, monkeypatch):
    """worker.rust(fast=False) must invoke stats,reagent,pdf (never image)."""
    captured_cmd = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        (tmp_path / "rust.jsonl").write_text("")

    monkeypatch.setenv("GENCODE", str(tmp_path / "g.fa"))
    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    worker.rust(tmp_path, fast=False)
    mod_idx = captured_cmd.index("--modules") + 1
    assert captured_cmd[mod_idx] == "stats,reagent,pdf"


# ---------------------------------------------------------------------------
# 2. V12 Upgrades: Recursive Dark-Gutter Split + Cross-Figure + H-Flip & R/G/B
# ---------------------------------------------------------------------------


def test_v12_recursive_dark_gutter_split_beside_chart():
    """Dark-gutter 2x2 fluorescence grid sitting next to a chart (len(raw_boxes)==2) splits cleanly."""
    p1 = cv.merge([_make_dapi_plane(10, 140, 140), _make_marker_plane(11, 140, 140), np.zeros((140, 140), np.uint8)])
    p2 = cv.merge([_make_dapi_plane(12, 140, 140), _make_marker_plane(13, 140, 140), np.zeros((140, 140), np.uint8)])
    p3 = cv.merge([_make_dapi_plane(14, 140, 140), _make_marker_plane(15, 140, 140), np.zeros((140, 140), np.uint8)])
    p4 = cv.merge([_make_dapi_plane(16, 140, 140), _make_marker_plane(17, 140, 140), np.zeros((140, 140), np.uint8)])

    # Build a 2x2 grid separated ONLY by 6px pure-black gutters (single dark contour!).
    grid = np.zeros((286, 286, 3), dtype=np.uint8)
    grid[0:140, 0:140] = p1
    grid[0:140, 146:286] = p2
    grid[146:286, 0:140] = p3
    grid[146:286, 146:286] = p4

    # Place a solid-framed chart/blot next to the dark grid on a white canvas -> len(raw_boxes) == 2!
    chart = np.full((286, 200, 3), 200, dtype=np.uint8)
    cv.rectangle(chart, (20, 80), (60, 260), (60, 60, 60), -1)
    cv.rectangle(chart, (90, 40), (130, 260), (90, 90, 90), -1)

    fig = _pack_horizontal([grid, chart], gutter=24, bg=255)
    panels = v12.extract_panels(fig, min_side=52)
    # Should recover all 4 fluorescence subpanels + the chart (>= 5 boxes, with 4 around 140x140).
    subpanels = [box for box, _ in panels if 125 <= box[2] <= 155 and 125 <= box[3] <= 155]
    assert len(subpanels) == 4


def test_v12_scan_paper_cross_figure_mirror_and_dapi_hflip():
    """Cross-figure mirrored brightfield AND cross-figure H-flipped DAPI reuse are both caught."""
    # Cross-figure mirror brightfield
    micro = _make_textured_microscopy(seed=301, h=220, w=220)
    fig_m1 = _pack_horizontal([micro])
    fig_m2 = _pack_horizontal([cv.flip(micro, 1)])
    hits_m = v12.scan_paper_v12({"fig1.png": fig_m1, "fig2.png": fig_m2})
    m_hits = [h for h in hits_m if h["rule"] == "mirror_affine_overlap"]
    assert len(m_hits) == 1
    assert m_hits[0]["evidence_json"]["cross_figure"] is True
    assert m_hits[0]["evidence_json"]["figure_a"] == "fig1.png"
    assert m_hits[0]["evidence_json"]["figure_b"] == "fig2.png"

    # Cross-figure H-flipped DAPI with swapped green marker
    dapi = _make_dapi_plane(seed=302, h=220, w=220)
    zeros = np.zeros_like(dapi)
    f_a = cv.merge([dapi, _make_marker_plane(303, 220, 220), zeros])
    f_b = cv.merge([cv.flip(dapi, 1), _make_marker_plane(304, 220, 220), zeros])
    hits_d = v12.scan_paper_v12(
        {"fig2.png": _pack_horizontal([f_a]), "fig5.png": _pack_horizontal([f_b])},
        captions_by_name={"fig2.png": "Control cells", "fig5.png": "Treated cells"},
    )
    d_hits = [h for h in hits_d if h["rule"] == "dapi_channel_mismatch"]
    assert len(d_hits) == 1
    ev = d_hits[0]["evidence_json"]
    assert ev["cross_figure"] is True
    assert ev["mirror"] is True
    assert ev["subtype"] == "channel_divergent_reuse"


def test_v12_green_channel_reuse_and_recolor_without_split_fp():
    """Green reuse with swapped DAPI and GFP->RFP recolor are caught; Merge vs Split is rejected."""
    green_shared = _make_dapi_plane(seed=401, h=220, w=220)
    zeros = np.zeros_like(green_shared)

    # Case 1: Same Green channel reused across figures with DIFFERENT DAPI counterstain
    pa = cv.merge([_make_dapi_plane(402, 220, 220), green_shared, zeros])
    pb = cv.merge([_make_dapi_plane(403, 220, 220), green_shared, zeros])
    hits = v12.scan_paper_v12(
        {"fig1.png": _pack_horizontal([pa]), "fig3.png": _pack_horizontal([pb])}
    )
    d_hits = [h for h in hits if h["rule"] == "dapi_channel_mismatch"]
    assert len(d_hits) == 1
    assert d_hits[0]["evidence_json"]["matched_channel"] == "green"
    assert d_hits[0]["evidence_json"]["subtype"] == "channel_divergent_reuse"

    # Case 2: Pure Green GFP recolored to pure Red RFP across figures
    gfp = cv.merge([zeros, green_shared, zeros])
    rfp = cv.merge([zeros, zeros, green_shared])
    hits_recolor = v12.scan_paper_v12(
        {"fig1.png": _pack_horizontal([gfp]), "fig4.png": _pack_horizontal([rfp])}
    )
    r_hits = [h for h in hits_recolor if h["rule"] == "dapi_channel_mismatch"]
    assert len(r_hits) == 1
    assert r_hits[0]["evidence_json"]["subtype"] == "cross_channel_recolor_reuse"

    # Benign FP rejection: Main Fig Merge vs Supp Fig single-channel Green split -> suppressed!
    merge = cv.merge([_make_dapi_plane(405, 220, 220), green_shared, _make_marker_plane(406, 220, 220)])
    hits_split = v12.scan_paper_v12(
        {"fig2.png": _pack_horizontal([merge]), "figS2.png": _pack_horizontal([gfp])}
    )
    assert not [h for h in hits_split if h["rule"] == "dapi_channel_mismatch"]


def test_v12_scan_paper_cross_figure_blot_densitometry():
    """Cross-figure duplicate blot densitometry number strips are caught by scan_paper_v12."""
    blank = np.full((120, 120, 3), 255, dtype=np.uint8)
    ocr_by_fig = {
        "fig2.png": [
            {"text": "1  3.6  0.3", "bbox": [20, 20, 150, 18], "panel": "2a"},
            {"text": "1  1.8  4.3", "bbox": [20, 60, 150, 18], "panel": "2a"},
        ],
        "fig6.png": [
            {"text": "1  3.6  0.3", "bbox": [20, 20, 150, 18], "panel": "6b"},
            {"text": "1  1.8  4.3", "bbox": [20, 60, 150, 18], "panel": "6b"},
        ],
    }
    hits = v12.scan_paper_v12(
        {"fig2.png": blank, "fig6.png": blank},
        ocr_lines_by_name=ocr_by_fig,
    )
    b_hits = [h for h in hits if h["rule"] == "blot_densitometry_dup"]
    assert len(b_hits) == 1
    assert b_hits[0]["evidence_json"]["cross_figure"] is True


# ---------------------------------------------------------------------------
# 3. V13 Detector 1: intra_panel_clone_stamp
# ---------------------------------------------------------------------------


def test_v13_intra_panel_clone_stamp_translation_detected():
    """Cloned cellular patch pasted elsewhere inside one microscopy panel is detected."""
    panel = _make_textured_microscopy(seed=501, h=320, w=320)
    patch = panel[35:115, 35:115].copy()
    # Paste patch to another location with mild noise/compression perturbation.
    rng = np.random.default_rng(502)
    pasted = np.clip(patch.astype(np.float32) + rng.normal(0, 1.5, patch.shape), 0, 255).astype(np.uint8)
    panel[185:265, 195:275] = pasted

    fig = _pack_horizontal([panel])
    hits = v13.detect_intra_panel_clone_stamp(fig, figure_name="fig3.png")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["rule"] == "intra_panel_clone_stamp"
    assert hit["module"] == "visual_v13"
    assert hit["scanner_name"] == "batch_v13/intra_panel_clone_stamp"
    ev = hit["evidence_json"]
    assert ev["hp_zncc"] >= 0.88
    assert ev["inliers"] >= 10
    assert ev["margin"] >= 0.45
    assert ev["mirror"] is False


def test_v13_intra_panel_clone_stamp_flipped_detected():
    """Mirrored patch cloned inside a single panel is detected."""
    panel = _make_textured_microscopy(seed=510, h=320, w=320)
    patch = panel[30:115, 30:115].copy()
    panel[180:265, 190:275] = cv.flip(patch, 1)

    hits = v13.detect_intra_panel_clone_stamp(_pack_horizontal([panel]), figure_name="fig4.png")
    assert len(hits) == 1
    assert hits[0]["evidence_json"]["mirror"] is True
    assert hits[0]["evidence_json"]["hp_zncc"] >= 0.88


def test_v13_intra_panel_clone_stamp_rejects_periodic_lattice_and_hatching():
    """Regular crystal lattices, periodic grids, and B&W hatching must be vetoed."""
    # 1. Periodic 2D crystal lattice (rich textured motif tiled on a 48px grid)
    tile = _make_textured_microscopy(seed=520, h=48, w=48)
    lattice = np.tile(tile, (6, 6, 1))
    assert v13.detect_intra_panel_clone_stamp(_pack_horizontal([lattice])) == []

    # 2. Periodic sinusoidal/interference crystal pattern
    yy, xx = np.indices((288, 288), dtype=np.float32)
    wave = 128 + 55 * np.sin(2 * np.pi * xx / 24.0) + 55 * np.cos(2 * np.pi * yy / 24.0)
    wave += 25 * np.sin(2 * np.pi * (xx + yy) / 24.0)
    crystal = cv.cvtColor(np.clip(wave, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
    assert v13.detect_intra_panel_clone_stamp(_pack_horizontal([crystal])) == []

    # 3. Clean independent microscopy panel (no cloning)
    clean = _make_textured_microscopy(seed=521, h=320, w=320)
    assert v13.detect_intra_panel_clone_stamp(_pack_horizontal([clean])) == []


# ---------------------------------------------------------------------------
# 4. V13 Detector 2: blot_rank_ecc_reuse
# ---------------------------------------------------------------------------


def test_v13_blot_rank_ecc_stretched_gamma_wide_strip_detected():
    """Wide 8:1 Western blot stretched 30% horizontally + gamma 1.8 is detected."""
    strip_a = _make_western_blot_strip(grain_seed=601, w=320, h=40)  # 8:1 aspect!
    # Apply 1.30x horizontal stretch + monotonic gamma 1.8 + brightness shift
    stretched = cv.resize(strip_a, (416, 40), interpolation=cv.INTER_CUBIC)
    strip_b = np.clip(245.0 * ((stretched.astype(np.float32) / 255.0) ** 1.8) + 5.0, 0, 255).astype(np.uint8)

    hits = v13.detect_blot_rank_ecc_reuse({"fig1.png": strip_a, "fig3.png": strip_b})
    assert len(hits) == 1
    hit = hits[0]
    assert hit["rule"] == "blot_rank_ecc_reuse"
    assert hit["module"] == "visual_v13"
    assert hit["scanner_name"] == "batch_v13/blot_rank_ecc_reuse"
    ev = hit["evidence_json"]
    assert ev["cross_figure"] is True
    assert ev["band_hp_zncc"] >= 0.72
    assert ev["flank_hp_zncc"] >= 0.70
    assert ev["margin"] >= 0.32
    assert ev["anisotropic_stretch"] == pytest.approx(1.30, abs=0.08)


@pytest.mark.parametrize("orient,flip_code", [("hflip", 1), ("vflip", 0), ("180deg", -1)])
def test_v13_blot_rank_ecc_orientations_detected(orient, flip_code):
    """H-flip, V-flip, and 180-degree rotated blot reuse are all detected."""
    strip_a = _make_western_blot_strip(grain_seed=610, w=260, h=48)
    strip_b = cv.flip(strip_a, flip_code)

    hits = v13.detect_blot_rank_ecc_reuse({"figA.png": strip_a, "figB.png": strip_b})
    assert len(hits) == 1
    assert hits[0]["evidence_json"]["orientation"] == orient


def test_v13_blot_rank_ecc_polarity_inverted_gel_detected():
    """Polarity-inverted blot/gel strip (light-on-dark vs dark-on-light) is detected."""
    strip_a = _make_western_blot_strip(grain_seed=620, w=280, h=46)
    strip_b = 255 - strip_a  # exact polarity inversion (e.g. Western blot <-> inverted gel)

    hits = v13.detect_blot_rank_ecc_reuse({"fig2.png": strip_a, "fig5.png": strip_b})
    assert len(hits) == 1
    ev = hits[0]["evidence_json"]
    assert ev["polarity_inverted"] is True
    assert ev["band_hp_zncc"] >= 0.72
    assert ev["flank_hp_zncc"] >= 0.70


def test_v13_blot_rank_ecc_rejects_same_shape_independent_grain():
    """Two blots with IDENTICAL band shapes but INDEPENDENT film grain MUST be rejected!"""
    strip_a = _make_western_blot_strip(grain_seed=701, band_seed=999, w=280, h=46)
    strip_b = _make_western_blot_strip(grain_seed=702, band_seed=999, w=280, h=46)

    assert v13.detect_blot_rank_ecc_reuse({"fig1.png": strip_a, "fig2.png": strip_b}) == []


def test_v13_blot_rank_ecc_rejects_noiseless_vector_cartoon():
    """Smooth noiseless cartoon bands with zero film grain must be rejected."""
    yy, xx = np.indices((46, 260), dtype=np.float32)
    bg = np.full((46, 260), 210.0, dtype=np.float32)
    for cx in (45, 105, 165, 220):
        bg -= 120.0 * np.exp(-(((xx - cx) / 14.0) ** 4 + ((yy - 23.0) / 5.0) ** 2))
    cartoon = cv.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv.COLOR_GRAY2BGR)

    assert v13.detect_blot_rank_ecc_reuse({"fig1.png": cartoon, "fig2.png": cartoon.copy()}) == []


# ---------------------------------------------------------------------------
# 5. Worker V13 Routing, Dedup, and JSON Serializability
# ---------------------------------------------------------------------------


def test_worker_v13_routing_dedup_and_json_serializable():
    for rule in v13.V13_RULES:
        assert worker.scanner_name({"rule": rule, "module": "visual_v13"}) == f"batch_v13/{rule}"

    # Verify scan_paper_v13 output is strictly JSON-serializable
    strip_a = _make_western_blot_strip(grain_seed=801, w=280, h=44)
    strip_b = cv.flip(strip_a, 1)
    hits = v13.scan_paper_v13({"fig1.png": strip_a, "fig2.png": strip_b})
    assert len(hits) == 1
    assert isinstance(json.dumps(hits), str)

    # Confirmed batch_v13/* hit on the same asset is suppressed by worker.finish()
    class _FakeCursor:
        def __init__(self, rows=None, rowcount=1):
            self._rows = list(rows or [])
            self.rowcount = rowcount

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _DB:
        def __init__(self):
            self.inserts = []

        def execute(self, sql, params=None):
            s = sql.strip().lower()
            if "update grade_s_candidates" in s:
                return _FakeCursor(rowcount=1)
            if "coalesce(max(id)" in s:
                return _FakeCursor([{"id": 1}])
            if "from findings f" in s:
                return _FakeCursor([{"scanner_name": "batch_v13/blot_rank_ecc_reuse", "asset_name": "fig1.png"}])
            if "insert into scanner_hits" in s:
                self.inserts.append(params)
            return _FakeCursor()

        def transaction(self):
            return contextlib.nullcontext()

    db = _DB()
    paper = {
        "pmcid": "PMC999999",
        "batch_job_id": "j1",
        "claimed_at": "2026-01-01 00:00:00",
        "predicted_grade": "S",
    }
    worker.finish(db, paper, hits, None)
    assert db.inserts == []


def test_intra_panel_clone_stamp_rejects_flat_vector_schematic_icons():
    """Repeated vector pathway icons / pie charts on pastel/white fills must be rejected."""
    canvas = np.full((340, 520, 3), (235, 240, 245), dtype=np.uint8)
    for ox in (45, 285):
        cv.rectangle(canvas, (ox, 70), (ox + 170, 240), (200, 175, 130), -1)
        cv.rectangle(canvas, (ox, 70), (ox + 170, 240), (40, 40, 40), 2)
        cv.circle(canvas, (ox + 85, 145), 42, (95, 140, 210), -1)
        cv.circle(canvas, (ox + 85, 145), 22, (235, 120, 85), -1)
        cv.line(canvas, (ox + 20, 205), (ox + 150, 205), (30, 30, 30), 2)
        cv.putText(canvas, "CAP1", (ox + 45, 232), cv.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    hits = v13.detect_intra_panel_clone_stamp(canvas, panel_boxes=[(0, 0, 520, 340)], figure_name="fig_vec.png")
    assert hits == []
