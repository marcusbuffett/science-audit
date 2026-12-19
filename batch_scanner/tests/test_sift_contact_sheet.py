"""Unit tests for scripts/sift_contact_sheet.py (offline, synthetic images)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import sift_contact_sheet as scs


def _identity_h(tx: float = 0.0, ty: float = 0.0) -> list[list[float]]:
    return [
        [1.0, 0.0, tx],
        [0.0, 1.0, ty],
        [0.0, 0.0, 1.0],
    ]


def _base_pair(**overrides) -> dict:
    pair = {
        "a": ["5-nihms12345f2.jpg", [40, 40, 160, 140]],
        "b": ["5-nihms12345f2.jpg", [260, 40, 160, 140]],
        "inliers": 42,
        "zncc": 0.88,
        "null": 0.04,
        "matrix": _identity_h(1.5, -1.0),
        "mirror": False,
        "channels": ["lightness", "lightness"],
    }
    pair.update(overrides)
    return pair


def _make_textured_panel(seed: int = 7, w: int = 160, h: int = 140) -> np.ndarray:
    """Create a realistic microscopy-like synthetic RGB patch with smooth blobs."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), 24, dtype=np.uint8)
    for _ in range(35):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        rad = int(rng.integers(5, 18))
        color = (
            int(rng.integers(40, 140)),
            int(rng.integers(90, 230)),
            int(rng.integers(40, 180)),
        )
        cv2.circle(base, (cx, cy), rad, color, -1)
    return cv2.GaussianBlur(base, (5, 5), 1.2)


# ---------------------------------------------------------------------------
# Metadata & geometry pre-filters
# ---------------------------------------------------------------------------


def test_prefilter_accepts_valid_same_figure_cross_panel():
    ok, reason, info = scs.prefilter_pair(_base_pair())
    assert ok is True
    assert reason == "ok"
    assert info["same_figure"] is True
    assert info["inliers"] == 42
    assert info["priority"] > 0


def test_prefilter_prioritizes_cross_figure_over_same_figure():
    ok_same, _, info_same = scs.prefilter_pair(_base_pair())
    ok_cross, _, info_cross = scs.prefilter_pair(
        _base_pair(b=["7-nihms12345f4.jpg", [260, 40, 160, 140]])
    )
    assert ok_same and ok_cross
    assert info_cross["same_figure"] is False
    assert info_cross["priority"] > info_same["priority"]


@pytest.mark.parametrize(
    "overrides,expected_reason",
    [
        ({"inliers": 12}, "low_inliers"),
        ({"zncc": 0.50}, "low_stored_zncc"),
        ({"zncc": 0.72, "null": 0.45}, "high_null_periodic"),
        ({"a": ["1-fig1.jpg", [10, 10, 30, 30]]}, "tiny_box"),
        ({"a": ["1-fig1.jpg", [10, 10, 400, 50]]}, "extreme_aspect_ratio"),
        (
            {
                "a": ["1-fig1.jpg", [50, 50, 160, 140]],
                "b": ["1-fig1.jpg", [70, 60, 160, 140]],
            },
            "self_overlap",
        ),
        (
            {
                "a": ["1-fig1.jpg", [50, 50, 160, 140]],
                "b": ["1-fig1.jpg", [50, 50, 160, 140]],
            },
            "self_overlap",
        ),
        (
            {
                "a": ["1-table_1.jpg", [10, 10, 150, 150]],
                "b": ["2-table_2.jpg", [10, 10, 150, 150]],
            },
            "artifact_filename",
        ),
        (
            {"matrix": [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]]},
            "bad_homography",
        ),
        (
            {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.02, 0.0, 1.0]]},
            "bad_homography",
        ),
        (
            {"matrix": _identity_h(500.0, 500.0)},
            "low_homography_overlap",
        ),
        (
            {
                "a": ["1-fig1.jpg", [40, 40, 160, 140]],
                "b": ["1-fig1.jpg", [220, 40, 160, 140]],
                "channels": ["R", "G"],
                "mirror": False,
                "matrix": _identity_h(0.5, -0.5),
            },
            "channel_merge_grid",
        ),
    ],
)
def test_prefilter_rejects_bad_candidates(overrides, expected_reason):
    ok, reason, _ = scs.prefilter_pair(_base_pair(**overrides))
    assert ok is False
    assert reason == expected_reason


def test_prefilter_rejects_low_hit_score():
    ok, reason, _ = scs.prefilter_pair(_base_pair(), min_score=0.80, hit_score=0.55)
    assert ok is False
    assert reason == "low_hit_score"


def test_select_best_pair_uses_other_examples_fallback():
    ev = _base_pair(inliers=10)  # top-level fails min_inliers=25
    ev["other_examples"] = [
        _base_pair(
            a=["2-fig1.jpg", [20, 20, 180, 160]],
            b=["5-fig4.jpg", [30, 30, 180, 160]],
            inliers=55,
            zncc=0.94,
        )
    ]
    best, reason = scs.select_best_pair(ev, min_inliers=25, min_score=0.70, hit_score=0.95)
    assert reason == "ok"
    assert best is not None
    assert best["asset_a"] == "fig1.jpg"
    assert best["asset_b"] == "fig4.jpg"
    assert best["inliers"] == 55


# ---------------------------------------------------------------------------
# Pixel quality & aligned ZNCC
# ---------------------------------------------------------------------------


def test_check_crop_quality_rejects_flat_and_blank():
    flat = np.full((120, 120, 3), 128, dtype=np.uint8)
    ok, reason = scs.check_crop_quality(flat)
    assert ok is False and reason == "flat_crop"

    blank = np.full((120, 120, 3), 255, dtype=np.uint8)
    blank[0:4, 0:4] = 0
    ok2, reason2 = scs.check_crop_quality(blank)
    assert ok2 is False and reason2 in ("flat_crop", "blank_crop")


def test_check_crop_quality_rejects_text_or_chart_panel():
    canvas = np.full((180, 240, 3), 255, dtype=np.uint8)
    # Draw axis lines + labels simulating a sparse chart/table
    cv2.line(canvas, (30, 150), (220, 150), (0, 0, 0), 2)
    cv2.line(canvas, (30, 20), (30, 150), (0, 0, 0), 2)
    for row_y in (40, 65, 90, 115):
        cv2.putText(canvas, "Ctrl  WT  KO  p<0.01", (40, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    ok, reason = scs.check_crop_quality(canvas)
    assert ok is False
    assert reason in ("text_panel", "chart_or_table_lines", "sparse_line_art")


def test_check_crop_quality_accepts_textured_microscopy():
    panel = _make_textured_panel(seed=11)
    ok, reason = scs.check_crop_quality(panel)
    assert ok is True
    assert reason == "ok"


def test_compute_aligned_zncc_distinguishes_match_vs_nonmatch():
    panel_a = _make_textured_panel(seed=21, w=180, h=150)
    # Shifted copy of panel_a by (+4, -3) px
    M_shift = np.float32([[1, 0, -4], [0, 1, 3]])
    panel_b_match = cv2.warpAffine(panel_a, M_shift, (180, 150))
    # Homography mapping B -> A shifts by (+4, -3)
    H = _identity_h(4.0, -3.0)
    zncc_match, ov_match = scs.compute_aligned_zncc(panel_a, panel_b_match, H, fallback_sift=False)
    assert zncc_match > 0.90
    assert ov_match > 0.70

    panel_b_other = _make_textured_panel(seed=99, w=180, h=150)
    zncc_other, _ = scs.compute_aligned_zncc(panel_a, panel_b_other, _identity_h(), fallback_sift=False)
    assert zncc_other < 0.35


def test_extract_crop_bounds():
    img = _make_textured_panel(seed=5, w=200, h=200)
    assert scs.extract_crop(img, (10, 10, 100, 100)) is not None
    assert scs.extract_crop(img, (10, 10, 192, 192)) is not None  # minor 2px clamp
    assert scs.extract_crop(img, (10, 10, 400, 400)) is None  # wildly out of bounds


# ---------------------------------------------------------------------------
# Contact-sheet composition & manifest schema
# ---------------------------------------------------------------------------


def test_compose_contact_sheet_and_manifest_schema(tmp_path: Path):
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()

    entries = []
    for i in range(12):
        pa = _make_textured_panel(seed=100 + i, w=160, h=130)
        pb = _make_textured_panel(seed=100 + i, w=160, h=130)
        ca = crops_dir / f"hit_{1000 + i}_a.png"
        cb = crops_dir / f"hit_{1000 + i}_b.png"
        cv2.imwrite(str(ca), pa)
        cv2.imwrite(str(cb), pb)
        entries.append(
            {
                "hit_id": 1000 + i,
                "paper_id": f"PMC{7000000 + i}",
                "doi": f"10.1038/s41586-021-{i:05d}-x",
                "journal": "Nature" if i % 2 == 0 else "Nat Commun",
                "year": 2021,
                "citations": 250 - i * 10,
                "score": 0.95,
                "fig_a": f"fig{i + 1}.jpg",
                "fig_b": f"fig{i + 2}.jpg",
                "box_a": [10, 10, 160, 130],
                "box_b": [200, 10, 160, 130],
                "same_figure": False,
                "mirror": (i % 3 == 0),
                "channels": ["lightness", "lightness"],
                "sift_inliers": 30 + i * 3,
                "stored_zncc": 0.89,
                "stored_null_zncc": 0.03,
                "aligned_zncc": 0.92,
                "overlap_frac": 0.85,
                "priority_score": 12.5,
                "crop_a_path": str(ca),
                "crop_b_path": str(cb),
            }
        )

    sheet_path = tmp_path / "sheet_001.png"
    scs.compose_contact_sheet(entries, sheet_path, cols=3, sheet_index=1)
    assert sheet_path.is_file()

    with Image.open(sheet_path) as im:
        expected_w = scs.SHEET_PAD * 2 + 3 * scs.CELL_W + 2 * scs.CELL_GAP
        expected_h = scs.SHEET_PAD * 2 + 4 * scs.CELL_H + 3 * scs.CELL_GAP
        assert im.size == (expected_w, expected_h)
        arr = np.asarray(im)
        assert arr.std() > 20.0  # non-blank rendered content

    # Verify header format
    line1, line2 = scs.format_cell_header(entries[0])
    assert "Hit #1000" in line1
    assert "PMC7000000" in line1
    assert "250c" in line1
    assert "inl=30" in line2
    assert "zncc=0.92" in line2
    assert "fig1 vs fig2" in line2

    # Verify manifest schema
    cells = [
        {
            "sheet_index": 1,
            "sheet_path": str(sheet_path),
            "cell_index": idx,
            "row": idx // 3,
            "col": idx % 3,
            **e,
        }
        for idx, e in enumerate(entries)
    ]
    manifest = scs.build_manifest(
        params={"journal": "prestigious", "min_inliers": 25, "min_score": 0.70, "limit": 12},
        stats={"db_queried": 20, "prefilter_passed": 15, "surviving_pairs": 12, "sheets_written": 1},
        sheets=[{"sheet_index": 1, "sheet_path": str(sheet_path), "num_pairs": 12, "cells": cells}],
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    loaded = json.loads(manifest_path.read_text())

    assert loaded["schema_version"] == 1
    assert len(loaded["sheets"]) == 1
    assert len(loaded["cells"]) == 12
    required_cell_keys = {
        "sheet_path",
        "cell_index",
        "row",
        "col",
        "hit_id",
        "paper_id",
        "doi",
        "journal",
        "citations",
        "crop_a_path",
        "crop_b_path",
        "sift_inliers",
        "aligned_zncc",
    }
    for cell in loaded["cells"]:
        assert required_cell_keys.issubset(cell.keys())


# ---------------------------------------------------------------------------
# V2 upgrades: channel_subset_merge, methods-journal filter, high_yield mode
# ---------------------------------------------------------------------------


def _make_fluorescence_panel(
    channels: tuple[str, ...],
    *,
    seed: int = 17,
    w: int = 160,
    h: int = 140,
    grayscale: bool = False,
    tint_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Create a dark-background (median < 40) synthetic fluorescence BGR crop."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    chan_map = {"B": 0, "G": 1, "R": 2}
    for _ in range(22):
        cx = int(rng.integers(12, w - 12))
        cy = int(rng.integers(12, h - 12))
        rad = int(rng.integers(5, 14))
        intensity = int(rng.integers(110, 235))
        if grayscale:
            color = (intensity, intensity, intensity)
        else:
            bgr = [0, 0, 0]
            for ch in channels:
                idx = chan_map[ch]
                bgr[idx] = min(255, int(round(intensity * tint_scale[idx])))
            color = tuple(bgr)
        cv2.circle(img, (cx, cy), rad, color, -1)
    return cv2.GaussianBlur(img, (5, 5), 1.0)


def _make_brightfield_ihc_panel(seed: int = 33, w: int = 160, h: int = 140) -> np.ndarray:
    """Create a brightfield IHC-like panel (light background > 180, brown/purple tissue)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (225, 228, 232), dtype=np.uint8)
    for _ in range(30):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        rad = int(rng.integers(5, 15))
        color = (int(rng.integers(60, 120)), int(rng.integers(90, 150)), int(rng.integers(130, 190)))
        cv2.circle(img, (cx, cy), rad, color, -1)
    return cv2.GaussianBlur(img, (5, 5), 1.0)


def test_channel_subset_merge_rejects_green_only_vs_green_dapi_merge():
    green_only = _make_fluorescence_panel(("G",), seed=42)
    green_dapi = _make_fluorescence_panel(("G", "B"), seed=42)

    rejected, reason = scs.detect_channel_subset_merge(
        green_only,
        green_dapi,
        same_figure=True,
        rotation=0.5,
        det=1.0,
    )
    assert rejected is True
    assert reason == "channel_subset_merge"


def test_channel_subset_merge_rejects_grayscale_vs_rgb_merge():
    gray_chan = _make_fluorescence_panel((), seed=42, grayscale=True)
    rgb_merge = _make_fluorescence_panel(("R", "G", "B"), seed=42, tint_scale=(0.5, 1.0, 0.8))

    rejected, reason = scs.detect_channel_subset_merge(
        gray_chan,
        rgb_merge,
        same_figure=True,
        rotation=1.0,
        det=1.0,
    )
    assert rejected is True
    assert reason == "channel_subset_merge"


def test_channel_subset_merge_allows_brightfield_ihc():
    ihc_a = _make_brightfield_ihc_panel(seed=51)
    ihc_b = _make_brightfield_ihc_panel(seed=51)

    rejected, reason = scs.detect_channel_subset_merge(
        ihc_a,
        ihc_b,
        same_figure=True,
        rotation=0.0,
        det=1.0,
        box_a=(20, 40, 160, 140),
        box_b=(220, 40, 160, 140),
        fig_height=1000,
    )
    assert rejected is False
    assert reason == "ok"


def test_channel_subset_merge_allows_cross_figure_fluorescence():
    green_only = _make_fluorescence_panel(("G",), seed=42)
    green_dapi = _make_fluorescence_panel(("G", "B"), seed=42)

    rejected, reason = scs.detect_channel_subset_merge(
        green_only,
        green_dapi,
        same_figure=False,
        rotation=0.0,
        det=1.0,
    )
    assert rejected is False
    assert reason == "ok"


def test_channel_subset_merge_allows_rotated_or_mirrored_fluorescence():
    green_only = _make_fluorescence_panel(("G",), seed=42)
    green_dapi = _make_fluorescence_panel(("G", "B"), seed=42)

    rej_rot, reason_rot = scs.detect_channel_subset_merge(
        green_only,
        green_dapi,
        same_figure=True,
        rotation=12.0,
        det=1.0,
    )
    assert rej_rot is False and reason_rot == "ok"

    rej_mir, reason_mir = scs.detect_channel_subset_merge(
        green_only,
        green_dapi,
        same_figure=True,
        rotation=0.0,
        det=-1.0,
    )
    assert rej_mir is False and reason_mir == "ok"


def test_channel_subset_merge_same_row_fluorescence_tint_flag():
    panel_a = _make_fluorescence_panel(("G", "B"), seed=77, tint_scale=(0.3, 1.0, 0.0))
    panel_b = _make_fluorescence_panel(("G", "B"), seed=77, tint_scale=(1.0, 0.4, 0.0))

    rej, reason = scs.detect_channel_subset_merge(
        panel_a,
        panel_b,
        same_figure=True,
        rotation=0.5,
        det=1.0,
        box_a=(40, 100, 160, 140),
        box_b=(240, 108, 160, 140),
        fig_height=1000,
        allow_same_row_fluorescence=False,
    )
    assert rej is True
    assert reason == "same_row_fluorescence"

    rej_allowed, reason_allowed = scs.detect_channel_subset_merge(
        panel_a,
        panel_b,
        same_figure=True,
        rotation=0.5,
        det=1.0,
        box_a=(40, 100, 160, 140),
        box_b=(240, 108, 160, 140),
        fig_height=1000,
        allow_same_row_fluorescence=True,
    )
    assert rej_allowed is False and reason_allowed == "ok"

    # Exact same-row copy-paste with identical channel ratios should NOT be rejected
    rej_copy, reason_copy = scs.detect_channel_subset_merge(
        panel_a,
        panel_a.copy(),
        same_figure=True,
        rotation=0.0,
        det=1.0,
        box_a=(40, 100, 160, 140),
        box_b=(240, 102, 160, 140),
        fig_height=1000,
        allow_same_row_fluorescence=False,
    )
    assert rej_copy is False and reason_copy == "ok"


@pytest.mark.parametrize(
    "journal,expected",
    [
        ("Nature Methods", True),
        ("Nat Methods", True),
        ("Nature Protocols", True),
        ("Nat Protoc.", True),
        ("Nature Biomedical Engineering", True),
        ("Nat Biomed Eng", True),
        ("BMC Bioinformatics", True),
        ("Bioinformatics", True),
        ("Nature", False),
        ("Nat Commun", False),
        ("Cell", False),
        ("Cancer Research", False),
    ],
)
def test_is_methods_journal_filtering(journal: str, expected: bool):
    assert scs.is_methods_journal(journal) is expected


def test_query_candidates_methods_exclusion_sql():
    captured: list[tuple[str, tuple]] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            captured.append((sql, params))

        def fetchall(self):
            return []

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

    scs.query_candidates(_FakeConn(), journal="prestigious", include_methods=False)
    sql_excl, params_excl = captured[-1]
    assert "NOT IN" in sql_excl
    assert "nature methods" in params_excl
    assert "nat methods" in params_excl
    assert "bioinformatics" in params_excl

    scs.query_candidates(_FakeConn(), journal="prestigious", include_methods=True)
    sql_incl, params_incl = captured[-1]
    assert "NOT IN" not in sql_incl
    assert "nature methods" not in params_incl


def test_high_yield_mode_prioritizes_transformed_and_cli_defaults():
    args = scs.parse_args([])
    assert args.mode == "high_yield"
    assert args.include_methods is False
    assert args.allow_same_row_fluorescence is False

    # Same-figure untransformed vs rotated (>5 deg)
    ok_base, _, info_base = scs.prefilter_pair(_base_pair(), mode="high_yield")
    theta = np.deg2rad(15.0)
    rot_h = [
        [float(np.cos(theta)), float(-np.sin(theta)), 10.0],
        [float(np.sin(theta)), float(np.cos(theta)), 10.0],
        [0.0, 0.0, 1.0],
    ]
    ok_rot, _, info_rot = scs.prefilter_pair(_base_pair(matrix=rot_h), mode="high_yield")
    assert ok_base and ok_rot
    assert info_rot["is_transformed"] is True
    assert info_rot["priority"] > info_base["priority"]


# ---------------------------------------------------------------------------
# V3 upgrades: split_panel_merge, same_grid_fluorescence, zoom_inset, 5-tier rank
# ---------------------------------------------------------------------------


def test_v3_split_panel_merge_rejects_horizontal_and_vertical_double_boxes():
    dapi = _make_fluorescence_panel(("B",), seed=101, w=160, h=140)
    gfp = _make_fluorescence_panel(("G",), seed=101, w=160, h=140)
    merge = _make_fluorescence_panel(("B", "G"), seed=101, w=160, h=140)

    # Horizontal 2-subpanel double box [DAPI | GFP] (320x140) vs single [Merge] (160x140)
    double_h = np.concatenate([dapi, gfp], axis=1)
    rej_h, reason_h = scs.detect_channel_subset_merge(
        double_h,
        merge,
        same_figure=True,
        rotation=0.8,
        det=1.0,
        box_a=(20, 40, 320, 140),
        box_b=(360, 40, 160, 140),
        fig_width=800,
        fig_height=600,
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_h is True
    assert reason_h == "split_panel_merge"

    # Vertical stacked 2-subpanel double box [GFP / DAPI] (160x280) vs single [GFP] (160x140)
    double_v = np.concatenate([gfp, dapi], axis=0)
    rej_v, reason_v = scs.detect_channel_subset_merge(
        double_v,
        gfp,
        same_figure=True,
        rotation=1.2,
        det=1.0,
        box_a=(20, 40, 160, 280),
        box_b=(200, 40, 160, 140),
        fig_width=800,
        fig_height=600,
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_v is True
    assert reason_v == "split_panel_merge"

    # Opt-out via --allow-same-row-fluorescence allows it (when not a channel subset of whole box)
    rej_opt, reason_opt = scs.detect_channel_subset_merge(
        double_h,
        merge,
        same_figure=True,
        rotation=0.8,
        det=1.0,
        box_a=(20, 40, 320, 140),
        box_b=(360, 40, 160, 140),
        fig_width=800,
        fig_height=600,
        mode="high_yield",
        allow_same_row_fluorescence=True,
    )
    assert rej_opt is False and reason_opt == "ok"


def test_v3_same_grid_fluorescence_rejects_same_row_and_same_col_empty_channel_merge():
    # Single-channel GFP panel vs Merge panel where other channel is dark/empty (both look green-only)
    gfp = _make_fluorescence_panel(("G",), seed=202, w=160, h=140)
    empty_merge = gfp.copy()

    # Same row, exact framing (shift ~ 1.5 px -> shift_frac ~ 0.01 < 0.08)
    rej_row, reason_row = scs.detect_channel_subset_merge(
        gfp,
        empty_merge,
        same_figure=True,
        rotation=0.4,
        det=1.0,
        box_a=(40, 40, 160, 140),
        box_b=(220, 42, 160, 140),
        fig_width=800,
        fig_height=600,
        scale_x=1.0,
        scale_y=1.0,
        matrix=_identity_h(1.5, -1.0),
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_row is True
    assert reason_row == "same_grid_fluorescence"

    # Same column (stacked vertically), exact framing
    rej_col, reason_col = scs.detect_channel_subset_merge(
        gfp,
        empty_merge,
        same_figure=True,
        rotation=0.2,
        det=1.0,
        box_a=(40, 40, 160, 140),
        box_b=(42, 200, 160, 140),
        fig_width=800,
        fig_height=600,
        scale_x=1.01,
        scale_y=0.99,
        matrix=_identity_h(-2.0, 1.0),
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_col is True
    assert reason_col == "same_grid_fluorescence"

    # Opt-out via allow_same_row_fluorescence=True
    rej_allow, reason_allow = scs.detect_channel_subset_merge(
        gfp,
        empty_merge,
        same_figure=True,
        rotation=0.2,
        det=1.0,
        box_a=(40, 40, 160, 140),
        box_b=(42, 200, 160, 140),
        fig_width=800,
        fig_height=600,
        scale_x=1.0,
        scale_y=1.0,
        matrix=_identity_h(-2.0, 1.0),
        mode="high_yield",
        allow_same_row_fluorescence=True,
    )
    assert rej_allow is False and reason_allow == "ok"


def test_v3_positive_control_shifted_fluorescence_9443_and_9441_must_survive():
    # #9443-like: WNV vs YFV fluorescence composite shifted (-48, +104 px) on 300x300 panels
    fluo_a = _make_fluorescence_panel(("G", "B"), seed=303, w=300, h=300)
    fluo_b = _make_fluorescence_panel(("G", "B"), seed=303, w=300, h=300)
    rej_9443, reason_9443 = scs.detect_channel_subset_merge(
        fluo_a,
        fluo_b,
        same_figure=True,
        rotation=0.5,
        det=1.0,
        box_a=(40, 40, 300, 300),
        box_b=(380, 40, 300, 300),
        fig_width=1000,
        fig_height=800,
        scale_x=1.0,
        scale_y=1.0,
        matrix=_identity_h(-48.0, 104.0),
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_9443 is False and reason_9443 == "ok"

    # #9441-like: Control/Control vs Prazosin/NICD confocal vasculature shifted (-332, -11 px) in same row
    vasc_a = _make_fluorescence_panel(("G", "R"), seed=404, w=500, h=400, tint_scale=(0.0, 1.0, 0.4))
    vasc_b = _make_fluorescence_panel(("G", "R"), seed=404, w=500, h=400, tint_scale=(0.0, 0.8, 0.6))
    rej_9441, reason_9441 = scs.detect_channel_subset_merge(
        vasc_a,
        vasc_b,
        same_figure=True,
        rotation=0.3,
        det=1.0,
        box_a=(20, 50, 500, 400),
        box_b=(540, 50, 500, 400),
        fig_width=1200,
        fig_height=900,
        scale_x=1.0,
        scale_y=1.0,
        matrix=_identity_h(-332.0, -11.0),
        mode="high_yield",
        allow_same_row_fluorescence=False,
    )
    assert rej_9441 is False and reason_9441 == "ok"


def test_v3_positive_control_zoomed_ihc_9451_and_rotated_brightfield_9432_must_survive():
    # #9451-like: 1.35x zoom IHC with ~83.7% overlap (MUST NOT be rejected as zoom_inset)
    ihc_pair = _base_pair(
        a=["1-fig3.jpg", [40, 40, 220, 220]],
        b=["1-fig3.jpg", [290, 40, 220, 220]],
        matrix=[
            [1.35, 0.0, -25.0],
            [0.0, 1.35, -25.0],
            [0.0, 0.0, 1.0],
        ],
    )
    ok_9451, reason_9451, _ = scs.prefilter_pair(ihc_pair, mode="high_yield")
    assert ok_9451 is True and reason_9451 == "ok"

    rej_zoom_9451, z_reason_9451 = scs.detect_zoom_inset(
        same_figure=True,
        rotation=0.2,
        det=1.35 * 1.35,
        mirror=False,
        scale=1.35,
        overlap_frac=0.837,
        box_a=(40, 40, 220, 220),
        box_b=(290, 40, 220, 220),
        mode="high_yield",
    )
    assert rej_zoom_9451 is False and z_reason_9451 == "ok"

    # #9432-like: rotated/mirrored brightfield MUST survive both prefilter and fluorescence checks
    theta = np.deg2rad(18.0)
    rot_h = [
        [float(np.cos(theta)), float(-np.sin(theta)), 12.0],
        [float(np.sin(theta)), float(np.cos(theta)), 8.0],
        [0.0, 0.0, 1.0],
    ]
    bf_pair = _base_pair(matrix=rot_h)
    ok_9432, reason_9432, info_9432 = scs.prefilter_pair(bf_pair, mode="high_yield")
    assert ok_9432 is True and reason_9432 == "ok"
    assert info_9432["rotated_or_mirrored"] is True

    bf_a = _make_brightfield_ihc_panel(seed=505)
    bf_b = _make_brightfield_ihc_panel(seed=505)
    rej_bf, bf_reason = scs.detect_channel_subset_merge(
        bf_a,
        bf_b,
        same_figure=True,
        rotation=18.0,
        det=1.0,
        box_a=(40, 40, 160, 140),
        box_b=(240, 40, 160, 140),
        matrix=rot_h,
        mode="high_yield",
    )
    assert rej_bf is False and bf_reason == "ok"


def test_v3_zoom_inset_rejects_disclosed_2_5x_inset_and_respects_flag():
    # Direct helper check: 2.5x zoom, overlap_frac=0.22, unrotated, same figure, adjacent row
    rej, reason = scs.detect_zoom_inset(
        same_figure=True,
        rotation=0.5,
        det=6.25,
        mirror=False,
        scale=2.5,
        overlap_frac=0.22,
        box_a=(40, 40, 200, 200),
        box_b=(260, 40, 200, 200),
        mode="high_yield",
        allow_zoom_insets=False,
    )
    assert rej is True and reason == "zoom_inset"

    # End-to-end prefilter_pair check (both scale=0.4 and scale=2.5 directions)
    zoom_pair_shrink = _base_pair(
        a=["1-fig2.jpg", [40, 40, 240, 240]],
        b=["1-fig2.jpg", [300, 40, 240, 240]],
        matrix=[
            [0.40, 0.0, 70.0],
            [0.0, 0.40, 70.0],
            [0.0, 0.0, 1.0],
        ],
    )
    ok_s, reason_s, _ = scs.prefilter_pair(zoom_pair_shrink, mode="high_yield", allow_zoom_insets=False)
    assert ok_s is False and reason_s == "zoom_inset"

    zoom_pair_expand = _base_pair(
        a=["1-fig2.jpg", [40, 40, 240, 240]],
        b=["1-fig2.jpg", [40, 300, 240, 240]],
        matrix=[
            [2.50, 0.0, -175.0],
            [0.0, 2.50, -175.0],
            [0.0, 0.0, 1.0],
        ],
    )
    ok_e, reason_e, _ = scs.prefilter_pair(zoom_pair_expand, mode="high_yield", allow_zoom_insets=False)
    assert ok_e is False and reason_e == "zoom_inset"

    # Opt-out via allow_zoom_insets=True
    ok_allow, reason_allow, _ = scs.prefilter_pair(zoom_pair_shrink, mode="high_yield", allow_zoom_insets=True)
    assert ok_allow is True and reason_allow == "ok"

    # CLI flag default & opt-out
    assert scs.parse_args([]).allow_zoom_insets is False
    assert scs.parse_args(["--allow-zoom-insets"]).allow_zoom_insets is True


def test_v3_high_yield_5_tier_priority_order():
    t1 = scs.high_yield_rank_tier(same_figure=False, rotated_or_mirrored=True, is_non_dark=False)
    t2 = scs.high_yield_rank_tier(same_figure=False, rotated_or_mirrored=False, is_non_dark=False)
    t3 = scs.high_yield_rank_tier(same_figure=True, rotated_or_mirrored=True, is_non_dark=False)
    t4 = scs.high_yield_rank_tier(same_figure=True, rotated_or_mirrored=False, is_non_dark=True)
    t5 = scs.high_yield_rank_tier(same_figure=True, rotated_or_mirrored=False, is_non_dark=False)
    assert (t1, t2, t3, t4, t5) == (5, 4, 3, 2, 1)
    assert t1 > t2 > t3 > t4 > t5


# ---------------------------------------------------------------------------
# V3.1 filter polish
# ---------------------------------------------------------------------------


def _cross_pair(name_a: str, name_b: str, **overrides) -> dict:
    return _base_pair(
        a=[name_a, [40, 40, 160, 140]], b=[name_b, [260, 40, 160, 140]], **overrides
    )


@pytest.mark.parametrize(
    "name_a,name_b",
    [
        ("0-ABC_A_12345_F0001_OC.jpg", "1-ABC_A_12345_F0001_PB.jpg"),
        ("ABC_A_12345_F0001_oc.jpg", "ABC_A_12345_F0001_PB.jpg"),
        ("ABC_A_12345_F0001.jpg", "ABC_A_12345_F0001.png"),
    ],
)
def test_v31_tf_color_print_duplicates_rejected(name_a, name_b):
    ok, reason, _ = scs.prefilter_pair(_cross_pair(name_a, name_b))
    assert (ok, reason) == (False, "tf_color_print_duplicate")


def test_v31_tf_different_figures_preserved():
    ok, reason, _ = scs.prefilter_pair(
        _cross_pair("ABC_A_12345_F0001_OC.jpg", "ABC_A_12345_F0002_OC.jpg")
    )
    assert (ok, reason) == (True, "ok")
    ok, _, _ = scs.prefilter_pair(
        _cross_pair("ABC_A_12345_F0001_OC.jpg", "ABC_A_12345_F0002_PB.jpg")
    )
    assert ok is True


@pytest.mark.parametrize(
    "name",
    ["elife-12345-sa2-fig1.jpg", "elife-12345-resp-fig1.jpg", "elife-12345-Author-Response-fig3.jpg",
     "elife-12345-decision-letter-fig1.jpg"],
)
def test_v31_elife_author_response_rejected(name):
    for pair in (
        _cross_pair("elife-12345-fig1.jpg", name),
        _cross_pair(name, "elife-12345-fig2.jpg"),
    ):
        ok, reason, _ = scs.prefilter_pair(pair)
        assert (ok, reason) == (False, "elife_author_response")


def test_v31_elife_normal_and_supplement_figures_preserved():
    ok, reason, _ = scs.prefilter_pair(
        _cross_pair("elife-12345-fig1.jpg", "elife-12345-fig1-figsupp1.jpg")
    )
    assert (ok, reason) == (True, "ok")


def _lin_h(a, b, c, d, tx=0.0, ty=0.0):
    return [[a, b, tx], [c, d, ty], [0.0, 0.0, 1.0]]


def test_v31_hic_transpose_diagonal_self_match_rejected():
    # box_b is the transpose of box_a across the main diagonal of one square matrix
    pair = _base_pair(
        a=["5-hic.jpg", [200, 40, 100, 100]],
        b=["5-hic.jpg", [40, 200, 100, 100]],
        matrix=_lin_h(0, 1, 1, 0),
        mirror=True,
    )
    assert scs.prefilter_pair(pair)[:2] == (False, "diagonal_mirror_self_match")
    # anti-diagonal reflection: (x, y) -> (c - y, c - x), c = 500
    pair = _base_pair(
        a=["5-hic.jpg", [500 - 140 - 100, 500 - 40 - 100, 100, 100]],
        b=["5-hic.jpg", [40, 140, 100, 100]],
        matrix=_lin_h(0, -1, -1, 0, tx=100, ty=100),
        mirror=True,
    )
    assert scs.prefilter_pair(pair)[:2] == (False, "diagonal_mirror_self_match")
    # not applied outside high_yield mode
    pair = _base_pair(
        a=["5-hic.jpg", [200, 40, 100, 100]],
        b=["5-hic.jpg", [40, 200, 100, 100]],
        matrix=_lin_h(0, 1, 1, 0),
    )
    assert scs.prefilter_pair(pair, mode="strict")[0] is True


@pytest.mark.parametrize(
    "name,matrix,mirror",
    [
        ("flip_x", _lin_h(-1, 0, 0, 1, tx=160), True),
        ("flip_y", _lin_h(1, 0, 0, -1, ty=140), True),
        ("rot180", _lin_h(-1, 0, 0, -1, tx=160, ty=140), False),
        ("rot90", _lin_h(0, -1, 1, 0, tx=140), False),
        ("rot90_ccw", _lin_h(0, 1, -1, 0, ty=160), False),
    ],
)
def test_v31_genuine_mirrors_and_rotations_not_diagonal_rejected(name, matrix, mirror):
    # Same-figure side-by-side panels, plus the transposed-box layout as worst case
    for box_a, box_b in (
        ([40, 40, 140, 140], [260, 40, 140, 140]),
        ([200, 40, 100, 100], [40, 200, 100, 100]),
    ):
        pair = _base_pair(
            a=["5-fig.jpg", box_a], b=["5-fig.jpg", box_b], matrix=matrix, mirror=mirror
        )
        _, reason, _ = scs.prefilter_pair(pair)
        assert reason != "diagonal_mirror_self_match", name


def test_v31_transpose_in_different_figures_not_rejected():
    pair = _base_pair(
        a=["5-hic.jpg", [200, 40, 100, 100]],
        b=["7-other.jpg", [40, 200, 100, 100]],
        matrix=_lin_h(0, 1, 1, 0),
    )
    assert scs.prefilter_pair(pair)[0] is True


def _install_fake_assets(monkeypatch, files: dict[str, Path]):
    monkeypatch.setattr(scs, "make_http_session", lambda: object())
    monkeypatch.setattr(scs, "fetch_paper_assets", lambda *a, **k: dict(files))


def _process_item(tmp_path: Path, asset_a: str, asset_b: str):
    _, _, info = scs.prefilter_pair(_cross_pair(asset_a, asset_b))
    item = {"pair": info, "paper_id": "P1", "hit_id": 1}
    return scs.process_candidate(
        item, crops_dir=tmp_path / "crops", cache_dir=tmp_path / "cache", min_zncc=0.45
    )


def test_v31_identical_sha256_cross_file_rejected(tmp_path: Path):
    img = np.concatenate([_make_textured_panel(3, 480, 240)] * 1)
    pa, pb = tmp_path / "a.jpg", tmp_path / "b.jpg"
    cv2.imwrite(str(pa), img)
    pb.write_bytes(pa.read_bytes())

    mp = pytest.MonkeyPatch()
    try:
        _install_fake_assets(mp, {"fig1.jpg": pa, "fig7.jpg": pb})
        res, reason = _process_item(tmp_path, "5-fig1.jpg", "7-fig7.jpg")
        assert res is None and reason == "identical_file_bytes"
        # same content, different bytes (re-encoded) is NOT a byte duplicate
        cv2.imwrite(str(pb), img, [cv2.IMWRITE_JPEG_QUALITY, 60])
        _, reason = _process_item(tmp_path, "5-fig1.jpg", "7-fig7.jpg")
        assert reason != "identical_file_bytes"
    finally:
        mp.undo()


def test_v31_scale_normalized_zncc_rescues_cross_resolution_duplicate():
    rng = np.random.default_rng(0)
    # Native high-res figure (blobs + fine grain); the low-res copy is its area-downsample.
    base = cv2.resize(_make_textured_panel(seed=5, w=100, h=90), (250, 225), interpolation=cv2.INTER_CUBIC)
    noisy = np.clip(base.astype(np.int16) + rng.normal(0, 110, base.shape), 0, 255).astype(np.uint8)
    low = cv2.resize(noisy, (100, 90), interpolation=cv2.INTER_AREA)
    H = np.array([[2.5, 0, 0], [0, 2.5, 0], [0, 0, 1.0]])  # low (B) -> high (A)
    raw, _ = scs._overlap_zncc_homography(noisy, low, H)
    fixed, ov = scs.compute_overlap_zncc_homography(noisy, low, H)
    assert fixed > raw + 0.1
    assert fixed >= 0.75 and raw < 0.70
    assert ov > 0.5
    # reversed direction (B is the high-res crop) is symmetric
    fixed_rev, _ = scs.compute_overlap_zncc_homography(low, noisy, np.linalg.inv(H))
    assert fixed_rev >= 0.45

    # mismatched random content is still rejected
    other = _make_textured_panel(seed=77, w=100, h=90)
    z_other, _ = scs.compute_overlap_zncc_homography(noisy, other, H)
    assert z_other < 0.45
    rnd = rng.integers(0, 255, noisy.shape, dtype=np.uint8)
    z_noise, _ = scs.compute_overlap_zncc_homography(rnd, low, H)
    assert z_noise < 0.45


def test_v31_scale_normalization_inactive_for_similar_scale():
    a = _make_textured_panel(seed=21, w=180, h=150)
    H = np.array(_identity_h(4.0, -3.0))
    assert scs.compute_overlap_zncc_homography(a, a, H) == scs._overlap_zncc_homography(a, a, H)


# ---------------------------------------------------------------------------
# V3.2
# ---------------------------------------------------------------------------


def _hcat_gutter(left, right, gut=(255, 255, 255), gw=4):
    g = np.full((left.shape[0], gw, 3), gut, dtype=np.uint8)
    return np.concatenate([left, g, right], axis=1)


def _vcat_gutter(top, bot, gut=(255, 255, 255), gw=4):
    g = np.full((gw, top.shape[1], 3), gut, dtype=np.uint8)
    return np.concatenate([top, g, bot], axis=0)


def _two_up(c1, c2, **kw):
    return _hcat_gutter(
        _make_fluorescence_panel(c1, seed=5, w=100, h=100),
        _make_fluorescence_panel(c2, seed=6, w=100, h=100),
        **kw,
    )


def _split_kwargs(**over):
    kw = dict(same_figure=True, rotation=0.0, det=1.0, shift_frac=0.0)
    kw.update(over)
    return kw


def test_v32_find_gutters_white_black_and_zone_rules():
    img = _two_up(("G",), ("R",))
    g = scs._find_gutters(img)
    assert len(g["v"]) == 1 and not g["h"]
    assert g["v"][0][1] - g["v"][0][0] >= 2
    blk = _two_up(("G",), ("R",), gut=(0, 0, 0), gw=3)
    assert len(scs._find_gutters(blk)["v"]) == 1
    # 1px line too thin; band outside the middle zone is ignored; all-black background is no gutter
    assert not scs._find_gutters(_two_up(("G",), ("R",), gw=1))["v"]
    left = _make_fluorescence_panel(("G",), seed=5, w=30, h=100)
    right = _make_fluorescence_panel(("R",), seed=6, w=170, h=100)
    assert not scs._find_gutters(_hcat_gutter(left, right))["v"]
    assert not scs._find_gutters(np.zeros((120, 120, 3), np.uint8))["v"]
    # 2x2 grid
    grid = _vcat_gutter(_two_up(("G",), ("R",)), _two_up(("B",), ("G",)))
    gg = scs._find_gutters(grid)
    assert len(gg["v"]) == 1 and len(gg["h"]) == 1
    assert len(scs._split_by_gutters(grid, gg)) == 4


@pytest.mark.parametrize("gut", [(255, 255, 255), (0, 0, 0)])
def test_v32_compound_subpanel_split_rejects_2up_channel_split(gut):
    a = _two_up(("G",), ("R",), gut=gut)
    b = _two_up(("R",), ("G",), gut=gut)
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs()) == (True, "compound_subpanel_split")


def test_v32_compound_subpanel_split_rejects_2x2_grid():
    a = _vcat_gutter(_two_up(("G",), ("R",)), _two_up(("B",), ("G",)))
    b = _vcat_gutter(_two_up(("G",), ("R",)), _two_up(("B",), ("R",)))  # one cell differs
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs())[0] is True


def test_v32_compound_subpanel_split_preserves_genuine_duplicates():
    a = _two_up(("G",), ("R",))
    b = _two_up(("R",), ("G",))
    # genuine cross-condition shifted FOV
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs(shift_frac=0.3))[0] is False
    # rotated
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs(rotation=12.0))[0] is False
    # det != 1 (rescaled), different figures, mode all, escape flag
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs(det=0.4))[0] is False
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs(same_figure=False))[0] is False
    assert scs.split_compound_subpanel_merge(a, b, **_split_kwargs(), mode="all")[0] is False
    assert scs.split_compound_subpanel_merge(
        a, b, **_split_kwargs(), allow_same_row_fluorescence=True
    )[0] is False
    # same channels in matching sub-panels: not a channel split
    assert scs.split_compound_subpanel_merge(a, a.copy(), **_split_kwargs())[0] is False
    # no gutters (single panels), brightfield, mismatched grids
    p = _make_fluorescence_panel(("G",), seed=5)
    q = _make_fluorescence_panel(("R",), seed=5)
    assert scs.split_compound_subpanel_merge(p, q, **_split_kwargs())[0] is False
    bf = _hcat_gutter(_make_brightfield_ihc_panel(1, 100, 100), _make_brightfield_ihc_panel(2, 100, 100))
    assert scs.split_compound_subpanel_merge(bf, bf.copy(), **_split_kwargs())[0] is False
    assert scs.split_compound_subpanel_merge(a, _vcat_gutter(p, q), **_split_kwargs())[0] is False


def _roi_pair(*, draw=True, color=(0, 255, 255), dashed=False, ratio=2.5, box=(60, 50, 140, 110), bright=False):
    low = _make_brightfield_ihc_panel(seed=3, w=240, h=180) if bright else _make_textured_panel(seed=3, w=240, h=180)
    x0, y0, x1, y1 = box
    region = low[y0:y1, x0:x1]
    high = cv2.resize(region, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_CUBIC)
    if draw:
        if dashed:
            for x in range(x0, x1, 8):
                cv2.line(low, (x, y0), (min(x + 4, x1), y0), color, 2)
                cv2.line(low, (x, y1), (min(x + 4, x1), y1), color, 2)
            for y in range(y0, y1, 8):
                cv2.line(low, (x0, y), (x0, min(y + 4, y1)), color, 2)
                cv2.line(low, (x1, y), (x1, min(y + 4, y1)), color, 2)
        else:
            cv2.rectangle(low, (x0, y0), (x1, y1), color, 2)
    # x_a = ratio * (x_b - x0): crop_b (low) -> crop_a (high)
    H = np.array([[ratio, 0, -ratio * x0], [0, ratio, -ratio * y0], [0, 0, 1.0]])
    return high, low, H


@pytest.mark.parametrize(
    "color,dashed",
    [((0, 255, 255), False), ((255, 255, 255), False), ((0, 0, 255), False), ((0, 0, 0), False), ((0, 255, 255), True)],
)
def test_v32_zoom_inset_roi_box_rejects_drawn_rectangle(color, dashed):
    high, low, H = _roi_pair(color=color, dashed=dashed, bright=(color == (0, 0, 0)))
    assert scs.detect_zoom_inset_roi_box(high, low, H, same_figure=True) == (True, "zoom_inset_roi_box")
    # symmetric orientation: crop_a is the low-mag panel
    assert scs.detect_zoom_inset_roi_box(low, high, np.linalg.inv(H), same_figure=True)[0] is True


def test_v32_zoom_inset_roi_box_preserves_unboxed_and_out_of_scope():
    high, low, H = _roi_pair(draw=False)
    assert scs.detect_zoom_inset_roi_box(high, low, H, same_figure=True)[0] is False
    # #9451-like unboxed 1.35x cross-condition overlap
    h135, l135, H135 = _roi_pair(draw=False, ratio=1.35)
    assert scs.detect_zoom_inset_roi_box(h135, l135, H135, same_figure=True)[0] is False
    # boxed but outside the handled scale range / flags / figure
    hb, lb, Hb = _roi_pair()
    h12, l12, H12 = _roi_pair(ratio=1.2)
    assert scs.detect_zoom_inset_roi_box(h12, l12, H12, same_figure=True)[0] is False
    assert scs.detect_zoom_inset_roi_box(hb, lb, Hb, same_figure=True, allow_zoom_insets=True)[0] is False
    assert scs.detect_zoom_inset_roi_box(hb, lb, Hb, same_figure=True, mode="all")[0] is False
    assert scs.detect_zoom_inset_roi_box(hb, lb, Hb, same_figure=False)[0] is False
    # rectangle drawn somewhere other than the matched region
    other = lb.copy()
    other[:] = _make_textured_panel(seed=3, w=240, h=180)
    cv2.rectangle(other, (150, 20), (220, 70), (0, 255, 255), 2)
    assert scs.detect_zoom_inset_roi_box(hb, other, Hb, same_figure=True)[0] is False
    # box whose projection touches the low-mag crop border cannot show a stroke
    he, le, He = _roi_pair(draw=False, box=(0, 0, 100, 80))
    assert scs.detect_zoom_inset_roi_box(he, le, He, same_figure=True)[0] is False


def _dark_glow(seed, w=160, h=140):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    glow = 30.0 * np.exp(-(((xx - w / 2) / (0.6 * w)) ** 2 + ((yy - h / 2) / (0.6 * h)) ** 2))
    img = glow[..., None] + rng.normal(0, 2.0, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_v32_highpass_null_fails_dark_background_glow_inflation():
    a, b = _dark_glow(1), _dark_glow(2)
    H = np.eye(3)
    # plain ZNCC is inflated by the shared vignette...
    plain, _ = scs._overlap_zncc_homography(a, b, H)
    assert plain > 0.6
    hp, null = scs.compute_highpass_zncc_with_null(a, b, H)
    assert hp - null < 0.20
    assert scs.detect_dark_bg_null_fail(a, b, hp, null) == (True, "dark_bg_null_fail")


def test_v32_highpass_null_preserves_true_dark_overlap_and_trims_frame():
    a = _make_fluorescence_panel(("G",), seed=41, w=180, h=150)
    b = cv2.warpAffine(a, np.float32([[1, 0, -4], [0, 1, 3]]), (180, 150))
    H = np.array(_identity_h(4.0, -3.0))
    hp, null = scs.compute_highpass_zncc_with_null(a, b, H)
    assert hp > 0.8 and hp - null >= 0.20
    assert scs.detect_dark_bg_null_fail(a, b, hp, null) == (False, "ok")
    # zero-offset frame artifact (#9654-like): identical bright border on unrelated content
    c, d = _make_fluorescence_panel(("G",), seed=1, w=180, h=150), _make_fluorescence_panel(("G",), seed=2, w=180, h=150)
    for im in (c, d):
        cv2.rectangle(im, (0, 0), (179, 149), (255, 255, 255), 3)
    hp_f, null_f = scs.compute_highpass_zncc_with_null(c, d, np.eye(3))
    assert hp_f < 0.3
    # tiny overlap -> not scorable, never rejected
    assert all(math.isnan(v) for v in scs.compute_highpass_zncc_with_null(a, b, np.array(_identity_h(500.0, 0.0))))
    assert scs.detect_dark_bg_null_fail(a, b, float("nan"), float("nan"))[0] is False


def test_v32_null_fail_not_applied_to_bright_pairs():
    a = _make_brightfield_ihc_panel(5, 160, 140)
    assert scs.detect_dark_bg_null_fail(a, a, 0.30, 0.25) == (False, "ok")


def test_v32_text_scalebar_mask_targets_border_text_only():
    img = np.full((140, 160, 3), 20, np.uint8)
    cv2.putText(img, "Erk1/2", (4, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.rectangle(img, (120, 128), (152, 131), (255, 255, 255), -1)  # scale bar
    cv2.circle(img, (80, 70), 20, (255, 255, 255), -1)  # central bright cell: kept
    m = scs._text_scalebar_mask(img)
    assert m[128:136, 4:45].any() and m[128:132, 125:150].all()
    assert not m[60:80, 70:90].any()


def test_v32_text_only_match_fails_and_scale_bar_does_not_hurt_real_overlap():
    rng = np.random.default_rng(0)

    def labelled(seed):
        base = np.clip(20 + rng.normal(0, 4, (140, 160)) , 0, 255).astype(np.uint8)
        im = cv2.merge([base] * 3)
        cv2.putText(im, "Tac+rKlotho", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.rectangle(im, (100, 124), (150, 130), (255, 255, 255), -1)
        return im

    a, b = labelled(1), labelled(2)
    H = np.eye(3)
    orig = scs._text_scalebar_mask
    try:
        scs._text_scalebar_mask = lambda c: np.zeros(c.shape[:2], bool)
        unmasked, _ = scs.compute_aligned_zncc(a, b, H, fallback_sift=False)
    finally:
        scs._text_scalebar_mask = orig
    masked, _ = scs.compute_aligned_zncc(a, b, H, fallback_sift=False)
    assert unmasked > 0.45 > masked
    # SIFT fallback also ignores text keypoints
    assert scs.compute_aligned_zncc(a, b, H)[0] < 0.45

    # real overlap that happens to carry a scale bar still aligns strongly
    t1 = _make_textured_panel(seed=12, w=180, h=150)
    t2 = cv2.warpAffine(t1, np.float32([[1, 0, -3], [0, 1, 2]]), (180, 150))
    for im in (t1, t2):
        cv2.rectangle(im, (140, 136), (172, 140), (255, 255, 255), -1)
    z, _ = scs.compute_aligned_zncc(t1, t2, np.array(_identity_h(3.0, -2.0)), fallback_sift=False)
    assert z > 0.9


def test_v32_filter_matching_notices_related_article_doi_guard():
    notices = [
        {"type": "corrected-article", "doi": "10.1000/TARGET"},
        {"type": "retracted-article", "pmcid": "PMC123"},
        {"type": "retraction-forward", "doi": "10.1000/target"},  # forward link: never a notice of this paper
        {"type": "corrected-article", "doi": "10.9999/other"},  # other paper
        {"type": "retracted-article", "pmcid": "PMC999"},
        {"type": "commentary", "doi": "10.1000/target"},
        {"type": "corrected-article"},
    ]
    got = scs.filter_matching_notices("https://doi.org/10.1000/target", "PMC123", notices)
    assert got == notices[:2]
    assert scs.filter_matching_notices("10.1000/target", None, notices) == [notices[0]]
    assert scs.filter_matching_notices(None, None, notices) == []
    assert scs.filter_matching_notices("10.1/x", "PMC1", []) == []


def test_v32_is_paper_already_corrected():
    assert scs.is_paper_already_corrected({"has_correction": True}) is True
    assert scs.is_paper_already_corrected({"doi": "10.1/x"}) is False
    xml = (
        '<article xmlns:xlink="http://www.w3.org/1999/xlink"><front>'
        '<related-article related-article-type="corrected-article" ext-link-type="doi" xlink:href="10.1/x"/>'
        "</front></article>"
    )
    assert scs.is_paper_already_corrected({"doi": "10.1/x"}, xml) is True
    assert scs.is_paper_already_corrected({"doi": "10.2/y"}, xml) is False  # CMV-B30-style unrelated link
    fwd = xml.replace("corrected-article", "retraction-forward")
    assert scs.is_paper_already_corrected({"doi": "10.1/x"}, fwd) is False
    assert scs.is_paper_already_corrected({"doi": "10.1/x"}, "<not xml") is False
    pmc = xml.replace('ext-link-type="doi"', 'ext-link-type="pmc"').replace("10.1/x", "PMC77")
    assert scs.is_paper_already_corrected({"pmcid": "PMC77"}, pmc) is True


def test_v32_skip_corrected_flag_and_sql():
    assert scs.parse_args([]).skip_corrected is False
    assert scs.parse_args(["--skip-corrected"]).skip_corrected is True
    captured: list[str] = []

    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            captured.append(sql)

        def fetchall(self):
            return []

    class _Conn:
        def cursor(self):
            return _Cur()

    scs.query_candidates(_Conn())
    scs.query_candidates(_Conn(), skip_corrected=True)
    assert "has_correction" not in captured[0]
    assert "NOT COALESCE(p.has_correction, false)" in captured[1]
    assert "%s" in captured[1]


def test_v32_process_candidate_records_hp_metadata_and_rejects_roi_box(tmp_path: Path):
    mp = pytest.MonkeyPatch()
    try:
        # cross-figure true overlap: manifest cell carries hp_zncc / shift_null_margin
        patch = _make_textured_panel(5, 160, 140)
        ca = np.full((240, 480, 3), 30, np.uint8)
        cb = ca.copy()
        ca[40:180, 40:200] = patch
        cb[40:180, 260:420] = cv2.GaussianBlur(patch, (3, 3), 0.6)
        pa, pb = tmp_path / "a.png", tmp_path / "b.png"
        cv2.imwrite(str(pa), ca)
        cv2.imwrite(str(pb), cb)
        _install_fake_assets(mp, {"fig1.jpg": pa, "fig7.jpg": pb})
        _, _, info = scs.prefilter_pair(_cross_pair("5-fig1.jpg", "7-fig7.jpg", matrix=_identity_h()))
        res, reason = scs.process_candidate(
            {"pair": info, "paper_id": "P1", "hit_id": 1},
            crops_dir=tmp_path / "crops", cache_dir=tmp_path / "cache", min_zncc=0.45,
        )
        assert reason == "ok", reason
        assert res["hp_zncc"] > 0.5
        assert res["shift_null_margin"] >= 0.2

        # same-figure zoom inset whose low-mag panel draws an ROI box
        high, low, H = _roi_pair()
        fig = np.zeros((200, 600, 3), np.uint8)
        fig[:180, :240] = low
        fig[:150, 300:500] = high
        pf = tmp_path / "fig.png"
        cv2.imwrite(str(pf), fig)
        _install_fake_assets(mp, {"5-fig2.png": pf})
        pair = {
            "asset_a": "5-fig2.png", "asset_b": "5-fig2.png",
            "box_a": (300, 0, 200, 150), "box_b": (0, 0, 240, 180),
            "same_figure": True, "rotation": 0.0, "det": 6.25, "mirror": False,
            "matrix": H.tolist(), "scale": 2.5, "priority": 1.0, "channels": ["l", "l"],
            "inliers": 40, "stored_zncc": 0.9, "stored_null": 0.0, "min_cov": 1.0,
        }
        item = {"pair": pair, "paper_id": "P1", "hit_id": 2}
        res, reason = scs.process_candidate(
            item, crops_dir=tmp_path / "c", cache_dir=tmp_path / "k", min_zncc=0.45
        )
        assert (res, reason) == (None, "zoom_inset_roi_box")
        res, reason = scs.process_candidate(
            item, crops_dir=tmp_path / "c", cache_dir=tmp_path / "k", min_zncc=0.45, allow_zoom_insets=True
        )
        assert reason == "ok"
    finally:
        mp.undo()


# ---------------------------------------------------------------------------
# V3.3: sparse-channel same-field split, corner-label inliers, --min-citations
# ---------------------------------------------------------------------------


def _sparse_kwargs(**over):
    kw = dict(
        same_figure=True, rotation=0.2, det=1.0, matrix=_identity_h(1.5, -1.0),
        box_a=(40, 40, 160, 140), box_b=(220, 42, 160, 140), mirror=False,
    )
    kw.update(over)
    return kw


def _sparse_merge(dapi: np.ndarray, seed: int = 5) -> np.ndarray:
    """DAPI panel plus ~1% sparse bright red/green dots."""
    merge = dapi.copy()
    rng = np.random.default_rng(seed)
    h, w = merge.shape[:2]
    for _ in range(4):
        cx, cy = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
        cv2.circle(merge, (cx, cy), 4, (0, 200, 220), -1)
    return merge


def test_v33_sparse_channel_dapi_vs_sparse_merge_rejected():
    dapi = _make_fluorescence_panel(("B",), seed=31)
    merge = _sparse_merge(dapi)
    assert scs.detect_sparse_channel_subset_merge(dapi, merge, **_sparse_kwargs()) == (
        True, "sparse_channel_subset_merge")
    assert scs.detect_sparse_channel_subset_merge(
        dapi, merge, **_sparse_kwargs(allow_same_row_fluorescence=True)) == (False, "ok")


def test_v33_sparse_channel_red_dapi_vs_green_dapi_rejected():
    red = _make_fluorescence_panel(("R", "B"), seed=32)
    green = _make_fluorescence_panel(("G", "B"), seed=32)
    assert scs.detect_sparse_channel_subset_merge(
        red, green, **_sparse_kwargs(matrix=_identity_h(3.0, 2.0))
    ) == (True, "sparse_channel_subset_merge")


def test_v33_sparse_channel_exact_copy_survives():
    a = _make_fluorescence_panel(("G", "B"), seed=33)
    assert scs.detect_sparse_channel_subset_merge(a, a.copy(), **_sparse_kwargs()) == (False, "ok")


def test_v33_sparse_channel_shifted_or_rotated_duplicate_survives():
    dapi = _make_fluorescence_panel(("B",), seed=34)
    merge = _sparse_merge(dapi)
    assert scs.detect_sparse_channel_subset_merge(
        dapi, merge, **_sparse_kwargs(matrix=_identity_h(35.0, 0.0))) == (False, "ok")
    assert scs.detect_sparse_channel_subset_merge(
        dapi, merge, **_sparse_kwargs(rotation=90.0)) == (False, "ok")
    # different figure never rejected
    assert scs.detect_sparse_channel_subset_merge(
        dapi, merge, **_sparse_kwargs(same_figure=False)) == (False, "ok")


def _label_panel(tissue_seed: int, w=240, h=200) -> np.ndarray:
    rng = np.random.default_rng(tissue_seed)
    img = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3), dtype=np.uint8), (0, 0), 2.0)
    img[: int(0.22 * h), : int(0.45 * w)] = 255
    cv2.putText(img, "WT/KO", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "Cre+/-", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def test_v33_corner_label_only_inliers_rejected_and_real_overlap_survives():
    a, b = _label_panel(1), _label_panel(2)
    assert scs.detect_corner_label_inliers_only(a, b, _identity_h()) == (
        True, "corner_label_inliers_only")
    # identical tissue + label: inliers spread everywhere -> survives
    assert scs.detect_corner_label_inliers_only(a, a.copy(), _identity_h()) == (False, "ok")


def test_v33_min_citations_cli_and_sql():
    assert scs.parse_args([]).min_citations == 0
    assert scs.parse_args(["--min-citations", "50"]).min_citations == 50
    captured: list[tuple[str, tuple]] = []

    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            captured.append((sql, params))

        def fetchall(self):
            return []

    class _Conn:
        def cursor(self):
            return _Cur()

    scs.query_candidates(_Conn(), journal="all")
    scs.query_candidates(_Conn(), journal="all", min_citations=50, max_fetch=77)
    assert "COALESCE(p.citations, g.citations, 0) >= %s" not in captured[0][0]
    sql, params = captured[1]
    assert "COALESCE(p.citations, g.citations, 0) >= %s" in sql
    assert params[-2:] == (50, 77)
    assert sql.count("%s") == len(params)


def test_query_excludes_correction_notice_titles():
    captured: list[str] = []

    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            captured.append(sql)

        def fetchall(self):
            return []

    class _Conn:
        def cursor(self):
            return _Cur()

    scs.query_candidates(_Conn(), journal="all")
    sql = captured[-1]
    assert "COALESCE(p.title, g.title, '') !~*" in sql
    assert "NOT COALESCE(p.is_retracted, false)" in sql
    for word in ("Correction", "Erratum", "Corrigendum", "Retraction", "Expression of Concern"):
        assert word in sql


def test_graphical_abstract_paired_with_main_figure_rejected():
    assert scs.is_graphical_abstract("Figa_HTML.jpg")
    assert scs.is_graphical_abstract("ga1.jpg")
    assert scs.is_graphical_abstract("fx1.jpg")
    assert scs.is_graphical_abstract("1-fx1.jpg")
    assert scs.is_graphical_abstract("gra1.jpg")
    assert not scs.is_graphical_abstract("gr1.jpg")
    assert not scs.is_graphical_abstract("2-gr10.jpg")
    assert not scs.is_graphical_abstract("5-nihms12345f2.jpg")
    assert not scs.is_graphical_abstract("sga2f1.jpg")
    ok, reason, _ = scs.prefilter_pair(_base_pair(a=["Figa_HTML.jpg", [40, 40, 160, 140]]))
    assert not ok and reason == "graphical_abstract"
    ok, reason, _ = scs.prefilter_pair(_base_pair(a=["1-fx1.jpg", [40, 40, 160, 140]]))
    assert not ok and reason == "graphical_abstract"
    ok, reason, _ = scs.prefilter_pair(_base_pair(a=["2-gr1.jpg", [40, 40, 160, 140]]))
    assert reason != "graphical_abstract"
    ok, reason, _ = scs.prefilter_pair(_base_pair())
    assert reason != "graphical_abstract"
