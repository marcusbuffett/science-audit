"""Unit tests for Track F (v14) non-duplication visual forensics."""

from __future__ import annotations

import io
import json
import struct
import zlib
from pathlib import Path

import cv2 as cv
import pymupdf as fitz
import numpy as np
from PIL import Image, PngImagePlugin

from batch_scanner.detectors import microscopy_blot_raw_forensics as v14


# ---------------------------------------------------------------------------
# Helpers for synthetic fixtures
# ---------------------------------------------------------------------------


def _make_png_with_text(path: Path, chunks: dict[str, str], size: tuple[int, int] = (96, 96)) -> Path:
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 210, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    meta = PngImagePlugin.PngInfo()
    for k, v in chunks.items():
        meta.add_text(k, v)
    img.save(path, format="PNG", pnginfo=meta)
    return path


def _make_jpeg_with_xmp(path: Path, xmp_xml: str, size: tuple[int, int] = (128, 128)) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    assert raw[:2] == b"\xff\xd8"
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    path.write_bytes(raw[:2] + app1 + raw[2:])
    return path


def _make_tiff_with_tags(
    path: Path,
    *,
    description: str = "",
    document_name: str = "",
    software: str = "ImageJ",
    exposure_s: float | None = None,
    datetime_original: str | None = None,
    size: tuple[int, int] = (128, 128),
) -> Path:
    rng = np.random.default_rng(11)
    arr = rng.integers(20, 200, size=(size[1], size[0]), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    exif = Image.Exif()
    if document_name:
        exif[269] = document_name
    if description:
        exif[270] = description
    if software:
        exif[305] = software
    if exposure_s is not None or datetime_original is not None:
        sub = exif.get_ifd(0x8769)
        if exposure_s is not None:
            sub[33434] = exposure_s
        if datetime_original is not None:
            sub[36867] = datetime_original
    img.save(path, format="TIFF", exif=exif.tobytes())
    return path


def _make_pdf_with_embedded_image(pdf_path: Path, img_bytes: bytes) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_image(fitz.Rect(20, 20, 380, 280), stream=img_bytes)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _make_realistic_blot_membrane(
    width: int = 520, height: int = 240, seed: int = 123
) -> np.ndarray:
    """Create a realistic noisy Western blot membrane with distinct asymmetric bands."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Mild uneven membrane illumination + genuine fine & medium grain
    base = 205.0 - 8.0 * np.sin(xx / 140.0) + 5.0 * np.cos(yy / 90.0)
    grain_fine = rng.normal(0.0, 6.5, size=(height, width)).astype(np.float32)
    grain_med = cv.GaussianBlur(rng.normal(0.0, 9.0, size=(height, width)).astype(np.float32), (5, 5), 1.2)
    mem = base + grain_fine + grain_med

    # Distinct asymmetric protein bands across lanes (varied intensities, doublets, empty lanes)
    bands = [
        # Row 1: strong lane 1, faint doublet lane 2, huge lane 3, empty lane 4, skewed lane 5, medium lane 6
        (75, 74, 18, 6, 155),
        (145, 86, 11, 5, 70),
        (147, 65, 9, 4, 90),
        (225, 79, 22, 8, 165),
        (375, 92, 14, 7, 130),
        (450, 72, 10, 4, 85),
        # Lower row: totally different band pattern (ladder + single wide smear)
        (95, 175, 12, 12, 110),
        (260, 160, 34, 9, 135),
        (420, 180, 15, 6, 120),
        # Asymmetric landmark specks/artifacts
        (185, 58, 7, 4, 75),
        (340, 100, 10, 4, 85),
    ]
    for cx, cy, sx, sy, depth in bands:
        blob = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        mem -= depth * blob

    return np.clip(mem, 8, 248).astype(np.uint8)


def _embed_strip_on_white_canvas(strip: np.ndarray, pad: int = 36) -> np.ndarray:
    h, w = strip.shape[:2]
    canvas = np.full((h + 2 * pad, w + 2 * pad), 255, dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = strip
    return cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Rule 1 Tests: microscopy_ai_or_provenance_metadata
# ---------------------------------------------------------------------------


def test_rule1_ai_metadata_png_comfyui_and_a1111(tmp_path: Path):
    p1 = _make_png_with_text(
        tmp_path / "fig1_microscopy.png",
        {"prompt": json.dumps({"3": {"class_type": "KSampler", "inputs": {"seed": 42}}})},
    )
    hits = v14.scan_paper([p1])
    assert len(hits) == 1
    assert hits[0]["rule"] == "microscopy_ai_or_provenance_metadata"
    assert hits[0]["module"] == "raw_visual_v14"
    assert hits[0]["evidence"]["subtype"] == "ai_generation_provenance"
    assert hits[0]["evidence"]["signatures"][0]["signature"] == "comfyui_workflow"

    p2 = _make_png_with_text(
        tmp_path / "fig2_histology.png",
        {"parameters": "fluorescence micrograph\nNegative prompt: blurry\nSteps: 28, Sampler: Euler a, CFG scale: 7"},
    )
    hits2 = v14.scan_paper([p2])
    assert len(hits2) == 1
    assert hits2[0]["evidence"]["signatures"][0]["signature"] == "automatic1111_sd_params"


def test_rule1_ai_metadata_jpeg_genfill_and_pdf_xobject(tmp_path: Path):
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#">'
        '<stEvt:softwareAgent>Adobe Firefly Generative Fill</stEvt:softwareAgent>'
        '<stEvt:digitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia</stEvt:digitalSourceType>'
        '</rdf:Description></rdf:RDF></x:xmpmeta>'
    )
    jpg = _make_jpeg_with_xmp(tmp_path / "fig3_blot.jpg", xmp)
    hits = v14.scan_paper([jpg])
    assert len(hits) == 1
    sigs = {s["signature"] for s in hits[0]["evidence"]["signatures"]}
    assert "c2pa_trained_algorithmic_media" in sigs
    assert "adobe_firefly_or_genfill" in sigs

    # Now embed that exact JPEG inside a PDF and ensure XObject inspection catches it
    pdf = _make_pdf_with_embedded_image(tmp_path / "paper_fig.pdf", jpg.read_bytes())
    pdf_hits = v14.scan_paper([pdf])
    assert len(pdf_hits) == 1
    assert "#xref" in pdf_hits[0]["evidence"]["asset"]


def test_rule1_ai_metadata_excludes_generative_ai_topic_papers(tmp_path: Path):
    p = _make_png_with_text(
        tmp_path / "fig1_synthetic.png",
        {"Software": "Stable Diffusion XL", "Description": "Generated with Midjourney"},
    )
    xml = (
        "<article><front><article-meta>"
        "<title-group><article-title>Evaluating Stable Diffusion for Synthetic Histopathology Image Generation</article-title></title-group>"
        "<abstract><p>We benchmark generative AI models.</p></abstract>"
        "</article-meta></front></article>"
    )
    hits = v14.scan_paper([p], xml=xml)
    assert hits == []


def test_rule1_benign_photoshop_export_not_flagged(tmp_path: Path):
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
        '<xmp:CreatorTool>Adobe Photoshop 25.0 (Macintosh)</xmp:CreatorTool>'
        '</rdf:Description></rdf:RDF></x:xmpmeta>'
    )
    jpg = _make_jpeg_with_xmp(tmp_path / "fig1_clean.jpg", xmp)
    assert v14.scan_paper([jpg]) == []


def test_rule1_microscopy_exposure_gain_contradiction(tmp_path: Path):
    f_ctrl = _make_tiff_with_tags(
        tmp_path / "Fig2A_Control_GFP.tif",
        description="ImageJ=1.53t\nChannel=GFP\nExposure Time=100 ms\nGain=1.5\nPhysicalSizeX=0.325",
    )
    f_trt = _make_tiff_with_tags(
        tmp_path / "Fig2B_Treated_GFP.tif",
        description="ImageJ=1.53t\nChannel=GFP\nExposure Time=450 ms\nGain=1.5\nPhysicalSizeX=0.325",
    )
    hits = v14.scan_paper([f_ctrl, f_trt])
    assert len(hits) == 1
    assert hits[0]["evidence"]["subtype"] == "microscopy_exposure_gain_conflict"
    assert hits[0]["evidence"]["ratio"] == 4.5

    # Different channels (DAPI vs GFP) must NOT be flagged
    f_dapi = _make_tiff_with_tags(
        tmp_path / "Fig2A_Control_DAPI.tif",
        description="ImageJ=1.53t\nChannel=DAPI\nExposure Time=50 ms\nPhysicalSizeX=0.325",
    )
    f_gfp = _make_tiff_with_tags(
        tmp_path / "Fig2B_Treated_GFP.tif",
        description="ImageJ=1.53t\nChannel=GFP\nExposure Time=500 ms\nPhysicalSizeX=0.325",
    )
    assert v14.scan_paper([f_dapi, f_gfp]) == []


def test_rule1_microscopy_label_contradiction_and_duplicate_source_name(tmp_path: Path):
    f1 = _make_tiff_with_tags(
        tmp_path / "Fig3_Treated_DrugX.tif",
        document_name="20240511_Control_Untreated_rep1.nd2",
        description="ImageJ=1.54f\nPhysicalSizeX=0.22",
    )
    hits = v14.scan_paper([f1])
    assert any(h["evidence"]["subtype"] == "microscopy_label_contradiction" for h in hits)

    f_a = _make_tiff_with_tags(
        tmp_path / "Fig4A_Control.tif",
        document_name="20240801_SampleA_Slide04.lif",
        description="ImageJ=1.54f",
    )
    f_b = _make_tiff_with_tags(
        tmp_path / "Fig4B_Knockout.tif",
        document_name="20240801_SampleA_Slide04.lif",
        description="ImageJ=1.54f",
    )
    hits_dup = v14.scan_paper([f_a, f_b])
    assert any(h["evidence"]["subtype"] == "microscopy_duplicate_source_filename" for h in hits_dup)


def test_rule1_microscopy_timestamp_live_vs_fixed_guard(tmp_path: Path):
    d0 = _make_tiff_with_tags(
        tmp_path / "Fig5A_Day0.tif",
        description="ImageJ=1.54\nPhysicalSizeX=0.5",
        datetime_original="2024:05:10 14:22:10",
    )
    d7 = _make_tiff_with_tags(
        tmp_path / "Fig5B_Day7.tif",
        description="ImageJ=1.54\nPhysicalSizeX=0.5",
        datetime_original="2024:05:10 14:24:05",
    )
    live_xml = "<article><front><article-meta><abstract><p>Longitudinal live-cell imaging over 7 days.</p></abstract></article-meta></front></article>"
    hits_live = v14.scan_paper([d0, d7], xml=live_xml)
    assert len(hits_live) == 1
    assert hits_live[0]["evidence"]["subtype"] == "collapsed_live_timecourse_timestamp"

    # Fixed tissue slides harvested on Day 0 & Day 7 CAN legitimately be imaged on the same afternoon!
    fixed_xml = "<article><front><article-meta><abstract><p>Paraffin embedded fixed tissue sections harvested at Day 0 and Day 7.</p></abstract></article-meta></front></article>"
    hits_fixed = v14.scan_paper([d0, d7], xml=fixed_xml)
    assert hits_fixed == []


# ---------------------------------------------------------------------------
# Rule 2 Tests: inpainting_noise_deadzone
# ---------------------------------------------------------------------------


def test_rule2_detects_rectangular_erasure_deadzone_in_noisy_blot(tmp_path: Path):
    mem = _make_realistic_blot_membrane(420, 200, seed=99)
    # Paint over an unwanted speck/band with flat mid-gray matching surrounding background
    y1, y2, x1, x2 = 42, 74, 130, 174
    ring_val = int(np.median(mem[y1 - 8 : y2 + 8, x1 - 8 : x2 + 8]))
    mem[y1:y2, x1:x2] = ring_val

    canvas = _embed_strip_on_white_canvas(mem, pad=30)
    p = tmp_path / "fig2_erased_blot.png"
    cv.imwrite(str(p), canvas)

    hits = v14.scan_inpainting_deadzone(p)
    assert len(hits) == 1
    h = hits[0]
    assert h["rule"] == "inpainting_noise_deadzone"
    assert h["evidence"]["area_px"] >= 900
    assert h["evidence"]["variance_ratio"] >= 20.0
    assert h["evidence"]["intensity_diff_from_ring"] <= 10.0


def test_rule2_clean_noisy_blot_has_zero_hits(tmp_path: Path):
    mem = _make_realistic_blot_membrane(420, 200, seed=77)
    canvas = _embed_strip_on_white_canvas(mem, pad=30)
    p = tmp_path / "fig2_clean_blot.png"
    cv.imwrite(str(p), canvas)
    assert v14.scan_inpainting_deadzone(p) == []


def test_rule2_rejects_saturated_overexposed_band_and_white_scale_bar(tmp_path: Path):
    mem = _make_realistic_blot_membrane(420, 200, seed=55)
    # Add a saturated pure-black overexposed band (intensity = 2) and a pure-white scale bar (255)
    mem[60:90, 120:175] = 2
    mem[165:178, 300:380] = 255
    canvas = _embed_strip_on_white_canvas(mem, pad=30)
    p = tmp_path / "fig2_saturated_and_bar.png"
    cv.imwrite(str(p), canvas)
    assert v14.scan_inpainting_deadzone(p) == []


def test_rule2_rejects_vector_bar_chart_with_flat_gray_bars(tmp_path: Path):
    chart = np.full((360, 480, 3), 255, dtype=np.uint8)
    # Axes
    cv.line(chart, (60, 300), (440, 300), (20, 20, 20), 2)
    cv.line(chart, (60, 40), (60, 300), (20, 20, 20), 2)
    # Flat gray bars
    cv.rectangle(chart, (100, 120), (160, 299), (150, 150, 150), -1)
    cv.rectangle(chart, (200, 80), (260, 299), (185, 185, 185), -1)
    cv.rectangle(chart, (300, 160), (360, 299), (120, 120, 120), -1)
    p = tmp_path / "fig1_barchart.png"
    cv.imwrite(str(p), chart)
    assert v14.scan_inpainting_deadzone(p) == []


# ---------------------------------------------------------------------------
# Rule 3 Tests: raw_blot_vs_main_mismatch
# ---------------------------------------------------------------------------


def test_rule3_detects_horizontal_flip_against_raw_blot_pdf(tmp_path: Path):
    raw_mem = _make_realistic_blot_membrane(560, 260, seed=321)
    ok, png_buf = cv.imencode(".png", raw_mem)
    assert ok
    raw_pdf = _make_pdf_with_embedded_image(tmp_path / "S1_raw_images.pdf", png_buf.tobytes())

    # Main figure takes a crop from row 1, rescales it slightly, and FLIPS IT HORIZONTALLY!
    crop = raw_mem[48:112, 45:470]
    flipped = cv.resize(crop[:, ::-1], (340, 52), interpolation=cv.INTER_AREA)
    main_fig = _embed_strip_on_white_canvas(flipped, pad=40)
    main_path = tmp_path / "Fig2_HTML.jpg"
    cv.imwrite(str(main_path), main_fig, [int(cv.IMWRITE_JPEG_QUALITY), 92])

    hits = v14.scan_paper([main_path, raw_pdf])
    flip_hits = [h for h in hits if h["rule"] == "raw_blot_vs_main_mismatch"]
    assert len(flip_hits) == 1
    ev = flip_hits[0]["evidence"]
    assert ev["orientation"] == "flip_h"
    assert ev["transformed_ncc"] >= 0.94
    assert ev["transformed_ncc"] - ev["best_normal_ncc"] >= 0.30
    assert ev["best_normal_gradient_ncc"] < 0.38


def test_rule3_detects_vertical_flip_and_rot180_against_raw_blot_pdf(tmp_path: Path):
    raw_mem = _make_realistic_blot_membrane(560, 260, seed=444)
    ok, png_buf = cv.imencode(".png", raw_mem)
    assert ok
    raw_pdf = _make_pdf_with_embedded_image(tmp_path / "S1_raw_images.pdf", png_buf.tobytes())

    # Rotate 180 degrees (both lane order AND vertical orientation inverted!)
    crop = raw_mem[48:112, 45:470]
    rot180 = cv.resize(crop[::-1, ::-1], (340, 52), interpolation=cv.INTER_AREA)
    main_path = tmp_path / "Fig4_rot180.png"
    cv.imwrite(str(main_path), _embed_strip_on_white_canvas(rot180, pad=36))

    hits = v14.scan_raw_blot_vs_main([main_path], [raw_pdf])
    assert len(hits) == 1
    assert hits[0]["evidence"]["orientation"] == "rot_180"
    assert hits[0]["evidence"]["transformed_ncc"] >= 0.95
    assert hits[0]["evidence"]["transformed_ncc"] - hits[0]["evidence"]["best_normal_ncc"] >= 0.30
    assert hits[0]["evidence"]["best_normal_gradient_ncc"] < 0.38


def test_rule3_benign_normal_crop_and_polarity_inversion_not_flagged(tmp_path: Path):
    raw_mem = _make_realistic_blot_membrane(560, 260, seed=654)
    ok, png_buf = cv.imencode(".png", raw_mem)
    assert ok
    raw_pdf = _make_pdf_with_embedded_image(tmp_path / "uncropped_blots.pdf", png_buf.tobytes())

    # Normal crop (unflipped) AND contrast-inverted unflipped crop should NOT trigger orientation mismatch!
    crop1 = cv.resize(raw_mem[48:112, 45:470], (340, 52), interpolation=cv.INTER_AREA)
    crop2 = 255 - crop1  # Display polarity inversion only, same orientation
    h_tot = crop1.shape[0] * 2 + 110
    w_tot = crop1.shape[1] + 80
    canvas = np.full((h_tot, w_tot), 255, dtype=np.uint8)
    canvas[30 : 30 + crop1.shape[0], 40 : 40 + crop1.shape[1]] = crop1
    canvas[60 + crop1.shape[0] : 60 + 2 * crop1.shape[0], 40 : 40 + crop2.shape[1]] = crop2
    main_path = tmp_path / "Fig1_normal.png"
    cv.imwrite(str(main_path), cv.cvtColor(canvas, cv.COLOR_GRAY2BGR))

    hits = v14.scan_raw_blot_vs_main([main_path], [raw_pdf])
    assert hits == []


def test_rule3_detects_unsignaled_excised_lane_splice_and_allows_divided_splice(tmp_path: Path):
    raw_mem = _make_realistic_blot_membrane(560, 260, seed=888)
    ok, png_buf = cv.imencode(".png", raw_mem)
    assert ok
    raw_pdf = _make_pdf_with_embedded_image(tmp_path / "original_blots.pdf", png_buf.tobytes())

    # Splice lanes 1-2 (x=45..195) directly next to lanes 5-6 (x=335..485), excising lanes 3-4 with NO divider
    left = raw_mem[52:108, 45:195]
    right = raw_mem[52:108, 335:485]
    spliced_unsignaled = np.concatenate([left, right], axis=1)
    p_unsig = tmp_path / "Fig3_unsignaled_splice.png"
    cv.imwrite(str(p_unsig), _embed_strip_on_white_canvas(spliced_unsignaled, pad=36))

    hits = v14.scan_raw_blot_vs_main([p_unsig], [raw_pdf])
    assert len(hits) == 1
    assert hits[0]["evidence"]["subtype"] == "unsignaled_excised_lanes_splice"

    # Now insert a visible 4px white divider line -> disclosed splice, must NOT be flagged!
    divider = np.full((left.shape[0], 4), 255, dtype=np.uint8)
    spliced_disclosed = np.concatenate([left, divider, right], axis=1)
    p_disc = tmp_path / "Fig3_disclosed_splice.png"
    cv.imwrite(str(p_disc), _embed_strip_on_white_canvas(spliced_disclosed, pad=36))
    assert v14.scan_raw_blot_vs_main([p_disc], [raw_pdf]) == []


# ---------------------------------------------------------------------------
# Empirical FP-guard regression tests (from 2,200-paper sweep)
# ---------------------------------------------------------------------------


def test_exports_and_hit_schema_contract(tmp_path: Path):
    assert v14.V14_RULES == {
        "microscopy_ai_or_provenance_metadata",
        "inpainting_noise_deadzone",
        "raw_blot_vs_main_mismatch",
    }
    assert v14.V14_RAW_VISUAL_RULES == v14.V14_RULES
    assert v14.MODULE == "raw_visual_v14"

    p = _make_png_with_text(tmp_path / "fig1.png", {"Software": "Adobe Firefly"})
    hits = v14.scan_paper([p])
    assert len(hits) == 1
    h = hits[0]
    for req_key in ("rule", "module", "tier", "score", "file", "evidence"):
        assert req_key in h
    assert h["module"] == "raw_visual_v14"
    assert h["file"] == "fig1.png"
    assert isinstance(h["score"], float) and 0.8 <= h["score"] <= 1.0


def test_rule2_fp_guards_reject_heatmap_lumen_lifted_black_and_label_box(tmp_path: Path):
    rng = np.random.default_rng(2025)

    # 1. Viridis/jet pseudo-color heatmap with a flat teal block in the middle
    hm = rng.integers(20, 220, size=(220, 260, 3), dtype=np.uint8)
    hm[:, :, 0] = rng.integers(80, 200, size=(220, 260), dtype=np.uint8)
    hm[:, :, 1] = rng.integers(120, 240, size=(220, 260), dtype=np.uint8)
    hm[:, :, 2] = rng.integers(10, 70, size=(220, 260), dtype=np.uint8)
    hm[80:130, 90:155] = (140, 140, 40)  # flat vivid teal cell
    p_hm = tmp_path / "heatmap.png"
    cv.imwrite(str(p_hm), hm)
    assert v14.scan_inpainting_deadzone(p_hm) == []

    # 2. Smooth brightfield histology / adipocyte lumen surrounded by dark walls (zero HF grain)
    bf = np.full((240, 300, 3), 220, dtype=np.uint8)
    for cx in range(40, 280, 55):
        for cy in range(40, 220, 55):
            cv.circle(bf, (cx, cy), 24, (90, 75, 110), 4)
    bf = cv.GaussianBlur(bf, (5, 5), 1.4)
    p_bf = tmp_path / "brightfield_lumen.png"
    cv.imwrite(str(p_bf), bf)
    assert v14.scan_inpainting_deadzone(p_bf) == []

    # 3. Overexposed dark blot band clipped at lifted-black floor (gray=30 inside gray=185 blot)
    mem = _make_realistic_blot_membrane(420, 200, seed=101)
    mem[55:105, 120:200] = 30
    p_dark = tmp_path / "lifted_black_band.png"
    cv.imwrite(str(p_dark), _embed_strip_on_white_canvas(mem, pad=30))
    assert v14.scan_inpainting_deadzone(p_dark) == []

    # 4. Dark text-label box overlaid on a noisy micrograph
    noisy = np.clip(rng.normal(140, 18, size=(240, 320)), 20, 235).astype(np.uint8)
    noisy_bgr = cv.cvtColor(noisy, cv.COLOR_GRAY2BGR)
    cv.rectangle(noisy_bgr, (90, 80), (230, 140), (55, 55, 55), -1)
    cv.putText(noisy_bgr, "Cell A", (105, 122), cv.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2)
    p_lbl = tmp_path / "label_box.png"
    cv.imwrite(str(p_lbl), noisy_bgr)
    assert v14.scan_inpainting_deadzone(p_lbl) == []


def test_rule3_fp_guard_rejects_generic_single_band_doublet_splice(tmp_path: Path):
    """Two generic single-band halves on clean background must not trigger splice FP."""
    rng = np.random.default_rng(777)
    # Build two independent smooth blots with generic dark ovals (no shared physical membrane grain)
    yy1, xx1 = np.mgrid[0:180, 0:420].astype(np.float32)
    raw = np.full((180, 420), 230.0, dtype=np.float32) + rng.normal(0, 1.5, (180, 420)).astype(np.float32)
    for cx in (65, 155, 245, 355):
        raw -= 200.0 * np.exp(-0.5 * (((xx1 - cx) / 22.0) ** 2 + ((yy1 - 90.0) / 8.0) ** 2))
    raw_u8 = np.clip(raw, 5, 250).astype(np.uint8)
    ok, png_buf = cv.imencode(".png", raw_u8)
    assert ok
    raw_pdf = _make_pdf_with_embedded_image(tmp_path / "S1_raw_images.pdf", png_buf.tobytes())

    # Main strip: two generic identical-looking dark ovals from a totally different smooth blot
    yy2, xx2 = np.mgrid[0:60, 0:220].astype(np.float32)
    main = np.full((60, 220), 225.0, dtype=np.float32) + rng.normal(0, 1.5, (60, 220)).astype(np.float32)
    for cx in (55, 165):
        main -= 195.0 * np.exp(-0.5 * (((xx2 - cx) / 22.0) ** 2 + ((yy2 - 30.0) / 8.0) ** 2))
    main_p = tmp_path / "Fig2_two_ovals.png"
    cv.imwrite(str(main_p), _embed_strip_on_white_canvas(np.clip(main, 5, 250).astype(np.uint8), pad=30))

    assert v14.scan_raw_blot_vs_main([main_p], [raw_pdf]) == []

