"""Unit tests for cross-paper image & numeric sweep precision filters."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg.rows import dict_row

from scripts import cross_paper_numeric_index as num
from scripts import sweep_panel_index_gcs as panel
from scripts.lib.sweep_helpers import BLOT_DCT_DIM, EMBED_DIM


# ---------------------------------------------------------------------------
# Synthetic experimental vs non-experimental image generators
# ---------------------------------------------------------------------------


def _make_western_blot_crop(h: int = 90, w: int = 320, seed: int = 1) -> np.ndarray:
    """Realistic grayscale western blot strip with soft bands, uneven illumination, and film grain."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 212.0 - 18.0 * (xx / w) + 10.0 * np.sin(yy / 22.0)
    for cx in (45, 95, 155, 215, 275):
        band = 135.0 * np.exp(-(((xx - cx) / 14.0) ** 2 + ((yy - (h * 0.52)) / 8.5) ** 2))
        bg -= band
    noise = rng.normal(0.0, 7.5, size=(h, w)).astype(np.float32)
    gray = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)


def _make_fluorescence_microscopy_crop(h: int = 220, w: int = 240, seed: int = 2) -> np.ndarray:
    """Dark-background multi-channel confocal fluorescence microscopy with Gaussian cells/nuclei."""
    rng = np.random.default_rng(seed)
    img = rng.normal(6.0, 2.2, size=(h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(38):
        cy = float(rng.uniform(12, h - 12))
        cx = float(rng.uniform(12, w - 12))
        rad = float(rng.uniform(4.5, 13.0))
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)))
        img[:, :, 0] += float(rng.uniform(90, 210)) * blob  # DAPI blue
        img[:, :, 1] += float(rng.uniform(40, 180)) * blob * (0.6 + 0.4 * np.sin(xx / 7.0))  # GFP green
        if rng.random() > 0.4:
            img[:, :, 2] += float(rng.uniform(60, 170)) * blob  # RFP red
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_histology_he_crop(h: int = 240, w: int = 260, seed: int = 3) -> np.ndarray:
    """Textured H&E brightfield histology crop with pink eosin stroma and purple hematoxylin nuclei."""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 205.0 + rng.normal(0.0, 18.0, size=(h, w))  # B
    base[:, :, 1] = 155.0 + rng.normal(0.0, 20.0, size=(h, w))  # G
    base[:, :, 2] = 220.0 + rng.normal(0.0, 16.0, size=(h, w))  # R
    base = cv.GaussianBlur(base, (3, 3), 0.7)
    for _ in range(140):
        cx = int(rng.integers(5, w - 5))
        cy = int(rng.integers(5, h - 5))
        r = int(rng.integers(3, 8))
        cv.circle(base, (cx, cy), r, (145.0, 62.0, 118.0), -1)
    base += rng.normal(0.0, 9.0, size=(h, w, 3)).astype(np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _make_facs_dotplot_crop(h: int = 240, w: int = 240, seed: int = 4) -> np.ndarray:
    """Flow cytometry dotplot on white canvas with dense textured scatter clouds."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv.rectangle(img, (24, 16), (w - 16, h - 24), (30, 30, 30), 2)
    for (mx, my, sx, sy, npts) in (
        (85, 165, 18, 16, 1800),
        (165, 78, 22, 18, 1600),
        (155, 160, 15, 14, 900),
    ):
        xs = np.clip(rng.normal(mx, sx, npts).astype(int), 27, w - 19)
        ys = np.clip(rng.normal(my, sy, npts).astype(int), 19, h - 27)
        for x, y in zip(xs, ys):
            col = (
                int(rng.integers(20, 230)),
                int(rng.integers(40, 220)),
                int(rng.integers(40, 230)),
            )
            img[y, x] = col
    return img


def _make_vector_schematic_crop(h: int = 300, w: int = 420) -> np.ndarray:
    """Clean vector diagram on white canvas with flat-colored boxes, circles, and arrows."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv.rectangle(img, (25, 40), (155, 130), (220, 160, 70), -1)
    cv.rectangle(img, (25, 40), (155, 130), (40, 40, 40), 2)
    cv.rectangle(img, (250, 40), (390, 130), (95, 185, 120), -1)
    cv.rectangle(img, (250, 40), (390, 130), (40, 40, 40), 2)
    cv.arrowedLine(img, (162, 85), (242, 85), (50, 50, 50), 3)
    cv.circle(img, (210, 220), 42, (110, 120, 230), -1)
    cv.putText(img, "Step 1", (55, 92), cv.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv.putText(img, "Step 2", (285, 92), cv.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    return img


def _make_guideline_table_crop(h: int = 320, w: int = 280) -> np.ndarray:
    """Bimodal white-and-black clinical guideline table / chemical line art."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for y in range(25, h - 20, 34):
        cv.line(img, (12, y), (w - 12, y), (20, 20, 20), 1)
    for x in (12, 120, w - 12):
        cv.line(img, (x, 25), (x, h - 20), (20, 20, 20), 1)
    for i, label in enumerate(("Class I", "Class IIa", "Class IIb", "Class III", "LOE A", "LOE B")):
        cv.putText(img, label, (18, 48 + i * 34), cv.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1)
        cv.putText(img, "Strong", (130, 48 + i * 34), cv.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1)
    return img


def _make_colored_banner_logo_crop(h: int = 84, w: int = 345) -> np.ndarray:
    """Journal header banner logo (e.g. 345x84 Wiley/Elsevier masthead)."""
    img = np.full((h, w, 3), (140, 75, 25), dtype=np.uint8)
    cv.rectangle(img, (10, 14), (70, 70), (255, 255, 255), -1)
    cv.putText(img, "JOURNAL OF CLINICAL", (85, 48), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def _make_full_bleed_infographic_crop(h: int = 260, w: int = 320) -> np.ndarray:
    """Full-bleed colored vector graphic with flat fills and no natural texture."""
    img = np.full((h, w, 3), (235, 240, 248), dtype=np.uint8)
    cv.rectangle(img, (0, 0), (w, 70), (160, 90, 40), -1)
    cv.rectangle(img, (20, 95), (150, 235), (80, 175, 110), -1)
    cv.rectangle(img, (170, 95), (300, 235), (70, 120, 215), -1)
    cv.putText(img, "SUMMARY", (90, 45), cv.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return img


# ---------------------------------------------------------------------------
# 1. Panel Sweep: Pixel-Level Experimental vs Non-Experimental Crop Filter
# ---------------------------------------------------------------------------


def test_pixel_crop_filter_preserves_experimental_modalities() -> None:
    for name, img, mod in (
        ("western_blot", _make_western_blot_crop(), "blot"),
        ("fluorescence", _make_fluorescence_microscopy_crop(), "microscopy"),
        ("histology_he", _make_histology_he_crop(), "histology"),
        ("facs_dotplot", _make_facs_dotplot_crop(), "figure"),
    ):
        ok, reason, metrics = panel.assess_crop_experimental(img, modality=mod)
        assert ok, f"experimental {name} was falsely rejected ({reason}): {metrics}"
        assert reason is None


def test_pixel_crop_filter_rejects_schematics_tables_and_logos() -> None:
    cases = [
        ("vector_schematic", _make_vector_schematic_crop(), "figure", "flat_vector_schematic"),
        ("guideline_table", _make_guideline_table_crop(), "figure", "bimodal_table_or_lineart"),
        ("banner_logo", _make_colored_banner_logo_crop(), "figure", "banner_logo_crop"),
        ("infographic", _make_full_bleed_infographic_crop(), "figure", "flat_vector_graphic"),
        ("tiny_icon", np.full((80, 90, 3), 200, dtype=np.uint8), "figure", "tiny_icon_crop"),
    ]
    for name, img, mod, expected_reason in cases:
        ok, reason, metrics = panel.assess_crop_experimental(img, modality=mod)
        assert not ok, f"non-experimental {name} should have been rejected: {metrics}"
        assert reason == expected_reason, f"{name}: expected {expected_reason}, got {reason} ({metrics})"


# ---------------------------------------------------------------------------
# 2. Panel Sweep: Reviews, Guidelines, Editions, Captions, Benchmarks, Logos
# ---------------------------------------------------------------------------


def test_review_guideline_and_journal_filters() -> None:
    assert panel.is_review_or_guideline_title(
        "Electrocatalysts for the hydrogen evolution reaction in alkaline and neutral media. A comparative review"
    ) == "review_title"
    assert panel.is_review_or_guideline_title(
        "Recent Progress on Two-Dimensional Materials"
    ) == "review_title"
    assert panel.is_review_or_guideline_title(
        "Current and Emerging Methods for Ovarian Cancer Screening and Diagnostics: A Comprehensive Review."
    ) == "review_title"
    assert panel.is_review_or_guideline_title(
        "The 2024 phononic crystals roadmap"
    ) == "review_title"
    assert panel.is_review_or_guideline_title(
        "KDIGO 2021 Clinical Practice Guideline for the Management of Blood Pressure in Chronic Kidney Disease"
    ) == "guideline_or_consensus_title"
    assert panel.is_review_or_guideline_title(
        "2018 AHA/ACC Guideline on the Management of Blood Cholesterol: A Report of the American College of Cardiology/American Heart Association Task Force on Clinical Practice Guidelines"
    ) == "guideline_or_consensus_title"
    assert panel.is_review_or_guideline_title(
        "World Endometriosis Society consensus on the classification of endometriosis"
    ) == "guideline_or_consensus_title"
    assert panel.is_review_or_guideline_title(
        "6. Glycemic Targets: Standards of Medical Care in Diabetes—2020"
    ) == "guideline_or_consensus_title"

    # Primary experimental research studies must NOT be rejected
    assert panel.is_review_or_guideline_title(
        "Muscle-specific CRISPR/Cas9 dystrophin gene editing ameliorates pathophysiology in a mouse model for Duchenne muscular dystrophy"
    ) is None
    assert panel.is_review_or_guideline_title(
        "Retrospective chart review of 412 patients undergoing laparoscopic nephrectomy"
    ) is None

    # Review journals vs primary journals
    assert panel.is_review_journal("Progress in Materials Science")
    assert panel.is_review_journal("Nanotechnology Reviews")
    assert panel.is_review_journal("Applied Physics Reviews")
    assert panel.is_review_journal("Mater Sci Eng R Rep")
    assert panel.is_review_journal("Adv Colloid Interface Sci")
    assert panel.is_review_journal("Nature Reviews Cancer")
    assert not panel.is_review_journal("Physical Review Letters")
    assert not panel.is_review_journal("Phys Rev B")
    assert not panel.is_review_journal("Nature Communications")
    assert not panel.is_review_journal("Oncotarget")


def test_fuzzy_updated_edition_and_copublication_titles() -> None:
    assert panel.is_same_or_updated_edition_title(
        "Cancer of the cervix uteri",
        "Cancer of the cervix uteri: 2021 update",
    )
    assert panel.is_same_or_updated_edition_title(
        "2011 ACCF/AHA/HRS Focused Updates Incorporated Into the ACC/AHA/ESC 2006 Guidelines for the Management of Patients With Atrial Fibrillation",
        "ACC/AHA/ESC 2006 guidelines for the management of patients with atrial fibrillation: full text",
    )
    assert panel.is_same_or_updated_edition_title(
        "Updated standardized endpoint definitions for transcatheter aortic valve implantation: The Valve Academic Research Consortium-2 consensus document",
        "Updated standardized endpoint definitions for transcatheter aortic valve implantation: the Valve Academic Research Consortium-2 consensus document (VARC-2)",
    )
    assert not panel.is_same_or_updated_edition_title(
        "Mitochondrial fission regulates macrophage polarization in hepatocellular carcinoma",
        "Autophagy inhibition sensitizes colorectal cancer xenografts to oxaliplatin",
    )


def test_cross_journal_boilerplate_checklist_and_benchmark_guards() -> None:
    # Cross-journal CONSORT checkmark logo with identical extracted PDF hash suffix
    assert panel.is_pdf_page1_boilerplate(
        "4-mmc1-p15-259-08d79cf93a77.png",
        [1, 1, 128, 144],
        "3-41598_2022_9662_MOESM2_ESM-p1-403-08d79cf93a77.png",
        [1, 1, 128, 144],
        1.0,
        journal_a="Lancet Rheumatol",
        journal_b="Sci Rep",
    )
    # TRIPOD checklist logo in MOESM1/2 render PNG
    assert panel.is_pdf_page1_boilerplate(
        "3-41598_2025_8822_MOESM2_ESM-p1-render-0b624527bcd8.png",
        [1268, 34, 384, 100],
        "3-41598_2023_29105_MOESM1_ESM-p1-render-f31375b0757b.png",
        [1268, 34, 384, 100],
        1.0,
        journal_a="Sci Rep",
        journal_b="Sci Rep",
    )
    # Wiley abbreviated vs full journal name header logo on p3 vs p1 (same DOI stem 10.1111/jcpe)
    assert panel.is_pdf_page1_boilerplate(
        "article.pdf-p3-3.jpg",
        [0, 0, 345, 83],
        "0-PMC7027895.1.pdf-p1-1.jpg",
        [0, 0, 345, 83],
        0.976,
        journal_a="Journal Of Clinical Periodontology",
        journal_b="J Clin Periodontol",
        doi_a="10.1111/jcpe.13823",
        doi_b="10.1111/jcpe.13189",
    )
    # Cross-journal identical-box standalone Wiley badge (228x116)
    assert panel.is_pdf_page1_boilerplate(
        "2-PAI-31-454-g003.jpg",
        [0, 0, 228, 116],
        "5-ALL-77-2888-g006.jpg",
        [0, 0, 228, 116],
        1.0,
        journal_a="Pediatr Allergy Immunol",
        journal_b="Allergy",
    )
    # Genuine cross-paper microscopy subpanel reuse must NOT be treated as boilerplate
    assert not panel.is_pdf_page1_boilerplate(
        "41419_2017_218_Fig5_HTML.jpg",
        [120, 340, 280, 240],
        "41419_2018_955_Fig5_HTML.jpg",
        [410, 110, 280, 240],
        0.96,
        journal_a="Cell Death Dis",
        journal_b="Cell Death Dis",
        modality="microscopy",
    )

    # Shared CV benchmark journal & brain atlas detection
    assert panel.is_shared_benchmark_or_atlas(
        journal_a="Medical Image Analysis",
        journal_b="Sci Rep",
        title_a="Trainable COSFIRE filters for vessel delineation with application to retinal images",
    ) == "shared_cv_benchmark_journal"
    assert panel.is_shared_benchmark_or_atlas(
        journal_a="Sci Rep",
        journal_b="PLoS One",
        title_a="Deep segmentation of retinal vessels on DRIVE and STARE benchmarks",
    ) == "shared_benchmark_dataset"
    assert panel.is_shared_benchmark_or_atlas(
        journal_a="Nat Neurosci",
        journal_b="Nat Hum Behav",
        caption_b="Figure 4d. Cortical community division mapped on the Power 264 brain atlas.",
    ) == "shared_reference_atlas"
    assert panel.is_shared_benchmark_or_atlas(
        journal_a="Nat Commun",
        journal_b="Cell Death Dis",
        title_a="METTL3 drives tumor growth via m6A modification",
        title_b="YTHDF2 promotes breast cancer metastasis",
    ) is None


def test_xml_metadata_extraction_and_caption_filtering() -> None:
    xml_doc = ET.ElementTree(
        ET.fromstring(
            """
            <article article-type="review-article" xmlns:xlink="http://www.w3.org/1999/xlink">
              <front>
                <article-meta>
                  <article-categories>
                    <subj-group><subject>Review Article</subject></subj-group>
                  </article-categories>
                  <title-group>
                    <article-title>Hydrogel platforms for tissue engineering</article-title>
                  </title-group>
                  <contrib-group>
                    <contrib contrib-type="author"><name><surname>Zhang</surname></name></contrib>
                  </contrib-group>
                </article-meta>
              </front>
              <body>
                <fig id="f1">
                  <label>Fig. 3.</label>
                  <caption><p>Schematic illustration of the hydrogel synthesis. Reproduced with permission from Ref. [54].</p></caption>
                  <graphic xlink:href="gr3.jpg"/>
                </fig>
              </body>
            </article>
            """
        )
    )
    title, surnames, meta = panel._parse_xml_article_metadata(xml_doc)
    assert "hydrogel platforms" in title
    assert surnames == {"zhang"}
    assert meta["article_type"] == "review-article"
    assert "Review Article" in meta["subjects"]
    cap = panel._lookup_caption_for_figure(meta["captions"], "5-gr3_lrg.jpg")
    assert "Reproduced with permission" in cap
    assert panel.is_attributed_or_schematic_caption(cap) == "attributed_caption_reproduction"
    assert panel.is_non_primary_article_type(meta["article_type"], meta["subjects"])


def test_dino_reranker_pixel_filter_rejects_schematics_and_keeps_microscopy() -> None:
    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def get_outputs(self):
            return [SimpleNamespace(name="output")]

        def run(self, _outs, _feed):
            vec = np.zeros((1, 16), dtype=np.float32)
            vec[0, 0] = 1.0
            return [vec]

    reranker = panel.ForensicDinoReranker(session=_FakeSession())
    micro_a = _make_fluorescence_microscopy_crop(seed=10)
    micro_b = _make_fluorescence_microscopy_crop(seed=10)
    schem = _make_vector_schematic_crop()

    cands = [
        {
            "paper_a": "PMC100",
            "paper_b": "PMC200",
            "figure_a": "fig1.jpg",
            "figure_b": "fig2.jpg",
            "box_a": [10, 10, 240, 220],
            "box_b": [20, 30, 240, 220],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "modality": "microscopy",
            "score": 0.94,
        },
        {
            "paper_a": "PMC300",
            "paper_b": "PMC400",
            "figure_a": "fig1.jpg",
            "figure_b": "fig3.jpg",
            "box_a": [0, 0, 420, 300],
            "box_b": [0, 0, 420, 300],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "modality": "figure",
            "score": 0.99,
        },
    ]
    crops = {
        ("PMC100", "fig1.jpg"): micro_a,
        ("PMC200", "fig2.jpg"): micro_b,
        ("PMC300", "fig1.jpg"): schem,
        ("PMC400", "fig3.jpg"): schem,
    }
    kept = reranker.rerank_candidates(
        cands,
        crop_resolver=lambda c, s: crops[(c[f"paper_{s}"], c[f"figure_{s}"])],
        min_cos=0.65,
        filter_non_experimental=True,
    )
    assert [(c["paper_a"], c["paper_b"]) for c in kept] == [("PMC100", "PMC200")]


def test_filter_existing_new_hits_dry_run_and_apply_scratch_db(scratch_db) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        conn.execute("TRUNCATE scanner_hits, grade_s_candidates, papers CASCADE")
        conn.execute(
            """
            INSERT INTO grade_s_candidates (pmcid, title, journal, corpus_source) VALUES
                ('PMC_REV', 'A comprehensive review of cancer nanomedicine', 'Bioact Mater', 'pmc_oa'),
                ('PMC_PRI1', 'CRISPR editing restores dystrophin in mice', 'Nat Commun', 'pmc_oa'),
                ('PMC_PRI2', 'METTL3 regulates macrophage polarization in liver cancer', 'Cell Death Dis', 'pmc_oa'),
                ('PMC_PRI3', 'YTHDF2 promotes glioma progression via STAT3', 'Oncotarget', 'pmc_oa')
            """
        )
        ev_review = {
            "paper_a": "PMC_PRI1",
            "paper_b": "PMC_REV",
            "journal_a": "Nat Commun",
            "journal_b": "Bioact Mater",
            "figure_a": "fig1.jpg",
            "figure_b": "gr3.jpg",
            "box_a": [10, 20, 400, 300],
            "box_b": [10, 20, 400, 300],
            "score": 0.98,
            "sift_zncc": 0.97,
            "modality": "figure",
        }
        ev_logo = {
            "paper_a": "PMC_PRI2",
            "paper_b": "PMC_PRI3",
            "journal_a": "Pediatr Allergy Immunol",
            "journal_b": "Allergy",
            "figure_a": "2-PAI-31-454-g003.jpg",
            "figure_b": "5-ALL-77-2888-g006.jpg",
            "box_a": [0, 0, 228, 116],
            "box_b": [0, 0, 228, 116],
            "score": 1.0,
            "sift_zncc": 1.0,
            "modality": "figure",
        }
        ev_real = {
            "paper_a": "PMC_PRI2",
            "paper_b": "PMC_PRI3",
            "journal_a": "Cell Death Dis",
            "journal_b": "Oncotarget",
            "figure_a": "41419_2022_fig4.jpg",
            "figure_b": "oncotarget_fig2.jpg",
            "box_a": [120, 80, 260, 220],
            "box_b": [340, 210, 260, 220],
            "score": 0.96,
            "sift_zncc": 0.95,
            "modality": "microscopy",
        }
        for idx, (pid, ev) in enumerate(
            [("PMC_PRI1", ev_review), ("PMC_PRI2", ev_logo), ("PMC_PRI2", ev_real)], start=1
        ):
            conn.execute(
                """
                INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, %s, 'batch_v17/cross_paper_image_reuse', 0.98, 'new', 'test', %s::jsonb, FALSE)
                """,
                (idx, pid, json.dumps(ev)),
            )
        conn.commit()

    # Dry-run must not mutate DB
    dry = panel.filter_existing_new_hits(apply=False)
    assert dry["total_checked"] == 3
    assert dry["would_dismiss"] == 2
    assert dry["dismissed"] == 0
    assert dry["kept"] == 1
    assert dry["reasons"] == {"review_title": 1, "pdf_or_logo_boilerplate": 1}

    # Apply dismisses the 2 FP rows and preserves the 1 real microscopy hit
    applied = panel.filter_existing_new_hits(apply=True)
    assert applied["dismissed"] == 2
    assert applied["kept"] == 1
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        statuses = {
            r["id"]: (r["status"], (r["source_metadata"] or {}).get("dismiss_reason"))
            for r in conn.execute("SELECT id, status, source_metadata FROM scanner_hits ORDER BY id")
        }
    assert statuses[1] == ("dismissed", "prescreen_review_title")
    assert statuses[2] == ("dismissed", "prescreen_pdf_or_logo_boilerplate")
    assert statuses[3] == ("new", None)


# ---------------------------------------------------------------------------
# 3. Numeric Sweep: Tightened column_affine & Retired Rule Gating
# ---------------------------------------------------------------------------


def test_numeric_column_affine_preserves_true_rescaled_experimental_data() -> None:
    rng = np.random.default_rng(12345)
    # 24-point irregular experimental / PRNG measurement sequence (matching confirmed critical findings)
    x_a = rng.normal(loc=10.0, scale=3.5, size=24)
    # Exact affine rescaling with realistic 5-sig-fig workbook rounding
    x_b = np.round(0.849673 * x_a + 4.098039, 5)
    res = num.verify_column_affine_gate(x_a, x_b, header_a="US healthy rat", header_b="EFRET")
    assert res is not None
    assert res["rule"] == num.RULE_COLUMN_AFFINE
    assert res["mode"] == "affine"
    assert res["n_aligned"] == 24
    assert res["r2"] >= 0.9995
    assert res["corr_d2"] >= 0.999


def test_numeric_column_affine_rejects_smooth_monotonic_periodic_short_and_ref_standards() -> None:
    # 1. Smooth monotone exponential projection with slight rounding jitter (30 pts)
    t = np.linspace(0.0, 3.0, 30)
    smooth_a = np.round(np.exp(0.9 * t) + 0.002 * np.sin(5.0 * t), 5)
    smooth_b = np.round(2.5 * smooth_a - 1.2, 5)
    assert num.verify_column_affine_gate(smooth_a, smooth_b) is None

    # 2. Smooth non-monotonic analytic peak (Gauss-Lorentz XPS lineshape)
    g = np.linspace(-4.0, 4.0, 40)
    peak_a = 100.0 * np.exp(-0.5 * g * g) + 20.0 / (1.0 + g * g)
    peak_b = 1.7 * peak_a + 5.0
    assert num.verify_column_affine_gate(peak_a, peak_b) is None

    # 3. Repeating period-3 block (isotopologue/replicate cycle coincidence)
    rng = np.random.default_rng(7)
    base_cycle = np.tile(np.array([0.57, 0.26, 0.117]), 10)
    per_a = base_cycle + rng.normal(0.0, 0.001, size=base_cycle.size)
    per_b = 0.15 * per_a + 0.02
    assert num.verify_column_affine_gate(per_a, per_b) is None

    # 4. Short 14-point slice (below VERIFY_MIN_ALIGNED_N = 18)
    short_a = rng.normal(5.0, 2.0, size=14)
    short_b = 2.0 * short_a + 1.0
    assert num.verify_column_affine_gate(short_a, short_b) is None

    # 5. Reference foil / COSMIC signature header guard
    irr_a = rng.normal(1.0, 0.4, size=32)
    irr_b = 1.66 * irr_a + 0.1
    assert num.verify_column_affine_gate(irr_a, irr_b, header_a="Ru-foil", header_b="Ru foil") is None
    assert num.verify_column_affine_gate(irr_a, irr_b, header_a="SBS5", header_b="Signature 5") is None

    # 6. Extreme slope artifact (e.g. slope = 2e6)
    assert num.verify_column_affine_gate(irr_a, 2e6 * irr_a + 3.0) is None


def test_numeric_pre_gate_rejects_temp_dirs_and_shared_repo_files() -> None:
    rej: dict[str, int] = {
        "temp_paper_id": 0,
        "shared_repo_file": 0,
        "same_paper": 0,
        "same_doi": 0,
        "correction_or_retraction": 0,
        "public_benchmark": 0,
        "duplicate_title_preprint": 0,
    }
    # Temp staging directory artifact (paper_b = tmpc2x3ciue)
    assert (
        num._pre_gate_pair(
            {"paper_id": "PMID39934334", "asset": "pub10-41556_2024_1598.xlsx"},
            {"paper_id": "tmpc2x3ciue", "asset": "pub10-41556_2024_1598.xlsx"},
            title_sim_threshold=0.88,
            rejected=rej,
        )
        is None
    )
    assert rej["temp_paper_id"] == 1

    # Shared GitHub/Zenodo repo CSVs on both sides
    assert (
        num._pre_gate_pair(
            {"paper_id": "PMID36536243", "asset": "repo-2-inter_observer_metrics.csv", "doi": "10.1038/a"},
            {"paper_id": "PMID38519748", "asset": "repo-2-inter_observer_metrics.csv", "doi": "10.1038/b"},
            title_sim_threshold=0.88,
            rejected=rej,
        )
        is None
    )
    assert rej["shared_repo_file"] == 1

    # One-sided shared reference repo file (e.g. IPCC/FAO/GFD)
    assert (
        num._pre_gate_pair(
            {"paper_id": "PMC100", "asset": "repo-17-gfd_qcdatabase_2019.csv", "doi": "10.1038/a"},
            {"paper_id": "PMC200", "asset": "pub1-41586_2021_3695_MOESM2_ESM.xlsx", "doi": "10.1038/b"},
            title_sim_threshold=0.88,
            rejected=rej,
        )
        is None
    )
    assert rej["shared_repo_file"] == 2

    # Clean primary publisher Source Data pair passes pre-gate
    auth = num._pre_gate_pair(
        {
            "paper_id": "PMC11081260",
            "asset": "1-pone.0302931.s001.xlsx",
            "doi": "10.1371/journal.pone.0302931",
            "title_norm": "business study performance",
            "authors_json": json.dumps(["Wang"]),
        },
        {
            "paper_id": "PMID33568811",
            "asset": "pub1-41586_2021_3200_MOESM19_ESM.xlsx",
            "doi": "10.1038/s41586-021-03200-3",
            "title_norm": "cooperative epithelial phagocytosis",
            "authors_json": json.dumps(["Hoijman"]),
        },
        title_sim_threshold=0.88,
        rejected=rej,
    )
    assert auth is not None
    assert auth["author_relation"] == "unrelated_authors"


def test_numeric_query_and_verify_skips_retired_rules_by_default(tmp_path: Path) -> None:
    idx_dir = tmp_path / "index"
    idx_dir.mkdir()
    (idx_dir / "manifest.json").write_text("{}", encoding="utf-8")

    # Minimal genealogy + curve candidate tables (retired rules) and empty shingle candidates
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "paper_a": "PMC1",
                    "paper_b": "PMC2",
                    "book_a": "b1",
                    "book_b": "b2",
                    "file_sha256_df": 0,
                    "workbook_uid_df": 2,
                    "styles_sha256_df": 0,
                    "calc_chain_sha256_df": 0,
                    "theme_sha256_df": 0,
                    "created_creator_df": 0,
                }
            ]
        ),
        str(idx_dir / "genealogy_candidates.parquet"),
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "book_id": "b1",
                    "paper_id": "PMC1",
                    "asset": "a.xlsx",
                    "doi": "10.1038/a",
                    "title_norm": "first paper",
                    "journal": "Nature",
                    "year": 2024,
                    "authors_json": '["Alpha"]',
                    "article_type": "research-article",
                    "public_benchmark_tag": "",
                    "file_sha256": "aaa",
                    "workbook_uid": "{GUID-1}",
                    "styles_sha256": "",
                    "calc_chain_sha256": "",
                    "theme_sha256": "",
                    "dc_creator_norm": "alice",
                    "created_ts_sec": 1700000000,
                    "sheet_names_sig": "fig1a|fig1b",
                },
                {
                    "book_id": "b2",
                    "paper_id": "PMC2",
                    "asset": "b.xlsx",
                    "doi": "10.1038/b",
                    "title_norm": "second paper",
                    "journal": "Nature",
                    "year": 2024,
                    "authors_json": '["Beta"]',
                    "article_type": "research-article",
                    "public_benchmark_tag": "",
                    "file_sha256": "bbb",
                    "workbook_uid": "{GUID-1}",
                    "styles_sha256": "",
                    "calc_chain_sha256": "",
                    "theme_sha256": "",
                    "dc_creator_norm": "bob",
                    "created_ts_sec": 1700000000,
                    "sheet_names_sig": "fig2a|fig2b",
                },
            ]
        ),
        str(idx_dir / "meta.parquet"),
    )

    summary_default = num.query_and_verify(tmp_path, enrich_db=False)
    assert summary_default["verified_hits"] == 0
    assert summary_default["rejected_counts"]["retired_rule_skipped"] == 1

    summary_opt_in = num.query_and_verify(tmp_path, enrich_db=False, include_retired_rules=True)
    assert summary_opt_in["verified_hits"] == 1
    assert summary_opt_in["hits_by_rule"] == {num.RULE_WORKBOOK_GENEALOGY: 1}
