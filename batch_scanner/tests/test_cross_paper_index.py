"""Unit and synthetic end-to-end tests for Phase 2 Cross-Paper Visual Indexer."""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from batch_scanner import panel_index as pi
from scripts import cross_paper_index as cpi
from scripts import export_sscd_onnx as exp_sscd


# ---------------------------------------------------------------------------
# Synthetic biomedical figure generators (deterministic, high-entropy)
# ---------------------------------------------------------------------------


def make_micrograph(seed: int = 1, size: int = 240) -> np.ndarray:
    """Textured brightfield/H&E-like micrograph with rich SIFT & DCT structure."""
    rng = np.random.default_rng(seed)
    img = rng.normal(140.0, 14.0, (size, size, 3)).astype(np.float32)
    # Soft spatial background gradient
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / float(size)
    img[:, :, 0] += 18.0 * np.sin(3.0 * xx + seed)
    img[:, :, 2] += 16.0 * np.cos(2.5 * yy + seed)
    for _ in range(220):
        cx = int(rng.integers(10, size - 10))
        cy = int(rng.integers(10, size - 10))
        r = int(rng.integers(4, 15))
        col = tuple(float(v) for v in rng.uniform(25, 225, 3))
        cv.circle(img, (cx, cy), r, col, -1)
        cv.circle(
            img,
            (cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-2, 3))),
            max(2, r // 3),
            (235.0, 220.0, 210.0),
            -1,
        )
    for _ in range(70):
        p1 = tuple(int(v) for v in rng.integers(8, size - 8, 2))
        p2 = (
            int(np.clip(p1[0] + rng.integers(-40, 40), 4, size - 4)),
            int(np.clip(p1[1] + rng.integers(-40, 40), 4, size - 4)),
        )
        col = tuple(float(v) for v in rng.uniform(30, 180, 3))
        cv.line(img, p1, p2, col, 1, cv.LINE_AA)
    blurred = cv.GaussianBlur(img, (0, 0), 0.9) + rng.normal(0.0, 3.0, img.shape)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def make_fluorescence(seed: int = 7, channel: str = "G", size: int = 220) -> np.ndarray:
    """Dark-background fluorescence micrograph in pure G (GFP) or R (RFP) or B (DAPI)."""
    rng = np.random.default_rng(seed)
    plane = rng.normal(14.0, 5.0, (size, size)).astype(np.float32)
    for _ in range(200):
        cx = int(rng.integers(10, size - 10))
        cy = int(rng.integers(10, size - 10))
        r = int(rng.integers(4, 13))
        cv.circle(plane, (cx, cy), r, float(rng.uniform(75, 210)), -1)
        cv.circle(plane, (cx + 1, cy - 1), max(2, r // 3), float(rng.uniform(180, 250)), -1)
    for _ in range(60):
        p1 = tuple(int(v) for v in rng.integers(8, size - 8, 2))
        p2 = (
            int(np.clip(p1[0] + rng.integers(-35, 35), 4, size - 4)),
            int(np.clip(p1[1] + rng.integers(-35, 35), 4, size - 4)),
        )
        cv.line(plane, p1, p2, float(rng.uniform(60, 160)), 1, cv.LINE_AA)
    u8 = np.clip(
        cv.GaussianBlur(plane, (0, 0), 1.0) + rng.normal(12.0, 4.0, plane.shape),
        0,
        255,
    ).astype(np.uint8)
    # Add faint realistic background sensor floor across all channels so raw entropy >= 3.5.
    bg = np.clip(rng.normal(6.0, 2.5, (size, size)), 0, 25).astype(np.uint8)
    ch_map = {"B": [u8, bg, bg], "G": [bg, u8, bg], "R": [bg, bg, u8]}
    return cv.merge(ch_map[channel])


def recolor_gfp_to_rfp(gfp_bgr: np.ndarray, gamma: float = 0.82) -> np.ndarray:
    """Recolor a pure green (GFP) panel into pure red (RFP) with gamma shift."""
    g = gfp_bgr[:, :, 1].astype(np.float32) / 255.0
    r_new = np.clip(255.0 * (g**gamma), 0, 255).astype(np.uint8)
    b_low = gfp_bgr[:, :, 0]
    return cv.merge([b_low, b_low.copy(), r_new])


def make_western_blot(seed: int = 33, h: int = 64, w: int = 256) -> np.ndarray:
    """Horizontal Western blot strip (4:1 aspect) with realistic film grain and bands."""
    rng = np.random.default_rng(seed)
    img = rng.normal(205.0, 9.0, (h, w)).astype(np.float32)
    xs = np.linspace(0.0, 1.0, w)[None, :]
    ys = np.linspace(0.0, 1.0, h)[:, None]
    img += 10.0 * np.sin(4.5 * xs + seed) + 5.0 * np.cos(3.0 * ys)
    yy, xx = np.ogrid[:h, :w]
    for lane in range(5):
        cx = int(26 + lane * 50 + rng.integers(-7, 7))
        cy = int(32 + rng.integers(-8, 8))
        rx = float(rng.uniform(10.0, 17.0))
        ry = float(rng.uniform(4.5, 8.5))
        strength = float(rng.uniform(75.0, 160.0))
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        img -= strength * blob
    # Fine film speckle grain (preserved under H-flip and monotonic gamma!)
    grain = cv.GaussianBlur(rng.normal(0.0, 7.5, (h, w)).astype(np.float32), (3, 3), 0.6)
    img = cv.GaussianBlur(img, (0, 0), 0.7) + grain
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv.cvtColor(u8, cv.COLOR_GRAY2BGR)


def make_bilevel_vector_art(size: int = 200) -> np.ndarray:
    """Flat white canvas with pure black box & lines (should be filtered out)."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    cv.rectangle(img, (20, 20), (180, 180), (0, 0, 0), 2)
    cv.line(img, (20, 100), (180, 100), (0, 0, 0), 2)
    cv.putText(img, "ABC", (55, 85), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    return img


def make_composite_on_white(panels: list[np.ndarray], pad: int = 24) -> np.ndarray:
    """Place panels cleanly on a white figure canvas separated by white gutters."""
    total_w = max(p.shape[1] for p in panels) + 2 * pad
    total_h = sum(p.shape[0] for p in panels) + (len(panels) + 1) * pad
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    y = pad
    for p in panels:
        ph, pw = p.shape[:2]
        canvas[y : y + ph, pad : pad + pw] = p
        y += ph + pad
    return canvas


# ---------------------------------------------------------------------------
# 1. Stage-1 PanelIndexEmitter Parquet Roundtrip & Filtering Tests
# ---------------------------------------------------------------------------


def test_panel_emitter_parquet_roundtrip_and_filters(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    micro = make_micrograph(seed=101)
    gfp = make_fluorescence(seed=102, channel="G")
    blot = make_western_blot(seed=103, h=64, w=256)
    vector_art = make_bilevel_vector_art()
    flat_panel = np.full((180, 180, 3), 120, dtype=np.uint8)

    fig_combo = make_composite_on_white([micro, blot])
    emb = pi.VisualEmbedder()
    assert emb.embedder_version == pi.DCT_FALLBACK_EMBEDDER_VERSION

    with pi.PanelIndexEmitter(shard_dir, embedder=emb, flush_every_papers=1) as emitter:
        n1 = emitter.add_paper(
            {
                "paper_id": "PMC100001",
                "doi": "https://doi.org/10.1000/Alpha.1",
                "year": 2024,
                "journal": "Nat Cell Biol",
                "title": "Autophagy regulates tumor progression!",
                "authors": [{"name": "Alice Smith", "surname": "Smith", "orcid": "0000-0001-2345-6789"}],
            },
            {
                "fig1.png": fig_combo,
                "fig2_fl.png": gfp,
                "ga1.png": micro,  # Graphical abstract -> MUST be skipped
                "fig3_vec.png": vector_art,  # Bilevel vector art -> MUST be skipped
                "fig4_flat.png": flat_panel,  # Low entropy flat -> MUST be skipped
                "fig5_reprint.png": micro,  # Reprint caption -> MUST be skipped
            },
            captions_by_name={
                "fig1.png": "Histology and Western blot analysis.",
                "fig2_fl.png": "GFP fluorescence microscopy.",
                "fig5_reprint.png": "Corrected figure reproducing original panel.",
            },
        )
        assert n1 >= 4  # micro(rgb), blot(rgb+blot_dct), gfp(rgb), gfp(G)
        assert len(emitter.written_shards) == 1

    table = pi.read_parquet_shards(shard_dir)
    expected_cols = {
        "panel_id",
        "paper_id",
        "doi",
        "year",
        "journal",
        "title_norm",
        "authors_json",
        "article_type",
        "figure",
        "x",
        "y",
        "w",
        "h",
        "modality",
        "channel",
        "sha256",
        "phash64",
        "dhash64",
        "entropy",
        "white_frac",
        "is_dark_fl",
        "embedder_version",
        "vec_i8",
        "blot_dct_i8",
        "source_path",
    }
    assert expected_cols.issubset(set(table.column_names))
    assert table.schema.metadata[b"embedder_version"] == pi.DCT_FALLBACK_EMBEDDER_VERSION.encode()

    rows = table.to_pylist()
    figs = {r["figure"] for r in rows}
    assert figs == {"fig1.png", "fig2_fl.png"}  # ga1, vec, flat, reprint all filtered!

    # Check normalized metadata fields
    for r in rows:
        assert r["paper_id"] == "PMC100001"
        assert r["doi"] == "10.1000/alpha.1"
        assert r["title_norm"] == "autophagy regulates tumor progression"
        assert r["embedder_version"] == pi.DCT_FALLBACK_EMBEDDER_VERSION
        assert len(r["vec_i8"]) == pi.EMBED_DIM
        assert all(-128 <= v <= 127 for v in r["vec_i8"])
        assert r["entropy"] >= 3.5

    # Check blot |DCT| descriptor present ONLY on wide blot strip
    blot_rows = [r for r in rows if r["modality"] == "blot"]
    assert len(blot_rows) == 1
    assert blot_rows[0]["blot_dct_i8"] is not None
    assert len(blot_rows[0]["blot_dct_i8"]) == pi.BLOT_DCT_DIM

    micro_rows = [r for r in rows if r["figure"] == "fig1.png" and r["modality"] != "blot"]
    assert len(micro_rows) == 1
    assert micro_rows[0]["blot_dct_i8"] is None

    # Check cross-channel IF view emitted for active G channel
    fl_channels = {r["channel"] for r in rows if r["figure"] == "fig2_fl.png"}
    assert {"rgb", "G"}.issubset(fl_channels)
    assert all(r["is_dark_fl"] for r in rows if r["figure"] == "fig2_fl.png")


def test_read_parquet_shards_rejects_mixed_embedder_versions(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    s1 = tmp_path / "s1.parquet"
    s2 = tmp_path / "s2.parquet"
    schema = pi.get_panel_arrow_schema()

    def _write_one(dest: Path, ver: str) -> None:
        row = {
            "panel_id": f"p_{ver}",
            "paper_id": "PMC1",
            "doi": "",
            "year": 2024,
            "journal": "",
            "title_norm": "",
            "authors_json": "[]",
            "article_type": "research-article",
            "figure": "f.png",
            "x": 0,
            "y": 0,
            "w": 100,
            "h": 100,
            "modality": "microscopy",
            "channel": "rgb",
            "sha256": "abc",
            "phash64": 1,
            "dhash64": 2,
            "entropy": 5.0,
            "white_frac": 0.1,
            "is_dark_fl": False,
            "embedder_version": ver,
            "vec_i8": [0] * pi.EMBED_DIM,
            "blot_dct_i8": None,
            "source_path": "",
        }
        t = pa.Table.from_pylist(
            [row],
            schema=schema.with_metadata({b"embedder_version": ver.encode("utf-8")}),
        )
        pq.write_table(t, str(dest))

    _write_one(s1, pi.SSCD_EMBEDDER_VERSION)
    _write_one(s2, pi.DCT_FALLBACK_EMBEDDER_VERSION)

    with pytest.raises(ValueError, match="Mixed embedder_version"):
        pi.read_parquet_shards(tmp_path)

    with pytest.raises(ValueError, match="Embedder version mismatch"):
        pi.read_parquet_shards(s1, expected_embedder_version=pi.DCT_FALLBACK_EMBEDDER_VERSION)


def test_visual_embedder_strict_no_fallback_error():
    with pytest.raises(FileNotFoundError):
        pi.VisualEmbedder(model_path="/nonexistent/sscd.onnx", allow_fallback=False)


# ---------------------------------------------------------------------------
# 2. AnnIndex Backend Equivalence (USearch HNSW i8 vs Numpy Fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_numpy", [False, True])
def test_ann_index_save_load_and_single_row_search(tmp_path: Path, force_numpy: bool):
    rng = np.random.default_rng(42)
    vecs = pi.quantize_l2_int8(rng.normal(size=(12, 64)).astype(np.float32))
    keys = np.arange(100, 112, dtype=np.uint64)

    idx = cpi.AnnIndex(64, force_numpy=force_numpy)
    if force_numpy:
        assert idx.backend == "numpy"
    elif cpi._try_import_usearch() is not None:
        assert idx.backend == "usearch"
    else:
        assert idx.backend == "numpy"
    idx.add(keys, vecs)
    assert len(idx) == 12

    idx_path = tmp_path / f"test_{idx.backend}.usearch"
    idx.save(idx_path)

    loaded = cpi.AnnIndex(64, force_numpy=force_numpy)
    loaded.load(idx_path, mmap=True)
    assert len(loaded) == 12

    # Single-row query (tests USearch Matches vs BatchMatches edge case) with k > N
    q_keys, q_sims, q_counts = loaded.search(vecs[:1], k=20)
    assert q_keys.shape == (1, 12)
    assert int(q_counts[0]) == 12
    assert int(q_keys[0, 0]) == 100
    assert float(q_sims[0, 0]) > 0.99

    # Multi-row batch query
    b_keys, b_sims, b_counts = loaded.search(vecs[:4], k=3)
    assert b_keys.shape == (4, 3)
    assert list(b_keys[:, 0]) == [100, 101, 102, 103]
    assert np.all(b_sims[:, 0] > 0.99)
    assert np.all(b_counts == 3)


# ---------------------------------------------------------------------------
# 3. D4 Asymmetric Cross-Paper Retrieval + End-to-End Verification Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_numpy", [False, True])
def test_d4_asymmetric_cross_paper_retrieval_and_verification(
    tmp_path: Path, force_numpy: bool
):
    """End-to-end synthetic corpus test:
    - Paper A: micrograph P + GFP green panel F + Western blot B (4:1 aspect)
    - Paper B: P rotated 90 deg + hflip + brightness shifted
    - Paper C: F recolored GFP green -> RFP red + gamma shifted
    - Paper D: B horizontally flipped + gamma adjusted
    - Papers E, F: unrelated distractors
    """
    img_root = tmp_path / "images"
    shard_dir = tmp_path / "shards"
    index_dir = tmp_path / "index"
    cs_dir = tmp_path / "contact_sheets"

    p_orig = make_micrograph(seed=11)
    p_rot_flip_bright = np.clip(
        np.rot90(p_orig, 1)[:, ::-1].astype(np.float32) * 1.15 + 16.0, 0, 255
    ).astype(np.uint8)

    f_gfp = make_fluorescence(seed=22, channel="G")
    f_rfp = recolor_gfp_to_rfp(f_gfp, gamma=0.82)

    b_orig = make_western_blot(seed=33, h=64, w=256)
    b_flip_gamma = np.clip(
        255.0 * ((b_orig[:, ::-1].astype(np.float32) / 255.0) ** 1.6), 0, 255
    ).astype(np.uint8)

    d_micro = make_micrograph(seed=91)
    d_blot = make_western_blot(seed=92, h=64, w=256)

    corpus = [
        (
            {
                "paper_id": "PMC_A",
                "doi": "10.1000/paper.a",
                "year": 2022,
                "journal": "Cell Death Dis",
                "title": "Oncogenic signaling in hepatocellular carcinoma",
                "authors": ["Alice Chen", "Bob Patel"],
            },
            {"fig1_micro.png": p_orig, "fig2_gfp.png": f_gfp, "fig3_blot.png": b_orig},
        ),
        (
            {
                "paper_id": "PMC_B",
                "doi": "10.1000/paper.b",
                "year": 2023,
                "journal": "Theranostics",
                "title": "Metabolic reprogramming in pancreatic adenocarcinoma",
                "authors": ["Carlos Rivera", "Diana Novak"],
            },
            {"fig4_rotflip.png": p_rot_flip_bright},
        ),
        (
            {
                "paper_id": "PMC_C",
                "doi": "10.1000/paper.c",
                "year": 2024,
                "journal": "Mol Cancer",
                "title": "Immune checkpoint blockade in melanoma models",
                "authors": ["Elena Rossi", "Frank Weber"],
            },
            {"fig2_rfp.png": f_rfp},
        ),
        (
            {
                "paper_id": "PMC_D",
                "doi": "10.1000/paper.d",
                "year": 2024,
                "journal": "Redox Biol",
                "title": "Oxidative stress pathways in renal fibrosis",
                "authors": ["Grace Kim", "Henry Okafor"],
            },
            {"fig5_blot_flip.png": b_flip_gamma},
        ),
        (
            {
                "paper_id": "PMC_E",
                "doi": "10.1000/paper.e",
                "year": 2024,
                "journal": "PLoS One",
                "title": "Unrelated distraction study of lung epithelium",
                "authors": ["Ivan Petrov"],
            },
            {"fig1_other.png": d_micro, "fig2_other_blot.png": d_blot},
        ),
    ]

    with pi.PanelIndexEmitter(shard_dir, flush_every_papers=10) as emitter:
        for meta, figs in corpus:
            pdir = img_root / meta["paper_id"]
            pdir.mkdir(parents=True, exist_ok=True)
            src_paths = {}
            for fname, arr in figs.items():
                fp = pdir / fname
                assert cv.imwrite(str(fp), arr)
                src_paths[fname] = str(fp)
            emitter.add_paper(meta, figs, source_paths_by_name=src_paths)

    manifest = cpi.build_index_from_shards(shard_dir, index_dir, force_numpy=force_numpy)
    assert manifest["visual_count"] >= 7
    assert manifest["blot_count"] >= 3

    loaded_idx = cpi.CrossPaperIndex(index_dir, mmap=True)
    raw_cands = cpi.query_index_with_shards(
        loaded_idx,
        shard_dir,
        top_k=10,
        min_cos_visual=0.62,
        min_cos_blot=0.72,
        d4_expand=True,
        image_root=img_root,
    )
    gated = cpi.filter_cross_paper_candidates(raw_cands, max_paper_degree=15)
    assert len(gated["hub_clusters"]) == 0

    fetcher = cpi.LazyFigureFetcher(image_root=img_root)
    hits, sheets = cpi.verify_candidates_batch(
        gated["candidates"], fetcher=fetcher, contact_sheet_dir=cs_dir
    )

    # Expect all 3 true pairs verified and zero false positives with distractor PMC_E.
    pairs_by_scanner = {
        (tuple(sorted([h["evidence_json"]["paper_a"], h["evidence_json"]["paper_b"]])), h["scanner_name"]): h
        for h in hits
    }
    assert (("PMC_A", "PMC_B"), "cross_corpus/panel_reuse") in pairs_by_scanner
    assert (("PMC_A", "PMC_C"), "cross_corpus/if_channel_reuse") in pairs_by_scanner
    assert (("PMC_A", "PMC_D"), "cross_corpus/blot_reuse") in pairs_by_scanner
    assert all("PMC_E" not in pair for pair, _ in pairs_by_scanner)

    # Check D4 transform and author stratification metadata on hit payloads
    ab_hit = pairs_by_scanner[(("PMC_A", "PMC_B"), "cross_corpus/panel_reuse")]
    assert ab_hit["evidence_json"]["author_relation"] == "unrelated_authors"
    assert ab_hit["evidence_json"]["priority"] == 1
    assert ab_hit["evidence_json"]["d4_transform"].startswith("hflip_")
    assert ab_hit["evidence_json"]["verification"]["mirror"] is True

    ac_hit = pairs_by_scanner[(("PMC_A", "PMC_C"), "cross_corpus/if_channel_reuse")]
    assert ac_hit["evidence_json"]["verification"]["hp_zncc"] >= 0.72

    ad_hit = pairs_by_scanner[(("PMC_A", "PMC_D"), "cross_corpus/blot_reuse")]
    assert ad_hit["evidence_json"]["verification"]["method"] == "rank_ecc_blot"
    assert ad_hit["evidence_json"]["verification"]["mirror"] is True

    # Contact sheet rendered cleanly
    assert len(sheets) == 1 and sheets[0].is_file()
    sheet_img = cv.imread(str(sheets[0]))
    assert sheet_img is not None and sheet_img.shape[0] > 0 and sheet_img.shape[1] > 0


# ---------------------------------------------------------------------------
# 4. Hub-Degree Quarantine Test (20-Paper Stock Icon vs Genuine 2-Paper Reuse)
# ---------------------------------------------------------------------------


def test_hub_degree_quarantine_isolates_stock_icon_and_keeps_genuine_pair(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    index_dir = tmp_path / "index"

    stock_icon = make_micrograph(seed=555)
    genuine_reuse = make_micrograph(seed=777)

    hub_topics = [
        "Macrophage polarization in hepatic steatosis",
        "CRISPR screening of pancreatic organoids",
        "Mitophagy dynamics during ischemic stroke",
        "Vascular endothelial growth factor blockade",
        "Synaptic pruning in adolescent prefrontal cortex",
        "Epigenetic silencing of tumor suppressor loci",
        "Gut microbiome metabolites in ulcerative colitis",
        "Hematopoietic stem cell niche remodeling",
        "Cardiac fibroblast activation after myocardial infarction",
        "Renal tubular epithelial senescence pathways",
        "Pulmonary surfactant lipid homeostasis in neonates",
        "Osteoclast differentiation under mechanical loading",
        "Retinal ganglion cell survival in glaucoma models",
        "T cell exhaustion in chronic viral infection",
        "Adipose tissue thermogenesis via brown fat uncoupling",
        "Bone marrow mesenchymal stromal cell paracrine signaling",
        "Chondrocyte extracellular matrix degradation in arthritis",
        "Melanocyte lineage commitment in zebrafish embryos",
        "Alveolar type II cell regeneration after influenza",
        "Schwann cell myelination in peripheral nerve injury",
    ]
    with pi.PanelIndexEmitter(shard_dir, flush_every_papers=50) as emitter:
        # 20 unrelated papers all embedding the exact same stock "BioRender" graphic
        for i, topic in enumerate(hub_topics):
            emitter.add_paper(
                {
                    "paper_id": f"PMC_HUB_{i:02d}",
                    "doi": f"10.2000/hub.{i}",
                    "year": 2023,
                    "journal": "Front Oncol",
                    "title": topic,
                    "authors": [f"Author{i} Surname{i}"],
                },
                {"fig1_icon.png": stock_icon},
            )
        # 2 unrelated papers sharing a genuinely reused unique micrograph
        emitter.add_paper(
            {
                "paper_id": "PMC_TRUE_1",
                "doi": "10.3000/true.1",
                "year": 2023,
                "journal": "Mol Cancer",
                "title": "Glioblastoma stem cell invasion assay",
                "authors": ["Maria Lopez"],
            },
            {"fig2_panel.png": genuine_reuse},
        )
        emitter.add_paper(
            {
                "paper_id": "PMC_TRUE_2",
                "doi": "10.3000/true.2",
                "year": 2024,
                "journal": "Cell Death Dis",
                "title": "Colorectal metastasis migration analysis",
                "authors": ["Kenji Takahashi"],
            },
            {"fig3_panel.png": genuine_reuse},
        )

    cpi.build_index_from_shards(shard_dir, index_dir)
    loaded = cpi.CrossPaperIndex(index_dir, mmap=True)
    # top_k=25 so every hub panel sees all 19 other hub papers (> max_paper_degree=15)
    raw = cpi.query_index_with_shards(loaded, shard_dir, top_k=25, min_cos_visual=0.80)
    gated = cpi.filter_cross_paper_candidates(raw, max_paper_degree=15)

    # All 20 hub papers quarantined into 1 hub cluster, 0 hub pairs emitted!
    assert len(gated["hub_clusters"]) == 1
    cluster = gated["hub_clusters"][0]
    assert cluster["paper_count"] == 20
    assert cluster["max_paper_degree"] == 19
    assert gated["rejected_counts"]["hub_quarantined"] > 0

    # Only the genuine 2-paper reuse survives!
    surviving_pairs = {
        tuple(sorted([c["paper_a"], c["paper_b"]])) for c in gated["candidates"]
    }
    assert surviving_pairs == {("PMC_TRUE_1", "PMC_TRUE_2")}


# ---------------------------------------------------------------------------
# 5. Preprint / Erratum / Same-DOI Dedup + Author Stratification Tests
# ---------------------------------------------------------------------------


def test_preprint_erratum_doi_dedup_and_author_stratification():
    def _cand(
        pa: str,
        pb: str,
        *,
        doi_a: str = "",
        doi_b: str = "",
        title_a: str = "Alpha study on breast cancer proliferation",
        title_b: str = "Beta study on cardiac hypertrophy mechanisms",
        authors_a=None,
        authors_b=None,
        type_a: str = "research-article",
        type_b: str = "research-article",
        fig_a: str = "fig1.png",
        fig_b: str = "fig2.png",
        score: float = 0.92,
    ) -> dict:
        return {
            "paper_a": pa,
            "paper_b": pb,
            "panel_a": f"{pa}_p1",
            "panel_b": f"{pb}_p1",
            "score": score,
            "track": "visual",
            "d4_transform": "rot0",
            "meta_a": {
                "paper_id": pa,
                "doi": doi_a,
                "title_norm": pi.normalize_title(title_a),
                "authors_json": pi.serialize_authors_json(authors_a),
                "article_type": type_a,
                "figure": fig_a,
            },
            "meta_b": {
                "paper_id": pb,
                "doi": doi_b,
                "title_norm": pi.normalize_title(title_b),
                "authors_json": pi.serialize_authors_json(authors_b),
                "article_type": type_b,
                "figure": fig_b,
            },
        }

    candidates = [
        # Rejected: identical DOI (despite URL prefix & case difference)
        _cand(
            "PMC1",
            "PMC2",
            doi_a="https://doi.org/10.1038/s41586-024-0001",
            doi_b="10.1038/S41586-024-0001",
        ),
        # Rejected: identical-title preprint vs published version
        _cand(
            "PMC3",
            "PMC4",
            doi_a="10.1101/2023.01.01.123456",
            doi_b="10.1038/s41467-024-9999",
            title_a="Single-cell spatial transcriptomics reveals tumor microenvironment plasticity",
            title_b="Single cell spatial transcriptomics reveals tumor microenvironment plasticity!",
        ),
        # Rejected: erratum/correction article
        _cand("PMC5", "PMC6", type_b="correction"),
        # Rejected: graphical abstract filename
        _cand("PMC7", "PMC8", fig_a="fx1.jpg"),
        # Surviving Priority 1: completely unrelated authors
        _cand(
            "PMC10",
            "PMC11",
            authors_a=["Alice Chen", "Bob Patel"],
            authors_b=["Carlos Rivera", "Diana Novak"],
            score=0.88,
        ),
        # Surviving Priority 2: shared author surname
        _cand(
            "PMC12",
            "PMC13",
            authors_a=["Smith, Jane", "Li, Wei"],
            authors_b=["Jane Smith", "Robert Jones"],
            score=0.95,
        ),
        # Surviving Priority 2: shared ORCID even with different name formatting
        _cand(
            "PMC14",
            "PMC15",
            authors_a=[{"name": "J. Doe", "orcid": "0000-0002-1825-0097"}],
            authors_b=[{"name": "Jane Roe-Doe", "orcid": "https://orcid.org/0000-0002-1825-0097"}],
            score=0.94,
        ),
        # Surviving Priority 3: missing authors
        _cand("PMC16", "PMC17", authors_a=[], authors_b=["Elena Rossi"], score=0.97),
    ]

    gated = cpi.filter_cross_paper_candidates(candidates, max_paper_degree=15)
    rc = gated["rejected_counts"]
    assert rc["same_doi"] == 1
    assert rc["duplicate_title_preprint"] == 1
    assert rc["correction_or_retraction"] == 1
    assert rc["reprint_or_abstract"] == 1

    survivors = gated["candidates"]
    assert len(survivors) == 4
    # Priority ordering: unrelated_authors (1) first, then shared_author (2), then unknown_authors (3)
    assert [(s["paper_a"], s["paper_b"], s["author_relation"], s["priority"]) for s in survivors] == [
        ("PMC10", "PMC11", "unrelated_authors", 1),
        ("PMC12", "PMC13", "shared_author", 2),
        ("PMC14", "PMC15", "shared_author", 2),
        ("PMC16", "PMC17", "unknown_authors", 3),
    ]
    assert "smith" in survivors[1]["shared_surnames"]
    assert "0000-0002-1825-0097" in survivors[2]["shared_orcids"]


# ---------------------------------------------------------------------------
# 6. Stage-2 Pixel Verifier Direct Tests (Positives & Negative Controls)
# ---------------------------------------------------------------------------


def test_verify_pair_pixels_positive_transforms_and_negatives():
    a = make_micrograph(seed=41)
    # Rotated 90 + hflip + brightness shift
    b_rot_flip = np.clip(
        np.rot90(a, 1)[:, ::-1].astype(np.float32) * 1.1 + 12.0, 0, 255
    ).astype(np.uint8)
    hit_rf = cpi.verify_pair_pixels(a, b_rot_flip)
    assert hit_rf is not None
    assert hit_rf["verified"] is True
    assert hit_rf["method"] == "sift_ransac"
    assert hit_rf["mirror"] is True
    assert hit_rf["hp_zncc"] >= 0.72
    assert hit_rf["margin"] >= 0.35

    # Polarity inverted (255 - img)
    b_inv = (255 - a).astype(np.uint8)
    hit_inv = cpi.verify_pair_pixels(a, b_inv)
    assert hit_inv is not None
    assert hit_inv["polarity_inverted"] is True
    assert hit_inv["hp_zncc"] >= 0.72
    assert hit_inv["margin"] >= 0.35

    # GFP -> RFP recolored fluorescence
    gfp = make_fluorescence(seed=42, channel="G")
    rfp = recolor_gfp_to_rfp(gfp, gamma=0.85)
    hit_if = cpi.verify_pair_pixels(gfp, rfp, track="if_channel")
    assert hit_if is not None
    assert hit_if["hp_zncc"] >= 0.72

    # Flipped + gamma-shifted Western blot (rank-ECC)
    blot_a = make_western_blot(seed=43, h=64, w=256)
    blot_b = np.clip(
        255.0 * ((blot_a[:, ::-1].astype(np.float32) / 255.0) ** 1.5), 0, 255
    ).astype(np.uint8)
    hit_blot = cpi.verify_pair_pixels(blot_a, blot_b, modality_hint="blot", track="blot")
    assert hit_blot is not None
    assert hit_blot["method"] == "rank_ecc_blot"
    assert hit_blot["mirror"] is True
    assert hit_blot["flank_hp"] >= 0.68
    assert hit_blot["band_hp"] >= 0.65
    assert hit_blot["margin"] >= 0.30

    # Negative controls: unrelated micrographs & unrelated blots cleanly rejected
    unrelated_micro = make_micrograph(seed=99)
    assert cpi.verify_pair_pixels(a, unrelated_micro) is None

    unrelated_blot = make_western_blot(seed=98, h=64, w=256)
    assert cpi.verify_pair_pixels(blot_a, unrelated_blot, modality_hint="blot", track="blot") is None

    # Single rotated text glyph ('p' vs 'd' on white background) must be rejected
    glyph_p = np.full((140, 110, 3), 255, dtype=np.uint8)
    cv.putText(glyph_p, "p", (18, 95), cv.FONT_HERSHEY_SIMPLEX, 3.6, (0, 0, 0), 10, cv.LINE_AA)
    glyph_d = np.rot90(glyph_p, 2)
    assert cpi.verify_pair_pixels(glyph_p, glyph_d) is None


def test_build_index_routes_blots_exclusively_to_blot_index(tmp_path: Path):
    """Wide blot strips must be routed exclusively to blot_i8.usearch, not sscd_i8.usearch."""
    shard_dir = tmp_path / "shards"
    idx_dir = tmp_path / "index"
    micro = make_micrograph(seed=501)
    blot = make_western_blot(seed=502, h=64, w=256)

    with pi.PanelIndexEmitter(shard_dir, flush_every_papers=10) as emitter:
        emitter.add_paper(
            {
                "paper_id": "PMC_ROUTE",
                "doi": "10.1/route",
                "year": 2022,
                "journal": "Test",
                "title": "Routing test",
                "authors": ["A. One"],
            },
            {"fig1.png": micro, "fig2.png": blot},
        )

    manifest = cpi.build_index_from_shards(shard_dir, idx_dir, force_numpy=True)
    assert manifest["blot_count"] >= 1
    assert manifest["visual_count"] == manifest["total_rows"] - manifest["blot_count"]


# ---------------------------------------------------------------------------
# 7. CLI run-pipeline & export_sscd_onnx Smoke Tests
# ---------------------------------------------------------------------------


def test_cli_run_pipeline_and_export_script_helpers(tmp_path: Path, capsys):
    img_root = tmp_path / "images"
    shard_dir = tmp_path / "shards"
    work_dir = tmp_path / "work"

    m = make_micrograph(seed=301)
    m_rot = np.rot90(m, 3)

    with pi.PanelIndexEmitter(shard_dir, flush_every_papers=10) as emitter:
        for pid, fname, arr, author, title in (
            ("PMC_CLI_1", "fig1.png", m, "Alice Kim", "Hepatic stellate cell activation in liver fibrosis"),
            ("PMC_CLI_2", "fig2.png", m_rot, "David Osei", "Cerebellar Purkinje neuron calcium signaling"),
        ):
            pdir = img_root / pid
            pdir.mkdir(parents=True, exist_ok=True)
            fp = pdir / fname
            cv.imwrite(str(fp), arr)
            emitter.add_paper(
                {
                    "paper_id": pid,
                    "doi": f"10.5000/{pid}",
                    "year": 2024,
                    "journal": "Nature",
                    "title": title,
                    "authors": [author],
                },
                {fname: arr},
                source_paths_by_name={fname: str(fp)},
            )

    rc = cpi.main(
        [
            "run-pipeline",
            "--shards",
            str(shard_dir),
            "--work-dir",
            str(work_dir),
            "--image-root",
            str(img_root),
            "--d4-expand",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verified_hits"] == 1
    assert Path(out["verified_path"]).is_file()
    lines = Path(out["verified_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    hit = json.loads(lines[0])
    assert hit["scanner_name"] == "cross_corpus/panel_reuse"

    # Smoke-test export_sscd_onnx CLI parser & sha256 helper without downloading weights
    parser = exp_sscd.build_arg_parser()
    parsed = parser.parse_args(["--out-dir", str(tmp_path), "--opset", "17"])
    assert parsed.opset == 17
    assert parsed.gcs_uri == exp_sscd.DEFAULT_GCS_URI
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"science-audit-sscd")
    assert len(exp_sscd.sha256_file(sample_file)) == 64


def test_cli_staged_subcommands_and_inverted_d4_retrieval(tmp_path: Path, capsys):
    img_root = tmp_path / "images"
    shard_dir = tmp_path / "shards"
    index_dir = tmp_path / "index"
    cands_json = tmp_path / "candidates.json"
    ver_jsonl = tmp_path / "verified.jsonl"

    m = make_micrograph(seed=404)
    m_inv = (255 - m).astype(np.uint8)

    with pi.PanelIndexEmitter(shard_dir, flush_every_papers=10) as emitter:
        for pid, fname, arr, author, title in (
            ("PMC_INV_1", "fig1.png", m, "Lin Zhang", "Autophagic flux in renal tubular injury"),
            ("PMC_INV_2", "fig2.png", m_inv, "Marco Bellini", "Skeletal muscle satellite cell quiescence"),
        ):
            pdir = img_root / pid
            pdir.mkdir(parents=True, exist_ok=True)
            fp = pdir / fname
            cv.imwrite(str(fp), arr)
            emitter.add_paper(
                {
                    "paper_id": pid,
                    "doi": f"10.6000/{pid}",
                    "year": 2024,
                    "journal": "eLife",
                    "title": title,
                    "authors": [author],
                },
                {fname: arr},
                source_paths_by_name={fname: str(fp)},
            )

    assert cpi.main(["build-index", "--shards", str(shard_dir), "--index-dir", str(index_dir)]) == 0
    _ = json.loads(capsys.readouterr().out)

    assert (
        cpi.main(
            [
                "query-shards",
                "--index-dir",
                str(index_dir),
                "--query-shards",
                str(shard_dir),
                "--out",
                str(cands_json),
                "--image-root",
                str(img_root),
                "--d4-expand",
                "--include-inverted",
            ]
        )
        == 0
    )
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["surviving_candidates"] == 1

    assert (
        cpi.main(
            [
                "verify-candidates",
                "--candidates",
                str(cands_json),
                "--out",
                str(ver_jsonl),
                "--image-root",
                str(img_root),
            ]
        )
        == 0
    )
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["verified_hits"] == 1
    hit = json.loads(ver_jsonl.read_text(encoding="utf-8").strip())
    assert hit["evidence_json"]["verification"]["polarity_inverted"] is True
    assert hit["evidence_json"]["d4_transform"] == "inv_rot0"


def test_sscd_onnx_embedder_preprocess_and_quantization(tmp_path: Path):
    from types import SimpleNamespace

    fake_model = tmp_path / "sscd_disc_mixup_int8.onnx"
    fake_model.write_bytes(b"placeholder")
    emb = pi.SscdOnnxEmbedder(fake_model)

    def _fake_run(_, feed):
        x = feed["input"]  # (B, 3, 224, 224)
        assert x.shape[1:] == (3, 224, 224)
        # Deterministic 512-D projection from spatial means
        b = x.shape[0]
        pooled = x.reshape(b, 3, 16, 14, 16, 14).mean(axis=(3, 5))[:, 0].reshape(b, 256)
        out = np.concatenate([pooled, pooled * 0.5], axis=1).astype(np.float32)
        return [out]

    emb._session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input", shape=["batch", 3, 224, 224])],
        run=_fake_run,
    )
    emb._input_name = "input"
    emb._dynamic_batch = True

    vecs = emb.embed_batch([make_micrograph(seed=1), make_micrograph(seed=2)])
    assert vecs.shape == (2, pi.EMBED_DIM)
    assert vecs.dtype == np.int8
    assert emb.embedder_version == pi.SSCD_EMBEDDER_VERSION
