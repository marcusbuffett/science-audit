"""Unit and scratch-DB integration tests for the 48-Hour Breaking Flagship Watcher."""

from __future__ import annotations

import json
import os
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row

from batch_scanner import staged
from scripts import audit_queue_cli as qcli
from scripts import watch_breaking_flagships as watcher


def test_research_article_filter_and_issn_matching() -> None:
    assert watcher.is_research_article(
        "10.1038/s41586-026-11555-8",
        "Single-cell chromatin atlas of human hematopoiesis",
        crossref_type="journal-article",
    )
    assert watcher.is_research_article(
        "10.1056/nejmoa2607326",
        "TAVR in Patients with Moderate Aortic Stenosis",
        crossref_type="journal-article",
    )
    # Nature news & NEJM front-matter should be excluded
    assert not watcher.is_research_article(
        "10.1038/d41586-026-04185-7",
        "Daily briefing: What scientists are watching in 2027",
        crossref_type="journal-article",
    )
    assert not watcher.is_research_article(
        "10.1056/nejmicm2610243",
        "Gallbladder Hydrops in Acute Illness",
        crossref_type="journal-article",
    )
    assert not watcher.is_research_article(
        "10.1056/nejmp2606877",
        "A Perspective on Healthcare Economics",
        crossref_type="journal-article",
    )
    assert not watcher.is_research_article(
        "10.1038/s41467-026-80207-2",
        "Author Correction: Single-cell atlas of mouse liver",
        crossref_type="journal-article",
    )

    nat = watcher.match_journal_by_issns(["1476-4687"])
    assert nat is not None and nat.name == "Nature" and nat.tier == 1
    nc = watcher.match_journal_by_issns(["2041-1723"])
    assert nc is not None and nc.name == "Nature Communications" and nc.tier == 2
    stm = watcher.match_journal_by_issns(["1946-6242"])
    assert stm is not None and stm.name == "Science Translational Medicine"


def test_springer_figure_upgrade_and_pdf_extraction() -> None:
    html_doc = """
    <html><head>
      <meta name="citation_pdf_url" content="https://www.nature.com/articles/s41467-026-80207-2.pdf"/>
    </head><body>
      <img src="https://media.springernature.com/full/nature-cms/uploads/header.svg"/>
      <img src="//media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fs41467-026-80207-2/MediaObjects/41467_2026_80207_Fig1_HTML.png"/>
      <img src="https://media.springernature.com/m685/springer-static/image/art%3A10.1038%2Fs41467-026-80207-2/MediaObjects/41467_2026_80207_Fig2_HTML.jpg"/>
    </body></html>
    """
    figs = watcher.extract_springer_figure_urls(html_doc)
    assert figs == [
        "https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41467-026-80207-2/MediaObjects/41467_2026_80207_Fig1_HTML.png",
        "https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41467-026-80207-2/MediaObjects/41467_2026_80207_Fig2_HTML.jpg",
    ]
    assert (
        watcher.extract_springer_pdf_url(html_doc, "https://www.nature.com/articles/s41467-026-80207-2")
        == "https://www.nature.com/articles/s41467-026-80207-2.pdf"
    )


def test_staged_publish_and_load_bundle_supports_figures_and_pdf(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "data.csv").write_bytes(b"a,b\n1,2\n")
    (src / "fig0.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")
    (src / "article.pdf").write_bytes(b"%PDF-1.7\nfake-pdf")
    (src / "ignored.py").write_bytes(b"print(1)\n")

    local_cache = tmp_path / "cache"
    signals = staged.publish(
        src,
        "DOI_10.1038_s41586-026-99999-0",
        ["https://example.org/data.csv"],
        local_cache,
        None,
        extensions=staged.STAGED_ASSETS,
    )
    assert signals["staged_files"] == 3
    dest = tmp_path / "dest"
    dest.mkdir()
    staged.load_bundle(
        {"pmcid": "DOI_10.1038_s41586-026-99999-0", "impact_signals": signals},
        dest,
    )
    assert sorted(p.name for p in dest.iterdir()) == ["article.pdf", "data.csv", "fig0.png"]


def test_merge_discovered_deduplicates_and_prefers_tier1() -> None:
    cr = [
        watcher.DiscoveredPaper(
            doi="10.1038/s41467-026-00001-1",
            title="Nat Comm Paper",
            journal="Nature Communications",
            journal_slug="nat-commun",
            tier=2,
            publisher="springer_nature",
            published_date="2026-12-30",
            year=2026,
            sources=["crossref"],
        ),
        watcher.DiscoveredPaper(
            doi="10.1038/s41586-026-00002-2",
            title="Nature Paper",
            journal="Nature",
            journal_slug="nature",
            tier=1,
            publisher="springer_nature",
            published_date="2026-12-29",
            year=2026,
            sources=["crossref"],
        ),
    ]
    oa = [
        watcher.DiscoveredPaper(
            doi="10.1038/s41467-026-00001-1",
            title="Nat Comm Paper",
            journal="Nature Communications",
            journal_slug="nat-commun",
            tier=2,
            publisher="springer_nature",
            published_date="2026-12-30",
            year=2026,
            pmcid="PMC12345678",
            oa_pdf_url="https://www.nature.com/articles/s41467-026-00001-1.pdf",
            oa_pdf_version="publishedVersion",
            sources=["openalex"],
        ),
    ]
    merged = watcher.merge_discovered(cr, oa)
    assert [p.doi for p in merged] == [
        "10.1038/s41586-026-00002-2",
        "10.1038/s41467-026-00001-1",
    ]
    assert merged[1].pmcid == "PMC12345678"
    assert merged[1].oa_pdf_url == "https://www.nature.com/articles/s41467-026-00001-1.pdf"
    assert merged[1].sources == ["crossref", "openalex"]


def test_breaking_flagship_db_dedup_queue_priority_and_digest(
    scratch_db: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    # Add expected_impact column used by risk_prioritizer + audit_queue_cli
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        conn.execute("ALTER TABLE scanner_hits ADD COLUMN IF NOT EXISTS expected_impact DOUBLE PRECISION")
        # Seed a high-citation 2021 backlog paper with a competing GOLD hit
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations, corpus_source,
                predicted_grade, priority_score, scan_status
            )
            VALUES (
                'PMC8888888', '10.1038/s41586-021-00001-1', 'Backlog 2021 Nature Paper',
                'Nature', 2021, 900, 'pmc_oa', 'S', 95.0, 'flagged'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, summary, evidence_json, expected_impact, is_private
            )
            VALUES (
                1, 'PMC8888888', 'batch_v21/asift_stretched_reuse', 0.99, 'new',
                'Backlog hit', '{"rule":"asift_stretched_reuse"}'::jsonb, 9.5, FALSE
            )
            """
        )

    paper = watcher.DiscoveredPaper(
        doi="10.1038/s41586-026-99001-x",
        title="Fresh 2026 Breaking Nature Study",
        journal="Nature",
        journal_slug="nature",
        tier=1,
        publisher="springer_nature",
        published_date="2026-12-30",
        year=2026,
        sources=["crossref"],
    )
    stage_info = {
        "assets": {"workbooks": 2, "figures": 4, "pdf": 1, "xml": 0, "html_figures": 4, "pdf_figures": 0},
        "staged_urls": ["https://static-content.springer.com/esm/test.xlsx"],
        "errors": [],
    }
    staged_signals = {
        "staged_at": "2026-12-31T00:00:00+00:00",
        "staged_files": 7,
        "staged_gcs_prefix": "gs://test-bucket/staged_publisher/DOI_10.1038_s41586-026-99001-x/",
    }
    hits = [
        {
            "rule": "seeded_stream_affine",
            "module": "source_data_v6",
            "score": 0.98,
            "book": "MOESM4.xlsx",
            "sheet": "Fig 1a",
        }
    ]

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        pmcid_1, hit_ids_1 = watcher.commit_flagship_result(
            conn, paper, stage_info, staged_signals, hits, scanned=True
        )
        assert pmcid_1 == "DOI_10.1038_s41586-026-99001-x"
        assert len(hit_ids_1) == 1

        # Idempotent second commit must insert 0 duplicate candidates and 0 duplicate hits
        pmcid_2, hit_ids_2 = watcher.commit_flagship_result(
            conn, paper, stage_info, staged_signals, hits, scanned=True
        )
        assert pmcid_2 == pmcid_1
        assert hit_ids_2 == []
        cand_count = conn.execute(
            "SELECT COUNT(*) AS n FROM grade_s_candidates WHERE lower(doi) = %s",
            (paper.doi,),
        ).fetchone()["n"]
        assert cand_count == 1

    # filter_existing_candidates must skip the already-watched DOI
    eligible, dedup = watcher.filter_existing_candidates([paper])
    assert eligible == []
    assert dedup["already_watched"] == 1

    # claim-s1 with narrow --rules (like worker pool s1_rules) MUST still claim the breaking flagship hit FIRST
    args = qcli.build_parser().parse_args(
        [
            "claim-s1",
            "--worker",
            "pool-s1-test-1",
            "--limit",
            "1",
            "--rules",
            "batch_v21/asift_stretched_reuse",
        ]
    )
    rc = qcli.cmd_claim_s1(args)
    assert rc == 0
    claimed = json.loads(capsys.readouterr().out)["claimed"]
    assert len(claimed) == 1
    assert claimed[0]["paper_id"] == pmcid_1
    assert claimed[0]["scanner_name"] == "batch_v6/seeded_stream_affine"
    assert claimed[0]["is_breaking_flagship"] is True
    assert claimed[0]["breaking_published_date"] == "2026-12-30"

    # Seed an older under_review finding + a breaking under_review finding and verify claim-s2 picks breaking first
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        conn.execute(
            """
            INSERT INTO papers (pmcid, doi, title, journal_canonical, year, citations, status)
            VALUES
              ('PMC8888888', '10.1038/s41586-021-00001-1', 'Old Paper', 'Nature', 2021, 900, 'audited'),
              (%s, %s, 'Fresh Breaking Paper', 'Nature', 2026, 0, 'audited')
            """,
            (pmcid_1, paper.doi),
        )
        conn.execute(
            """
            INSERT INTO findings (
                id, paper_id, auditor_agent, category_raw, category_canonical, issue_type,
                conclusion_impact, initial_severity, effective_severity, effective_verdict,
                title, summary, lay_title, lay_summary, lay_what_happened, lay_why_it_matters,
                verification_script, verification_output, verification_sha256,
                cross_model_verified, source_metadata
            )
            VALUES
              (10, 'PMC8888888', 'pool-s1-a', 'image', 'unexplained_image_duplication', 'unexplained_image_duplication',
               'changes_or_invalidates_outcome', 'critical', 'critical', 'under_review',
               'Old finding', 'sum', 'lay', 'lsum', 'what', 'why', 'print(1)', '1', 'abc',
               FALSE, '{"stage1_model":"gpt-6.1-terra"}'::jsonb),
              (11, %s, 'pool-s1-b', 'prng', 'synthetic_or_prng_data', 'synthetic_or_prng_data',
               'changes_or_invalidates_outcome', 'critical', 'critical', 'under_review',
               'Breaking finding', 'sum', 'lay', 'lsum', 'what', 'why', 'print(1)', '1', 'def',
               FALSE, '{"stage1_model":"gpt-6.1-terra","breaking_flagship":true,"breaking_published_date":"2026-12-30"}'::jsonb)
            """,
            (pmcid_1,),
        )
        conn.execute(
            """
            INSERT INTO reviews (id, finding_id, reviewer_agent, reviewer_model, verdict, final_severity, rationale)
            VALUES
              (10, 10, 'pool-s1-a', 'gpt-6.1-terra', 'confirmed', 'critical', 'Stage 1 review'),
              (11, 11, 'pool-s1-b', 'gpt-6.1-terra', 'confirmed', 'critical', 'Stage 1 review')
            """
        )

    s2_args = qcli.build_parser().parse_args(
        ["claim-s2", "--worker", "pool-s2-claude-1", "--model", "claude-sonnet-5-5"]
    )
    assert qcli.cmd_claim_s2(s2_args) == 0
    s2_claimed = json.loads(capsys.readouterr().out)["claimed"]
    assert s2_claimed is not None
    assert s2_claimed["id"] == 11

    # Confirm finding #11 and verify digest emits it once and marks seen cleanly
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        conn.execute(
            "UPDATE findings SET effective_verdict = 'confirmed', cross_model_verified = TRUE, updated_at = NOW() WHERE id = 11"
        )
    state_file = tmp_path / "digest_state.json"
    out_dir = tmp_path / "digest_out"
    d1 = watcher.emit_digest(days=7, state_file=state_file, out_dir=out_dir, mark_seen=True, as_json=True)
    capsys.readouterr()
    assert d1["emitted_count"] == 1
    assert d1["emitted"][0]["finding_id"] == 11
    assert (out_dir / "latest_digest.md").is_file()

    # Second run without --all should emit 0 (already alerted)
    d2 = watcher.emit_digest(days=7, state_file=state_file, out_dir=out_dir, mark_seen=True, as_json=True)
    capsys.readouterr()
    assert d2["emitted_count"] == 0
