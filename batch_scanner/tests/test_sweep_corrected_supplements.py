"""Unit tests for Track 4D: scripts/sweep_corrected_supplements.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sweep_corrected_supplements as sweep


# ---------------------------------------------------------------------------
# 1. parse_corrected_figures
# ---------------------------------------------------------------------------


class TestParseCorrectedFigures:
    def test_elife_9597_exact_case(self):
        notice = (
            "Correction: In the published article, an image overlap was identified "
            "in Figure 3 and Figure 2—figure supplement 1. The corrected Figure 3 "
            "and Figure 2—figure supplement 1 are shown below."
        )
        corrected = sweep.parse_corrected_figures(notice)
        assert "fig:3" in corrected
        assert "fig:2-supp1" in corrected
        # Fig. 6—fig. supp. 1 was NOT addressed by the correction notice!
        assert "fig:6-supp1" not in corrected
        # Main Fig. 2 should NOT be spuriously marked corrected when only its supplement was.
        assert "fig:2" not in corrected

    def test_elife_supplement_variants(self):
        notice = (
            "Errors were corrected in Figure 2–figure supplements 1 and 2, "
            "Fig. 4—fig. supp. 3A, and Fig. 5-S2."
        )
        corrected = sweep.parse_corrected_figures(notice)
        assert corrected == {"fig:2-supp1", "fig:2-supp2", "fig:4-supp3", "fig:5-supp2"}

    def test_nature_extended_data(self):
        assert sweep.parse_corrected_figures(
            "In the version of this article initially published, Extended Data Fig. 4c "
            "contained a duplicated panel."
        ) == {"edfig:4"}

        assert sweep.parse_corrected_figures(
            "Extended Data Figures 1, 2, and 3 and ED Fig. 5a–c have been replaced."
        ) == {"edfig:1", "edfig:2", "edfig:3", "edfig:5"}

    def test_springer_main_and_supplementary(self):
        notice = (
            "An error occurred in Fig. 5a and Supplementary Fig. 2 during assembly."
        )
        assert sweep.parse_corrected_figures(notice) == {"fig:5", "sfig:2"}

        notice_range = (
            "Supplementary Figures S1–S3 and Suppl. Fig. S4B have been updated."
        )
        assert sweep.parse_corrected_figures(notice_range) == {
            "sfig:1",
            "sfig:2",
            "sfig:3",
            "sfig:4",
        }

    def test_cell_press_figure_s(self):
        assert sweep.parse_corrected_figures(
            "In the original version of this paper, Figure S3 showed an incorrect lane."
        ) == {"sfig:3"}
        assert sweep.parse_corrected_figures(
            "Panels in Fig. S3C and Supplemental Figure S2A were inadvertently duplicated."
        ) == {"sfig:3", "sfig:2"}

    def test_plos_and_embo(self):
        assert sweep.parse_corrected_figures(
            "There is an error in S1 Fig and S2 Figure."
        ) == {"sfig:1", "sfig:2"}
        assert sweep.parse_corrected_figures(
            "Figure EV1 and Fig. EV2B were replaced with the original micrographs."
        ) == {"evfig:1", "evfig:2"}

    def test_non_figure_notice_returns_empty(self):
        assert sweep.parse_corrected_figures(
            "Correction: The affiliation for the third author was misspelled."
        ) == set()
        assert sweep.parse_corrected_figures("") == set()


# ---------------------------------------------------------------------------
# 2. notice_applies_to_paper (related-article DOI guard)
# ---------------------------------------------------------------------------


class TestNoticeAppliesToPaper:
    def test_accepts_matching_elife_correction_notice(self):
        notice_meta = {
            "notice_doi": "10.7554/eLife.106301",
            "related_articles": [
                {
                    "related_article_type": "corrected-article",
                    "ext_link_type": "doi",
                    "href": "https://doi.org/10.7554/eLife.17243",
                }
            ],
        }
        assert sweep.notice_applies_to_paper(
            "10.7554/eLife.17243", "PMC4996650", notice_meta
        )

    def test_rejects_unrelated_retraction_forward_9597_case(self):
        # Unrelated retraction-forward pointing to PMC13494127 (different paper)
        unrelated_meta = {
            "related_article_type": "retraction-forward",
            "related_pmcid": "PMC13494127",
            "related_doi": "10.1000/unrelated-cmv-b31",
        }
        assert not sweep.notice_applies_to_paper(
            "10.7554/eLife.17243", "PMC4996650", unrelated_meta
        )

        # Even if wrapped inside related_articles list
        unrelated_list_meta = {
            "related_articles": [
                {
                    "related_article_type": "retraction-forward",
                    "ext_link_type": "pmc",
                    "href": "PMC13494127",
                }
            ]
        }
        assert not sweep.notice_applies_to_paper(
            "10.7554/eLife.17243", "PMC4996650", unrelated_list_meta
        )

    def test_rejects_different_paper_correction(self):
        other_paper_notice = {
            "related_articles": [
                {
                    "related_article_type": "corrected-article",
                    "doi": "10.7554/eLife.99999",
                    "pmcid": "PMC9999999",
                }
            ]
        }
        assert not sweep.notice_applies_to_paper(
            "10.7554/eLife.17243", "PMC4996650", other_paper_notice
        )

    def test_accepts_crossref_update_to_and_relation(self):
        cr_update_to = {
            "notice_doi": "10.1038/s41586-024-99999-0",
            "update-to": [
                {"DOI": "10.1038/s41586-020-12345-6", "type": "correction"}
            ],
        }
        assert sweep.notice_applies_to_paper(
            "10.1038/s41586-020-12345-6", "PMC7654321", cr_update_to
        )

        cr_relation = {
            "relation": {
                "updates": [{"id": "10.1038/s41586-020-12345-6", "id-type": "doi"}]
            }
        }
        assert sweep.notice_applies_to_paper(
            "10.1038/s41586-020-12345-6", "PMC7654321", cr_relation
        )

    def test_rejects_contradictory_doi_and_pmcid(self):
        contradictory = {
            "related_articles": [
                {
                    "related_article_type": "corrected-article",
                    "doi": "10.7554/eLife.99999",
                    "pmcid": "PMC4996650",
                }
            ]
        }
        assert not sweep.notice_applies_to_paper(
            "10.7554/eLife.17243", "PMC4996650", contradictory
        )

    def test_fails_closed_on_empty_metadata(self):
        assert not sweep.notice_applies_to_paper("10.7554/eLife.17243", "PMC4996650", {})
        assert not sweep.notice_applies_to_paper("10.7554/eLife.17243", "PMC4996650", None)


# ---------------------------------------------------------------------------
# 3. is_supplemental_figure_asset & figure_already_corrected
# ---------------------------------------------------------------------------


class TestSupplementalClassifierAndFilter:
    @pytest.mark.parametrize(
        ("filename", "label", "expected"),
        [
            # eLife
            ("elife-17243-fig2-figsupp1-v2.jpg", "Figure 2—figure supplement 1", True),
            ("elife-17243-fig6-figsupp1-v2.jpg", "", True),
            ("elife-17243-fig3-v2.jpg", "Figure 3", False),
            # Nature / Springer ESM & Extended Data
            ("41586_2020_1234_MOESM2_ESM.png", "", True),
            ("41586_2020_1234_Fig2_ESM.jpg", "", True),
            ("41586_2020_1234_ExtDataFig4.jpg", "Extended Data Fig. 4", True),
            ("EDFig4.png", "", True),
            ("41586_2020_1234_Fig1_HTML.png", "Fig. 1", False),
            # Elsevier / Cell Press
            ("mmc1.jpg", "", True),
            ("1-s2.0-S0092867418301234-figs3.jpg", "", True),
            ("gr2_lrg.jpg", "Figure S2", True),
            ("gr1_lrg.jpg", "Figure 1", False),
            # PLOS
            ("S1_Fig.tif", "S1 Fig", True),
            ("pone.0123456.s002.png", "", True),
            ("pone.0123456.g001.tif", "Fig 1", False),
            # EMBO EV
            ("FigEV2.png", "Figure EV2", True),
            ("embj2019101234-fig-0001-ev.jpg", "", True),
            ("EV1.tif", "", True),
            ("review_fig1.png", "Figure 1", False),
            # Non-image supplemental files must be excluded
            ("mmc1.pdf", "Supplemental Figure S1", False),
            ("41586_2020_1234_MOESM1_ESM.xlsx", "", False),
            ("elife-17243-fig2-data1.xlsx", "", False),
        ],
    )
    def test_is_supplemental_figure_asset(self, filename: str, label: str, expected: bool):
        assert sweep.is_supplemental_figure_asset(filename, label) is expected

    def test_figure_already_corrected_elife_9597(self):
        corrected = sweep.parse_corrected_figures(
            "Figure 3 and Figure 2—figure supplement 1 were corrected."
        )
        assert sweep.figure_already_corrected("Figure 2—figure supplement 1", corrected)
        assert sweep.figure_already_corrected("elife-17243-fig2-figsupp1-v2.jpg", corrected)
        assert not sweep.figure_already_corrected("Figure 6—figure supplement 1", corrected)
        assert not sweep.figure_already_corrected("elife-17243-fig6-figsupp1-v2.jpg", corrected)

    def test_figure_already_corrected_cross_publisher(self):
        assert sweep.figure_already_corrected("41586_2020_1234_ExtDataFig4.jpg", {"edfig:4"})
        assert not sweep.figure_already_corrected("41586_2020_1234_ExtDataFig5.jpg", {"edfig:4"})
        assert sweep.figure_already_corrected("41586_2020_1234_Fig2_ESM.png", {"sfig:2"})
        assert sweep.figure_already_corrected("figs3.jpg", {"sfig:3"})
        assert sweep.figure_already_corrected("S1_Fig.tif", {"sfig:1"})
        assert sweep.figure_already_corrected("pone.0123456.s002.png", {"sfig:2"})
        assert sweep.figure_already_corrected("FigEV2.png", {"evfig:2"})
        assert not sweep.figure_already_corrected("FigEV3.png", {"evfig:2"})


# ---------------------------------------------------------------------------
# 4. Mocked Dry-Run & Write-Hits Pipeline Tests
# ---------------------------------------------------------------------------


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]] | None = None):
        self._rows = rows or []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeDB:
    def __init__(self, papers: list[dict[str, Any]]):
        self.papers = papers
        self.scanner_hits: list[dict[str, Any]] = []
        self.executed_sql: list[str] = []
        self.commits = 0

    def execute(self, sql: str, params: Any = None) -> _FakeResult:
        sql_norm = " ".join(sql.split())
        self.executed_sql.append(sql_norm)
        upper = sql_norm.upper()

        if "FROM PAPERS" in upper:
            return _FakeResult(self.papers)

        if "PG_ADVISORY_XACT_LOCK(99001)" in upper:
            return _FakeResult([])

        if "SELECT COALESCE(MAX(ID), 0) + 1 AS ID FROM SCANNER_HITS" in upper:
            max_id = max((h["id"] for h in self.scanner_hits), default=0)
            return _FakeResult([{"id": max_id + 1}])

        if "SELECT ID FROM SCANNER_HITS" in upper:
            paper_id, scanner_name, fingerprint = params
            matches = [
                {"id": h["id"]}
                for h in self.scanner_hits
                if h["paper_id"] == paper_id
                and h["scanner_name"] == scanner_name
                and h["evidence_json"].get("fingerprint") == fingerprint
            ]
            return _FakeResult(matches)

        if upper.startswith("INSERT INTO SCANNER_HITS"):
            hit_id, paper_id, scanner_name, score, summary, evidence_jsonb = params
            self.scanner_hits.append(
                {
                    "id": hit_id,
                    "paper_id": paper_id,
                    "scanner_name": scanner_name,
                    "score": score,
                    "status": "new",
                    "summary": summary,
                    "evidence_json": evidence_jsonb.obj,
                }
            )
            return _FakeResult([])

        raise AssertionError(f"Unexpected SQL in test: {sql_norm}")

    def commit(self) -> None:
        self.commits += 1


def _sample_elife_xml() -> bytes:
    return b"""<?xml version="1.0" encoding="UTF-8"?>
    <article xmlns:xlink="http://www.w3.org/1999/xlink">
      <body>
        <fig id="fig3">
          <label>Figure 3.</label>
          <graphic xlink:href="elife-17243-fig3-v2.jpg"/>
        </fig>
        <fig id="fig2s1">
          <label>Figure 2&#x2014;figure supplement 1.</label>
          <graphic xlink:href="elife-17243-fig2-figsupp1-v2.jpg"/>
        </fig>
        <fig id="fig6s1">
          <label>Figure 6&#x2014;figure supplement 1.</label>
          <graphic xlink:href="elife-17243-fig6-figsupp1-v2.jpg"/>
        </fig>
      </body>
    </article>
    """


class TestSweepPipeline:
    def test_dry_run_pipeline_excludes_corrected_and_never_writes(self):
        fake_db = _FakeDB(
            papers=[
                {
                    "pmcid": "PMC4996650",
                    "doi": "10.7554/eLife.17243",
                    "title": "Sample eLife Paper",
                    "journal": "eLife",
                    "year": 2016,
                    "citations": 120,
                    "has_correction": True,
                    "s3_key": "PMC4996650.2/PMC4996650.xml",
                    "ftp_path": None,
                }
            ]
        )

        def fake_notices(pmcid: str, doi: str | None, session: Any = None) -> dict[str, Any]:
            return {
                "notices": [
                    {
                        "source": "europe_pmc",
                        "notice_doi": "10.7554/eLife.106301",
                        "text": "Corrected Figure 3 and Figure 2—figure supplement 1.",
                    }
                ],
                "rejected_notices": [
                    {
                        "source": "europe_pmc",
                        "related_article_type": "retraction-forward",
                        "related_pmcid": "PMC13494127",
                    }
                ],
                "corrected_figures": {"fig:3", "fig:2-supp1"},
                "mentions_figure": True,
            }

        def fake_s3_list(pmcid: str, s3_key: str | None = None, session: Any = None) -> list[str]:
            return [
                "PMC4996650.2/PMC4996650.xml",
                "PMC4996650.2/elife-17243-fig3-v2.jpg",
                "PMC4996650.2/elife-17243-fig2-figsupp1-v2.jpg",
                "PMC4996650.2/elife-17243-fig6-figsupp1-v2.jpg",
                "PMC4996650.2/elife-17243-fig2-data1.xlsx",
            ]

        def fake_download(key: str, dest: Path, session: Any = None) -> Path:
            assert key.endswith(".xml"), "Dry-run must not download image assets"
            dest.write_bytes(_sample_elife_xml())
            return dest

        results = sweep.run_sweep(
            fake_db,
            limit=10,
            write_hits=False,
            fetch_notices_fn=fake_notices,
            list_s3_fn=fake_s3_list,
            download_s3_fn=fake_download,
        )

        assert len(results) == 1
        r = results[0]
        assert r["pmcid"] == "PMC4996650"
        assert r["verified_notices"] == 1
        assert r["rejected_notices"] == 1
        assert r["corrected_figures"] == ["fig:2-supp1", "fig:3"]
        assert [c["filename"] for c in r["candidate_supplements"]] == [
            "elife-17243-fig6-figsupp1-v2.jpg"
        ]
        assert [c["filename"] for c in r["skipped_corrected_supplements"]] == [
            "elife-17243-fig2-figsupp1-v2.jpg"
        ]
        assert r["hits_written"] == 0
        # Dry-run must NEVER write to Postgres or acquire advisory lock
        assert fake_db.commits == 0
        assert fake_db.scanner_hits == []
        assert not any("INSERT" in sql.upper() for sql in fake_db.executed_sql)
        assert not any("PG_ADVISORY_XACT_LOCK" in sql.upper() for sql in fake_db.executed_sql)

    def test_write_hits_scans_uncorrected_locks_and_deduplicates(self):
        fake_db = _FakeDB(
            papers=[
                {
                    "pmcid": "PMC4996650",
                    "doi": "10.7554/eLife.17243",
                    "title": "Sample eLife Paper",
                    "journal": "eLife",
                    "year": 2016,
                    "citations": 120,
                    "has_correction": True,
                    "s3_key": "PMC4996650.2/PMC4996650.xml",
                    "ftp_path": None,
                }
            ]
        )

        def fake_notices(pmcid: str, doi: str | None, session: Any = None) -> dict[str, Any]:
            return {
                "notices": [{"notice_doi": "10.7554/eLife.106301"}],
                "rejected_notices": [],
                "corrected_figures": {"fig:3", "fig:2-supp1"},
                "mentions_figure": True,
            }

        def fake_s3_list(pmcid: str, s3_key: str | None = None, session: Any = None) -> list[str]:
            return [
                "PMC4996650.2/PMC4996650.xml",
                "PMC4996650.2/elife-17243-fig2-figsupp1-v2.jpg",
                "PMC4996650.2/elife-17243-fig6-figsupp1-v2.jpg",
            ]

        downloaded_keys: list[str] = []

        def fake_download(key: str, dest: Path, session: Any = None) -> Path:
            downloaded_keys.append(key)
            if key.endswith(".xml"):
                dest.write_bytes(_sample_elife_xml())
            else:
                img = np.full((64, 64, 3), 128, dtype=np.uint8)
                cv.imwrite(str(dest), img)
            return dest

        def fake_sift_scan(images: dict[str, Any]) -> list[dict[str, Any]]:
            assert list(images.keys()) == ["elife-17243-fig6-figsupp1-v2.jpg"]
            return [
                {
                    "rule": "sift_overlap",
                    "channels": ["lightness", "lightness"],
                    "a": ["elife-17243-fig6-figsupp1-v2.jpg", [0, 0, 30, 30]],
                    "b": ["elife-17243-fig6-figsupp1-v2.jpg", [32, 0, 30, 30]],
                    "zncc": 0.912,
                    "null": 0.08,
                    "mirror": False,
                    "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "inliers": 42,
                }
            ]

        # First run inserts 1 hit
        first = sweep.run_sweep(
            fake_db,
            limit=10,
            write_hits=True,
            fetch_notices_fn=fake_notices,
            list_s3_fn=fake_s3_list,
            download_s3_fn=fake_download,
            sift_scan_fn=fake_sift_scan,
        )
        assert first[0]["hits_found"] == 1
        assert first[0]["hits_written"] == 1
        assert len(fake_db.scanner_hits) == 1
        hit_row = fake_db.scanner_hits[0]
        assert hit_row["scanner_name"] == "batch_v12/corrected_paper_supp_sift"
        assert hit_row["paper_id"] == "PMC4996650"
        assert hit_row["score"] == pytest.approx(0.912)
        assert hit_row["evidence_json"]["notice_dois"] == ["10.7554/eLife.106301"]
        assert any("PG_ADVISORY_XACT_LOCK(99001)" in s.upper() for s in fake_db.executed_sql)
        assert "PMC4996650.2/elife-17243-fig2-figsupp1-v2.jpg" not in downloaded_keys

        # Second run deduplicates against the existing hit
        second = sweep.run_sweep(
            fake_db,
            limit=10,
            write_hits=True,
            fetch_notices_fn=fake_notices,
            list_s3_fn=fake_s3_list,
            download_s3_fn=fake_download,
            sift_scan_fn=fake_sift_scan,
        )
        assert second[0]["hits_found"] == 1
        assert second[0]["hits_written"] == 0
        assert len(fake_db.scanner_hits) == 1

    def test_cli_arg_parsing(self):
        args_default = sweep.parse_args([])
        assert args_default.limit == 50
        assert not args_default.write_hits
        assert args_default.pmcids is None

        args_custom = sweep.parse_args(
            ["--limit", "15", "--dry-run", "--pmcids", "PMC4996650,PMC1234567"]
        )
        assert args_custom.limit == 15
        assert args_custom.dry_run
        assert sweep._flatten_pmcids(args_custom.pmcids) == ["PMC4996650", "PMC1234567"]
