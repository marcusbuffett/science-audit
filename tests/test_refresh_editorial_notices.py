"""Unit tests for automated editorial notice checker."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.refresh_editorial_notices import (
    classify_rw_records,
    merge_notice_signals,
    normalize_doi,
    parse_crossref_work,
    parse_pubmed_efetch_xml,
    parse_retraction_watch_csv,
)


def test_normalize_doi():
    assert normalize_doi("https://doi.org/10.1038/S41586-021-03534-Y ") == "10.1038/s41586-021-03534-y"
    assert normalize_doi("doi: 10.1371/journal.pone.0123456") == "10.1371/journal.pone.0123456"
    assert normalize_doi(None) == ""


def test_parse_retraction_watch_csv(tmp_path: Path):
    csv_file = tmp_path / "rw.csv"
    csv_file.write_text(
        "Record ID,Title,OriginalPaperDOI,RetractionNature,RetractionDate,RetractionDOI,Reason\n"
        "1,Paper A,10.1038/s41586-020-00001-x,Retraction,2024-01-15,10.1038/s41586-024-00001-x,+Duplication\n"
        "2,Paper B,10.1371/journal.pone.0000002,Expression of concern,2025-02-01,10.1371/eoc,+Concerns\n"
        "3,Other,10.9999/other,Retraction,2023-01-01,,+Other\n",
        encoding="utf-8",
    )
    hits = parse_retraction_watch_csv(
        csv_file, {"10.1038/s41586-020-00001-x", "10.1371/journal.pone.0000002"}
    )
    assert set(hits.keys()) == {"10.1038/s41586-020-00001-x", "10.1371/journal.pone.0000002"}
    assert classify_rw_records(hits["10.1038/s41586-020-00001-x"]) == (True, False, False)
    assert classify_rw_records(hits["10.1371/journal.pone.0000002"]) == (False, False, True)


def test_parse_pubmed_efetch_xml():
    xml = b"""
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>111</PMID>
          <Article>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
              <PublicationType>Retracted Publication</PublicationType>
            </PublicationTypeList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>222</PMID>
          <Article>
            <PublicationTypeList>
              <PublicationType>Journal Article</PublicationType>
            </PublicationTypeList>
          </Article>
          <CommentsCorrectionsList>
            <CommentsCorrections RefType="ErratumIn">
              <RefSource>Nature. 2025;630:E1</RefSource>
              <PMID>999</PMID>
            </CommentsCorrections>
            <CommentsCorrections RefType="ExpressionOfConcernIn">
              <RefSource>Nature. 2025;631:E2</RefSource>
              <PMID>998</PMID>
            </CommentsCorrections>
          </CommentsCorrectionsList>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    parsed = parse_pubmed_efetch_xml(xml)
    assert parsed["111"]["is_retracted"] is True
    assert parsed["111"]["has_correction"] is False
    assert parsed["222"]["is_retracted"] is False
    assert parsed["222"]["has_correction"] is True
    assert parsed["222"]["has_expression_of_concern"] is True
    assert len(parsed["222"]["notice_links"]) == 2


def test_parse_crossref_work_and_merge():
    cr = parse_crossref_work(
        {
            "DOI": "10.1038/test",
            "updated-by": [{"type": "correction", "DOI": "10.1038/corr"}],
            "relation": {"has-expression-of-concern": [{"id": "10.1038/eoc"}]},
        }
    )
    assert cr["is_retracted"] is False
    assert cr["has_correction"] is True
    assert cr["has_expression_of_concern"] is True

    ret, corr, eoc, payload = merge_notice_signals(
        rw_records=[],
        openalex={"is_retracted": True},
        pubmed=None,
        crossref=cr,
        checked_at="2026-12-19T11:00:00Z",
    )
    assert (ret, corr, eoc) == (True, True, True)
    assert set(payload["channels"]) == {"retraction_watch", "openalex", "crossref"}
