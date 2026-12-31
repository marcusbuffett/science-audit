"""Unit and scratch_db tests for the OpenAlex PDF acquisition & GCS staging pipeline."""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_db_invariants  # noqa: E402
from scripts import seed_openalex_pdfs as harvester  # noqa: E402


def _make_pdf(tag: str = "sample", size: int = 8192) -> bytes:
    header = f"%PDF-1.7\n% {tag}\n".encode("ascii")
    footer = b"\n%%EOF\n"
    pad_len = max(0, size - len(header) - len(footer))
    return header + (b"0" * pad_len) + footer


def _make_work(
    *,
    work_id: str = "W100000001",
    doi: str = "10.1056/nejmoa2400001",
    pmcid: str | None = None,
    pmid: str | None = "39000001",
    title: str = "Randomized Phase 3 Trial of Targeted Therapy in Advanced Cancer",
    journal: str = "New England Journal of Medicine",
    issn_l: str = "0028-4793",
    year: int = 2024,
    citations: int = 450,
    has_pdf: bool = True,
    work_type: str = "article",
) -> dict[str, Any]:
    ids: dict[str, Any] = {
        "openalex": f"https://openalex.org/{work_id}",
        "doi": f"https://doi.org/{doi}",
    }
    if pmcid:
        ids["pmcid"] = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}"
    if pmid:
        ids["pmid"] = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"
    return {
        "id": f"https://openalex.org/{work_id}",
        "doi": f"https://doi.org/{doi}",
        "ids": ids,
        "title": title,
        "type": work_type,
        "publication_year": year,
        "publication_date": f"{year}-06-15",
        "cited_by_count": citations,
        "has_content": {"pdf": has_pdf, "grobid_xml": False},
        "primary_location": {
            "source": {
                "display_name": journal,
                "issn_l": issn_l,
                "issn": [issn_l],
            }
        },
        "primary_topic": {
            "domain": {"id": "https://openalex.org/domains/4", "display_name": "Health Sciences"}
        },
    }


class FakePdfStorage:
    """In-memory GCS double for zero-double-pay and upload verification."""

    def __init__(self, bucket_name: str = "test-corpus-bucket") -> None:
        self.bucket_name = bucket_name
        self.blobs: dict[str, tuple[bytes, str]] = {}
        self.inspect_calls: list[str] = []
        self.upload_calls: list[str] = []
        self._lock = threading.Lock()

    def object_uri(self, work_id: str) -> str:
        return f"gs://{self.bucket_name}/openalex_pdfs/{work_id}.pdf"

    def seed(self, work_id: str, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        with self._lock:
            self.blobs[work_id] = (data, sha)
        return sha

    def inspect_existing(self, work_id: str) -> tuple[str, int] | None:
        with self._lock:
            self.inspect_calls.append(work_id)
            item = self.blobs.get(work_id)
            if item is None:
                return None
            data, sha = item
            return sha, len(data)

    def upload_pdf(self, work_id: str, data: bytes, sha256: str) -> str:
        with self._lock:
            self.upload_calls.append(work_id)
            self.blobs[work_id] = (data, sha256)
        return self.object_uri(work_id)


class FakeOpenAlexClient:
    """Fake OpenAlex API/content client with programmable responses and prepaid balance."""

    def __init__(
        self,
        *,
        pdf_payloads: dict[str, bytes] | None = None,
        spend_guard: harvester.SpendGuard | None = None,
        initial_balance_usd: float = 1000.0,
        balance_drop_per_pdf: float = 0.01,
        metadata_pages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.pdf_payloads = pdf_payloads or {}
        self.spend_guard = spend_guard
        self.balance_usd = initial_balance_usd
        self.balance_drop_per_pdf = balance_drop_per_pdf
        self.metadata_pages = list(metadata_pages or [])
        self.metadata_calls: list[tuple[str, dict[str, Any]]] = []
        self.download_calls: list[str] = []
        self.last_prepaid_remaining_usd: float | None = initial_balance_usd
        self._lock = threading.Lock()

    def get_metadata(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.metadata_calls.append((endpoint, dict(params)))
            if self.spend_guard is not None:
                self.spend_guard.update_balance(self.balance_usd)
            if self.metadata_pages:
                return self.metadata_pages.pop(0)
            return {"meta": {"count": 0, "next_cursor": None}, "results": []}

    def download_pdf(self, work_id: str) -> bytes:
        with self._lock:
            self.download_calls.append(work_id)
            self.balance_usd = round(self.balance_usd - self.balance_drop_per_pdf, 4)
            self.last_prepaid_remaining_usd = self.balance_usd
            if self.spend_guard is not None:
                self.spend_guard.update_balance(self.balance_usd)
        if work_id not in self.pdf_payloads:
            raise RuntimeError(f"HTTP 404 for {work_id}")
        return self.pdf_payloads[work_id]


# ---------------------------------------------------------------------------
# Unit Tests: Identifiers, PDF Validation, Priority Scoring
# ---------------------------------------------------------------------------


def test_valid_worker_identifier_and_doi_sanitization() -> None:
    assert harvester.sanitize_doi_pmcid("10.1056/nejmoa2400001") == "DOI_10.1056_nejmoa2400001"
    assert (
        harvester.sanitize_doi_pmcid("https://doi.org/10.1016/S0021-9258(19)52451-6")
        == "DOI_10.1016_s0021-9258_19_52451-6"
    )
    # Historical DOIs with ".." or query-like chars must never violate valid_identifier()
    tricky = harvester.sanitize_doi_pmcid("10.1000/a..b/c(1)..d?foo=1")
    assert ".." not in tricky
    assert harvester.valid_worker_identifier(tricky)

    # Very long DOIs truncate deterministically under 255 chars
    long_doi = "10.1038/" + ("x" * 320)
    sanitized_long = harvester.sanitize_doi_pmcid(long_doi)
    assert len(sanitized_long) <= 255
    assert harvester.valid_worker_identifier(sanitized_long)
    assert sanitized_long == harvester.sanitize_doi_pmcid(long_doi)

    for ok_id in ["PMC12345", "PMID98765", "DOI_10.1038_s41586-024-00001-1"]:
        assert harvester.valid_worker_identifier(ok_id)
    for bad_id in ["", "PMC", "PMID", "DOI_", "DOI_a..b", "DOI_a/b", "DOI_a?b", "DOI_" + "a" * 252]:
        assert not harvester.valid_worker_identifier(bad_id)


def test_pdf_validation_header_and_size_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    ok, err = harvester.validate_pdf_bytes(_make_pdf("valid", 8192))
    assert ok and err is None

    ok, err = harvester.validate_pdf_bytes(b"%PDF-1.7\nshort")
    assert not ok and err is not None and "pdf_too_small" in err

    ok, err = harvester.validate_pdf_bytes(b"<html><body>Paywall</body></html>" * 200)
    assert not ok and err == "invalid_pdf_header"

    ok, err = harvester.validate_pdf_bytes(b"%PDF" + b"0" * 5000)
    assert not ok and err == "invalid_pdf_header"

    monkeypatch.setattr(harvester, "MAX_PDF_BYTES", 8192)
    ok, err = harvester.validate_pdf_bytes(_make_pdf("too-big", 10000))
    assert not ok and err is not None and "pdf_too_large" in err


def test_super_linear_priority_scoring_bounds_and_ordering() -> None:
    s_low = harvester.compute_priority_score(citations=0, year=2010, flagship=0, is_blast_radius=False, now_year=2026)
    s_mid = harvester.compute_priority_score(citations=200, year=2020, flagship=0, is_blast_radius=False, now_year=2026)
    s_high = harvester.compute_priority_score(citations=2000, year=2020, flagship=0, is_blast_radius=False, now_year=2026)
    s_recent = harvester.compute_priority_score(citations=200, year=2025, flagship=0, is_blast_radius=False, now_year=2026)
    s_tier2 = harvester.compute_priority_score(citations=200, year=2020, flagship=2, is_blast_radius=False, now_year=2026)
    s_tier1 = harvester.compute_priority_score(citations=200, year=2020, flagship=1, is_blast_radius=False, now_year=2026)
    s_blast = harvester.compute_priority_score(citations=200, year=2020, flagship=0, is_blast_radius=True, now_year=2026)
    s_huge = harvester.compute_priority_score(citations=500000, year=2026, flagship=1, is_blast_radius=True, now_year=2026)

    for score in (s_low, s_mid, s_high, s_recent, s_tier2, s_tier1, s_blast, s_huge):
        assert harvester.PRIORITY_MIN <= score <= harvester.PRIORITY_MAX
    assert s_low == 26000.0
    assert s_huge == 35000.0
    assert s_mid < s_high
    assert s_mid < s_recent  # citation velocity boost
    assert s_mid < s_tier2 < s_tier1  # flagship venue boost
    assert s_mid < s_blast  # blast-radius boost


# ---------------------------------------------------------------------------
# Unit Tests: Spend Guard Hard-Cap & Zero Double-Pay (Manifest + GCS Dedup)
# ---------------------------------------------------------------------------


def test_spend_guard_hard_cap_under_concurrency(tmp_path: Path) -> None:
    # 20 candidates, max spend $0.05 => strictly at most 5 paid OpenAlex PDF calls even with concurrency=8.
    candidates: list[harvester.PdfCandidate] = []
    payloads: dict[str, bytes] = {}
    for i in range(20):
        wid = f"W200000{i:02d}"
        w = _make_work(work_id=wid, doi=f"10.1056/nejmoa24{i:05d}", citations=500 - i)
        cand = harvester.work_to_candidate(w, cohort="landmarks")
        assert cand is not None
        candidates.append(cand)
        payloads[wid] = _make_pdf(wid, 8192)

    guard = harvester.SpendGuard(max_spend_usd=0.05, min_balance_usd=100.0)
    client = FakeOpenAlexClient(pdf_payloads=payloads, spend_guard=guard, initial_balance_usd=1000.0)
    storage = FakePdfStorage()
    manifest = harvester.ManifestCache(tmp_path / "manifest.jsonl")

    staged, stats = harvester.acquire_and_stage_pdfs(
        candidates,
        client=client,
        storage=storage,
        manifest=manifest,
        spend_guard=guard,
        concurrency=8,
    )

    assert len(client.download_calls) == 5
    assert len(staged) == 5
    assert stats["downloaded_paid"] == 5
    assert stats["stopped_by_budget"] == 15
    assert stats["spend"]["estimated_spend_usd"] == 0.05
    assert stats["spend"]["stop_reason"] is not None
    assert "max_spend_cap_reached" in stats["spend"]["stop_reason"]


def test_spend_guard_stops_when_prepaid_balance_below_reserve(tmp_path: Path) -> None:
    candidates = []
    payloads = {}
    for i in range(10):
        wid = f"W300000{i:02d}"
        w = _make_work(work_id=wid, doi=f"10.1016/j.cell.2024.{i:04d}")
        cand = harvester.work_to_candidate(w, cohort="landmarks")
        assert cand is not None
        candidates.append(cand)
        payloads[wid] = _make_pdf(wid, 8192)

    # Start at $100.02, drop $0.01 per PDF, reserve $100.00 -> allows 3 downloads until balance < 100.00
    guard = harvester.SpendGuard(max_spend_usd=20.0, min_balance_usd=100.0)
    client = FakeOpenAlexClient(
        pdf_payloads=payloads,
        spend_guard=guard,
        initial_balance_usd=100.01,
        balance_drop_per_pdf=0.01,
    )
    storage = FakePdfStorage()
    manifest = harvester.ManifestCache(tmp_path / "manifest.jsonl")

    staged, stats = harvester.acquire_and_stage_pdfs(
        candidates,
        client=client,
        storage=storage,
        manifest=manifest,
        spend_guard=guard,
        concurrency=1,
    )

    # Download #1 drops balance to 100.00 (>= 100.0), #2 drops to 99.99 (< 100.0) -> stops immediately!
    assert len(client.download_calls) == 2
    assert len(staged) == 2
    assert stats["stopped_by_budget"] == 8
    assert stats["spend"]["stop_reason"] is not None
    assert "prepaid_balance_below_reserve" in stats["spend"]["stop_reason"]


def test_gcs_dedup_and_manifest_zero_double_pay(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    storage = FakePdfStorage("dedup-bucket")

    # W1: already in local manifest cache
    pdf1 = _make_pdf("W40000001", 8192)
    sha1 = hashlib.sha256(pdf1).hexdigest()
    manifest = harvester.ManifestCache(manifest_path)
    manifest.put(
        {
            "work_id": "W40000001",
            "doi": "10.1056/nejmoa2400001",
            "pmcid": "DOI_10.1056_nejmoa2400001",
            "gcs_uri": storage.object_uri("W40000001"),
            "sha256": sha1,
            "size_bytes": len(pdf1),
            "staged_at": "2026-12-31T00:00:00+00:00",
        }
    )

    # W2: NOT in manifest, ALREADY in GCS -> must reuse for $0!
    pdf2 = _make_pdf("W40000002", 8192)
    sha2 = storage.seed("W40000002", pdf2)

    # W3: missing from both -> paid download ($0.01) + upload
    pdf3 = _make_pdf("W40000003", 8192)
    sha3 = hashlib.sha256(pdf3).hexdigest()

    # W4: missing from both, OpenAlex returns HTML instead of %PDF- -> rejected, not uploaded
    bad_pdf4 = b"<html><body>Error</body></html>" * 300

    cands = [
        harvester.work_to_candidate(_make_work(work_id="W40000001", doi="10.1056/nejmoa2400001"), cohort="landmarks"),
        harvester.work_to_candidate(_make_work(work_id="W40000002", doi="10.1056/nejmoa2400002"), cohort="landmarks"),
        harvester.work_to_candidate(_make_work(work_id="W40000003", doi="10.1056/nejmoa2400003"), cohort="landmarks"),
        harvester.work_to_candidate(_make_work(work_id="W40000004", doi="10.1056/nejmoa2400004"), cohort="landmarks"),
    ]
    assert all(c is not None for c in cands)
    typed_cands = [c for c in cands if c is not None]

    guard = harvester.SpendGuard(max_spend_usd=5.0, min_balance_usd=100.0)
    client = FakeOpenAlexClient(
        pdf_payloads={"W40000003": pdf3, "W40000004": bad_pdf4},
        spend_guard=guard,
    )

    staged, stats = harvester.acquire_and_stage_pdfs(
        typed_cands,
        client=client,
        storage=storage,
        manifest=manifest,
        spend_guard=guard,
        concurrency=1,
    )

    by_wid = {c.work_id: c for c in staged}
    assert set(by_wid.keys()) == {"W40000001", "W40000002", "W40000003"}
    assert by_wid["W40000001"].sha256 == sha1 and by_wid["W40000001"].reused_source == "manifest"
    assert by_wid["W40000002"].sha256 == sha2 and by_wid["W40000002"].reused_source == "gcs"
    assert by_wid["W40000003"].sha256 == sha3 and by_wid["W40000003"].reused_source is None

    # W1 and W2 NEVER touched OpenAlex content API; W4 was NOT uploaded to GCS!
    assert client.download_calls == ["W40000003", "W40000004"]
    assert storage.upload_calls == ["W40000003"]
    assert stats["reused_manifest"] == 1
    assert stats["reused_gcs"] == 1
    assert stats["downloaded_paid"] == 1
    assert stats["spend"]["pdfs_downloaded"] == 2
    assert stats["invalid_pdf"] == 1

    # Second run reloading manifest from disk: W1, W2, W3 all reuse for $0!
    manifest2 = harvester.ManifestCache(manifest_path)
    guard2 = harvester.SpendGuard(max_spend_usd=0.0, min_balance_usd=100.0)
    client2 = FakeOpenAlexClient(pdf_payloads={}, spend_guard=guard2)
    staged2, stats2 = harvester.acquire_and_stage_pdfs(
        typed_cands[:3],
        client=client2,
        storage=storage,
        manifest=manifest2,
        spend_guard=guard2,
        concurrency=4,
    )
    assert len(staged2) == 3
    assert client2.download_calls == []
    assert stats2["reused_manifest"] == 3
    assert stats2["spend"]["estimated_spend_usd"] == 0.0


def test_query_specs_and_dois_file_loader(tmp_path: Path) -> None:
    specs = harvester.build_landmarks_query_specs(min_citations=200)
    assert len(specs) == 3
    for spec in specs:
        assert "has_content.pdf:true" in spec["filter"]
        assert "locations.source.type:journal" in spec["filter"]
        assert "has_pmcid:false" in spec["filter"]
    assert "cited_by_count:>199" in specs[0]["filter"]
    assert "publication_year:>2021,cited_by_count:>49" in specs[2]["filter"]

    bf = harvester.build_breaking_flagships_query_spec(days=30)
    assert "has_content.pdf:true" in bf["filter"]
    assert "has_pmcid:false" in bf["filter"]
    assert "0028-0836" in bf["filter"]  # Nature
    assert "0028-4793" in bf["filter"]  # NEJM
    assert "0732-183X" in bf["filter"]  # JCO

    dois_path = tmp_path / "dois.txt"
    dois_path.write_text(
        "# comment line\n"
        "https://doi.org/10.1056/NEJMoa2400001\n"
        "doi:10.1056/nejmoa2400001\n"
        "10.1016/j.cell.2024.01.001 extra trailing note\n"
        "not-a-doi\n",
        encoding="utf-8",
    )
    assert harvester.load_dois_file(dois_path) == [
        "10.1056/nejmoa2400001",
        "10.1016/j.cell.2024.01.001",
    ]


# ---------------------------------------------------------------------------
# scratch_db Integration Tests: Discovery, Atomic Upsert, Readback, Invariants
# ---------------------------------------------------------------------------


def test_scratch_db_upsert_preserves_states_requeues_failed_and_passes_invariants(
    scratch_db: None,
) -> None:
    db_url = os.environ["DATABASE_URL"]
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        # Clean table in case another test used this session's scratch DB
        conn.execute("TRUNCATE TABLE grade_s_candidates")

        # Row A: failed blast_radius_non_pmc with PMID* key (matched by DOI!)
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, pmid, doi, title, journal, year, citations,
                corpus_source, predicted_grade, priority_score,
                impact_signals, scan_status, error_message, batch_job_id, claimed_at
            ) VALUES (
                'PMID990011', '990011', '10.1056/nejmoa2400001', 'Failed Blast Radius Study',
                'New England Journal of Medicine', 2024, 650,
                'blast_radius_non_pmc', 'S', 1200.0,
                '{"blast_radius": {"seed_author": "A1"}}'::jsonb,
                'failed', 'no downloadable source data', 'old-job-1', NOW() - interval '1 day'
            )
            """
        )

        # Row B: already scanned_clean blast_radius_non_pmc -> MUST NOT flip to pending
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations,
                corpus_source, predicted_grade, priority_score,
                impact_signals, scan_status
            ) VALUES (
                'DOI_10.1016_j.cell.2024.01.001', '10.1016/j.cell.2024.01.001',
                'Already Clean Study', 'Cell', 2024, 420,
                'blast_radius_non_pmc', 'S', 1500.0,
                '{"blast_radius": {"seed_author": "A2"}}'::jsonb, 'scanned_clean'
            )
            """
        )

        # Row C: already flagged blast_radius_non_pmc -> MUST NOT flip to pending
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations,
                corpus_source, predicted_grade, priority_score,
                impact_signals, scan_status
            ) VALUES (
                'DOI_10.1126_science.abc9999', '10.1126/science.abc9999',
                'Already Flagged Study', 'Science', 2023, 810,
                'blast_radius_non_pmc', 'S', 1600.0,
                '{"blast_radius": {"seed_author": "A3"}}'::jsonb, 'flagged'
            )
            """
        )

        # Row D: private biotech row -> MUST NEVER be modified or exposed
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations,
                corpus_source, predicted_grade, priority_score,
                impact_signals, scan_status, is_private, private_scope
            ) VALUES (
                'DOI_10.1038_s41591-024-00001-1', '10.1038/s41591-024-00001-1',
                'Private Diligence Target', 'Nature Medicine', 2024, 300,
                'blast_radius_non_pmc', 'S', 5000.0,
                '{"private_tag": "keep"}'::jsonb, 'pending', TRUE, 'public_biotech'
            )
            """
        )

        # Row F: already scanned PMC row -> landmarks discovery must exclude it
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations,
                corpus_source, predicted_grade, priority_score, scan_status
            ) VALUES (
                'PMC7777777', '10.1038/s41586-024-77777-7',
                'Already Scanned PMC Nature Paper', 'Nature', 2024, 900,
                'pmc_oa', 'S', 95.0, 'scanned_clean'
            )
            """
        )

    # 1. Test landmarks discovery skips PMC-in-OpenAlex, scanned-in-DB, private, and non-research works
    fake_discovery_client = FakeOpenAlexClient(
        metadata_pages=[
            {
                "meta": {"count": 4, "next_cursor": None},
                "results": [
                    _make_work(
                        work_id="W50000001",
                        doi="10.1038/s41586-024-77777-7",  # already in DB as PMC7777777
                        citations=900,
                    ),
                    _make_work(
                        work_id="W50000002",
                        doi="10.1038/s41591-024-00001-1",  # private row in DB
                        citations=300,
                    ),
                    _make_work(
                        work_id="W50000003",
                        doi="10.1056/nejmoa2409999",
                        pmcid="PMC8888888",  # has PMCID in OpenAlex -> free in PMC
                        citations=700,
                    ),
                    _make_work(
                        work_id="W50000004",
                        doi="10.1016/s0140-6736(24)00123-4",  # brand-new eligible landmark
                        title="Landmark Global Phase 3 Clinical Trial of Novel Vaccine",
                        journal="The Lancet",
                        issn_l="0140-6736",
                        citations=1200,
                    ),
                ],
            }
        ]
    )
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        conn.read_only = True
        found_landmarks, d_stats = harvester.discover_cursor_cohort(
            fake_discovery_client,
            conn,
            cohort="landmarks",
            specs=[{"name": "test_spec", "filter": "has_content.pdf:true", "sort": "cited_by_count:desc"}],
            limit=10,
        )
    assert [c.doi for c in found_landmarks] == ["10.1016/s0140-6736(24)00123-4"]
    assert d_stats["skipped_already_scanned"] == 1
    assert d_stats["skipped_private_row"] == 1
    assert d_stats["skipped_has_pmcid"] == 1

    # 2. Test blast_radius discovery picks ONLY failed/pending non-private blast_radius_non_pmc rows
    fake_br_client = FakeOpenAlexClient(
        metadata_pages=[
            {
                "meta": {"count": 1},
                "results": [
                    _make_work(
                        work_id="W60000001",
                        doi="10.1056/nejmoa2400001",
                        citations=650,
                        has_pdf=True,
                    )
                ],
            }
        ]
    )
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        conn.read_only = True
        found_br, br_stats = harvester.discover_blast_radius_cohort(fake_br_client, conn, limit=10)
    assert len(found_br) == 1
    assert found_br[0].existing_pmcid == "PMID990011"
    assert found_br[0].existing_corpus_source == "blast_radius_non_pmc"
    assert br_stats["dois_queried"] == 1
    assert br_stats["pdf_match_rate_pct"] == 100.0

    # 3. Test atomic upsert across Row A (failed), B (scanned_clean), C (flagged), D (private), E (new)
    def _staged_cand(work: dict[str, Any], cohort: str) -> harvester.PdfCandidate:
        c = harvester.work_to_candidate(work, cohort=cohort, require_research_filter=False)
        assert c is not None
        pdf = _make_pdf(c.work_id, 8192)
        c.gcs_uri = f"gs://test-bucket/openalex_pdfs/{c.work_id}.pdf"
        c.sha256 = hashlib.sha256(pdf).hexdigest()
        c.pdf_bytes = len(pdf)
        c.staged_at = "2026-12-31T12:00:00+00:00"
        return c

    to_upsert = [
        # Row A intentionally given DOI_* initially to prove DOI lookup resolves to PMID990011
        _staged_cand(_make_work(work_id="W60000001", doi="10.1056/nejmoa2400001", citations=650), "blast_radius"),
        _staged_cand(_make_work(work_id="W60000002", doi="10.1016/j.cell.2024.01.001", citations=420), "blast_radius"),
        _staged_cand(_make_work(work_id="W60000003", doi="10.1126/science.abc9999", citations=810), "blast_radius"),
        _staged_cand(_make_work(work_id="W60000004", doi="10.1038/s41591-024-00001-1", citations=300), "landmarks"),
        _staged_cand(
            _make_work(
                work_id="W50000004",
                doi="10.1016/s0140-6736(24)00123-4",
                title="Landmark Global Phase 3 Clinical Trial of Novel Vaccine",
                journal="The Lancet",
                issn_l="0140-6736",
                citations=1200,
            ),
            "landmarks",
        ),
    ]

    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        db_stats, written = harvester.upsert_candidates(conn, to_upsert)

    assert db_stats["inserted"] == 1
    assert db_stats["updated"] == 3
    assert db_stats["skipped_private"] == 1
    assert len(written) == 4

    # Fresh-connection readback must pass
    harvester.verify_upserts(written)

    # Verify exact DB state of every row + queue.rs openalex_pdf filter query
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        rows = {
            r["pmcid"]: dict(r)
            for r in conn.execute("SELECT * FROM grade_s_candidates").fetchall()
        }

        # Row A: matched existing PMID990011 (no duplicate DOI_* row created!)
        assert "DOI_10.1056_nejmoa2400001" not in rows
        row_a = rows["PMID990011"]
        assert row_a["corpus_source"] == "blast_radius_non_pmc"
        assert row_a["scan_status"] == "pending"
        assert row_a["error_message"] is None
        assert row_a["claimed_at"] is None
        assert row_a["batch_job_id"] is None
        assert row_a["priority_score"] >= harvester.PRIORITY_MIN
        assert row_a["impact_signals"]["blast_radius"] == {"seed_author": "A1"}
        assert row_a["impact_signals"]["openalex_pdf_gcs_uri"] == "gs://test-bucket/openalex_pdfs/W60000001.pdf"
        assert row_a["impact_signals"]["openalex_work_id"] == "W60000001"
        assert row_a["impact_signals"]["openalex_cohort"] == "blast_radius"

        # Row B & C: scanned_clean and flagged NEVER clobbered!
        assert rows["DOI_10.1016_j.cell.2024.01.001"]["scan_status"] == "scanned_clean"
        assert rows["DOI_10.1016_j.cell.2024.01.001"]["corpus_source"] == "blast_radius_non_pmc"
        assert rows["DOI_10.1126_science.abc9999"]["scan_status"] == "flagged"
        assert rows["DOI_10.1126_science.abc9999"]["corpus_source"] == "blast_radius_non_pmc"

        # Row D: private row completely untouched!
        row_d = rows["DOI_10.1038_s41591-024-00001-1"]
        assert row_d["is_private"] is True
        assert row_d["priority_score"] == 5000.0
        assert "openalex_pdf_gcs_uri" not in row_d["impact_signals"]
        assert row_d["impact_signals"] == {"private_tag": "keep"}

        # Row E: new openalex_pdf landmark row
        row_e = rows["DOI_10.1016_s0140-6736_24_00123-4"]
        assert row_e["corpus_source"] == "openalex_pdf"
        assert row_e["scan_status"] == "pending"
        assert row_e["is_private"] is False
        assert harvester.PRIORITY_MIN <= row_e["priority_score"] <= harvester.PRIORITY_MAX
        assert harvester.valid_worker_identifier(row_e["pmcid"])
        assert row_e["impact_signals"]["openalex_pdf_gcs_uri"] == "gs://test-bucket/openalex_pdfs/W50000004.pdf"

        # Verify queue.rs openalex_pdf filter claims Row A (blast_radius_non_pmc) and Row E (openalex_pdf), never Row D (private)
        claimable = [
            r["pmcid"]
            for r in conn.execute(
                """
                SELECT pmcid FROM grade_s_candidates
                WHERE scan_status = 'pending'
                  AND NOT is_private
                  AND (corpus_source = 'openalex_pdf' OR impact_signals ? 'openalex_pdf_gcs_uri')
                ORDER BY priority_score DESC, citations DESC, pmcid
                """
            ).fetchall()
        ]
        assert set(claimable) == {"PMID990011", "DOI_10.1016_s0140-6736_24_00123-4"}

        # Strict database invariants check (must pass with 0 errors, 0 warnings)
        with psycopg.connect(db_url) as inv_conn:
            errors, warnings = check_db_invariants.check_invariants(inv_conn)
        assert errors == []
        assert warnings == []
