import io
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from batch_scanner import fetch, pacing, staged, worker
from batch_scanner.fetch import FetchError, Package
from scripts import scan_staged_publisher as checker
from scripts import stage_publisher_source_data as downloader

PAPER = {"pmcid": "PMID1", "doi": "10.1038/example"}
BOOK = "https://static-content.springer.com/esm/example.csv"
CSV = b"x,y\n1,2\n3,5\n"


@pytest.fixture
def clock(monkeypatch):
    now = [0.]
    def sleep(delay):
        now[0] += delay
    monkeypatch.setattr(pacing, "time", SimpleNamespace(
        sleep=sleep, monotonic=lambda: now[0], time=lambda: 1000 + now[0]))
    return now


def transport(monkeypatch, responses):
    calls = []
    def send(adapter, request, **kwargs):
        calls.append((request.url, pacing.time.monotonic()))
        item = responses[len(calls)-1]
        if isinstance(item, Exception):
            raise item
        status, body, delay = item
        response = requests.Response()
        response.url = request.url
        response.status_code = status
        response.raw = io.BytesIO(body)
        if delay:
            response.headers["Retry-After"] = delay
        return response
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return calls


def test_host_clocks_and_recovery(clock):
    pacer = pacing.HostPacer(2.5, 8)
    pacer.wait("article")
    pacer.wait("cdn")
    assert clock[0] == 0
    pacer.wait("article")
    assert clock[0] == 2.5
    pacer.record("article", 429, "bad")
    pacer.wait("article")
    assert clock[0] == 7.5
    pacer.record("article", 503, "15")
    pacer.wait("article")
    assert clock[0] == 22.5
    assert pacer.hosts["cdn"].interval == 2.5
    for _ in range(19):
        pacer.record("article", 200)
    assert pacer.hosts["article"].interval == 8
    pacer.record("article", 200)
    assert pacer.hosts["article"].interval == 7.2


@pytest.mark.parametrize("delay", ["60", formatdate(1060, usegmt=True)])
def test_direct_retry_before_guard(tmp_path, monkeypatch, clock, delay):
    calls = transport(monkeypatch, [(429, b"", delay), (200, b"<p>OK</p>", None)])
    assert Package(tmp_path).fetch(PAPER) == "publisher_direct"
    assert [t for _, t in calls] == [0, 60]


def test_publisher_direct_no_double_pacing(tmp_path, monkeypatch, clock):
    monkeypatch.setenv("PUBLISHER_MIN_INTERVAL_SEC", "5")
    legacy = Mock(side_effect=AssertionError("legacy _pace_publisher should not run"))
    monkeypatch.setattr(fetch, "_pace_publisher", legacy)
    calls = transport(monkeypatch, [(200, b"<p>OK</p>", None)])
    assert Package(tmp_path).fetch(PAPER) == "publisher_direct"
    assert len(calls) == 1
    assert legacy.call_count == 0


def options(tmp_path):
    return SimpleNamespace(corpus="springer_all", reset_429=False, limit=1,
                           local_dir=tmp_path, gcs_bucket=None)


def test_exhaustion_keeps_pending(tmp_path, monkeypatch, clock):
    calls = transport(monkeypatch, [(429, b"", "40")] * 4)
    db = Mock()
    db.execute.return_value.fetchone.side_effect = [{"locked": True}, PAPER]
    pacer = pacing.HostPacer()
    downloader.run(db, options(tmp_path), pacer)
    assert [t for _, t in calls] == [0, 40, 80, 120]
    assert clock[0] == 160
    assert pacer.throttles == 4
    assert all(c.args[0].startswith("SELECT") for c in db.execute.call_args_list)
    assert not list(tmp_path.iterdir())


def test_denied_is_not_empty(tmp_path, monkeypatch, clock):
    transport(monkeypatch, [(403, b"", None)])
    with pytest.raises(FetchError):
        downloader.stage(PAPER, pacing.HostPacer(), tmp_path, None)


def test_timeout_defers_and_continues(tmp_path, monkeypatch, clock):
    paper2 = {"pmcid": "PMID2", "doi": "10.1038/ok"}
    transport(monkeypatch, [requests.Timeout("slow"), (200, b"<p>No tables</p>", None)])
    db = Mock()
    update_res = Mock(rowcount=1)
    lock_res = Mock()
    lock_res.fetchone.return_value = {"locked": True}
    p1_res = Mock()
    p1_res.fetchone.return_value = PAPER
    p2_res = Mock()
    p2_res.fetchone.return_value = paper2
    empty_res = Mock()
    empty_res.fetchone.return_value = None
    db.execute.side_effect = [lock_res, p1_res, update_res, p2_res, update_res, empty_res]
    args = options(tmp_path)
    args.limit = 2
    downloader.run(db, args, pacing.HostPacer())
    updates = [c for c in db.execute.call_args_list if c.args[0].lstrip().startswith("UPDATE")]
    assert len(updates) == 2
    failure, terminal, _, _, pmcid = updates[0].args[1]
    assert pmcid == "PMID1" and terminal is False
    assert failure.obj["stage_failure"]["kind"] == "other"
    assert updates[1].args[1][3] == "PMID2"
    assert updates[1].args[1][1] is True  # zero files -> scanned_clean


def test_zero_files_skips_storage_upload(tmp_path, monkeypatch, clock):
    transport(monkeypatch, [(200, b"<p>No source data</p>", None)])
    monkeypatch.setattr(staged, "bucket", lambda _: pytest.fail("should not upload empty bundle"))
    signals = downloader.stage(PAPER, pacing.HostPacer(), tmp_path, "test")
    assert signals["staged_files"] == 0
    assert signals["staged_urls"] == []
    assert "staged_gcs_prefix" not in signals
    assert "staged_local_dir" not in signals
    assert not list(tmp_path.iterdir())


def test_reset_429_requeues_failed(tmp_path, monkeypatch, clock):
    db = Mock()
    lock_res = Mock()
    lock_res.fetchone.return_value = {"locked": True}
    requeue_res = Mock(rowcount=7)
    empty_res = Mock()
    empty_res.fetchone.return_value = None
    db.execute.side_effect = [lock_res, requeue_res, empty_res]
    args = options(tmp_path)
    args.reset_429 = True
    downloader.run(db, args, pacing.HostPacer())
    sql, params = db.execute.call_args_list[1].args
    assert "scan_status='pending'" in sql and "scan_status='failed'" in sql
    assert params == ("%HTTP 429%",)


def test_dual_write_and_offline_check(tmp_path, monkeypatch, clock):
    calls = transport(monkeypatch, [(200, BOOK.encode(), None), (429, b"", "12"), (200, CSV, None)])
    remote = {}
    def blob(key):
        return SimpleNamespace(
            upload_from_filename=lambda path: remote.update({key: Path(path).read_bytes()}),
            download_to_filename=lambda path: Path(path).write_bytes(remote[key]))
    monkeypatch.setattr(staged, "bucket", lambda _: SimpleNamespace(blob=blob))
    signals = downloader.stage(PAPER, pacing.HostPacer(), tmp_path, "test")
    paper = dict(PAPER, impact_signals=signals)
    assert signals["staged_urls"] == [BOOK]
    assert signals["staged_files"] == 1
    assert list(remote)[-1] == "staged_publisher/PMID1/manifest.json"
    assert [t for _, t in calls] == [0, 0, 12]
    monkeypatch.setattr(requests.Session, "send", lambda *a, **kw: pytest.fail("publisher traffic"))
    local = Path(signals["staged_local_dir"])
    with monkeypatch.context() as m:
        m.setattr(staged, "bucket", lambda _: pytest.fail("expected local"))
        assert checker.check(paper) == []
        next(local.glob("*.csv")).write_bytes(b"corrupt")
        with pytest.raises(FetchError, match="checksum"):
            checker.check(paper)
    root = tmp_path / "check"
    root.mkdir()
    assert Package(root).fetch(paper) == "gcs_staged"
    assert not (root / "manifest.json").exists()
    assert next(root.glob("*.csv")).read_bytes() == CSV
    del signals["staged_local_dir"]
    assert checker.check(paper) == []


@pytest.mark.parametrize(
    "manifest_body,match",
    [
        (b"{not-json", "invalid staged manifest"),
        (json.dumps({"pmcid": "OTHER", "sha256": {"a.csv": "dead"}}).encode(), "invalid staged manifest"),
        (json.dumps({"pmcid": "PMID1", "sha256": {"../escape.csv": "dead"}}).encode(), "invalid staged filename"),
        (json.dumps({"pmcid": "PMID1", "sha256": {"evil.py": "dead"}}).encode(), "invalid staged filename"),
        (json.dumps({"pmcid": "PMID1", "sha256": {"missing.csv": "dead"}}).encode(), "staged file unavailable"),
    ],
)
def test_corrupt_staged_manifests_rejected(tmp_path, manifest_body, match):
    bundle = tmp_path / "PMID1"
    bundle.mkdir()
    (bundle / "manifest.json").write_bytes(manifest_body)
    paper = {
        "pmcid": "PMID1",
        "impact_signals": {"staged_local_dir": str(bundle), "staged_files": 1},
    }
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(FetchError, match=match):
        staged.load_bundle(paper, work)


def test_offline_checker_run_blocks_publisher_and_records_corrupt(tmp_path, monkeypatch):
    monkeypatch.setattr(requests.Session, "send", lambda *a, **kw: pytest.fail("publisher traffic"))
    good_dir = tmp_path / "PMID1"
    good_dir.mkdir()
    csv_path = good_dir / "pub0-example.csv"
    csv_path.write_bytes(CSV)
    good_signals = staged.publish(good_dir, "PMID1", [BOOK], tmp_path / "staged", None)

    bad_dir = tmp_path / "staged" / "PMID2"
    bad_dir.mkdir(parents=True)
    (bad_dir / "pub0-bad.csv").write_bytes(b"corrupted")
    (bad_dir / "manifest.json").write_text(json.dumps({
        "pmcid": "PMID2",
        "staged_files": 1,
        "sha256": {"pub0-bad.csv": "0" * 64},
    }))

    batch = [
        {"pmcid": "PMID1", "impact_signals": good_signals},
        {"pmcid": "PMID2", "impact_signals": {"staged_local_dir": str(bad_dir), "staged_files": 1}},
    ]
    claimed_filters = []
    finished = []

    def fake_claim(db, job, count, corpus):
        claimed_filters.append(corpus)
        return batch if len(claimed_filters) == 1 else []

    def fake_finish(db, paper, hits, error):
        finished.append((paper["pmcid"], hits, error))
        return ("failed" if error else "scanned_clean"), []

    monkeypatch.setattr(worker, "claim", fake_claim)
    monkeypatch.setattr(worker, "finish", fake_finish)
    with ThreadPoolExecutor(1) as pool:
        checker.run(Mock(), pool, 2, False)
    assert claimed_filters == ["staged_offline", "staged_offline"]
    assert finished[0] == ("PMID1", [], None)
    assert finished[1][0] == "PMID2"
    assert finished[1][1] == []
    assert "FetchError staged checksum mismatch" in finished[1][2]


def test_worker_filters_and_rate_limited_defers_not_fails(monkeypatch):
    assert "staged_publisher" in worker.FILTERS
    assert "staged_offline" in worker.FILTERS
    assert "pmc_oa" in worker.FILTERS

    paper = {
        "pmcid": "PMID9",
        "batch_job_id": "job-1",
        "claimed_at": "2026-12-17T00:00:00Z",
    }
    db = Mock()
    monkeypatch.setenv("BATCH_MAX_PAPERS", "1")
    monkeypatch.setenv("BATCH_CLAIM_SIZE", "1")
    monkeypatch.setenv("CLOUD_RUN_TASK_INDEX", "1")
    monkeypatch.setattr(worker, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(worker, "claim", lambda *a, **kw: [paper])
    monkeypatch.setattr(worker, "process", lambda p, **kw: (_ for _ in ()).throw(pacing.RateLimited("HTTP 429")))
    monkeypatch.setattr(worker, "finish", lambda *a, **kw: pytest.fail("429 must never call finish/fail"))
    worker.main()
    sql, params = db.execute.call_args.args
    assert "scan_status='pending'" in sql
    assert params == ("PMID9", "job-1", "2026-12-17T00:00:00Z")


def test_queue_roundtrip(tmp_path, monkeypatch, clock, scratch_db):
    transport(monkeypatch, [(200, BOOK.encode(), None), (200, CSV, None), (200, b"<p>None</p>", None)])
    with worker.connect() as db, ThreadPoolExecutor(1) as pool:
        db.execute("CREATE TEMP TABLE grade_s_candidates (LIKE public.grade_s_candidates INCLUDING ALL)")
        db.execute("SET search_path TO pg_temp")
        db.execute("""INSERT INTO grade_s_candidates(pmcid,doi,corpus_source,scan_status,error_message)
            VALUES ('PMID1','10.1038/a','blast_radius_springer','failed','HTTP 429'),
                   ('PMID2','10.1038/b','springer_nature','pending',NULL)""")
        args = options(tmp_path)
        args.reset_429 = True
        args.limit = None
        downloader.run(db, args, pacing.HostPacer())
        def states():
            return [(r["scan_status"], r["impact_signals"]["staged_files"]) for r in
                db.execute("SELECT * FROM grade_s_candidates ORDER BY pmcid")]
        assert states() == [("pending", 1), ("scanned_clean", 0)]
        checker.run(db, pool, 1, False)
        assert states() == [("scanned_clean", 1), ("scanned_clean", 0)]


def test_doi_prefix_sql_filtering():
    assert staged.parse_doi_prefixes(["10.1038/"]) == ("10.1038/",)
    assert staged.parse_doi_prefixes(["10.1038", "10.1038/, 10.7554/elife."]) == (
        "10.1038/",
        "10.7554/elife.",
    )
    assert staged.parse_doi_prefixes(None) == ()

    clause, params = staged.doi_prefix_sql(["10.1038/"])
    assert "LIKE %s ESCAPE '\\'" in clause
    assert params == ("10.1038/%", "doi\\_10.1038\\_%")

    # Execute the generated SQL predicate against an in-memory SQL table to verify
    # both DOI_10.1038_* and PMID* rows with doi='10.1038/...' match while 10.1007/*
    # and wildcard-trick rows are excluded, preserving priority_score/citations order.
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """CREATE TABLE grade_s_candidates (
            pmcid TEXT PRIMARY KEY, doi TEXT, priority_score REAL, citations INTEGER
        )"""
    )
    conn.executemany(
        "INSERT INTO grade_s_candidates VALUES (?, ?, ?, ?)",
        [
            ("DOI_10.1007_s00123-025-1", "10.1007/s00123-025-1", 100.0, 500),
            ("PMID99999", "10.1007/s00999-025-2", 99.0, 400),
            ("DOIx10.1038xbad", None, 98.0, 300),
            ("PMID88888", "10.10380/other-025-3", 97.0, 200),
            ("DOI_10.1038_s41586-025-1", "10.1038/s41586-025-1", 90.0, 50),
            ("DOI_10.1038_null_doi", None, 85.0, 20),
            ("PMID41203814", "10.1038/s41588-025-02348-2", 80.0, 10),
        ],
    )
    sqlite_clause = clause.replace("%s", "?")
    matched = [
        row[0]
        for row in conn.execute(
            f"SELECT pmcid FROM grade_s_candidates WHERE {sqlite_clause} "
            "ORDER BY priority_score DESC, citations DESC, pmcid",
            params,
        ).fetchall()
    ]
    assert matched == [
        "DOI_10.1038_s41586-025-1",
        "DOI_10.1038_null_doi",
        "PMID41203814",
    ]
    assert staged.matches_doi_prefixes({"pmcid": "PMID41203814", "doi": "10.1038/s41588-025-02348-2"}, ["10.1038/"])
    assert staged.matches_doi_prefixes({"pmcid": "DOI_10.1038_x", "doi": None}, ["10.1038/"])
    assert not staged.matches_doi_prefixes({"pmcid": "DOI_10.1007_x", "doi": "10.1007/x"}, ["10.1038/"])


def test_stage_a_pushes_doi_prefix_to_sql_and_skips_10_1007(tmp_path, monkeypatch, clock):
    calls = transport(monkeypatch, [(200, b"<p>No tables</p>", None)])
    db = Mock()
    lock_res = Mock()
    lock_res.fetchone.return_value = {"locked": True}
    requeue_res = Mock(rowcount=2)
    springerlink_row = Mock()
    springerlink_row.fetchone.return_value = {"pmcid": "DOI_10.1007_bad", "doi": "10.1007/bad"}
    nature_row = Mock()
    nature_row.fetchone.return_value = {"pmcid": "PMID41203814", "doi": "10.1038/s41588-025-02348-2"}
    update_res = Mock(rowcount=1)
    empty_res = Mock()
    empty_res.fetchone.return_value = None
    db.execute.side_effect = [lock_res, requeue_res, springerlink_row, nature_row, update_res, empty_res]

    args = options(tmp_path)
    args.reset_429 = True
    args.limit = 5
    args.doi_prefix = ["10.1038/"]
    downloader.run(db, args, pacing.HostPacer(1.5, 30.0))

    reset_sql, reset_params = db.execute.call_args_list[1].args
    assert "lower(COALESCE(doi, '')) LIKE %s ESCAPE '\\'" in reset_sql
    assert "lower(pmcid) LIKE %s ESCAPE '\\'" in reset_sql
    assert reset_params == ("%HTTP 429%", "10.1038/%", "doi\\_10.1038\\_%")

    select_sql, select_params = db.execute.call_args_list[2].args
    assert "(COALESCE(year, 0) >= 2018) DESC" in select_sql
    assert "priority_score DESC,citations DESC,pmcid" in select_sql
    assert "lower(COALESCE(doi, '')) LIKE %s ESCAPE '\\'" in select_sql
    assert select_params == ([], "10.1038/%", "doi\\_10.1038\\_%")

    # Even if a non-matching row slips through a mock, Stage A never fetches it over HTTP.
    assert len(calls) == 1
    assert "www.nature.com/articles/s41588-025-02348-2" in calls[0][0]


def test_host_pacer_same_host_serialized_fake_clock(monkeypatch):
    lock = threading.Lock()
    now = [0.0]

    def monotonic():
        with lock:
            return now[0]

    def sleep(delay):
        with lock:
            now[0] += delay

    monkeypatch.setattr(
        pacing,
        "time",
        SimpleNamespace(sleep=sleep, monotonic=monotonic, time=lambda: 1000.0 + monotonic()),
    )

    pacer = pacing.HostPacer(1.5, 30.0)
    barrier = threading.Barrier(4)
    dispatched = []

    def hit():
        barrier.wait(timeout=5)
        pacer.wait("www.nature.com")
        with lock:
            dispatched.append(now[0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(hit) for _ in range(4)]
        for fut in futures:
            fut.result(timeout=5)

    dispatched.sort()
    assert dispatched == [0.0, 1.5, 3.0, 4.5]
    for a, b in zip(dispatched, dispatched[1:]):
        assert b - a >= 1.5


def test_host_pacer_different_hosts_overlap_without_blocking(monkeypatch):
    lock = threading.Lock()
    now = [0.0]
    nature_sleeping = threading.Event()
    release_nature = threading.Event()
    sleeps = []

    def monotonic():
        with lock:
            return now[0]

    def sleep(delay):
        with lock:
            sleeps.append(delay)
        nature_sleeping.set()
        assert release_nature.wait(timeout=5)
        with lock:
            now[0] += delay

    monkeypatch.setattr(
        pacing,
        "time",
        SimpleNamespace(sleep=sleep, monotonic=monotonic, time=lambda: 1000.0 + monotonic()),
    )

    pacer = pacing.HostPacer(1.5, 30.0)
    # Prime www.nature.com so the next call enters sleep().
    pacer.wait("www.nature.com")

    with ThreadPoolExecutor(max_workers=3) as pool:
        nature_fut = pool.submit(pacer.wait, "www.nature.com")
        assert nature_sleeping.wait(timeout=5)

        # While www.nature.com is blocked in sleep(), other hosts proceed immediately.
        cdn_fut = pool.submit(pacer.wait, "static-content.springer.com")
        zenodo_fut = pool.submit(pacer.wait, "zenodo.org")
        cdn_fut.result(timeout=2)
        zenodo_fut.result(timeout=2)
        assert not nature_fut.done()

        release_nature.set()
        nature_fut.result(timeout=5)

    assert sleeps == [1.5]
    assert monotonic() == 1.5


def test_host_pacer_429_propagates_to_concurrent_waiters(monkeypatch):
    lock = threading.Lock()
    now = [0.0]
    t2_sleeping = threading.Event()
    t1_recorded = threading.Event()
    sleep_calls = []

    def monotonic():
        with lock:
            return now[0]

    def sleep(delay):
        with lock:
            first = len(sleep_calls) == 0
            sleep_calls.append(delay)
        if first:
            # Pause T2 mid-sleep so T1 can record a 429 Retry-After while T2 is waiting.
            t2_sleeping.set()
            assert t1_recorded.wait(timeout=5)
        with lock:
            now[0] += delay

    monkeypatch.setattr(
        pacing,
        "time",
        SimpleNamespace(sleep=sleep, monotonic=monotonic, time=lambda: 1000.0 + monotonic()),
    )

    pacer = pacing.HostPacer(1.5, 30.0)
    # T1 takes the slot at t=0.0.
    pacer.wait("www.nature.com")
    assert monotonic() == 0.0

    t2_dispatch = []

    def worker_t2():
        pacer.wait("www.nature.com")
        t2_dispatch.append(monotonic())

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_t2 = pool.submit(worker_t2)
        assert t2_sleeping.wait(timeout=5)

        # T1 gets HTTP 429 Retry-After: 20 while T2 is sleeping for the old 1.5s slot.
        pacer.record("www.nature.com", 429, "20")
        t1_recorded.set()

        fut_t2.result(timeout=5)

    # T2 must re-check after its initial 1.5s sleep and wait the remaining 18.5s.
    assert sleep_calls == [1.5, 18.5]
    assert t2_dispatch == [20.0]

    # T3 must also obey the doubled interval (3.0s) set by T1's 429.
    pacer.wait("www.nature.com")
    assert monotonic() == 23.0
    throttles, intervals = pacer.snapshot()
    assert throttles == 1
    assert intervals["www.nature.com"] == 3.0


def test_concurrent_stage_a_handoff_smoke(tmp_path, monkeypatch):
    clock_lock = threading.Lock()
    now = [0.0]

    def monotonic():
        with clock_lock:
            return now[0]

    def sleep(delay):
        with clock_lock:
            now[0] += delay

    monkeypatch.setattr(
        pacing,
        "time",
        SimpleNamespace(sleep=sleep, monotonic=monotonic, time=lambda: 1000.0 + monotonic()),
    )

    books = {
        "s41586-025-1": "https://static-content.springer.com/esm/p1.csv",
        "s41588-025-2": "https://static-content.springer.com/esm/p2.csv",
        "s41467-025-3": "https://static-content.springer.com/esm/p3.csv",
    }
    article_barrier = threading.Barrier(2)
    worker_threads = set()
    req_lock = threading.Lock()
    requested_urls = []

    def fake_send(adapter, request, **kwargs):
        with req_lock:
            requested_urls.append(request.url)
            worker_threads.add(threading.get_ident())
        response = requests.Response()
        response.url = request.url
        response.status_code = 200
        if "www.nature.com/articles/" in request.url:
            slug = request.url.rsplit("/", 1)[-1]
            # Wait briefly at barrier on two concurrent papers to prove real worker overlap.
            if slug in ("s41586-025-1", "s41588-025-2"):
                try:
                    article_barrier.wait(timeout=2)
                except threading.BrokenBarrierError:
                    pass
            body = books[slug].encode() if slug in books else b"<p>No source data</p>"
            response.raw = io.BytesIO(body)
        elif "static-content.springer.com/esm/" in request.url:
            response.raw = io.BytesIO(CSV)
        else:
            pytest.fail(f"unexpected url {request.url}")
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)

    coordinator_tid = threading.get_ident()
    rows = {
        "DOI_10.1007_skip1": {
            "pmcid": "DOI_10.1007_skip1",
            "doi": "10.1007/skip1",
            "source_urls": [],
            "scan_status": "pending",
            "impact_signals": {},
            "priority": 100,
        },
        "DOI_10.1038_s41586-025-1": {
            "pmcid": "DOI_10.1038_s41586-025-1",
            "doi": "10.1038/s41586-025-1",
            "source_urls": [],
            "scan_status": "pending",
            "impact_signals": {},
            "priority": 90,
        },
        "PMID41203814": {
            "pmcid": "PMID41203814",
            "doi": "10.1038/s41588-025-2",
            "source_urls": [],
            "scan_status": "pending",
            "impact_signals": {},
            "priority": 85,
        },
        "DOI_10.1038_s41467-025-3": {
            "pmcid": "DOI_10.1038_s41467-025-3",
            "doi": "10.1038/s41467-025-3",
            "source_urls": [],
            "scan_status": "pending",
            "impact_signals": {},
            "priority": 80,
        },
        "PMID41203999": {
            "pmcid": "PMID41203999",
            "doi": "10.1038/empty-4",
            "source_urls": [],
            "scan_status": "pending",
            "impact_signals": {},
            "priority": 75,
        },
    }

    class FakeDB:
        def execute(self, sql, params=None):
            # All DB access must stay serialized on the coordinator thread.
            assert threading.get_ident() == coordinator_tid
            if "pg_try_advisory_lock" in sql:
                return SimpleNamespace(fetchone=lambda: {"locked": True})
            if sql.lstrip().startswith("SELECT pmcid,doi,source_urls"):
                excluded = set(params[0])
                prefixes = ["10.1038/"] if "LIKE %s ESCAPE '\\'" in sql else []
                limit = params[-1] if "LIMIT %s" in sql else 1
                eligible = [
                    r
                    for r in sorted(rows.values(), key=lambda x: (-x["priority"], x["pmcid"]))
                    if r["scan_status"] == "pending"
                    and "staged_at" not in r["impact_signals"]
                    and r["pmcid"] not in excluded
                    and staged.matches_doi_prefixes(r, prefixes)
                ][:limit]
                result_rows = [
                    {"pmcid": r["pmcid"], "doi": r["doi"], "source_urls": r["source_urls"]}
                    for r in eligible
                ]
                return SimpleNamespace(
                    fetchall=lambda: result_rows,
                    fetchone=lambda: result_rows[0] if result_rows else None,
                )
            if sql.lstrip().startswith("UPDATE grade_s_candidates SET impact_signals"):
                signals_jsonb, is_empty, _, pmcid = params
                row = rows[pmcid]
                assert row["scan_status"] == "pending"
                assert "staged_at" not in row["impact_signals"]
                row["impact_signals"] = dict(row["impact_signals"], **signals_jsonb.obj)
                if is_empty:
                    row["scan_status"] = "scanned_clean"
                return SimpleNamespace(rowcount=1)
            raise AssertionError(f"unexpected sql: {sql}")

    args = SimpleNamespace(
        corpus="springer_all",
        doi_prefix=["10.1038/"],
        concurrency=4,
        reset_429=False,
        limit=None,
        local_dir=tmp_path,
        gcs_bucket=None,
    )
    pacer = pacing.HostPacer(1.5, 30.0)
    downloader.run(FakeDB(), args, pacer)

    # 10.1007/* was never touched.
    assert rows["DOI_10.1007_skip1"]["impact_signals"] == {}
    assert all("skip1" not in u for u in requested_urls)

    # All 4 10.1038/ papers (both DOI_* and PMID*) were staged cleanly across >= 2 threads.
    assert len(worker_threads) >= 2
    assert rows["PMID41203999"]["scan_status"] == "scanned_clean"
    assert rows["PMID41203999"]["impact_signals"]["staged_files"] == 0

    # Verify offline Stage B handoff on all 3 staged CSV bundles with publisher network blocked.
    monkeypatch.setattr(requests.Session, "send", lambda *a, **kw: pytest.fail("publisher traffic"))
    for pmcid in ("DOI_10.1038_s41586-025-1", "PMID41203814", "DOI_10.1038_s41467-025-3"):
        row = rows[pmcid]
        assert row["scan_status"] == "pending"
        assert row["impact_signals"]["staged_files"] == 1
        assert checker.check(row) == []


def test_concurrent_stage_a_clean_stop_event(tmp_path, monkeypatch, clock):
    stop_event = threading.Event()
    started = []

    def fake_stage(paper, pacer, local_dir, bucket_name):
        started.append(paper["pmcid"])
        stop_event.set()
        return {"staged_at": "2026-12-17T00:00:00+00:00", "staged_files": 0, "staged_urls": []}

    monkeypatch.setattr(downloader, "stage", fake_stage)
    papers = [
        {"pmcid": f"PMID{i}", "doi": f"10.1038/p{i}", "source_urls": []}
        for i in range(1, 7)
    ]
    idx = [0]
    committed = []

    class StopDB:
        def execute(self, sql, params=None):
            if "pg_try_advisory_lock" in sql:
                return SimpleNamespace(fetchone=lambda: {"locked": True})
            if sql.lstrip().startswith("SELECT pmcid,doi,source_urls"):
                limit = params[-1] if "LIMIT %s" in sql else 1
                batch = papers[idx[0] : idx[0] + limit]
                idx[0] += len(batch)
                return SimpleNamespace(fetchall=lambda: batch, fetchone=lambda: batch[0] if batch else None)
            if sql.lstrip().startswith("UPDATE grade_s_candidates"):
                committed.append(params[3])
                return SimpleNamespace(rowcount=1)
            raise AssertionError(sql)

    args = SimpleNamespace(
        corpus="springer_all",
        doi_prefix=["10.1038/"],
        concurrency=2,
        reset_429=False,
        limit=None,
        local_dir=tmp_path,
        gcs_bucket=None,
    )
    downloader.run(StopDB(), args, pacing.HostPacer(1.5, 30.0), stop_event=stop_event)
    # Only the initial in-flight batch (2 papers) ran and committed; remaining 4 were not claimed.
    assert sorted(started) == ["PMID1", "PMID2"]
    assert sorted(committed) == ["PMID1", "PMID2"]


def test_stage_a_cli_parsing(tmp_path):
    args = downloader.parse_args([
        "--corpus", "springer_all",
        "--doi-prefix", "10.1038/",
        "--doi-prefix", "10.7554/elife.,10.1371/",
        "--concurrency", "4",
        "--min-interval", "1.5",
        "--local-dir", str(tmp_path),
        "--no-gcs",
    ])
    assert args.concurrency == 4
    assert args.min_interval == 1.5
    assert staged.parse_doi_prefixes(args.doi_prefix) == (
        "10.1038/",
        "10.7554/elife.",
        "10.1371/",
    )
    with pytest.raises(SystemExit):
        downloader.parse_args(["--concurrency", "0", "--local-dir", str(tmp_path), "--no-gcs"])


def test_figshare_download_url_and_non_transient_repo_errors_preserve_springer_tables(tmp_path, monkeypatch, clock):
    from batch_scanner.external_repos import RepositoryClient

    # 1. Figshare API v2 uses snake_case `download_url` (not `downloadUrl`).
    figshare_meta = json.dumps({
        "version": 1,
        "license": {"name": "CC BY 4.0"},
        "files": [{"name": "data.csv", "download_url": "https://ndownloader.figshare.com/files/1", "size": len(CSV)}],
    }).encode()
    transport(monkeypatch, [(200, figshare_meta, None), (200, CSV, None)])
    rc = RepositoryClient(tmp_path / "fig", interval=0.0)
    try:
        res = rc.fetch({"repo": "figshare", "id": "28550636", "url": "https://doi.org/10.6084/m9.figshare.28550636", "version": None})
        assert len(res) == 1 and res[0]["status"] == "downloaded"
    finally:
        rc.close()

    # 2. If a Nature paper has valid Springer tables + a restricted/403 or 500 external repo link,
    #    staging keeps the Springer tables instead of discarding the entire paper.
    html_body = (
        f'<a href="{BOOK}">Source Data</a>'
        '<section id="data-availability">'
        'https://doi.org/10.7910/DVN/NHWVAJ https://doi.org/10.17605/OSF.IO/K275U'
        '</section>'
    ).encode()
    transport(monkeypatch, [
        (200, html_body, None),
        (200, CSV, None),
        (403, b"forbidden", None),
        (500, b"osf down", None),
    ])
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    signals = downloader.stage(PAPER, pacing.HostPacer(), stage_dir, None)
    assert signals["staged_files"] == 1
    assert signals["staged_urls"] == [BOOK]


def test_oversized_single_springer_file_preserves_remaining_tables(tmp_path, monkeypatch, clock):
    book2 = "https://static-content.springer.com/esm/example2.csv"
    html_body = f'<a href="{BOOK}">1</a><a href="{book2}">2</a>'.encode()
    transport(monkeypatch, [(200, html_body, None), (200, CSV, None), (200, CSV, None)])

    orig_download = Package.download_tables
    def flaky_download(self, url, name, slots=fetch.PUBLISHER_BOOK_MAX_FILES):
        if url == book2:
            raise ValueError("table too large")
        return orig_download(self, url, name, slots)

    monkeypatch.setattr(Package, "download_tables", flaky_download)
    stage_dir = tmp_path / "stage2"
    stage_dir.mkdir()
    signals = downloader.stage(PAPER, pacing.HostPacer(), stage_dir, None)
    assert signals["staged_files"] == 1
    assert signals["staged_urls"] == [BOOK]
