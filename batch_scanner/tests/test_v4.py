"""Offline JATS fixtures and opt-in temporary PostgreSQL queue tests."""

import os
from unittest.mock import Mock

import pytest
import requests

from batch_scanner import worker
from batch_scanner.detectors import xml_forensics_v4 as v4


def table(headers, *rows, caption=""):
    def tr(row):
        return "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"

    return f"<table-wrap><caption>{caption}</caption><table>{tr(headers)}{''.join(map(tr, rows))}</table></table-wrap>"


def article(tmp_path, content):
    path = tmp_path / "article.nxml"
    path.write_text(f'<article xmlns="urn:jats"><body>{content}</body></article>')
    return path


def scan(tmp_path, content, **kwargs):
    hits = v4.scan_xml(article(tmp_path, content), **kwargs)
    for hit in hits:
        assert hit["module"] == "xml_v4" and hit["asset"] == "article.nxml"
        assert hit["score"] >= 0.94 and hit["evidence"]
        assert worker.scanner_name(hit) == "batch_v4/" + hit["rule"]
    return [h["rule"] for h in hits]


@pytest.mark.parametrize(
    "label,n,mean,sd,expected",
    [
        ("MMSE", 10, "2.17", "1.00", ["grim"]),
        ("MMSE", 10, "2.00", "0.11", ["grimmer"]),
        ("PHQ-9", 10, "26.00", "12.00", ["bhatia_davis"]),
        ("MMSE", 10, "2.00", "0.00", []),
        ("MMSE", 10, "2.01", "0.00", []),
        ("MMSE", "10-12", "2.17", "0.11", []),
        ("MMSE change", 10, "2.17", "0.11", []),
        ("Weight", 10, "2.17", "0.11", []),
    ],
)
def test_grim(tmp_path, label, n, mean, sd, expected):
    assert (
        scan(tmp_path, table(["Scale", "N", "Mean", "SD"], [label, n, mean, sd]))
        == expected
    )


def test_arm_summary(tmp_path):
    xml = table(
        ["Score", "Treatment (n=10)"], ["GAD-7", "2.17 ± 1.20"], caption="Mean ± SD"
    )
    assert scan(tmp_path, xml) == ["grim"]
    for ambiguous in ("Mean ± SE", "Mean ± SD, missing data", "Adjusted mean ± SD"):
        assert not scan(tmp_path, xml.replace("Mean ± SD", ambiguous))


@pytest.mark.parametrize(
    "report,expected",
    [
        ("t(42) = 0.12, p = 0.001", ["statcheck_p"]),
        ("F(2, 48) = 24.01, p = 0.65", ["statcheck_p"]),
        ("t(42) = 0.12, p = 0.905", []),
        ("t(42) = 2.02, p = 0.051", []),
        ("Bonferroni corrected t(42) = 6.00, p = 0.32", []),
    ],
)
def test_statcheck(tmp_path, report, expected):
    assert scan(tmp_path, f"<p>{report}</p>") == expected


def test_continuous(tmp_path):
    xml = table(
        ["Mean ± SD", "A (n=40)", "B (n=40)", "P"],
        ["Weight", "10.11 ± 2.00", "10.12 ± 2.00", "0.001"],
        caption="Independent samples t-test",
    )
    assert scan(tmp_path, xml) == ["continuous_p"]
    assert not scan(tmp_path, xml.replace("0.001", "0.98"))
    assert not scan(tmp_path, xml.replace("Independent samples", "Paired"))


def test_regression(tmp_path):
    xml = table(["Term", "β", "HR", "95% CI"], ["Age", "0.693", "0.55", "0.45–0.67"])
    assert scan(tmp_path, xml) == ["regression_exp_beta"]
    assert scan(tmp_path, xml.replace("0.55", "2.00")) == ["regression_ratio_ci"]
    assert not scan(tmp_path, xml.replace("0.693", "−0.60"))
    assert not scan(tmp_path, xml.replace("β", "Standardized β"))
    pearson = table(["Pearson r", "N", "P"], ["0.01", 150, "0.001"])
    assert scan(tmp_path, pearson) == ["pearson_p"]
    assert not scan(tmp_path, pearson.replace("0.001", "0.91"))


def test_survival(tmp_path):
    xml = table(
        ["Time (months)", "Number at risk", "Events"],
        [0, 100, 0],
        [6, 80, 18],
        [12, 85, 21],
    )
    assert scan(tmp_path, xml) == ["km_risk_increase"]
    assert not scan(
        tmp_path, xml.replace("85", "10")
    )  # cumulative events can exceed those remaining
    assert not scan(tmp_path, xml.replace("12", "3"))
    assert not scan(tmp_path, xml.replace("<caption>", "<caption>Delayed entry"))
    assert not scan(
        tmp_path, table(["Time", "Arm", "At risk"], [0, "A", 50], [6, "B", 60])
    )
    horizontal = table(
        ["Months", 0, 6, 12],
        ["At risk", 100, 80, 65],
        ["Cumulative events", 0, 12, 120],
    )
    assert scan(tmp_path, horizontal) == ["km_events_exceed_risk"]
    assert not scan(tmp_path, horizontal.replace("120", "22"))
    assert not scan(
        tmp_path,
        table(["Time", "At risk", "Interval events"], [0, 100, 0], [6, 20, 70]),
    )  # 70 events could have occurred before the 6-month tick


TRIAL = "<p>This trial was registered at ClinicalTrials.gov (NCT12345678).</p>"
OUTCOME = "<p>The primary outcome was mortality at 30 days, p = 0.001.</p>"


@pytest.fixture
def registry(monkeypatch):
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT12345678"},
            "designModule": {"designInfo": {"allocation": "RANDOMIZED"}},
        },
        "resultsSection": {
            "outcomeMeasuresModule": {
                "outcomeMeasures": [
                    {
                        "type": "PRIMARY",
                        "title": "Mortality",
                        "timeFrame": "30 days",
                        "analyses": [{"pValue": "0.42"}],
                    },
                    {"type": "SECONDARY", "title": "Stroke", "timeFrame": "30 days"},
                ]
            }
        },
    }
    get = Mock(return_value=Mock(status_code=200, json=Mock(return_value=study)))
    monkeypatch.setattr(requests, "get", get)
    return get


def test_ctgov(tmp_path, registry):
    assert scan(tmp_path, TRIAL + OUTCOME, ctgov_timeout=1.25) == ["ctgov_primary_p"]
    registry.assert_called_once_with(
        "https://clinicaltrials.gov/api/v2/studies/NCT12345678",
        timeout=1.25,
        allow_redirects=False,
    )
    assert not scan(tmp_path, TRIAL + OUTCOME.replace("0.001", "0.42"))
    assert not scan(tmp_path, TRIAL + OUTCOME.replace("30 days", "60 days"))
    assert scan(tmp_path, TRIAL + OUTCOME.replace("mortality", "stroke")) == [
        "ctgov_primary_switch"
    ]
    assert not scan(tmp_path, TRIAL + OUTCOME.replace("mortality", "pain"))
    assert not scan(tmp_path, TRIAL + OUTCOME + "<p>Protocol amended.</p>")


def test_ctgov_enrollment(tmp_path, registry):
    study = registry.return_value.json.return_value
    study["protocolSection"]["statusModule"] = {"overallStatus": "COMPLETED"}
    study["protocolSection"]["designModule"]["enrollmentInfo"] = {
        "type": "ACTUAL",
        "count": 200,
    }
    flow = {
        "groups": [{"id": k, "title": k} for k in "AB"],
        "periods": [
            {
                "milestones": [
                    {
                        "type": "STARTED",
                        "achievements": [
                            {"groupId": k, "numSubjects": "100"} for k in "AB"
                        ],
                    }
                ]
            }
        ],
    }
    study["resultsSection"]["participantFlowModule"] = flow
    assert scan(tmp_path, TRIAL + "<p>300 participants were randomized.</p>") == [
        "ctgov_enrollment"
    ]
    assert not scan(tmp_path, TRIAL + "<p>200 participants were randomized.</p>")


@pytest.mark.parametrize(
    "mention",
    [
        "<sec><title>Discussion</title>" + TRIAL + "</sec>",
        "<p>Another trial (NCT12345678) reported this.</p>",
        "<ref-list><ref><p>Trial registration: NCT12345678</p></ref></ref-list>",
        "<p>Trial registration: NCT123456789</p>",
        TRIAL + "<p>Trial registration: NCT87654321</p>",
        "<p>Our prior study was registered as NCT12345678.</p>",
    ],
)
def test_ctgov_requires_own_id(tmp_path, registry, mention):
    assert not scan(tmp_path, mention + OUTCOME)
    assert not scan(tmp_path, TRIAL + OUTCOME, enable_ctgov=False)
    registry.assert_not_called()


@pytest.mark.parametrize(
    "failure", [requests.Timeout(), requests.ConnectionError(), 429, 503]
)
def test_ctgov_unavailable(tmp_path, registry, failure):
    if isinstance(failure, int):
        registry.return_value.status_code = failure
    else:
        registry.side_effect = failure
    assert scan(tmp_path, TRIAL + OUTCOME + "<p>z = 0.15, p = 0.001</p>") == [
        "statcheck_p"
    ]
    assert registry.call_count == 1 and registry.call_args.kwargs["timeout"] == 8.0


def test_merged_cells_do_not_copy_statistics(tmp_path):
    xml = table(["Time", "At risk"], [0, 8], [2, 10]).replace(
        "<td>8", '<td rowspan="2">8'
    )
    assert scan(tmp_path, xml + STAT) == ["statcheck_p"]


def test_isolate_detectors(tmp_path, monkeypatch):
    monkeypatch.setattr(v4.grim, "scale", Mock(side_effect=ValueError))
    assert scan(tmp_path, table(["Time", "At risk"], [0, 30], [1, 45])) == [
        "km_risk_increase"
    ]


SEG = table(
    ["Dice", "IoU", "Precision", "Recall", "F1"],
    ["0.70", "0.90", "0.80", "0.60", "0.95"],
)
STAT = "<p>t(42) = 0.12, p = 0.001</p>"
OLD = table(["Sensitivity", "Specificity", "Accuracy"], [80, 90, 95])


@pytest.mark.parametrize("fast", ["0", "1"])
def test_worker_leads(tmp_path, monkeypatch, fast):
    monkeypatch.setenv("BATCH_FAST_CLINICAL_ONLY", fast)
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    article(tmp_path, SEG + SEG + STAT + OLD)
    hits = {worker.scanner_name(h): h for h in worker.scan(tmp_path)}
    assert set(hits) == {
        "batch_v3/accuracy_outside_sens_spec",
        "batch_v4/iou_exceeds_dice",
        "batch_v4/f1_exceeds_harmonic_bound",
        "batch_v4/statcheck_p",
    }
    assert hits["batch_v4/iou_exceeds_dice"]["match_count"] == 2
    assert hits["batch_v4/f1_exceeds_harmonic_bound"]["upper_bound"] < 0.70
    article(tmp_path, SEG.replace("0.90", "0.60").replace("0.95", "0.68"))
    assert not worker.scan(tmp_path)


def test_xml_only_rescan(monkeypatch):
    monkeypatch.setenv("BATCH_SCAN_MODE", "v4_xml_rescan")

    monkeypatch.setattr(
        worker.clinical_diag_forensics,
        "check",
        lambda row: pytest.fail("unexpected v3 clinical check"),
    )

    def fetch(self, paper, *, xml_only, workbooks_and_xml_only=False):
        assert xml_only
        article(self.root, SEG + STAT + OLD)
        (self.root / "invalid.pdf").touch()
        return "fixture"

    monkeypatch.setattr(worker.Package, "fetch", fetch)
    monkeypatch.setattr(
        worker, "rust", lambda *a, **kw: pytest.fail("unexpected Rust scan")
    )
    hits, _, _ = worker.process({"pmcid": f"PMC{os.getpid()}00000"})
    assert {h["rule"] for h in hits} == {*worker.V4_CLINICAL, "statcheck_p"}


@pytest.mark.skipif(
    not os.getenv("BATCH_TEST_SQL"), reason="temporary PostgreSQL tables"
)
def test_rescan_queue(monkeypatch, tmp_path):
    monkeypatch.setenv("BATCH_SCAN_MODE", "v4_xml_rescan")
    article(tmp_path, SEG + STAT)
    hits = worker.scan(tmp_path)
    with worker.connect() as db:
        for name in ("grade_s_candidates", "scanner_hits"):
            db.execute(f"CREATE TEMP TABLE {name} (LIKE public.{name} INCLUDING ALL)")
        db.execute("SET search_path TO pg_temp")
        db.execute("""INSERT INTO grade_s_candidates
            (pmcid,corpus_source,predicted_grade,scan_status,batch_job_id,impact_signals) VALUES
            ('PMC1','pmc_oa','S','flagged','original','{"existing":1}'),
            ('PMC2','pmc_oa','S','scanned_clean','original','{}'),
            ('PMC3','pmc_oa','A','flagged','other','{}'),
            ('PMC4','pmc_oa','S','pending',NULL,'{}'),
            ('PMC5','pmc_oa','S','scanned_clean','original','{"v4_xml_done":true}')""")
        db.execute("""INSERT INTO scanner_hits(id,paper_id,scanner_name) VALUES
                      (5,'PMC1','batch_v4/statcheck_p')""")
        (first,) = worker.claim(db, "new", 1, "all")
        (other,) = worker.claim(db, "other", 10, "all")
        assert (first["pmcid"], other["pmcid"]) == ("PMC1", "PMC2")
        assert not worker.claim(db, "again", 10, "all")
        assert worker.finish(db, first, hits + hits, None) == ("rescanned", [6, 7])
        with pytest.raises(RuntimeError, match="lost claim"):
            worker.finish(db, first, hits, None)
        assert worker.finish(db, other, [], "download") == ("failed", [])
        assert not worker.claim(db, "again", 10, "all")
        db.execute("""UPDATE grade_s_candidates SET impact_signals=jsonb_build_object(
          'v4_xml_claimed',now()-interval '66 minutes') WHERE pmcid='PMC2'""")
        (retry,) = worker.claim(db, "again", 10, "all")
        with pytest.raises(RuntimeError, match="lost claim"):
            worker.finish(db, other, hits, None)
        assert worker.finish(db, retry, [], None) == ("rescanned", [])
        assert not worker.claim(db, "again", 10, "all")
        assert (
            db.execute("""SELECT scan_status,batch_job_id,impact_signals FROM grade_s_candidates
                            WHERE pmcid IN ('PMC1','PMC2') ORDER BY pmcid""").fetchall()
            == [
                {
                    "scan_status": "flagged",
                    "batch_job_id": "original",
                    "impact_signals": {"existing": 1, "v4_xml_done": True},
                },
                {
                    "scan_status": "scanned_clean",
                    "batch_job_id": "original",
                    "impact_signals": {"v4_xml_done": True},
                },
            ]
        )
        rows = db.execute(
            "SELECT scanner_name,evidence_json FROM scanner_hits WHERE id>5"
        ).fetchall()
        assert {row["scanner_name"] for row in rows} == {
            "batch_v4/" + r for r in worker.V4_CLINICAL
        }
        assert all(row["evidence_json"]["job"] == "new" for row in rows)
