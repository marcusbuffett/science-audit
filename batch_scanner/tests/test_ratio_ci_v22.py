"""Unit tests for the raw-scale ratio CI screen."""

import math
import random
from xml.sax.saxutils import escape

import pytest

from batch_scanner import worker
from batch_scanner.detectors import ratio_ci_v22 as v22

TITLE = "Statins and stroke: a systematic review and meta-analysis"
RAW = "HR 0.75 (95% CI 0.56-0.94) for death and OR = 1.45, 95% CI: 0.95 to 1.95 for stroke."
LOG = "HR 0.75 (95% CI 0.58-0.97) for death and OR = 1.45, 95% CI: 1.02 to 2.06 for stroke."


def scan(tmp_path, abstract, title=TITLE, extra=""):
    path = tmp_path / "paper.xml"
    path.write_text(
        '<article xmlns="urn:jats"><front><article-meta><title-group><article-title>'
        f"{escape(title)}</article-title></title-group><abstract><sec><title>Results</title>"
        f"<p>{escape(abstract)}</p></sec></abstract>{extra}</article-meta></front></article>",
        encoding="utf-8",
    )
    return v22.scan_paper(xml_paths=[path])


def test_raw_symmetric_intervals_are_flagged(tmp_path):
    (hit,) = scan(tmp_path, RAW)
    assert hit["rule"] == v22.RULE
    assert hit["evidence"]["estimates_flagged"] == 2
    assert [f["ci"] for f in hit["evidence"]["flagged"]] == [
        ["0.56", "0.94"],
        ["0.95", "1.95"],
    ]
    assert worker.scanner_name(hit) == "batch_v22/ratio_ci_symmetric_on_raw_scale"
    assert worker.reserved_leads([hit], {})


def test_adjusted_ratios_are_read(tmp_path):
    for measure in ("aOR", "AOR", "AHR", "adjusted odds ratio"):
        text = RAW.replace("HR", measure).replace("OR =", f"{measure} =")
        assert scan(tmp_path, text), measure


def test_log_symmetric_intervals_are_not_flagged(tmp_path):
    assert scan(tmp_path, LOG) == []


@pytest.mark.parametrize("places", [1, 2, 3])
def test_correct_intervals_survive_rounding(places):
    rng = random.Random(places)
    for _ in range(20_000):
        x, se = math.exp(rng.uniform(-2, 2)), rng.uniform(0.01, 1.0)
        printed = [
            f"{v:.{places}f}"
            for v in (x, x * math.exp(-1.96 * se), x * math.exp(1.96 * se))
        ]
        assert not v22.check(*printed), printed


@pytest.mark.parametrize(
    "values",
    [
        ("1.01", "0.96", "1.06"),  # Narrow, so both scales fit.
        ("1.2", "0.9", "1.5"),  # One decimal cannot tell the scales apart.
        ("0.75", "0.80", "0.94"),
        ("0.75", "0.00", "1.50"),
        ("75", "10", "140"),
    ],
)
def test_ambiguous_or_malformed_values_are_not_flagged(values):
    assert not v22.check(*values)


@pytest.mark.parametrize(
    "abstract",
    [
        "Pooled log RR 0.64 (95% CI 0.37-0.91) and RR 0.75 (95% CI 0.56-0.94).",
        "Pooled log(OR) = 0.64, 95% CI 0.37-0.91 and OR 0.75 (95% CI 0.56-0.94).",
        "We assessed surrogacy. " + RAW,
    ],
)
def test_quantities_with_symmetric_intervals_are_skipped(tmp_path, abstract):
    assert scan(tmp_path, abstract) == []


def test_log_rank_is_not_a_log_ratio(tmp_path):
    assert scan(tmp_path, "Log-rank tests were used. " + RAW)


def test_needs_two_flags_and_half_of_the_estimates(tmp_path):
    one = "HR 0.75 (95% CI 0.56-0.94)."
    assert scan(tmp_path, one) == []
    assert scan(tmp_path, one + " Again, " + one) == []
    assert scan(tmp_path, RAW + " " + LOG)
    more = " RR 1.60 (95% CI 1.20-2.13)."
    assert scan(tmp_path, RAW + " " + LOG + more) == []


def test_conjunction_and_other_study_types_are_ignored(tmp_path):
    words = "either 0.75 or 0.75 (0.56-0.94), or 1.45 (0.95-1.95)"
    assert scan(tmp_path, words) == []
    assert scan(tmp_path, RAW, title="A randomised trial of statins") == []


def test_unreadable_files_do_not_raise(tmp_path):
    broken = tmp_path / "broken.xml"
    broken.write_text("<article><front>")
    empty = tmp_path / "empty.xml"
    empty.write_text("<article/>")
    assert v22.scan_paper([broken, empty, tmp_path / "missing.xml"]) == []
