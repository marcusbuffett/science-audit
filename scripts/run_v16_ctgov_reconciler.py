# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "lxml>=5",
#   "numpy>=2,<3",
#   "psycopg[binary]>=3.2,<4",
#   "requests>=2.32,<3",
#   "scipy>=1.14,<2",
# ]
# ///
"""v16 ClinicalTrials.gov v2 bulk posted-results & prospective-registration reconciler.

$0, fast bulk reconciliation against ClinicalTrials.gov v2 posted-results studies:
1. Bulk-fetches all CT.gov v2 studies with ``AREA[HasResults]true`` (sharded by
   ``StudyFirstSubmitDate`` ranges for ~10s cold download, cached locally to
   ``data_tmp/ctgov_v2_results.jsonl.gz`` for instant re-runs).
2. Deterministically joins CT.gov ``ReferencePMID`` (``RESULT`` / ``DERIVED``)
   against PostgreSQL ``grade_s_candidates`` (``pmid`` / ``citing_ncts``),
   eliminating wrong-NCT regex citations.
3. Runs two zero-ambiguity forensic checks against matched PMC JATS XML:
   - ``ctgov_false_prospective_registration``
   - ``ctgov_posted_result_flip``
"""

from __future__ import annotations

import argparse
import calendar
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import gzip
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote

from lxml import etree
from psycopg.types.json import Jsonb
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_scanner.detectors.clinical_omics_registry import (  # noqa: E402
    COUNT_RX,
    CTGOV_BACKGROUND_NCT_RX,
    CTGOV_EXCLUDE_ABSTRACT_RX,
    CTGOV_EXCLUDE_TITLE_RX,
    DEFAULT_CACHE_DIR,
    NCT_RX,
    PRIMARY_PHRASE_RX,
    PV_VALUE_RX,
    SIGNED_NUM_RX,
    _SPACE_THOUSANDS_BAD_PREFIX_RX,
    _endpoint_terms,
    _flow_milestone_totals,
    _flow_started_by_group,
    _p_band,
    _parse_jats,
    _sentences,
    _time_windows,
    extract_article,
    parse_int_count,
)
from scripts.audit_db import connect  # noqa: E402

LOG = logging.getLogger(__name__)

MODULE_NAME = "ctgov_reconciler_v16"
CTGOV_SEARCH_URL = "https://clinicaltrials.gov/api/v2/studies"
S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
EPMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
DEFAULT_BULK_CACHE = ROOT / "data_tmp" / "ctgov_v2_results.jsonl.gz"

# Compact CT.gov v2 projection covering protocol metadata, references, flow, and outcomes
CTGOV_BULK_FIELDS = ",".join(
    [
        "NCTId",
        "BriefTitle",
        "OfficialTitle",
        "OverallStatus",
        "StudyType",
        "Phase",
        "DesignAllocation",
        "EnrollmentInfo",
        "StartDateStruct",
        "PrimaryCompletionDateStruct",
        "CompletionDateStruct",
        "StudyFirstSubmitDate",
        "StudyFirstPostDateStruct",
        "ResultsFirstSubmitDate",
        "ReferencePMID",
        "ReferenceType",
        "FlowGroupId",
        "FlowGroupTitle",
        "FlowPeriodTitle",
        "FlowMilestoneType",
        "FlowAchievementGroupId",
        "FlowAchievementNumSubjects",
        "FlowPreAssignmentDetails",
        "OutcomeMeasureType",
        "OutcomeMeasureTitle",
        "OutcomeMeasureTimeFrame",
        "OutcomeMeasureUnitOfMeasure",
        "OutcomeGroupId",
        "OutcomeGroupTitle",
        "OutcomeDenomCountGroupId",
        "OutcomeDenomCountValue",
        "OutcomeAnalysisGroupId",
        "OutcomeAnalysisNonInferiorityType",
        "OutcomeAnalysisPValue",
        "OutcomeAnalysisPValueComment",
        "OutcomeAnalysisStatisticalMethod",
        "OutcomeAnalysisParamType",
        "OutcomeAnalysisParamValue",
        "OutcomeAnalysisCINumSides",
        "OutcomeAnalysisCIPctValue",
        "OutcomeAnalysisCILowerLimit",
        "OutcomeAnalysisCIUpperLimit",
    ]
)

# Non-overlapping StudyFirstSubmitDate shards partitioning AREA[HasResults]true
# so bulk cold download finishes in ~10 seconds without missing any studies.
CTGOV_DATE_SHARDS = [
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[MIN,2007-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2008-01-01,2009-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2010-01-01,2012-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2013-01-01,2014-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2015-01-01,2016-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2017-01-01,2018-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2019-01-01,2020-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2021-01-01,2022-12-31]",
    "AREA[HasResults]true AND AREA[StudyFirstSubmitDate]RANGE[2023-01-01,MAX]",
]

PROSPECTIVE_CLAIM_RX = re.compile(
    r"\bprospectively\s+registered\b|"
    r"\bregistered\s+prospectively\b|"
    r"\bprospective(?:ly)?\s+(?:clinical\s+)?(?:trial\s+|study\s+)?registration\b|"
    r"\bregistered\b[^.;]{0,90}\b(?:prior\s+to|before)\s+(?:the\s+)?(?:start\s+of\s+)?"
    r"(?:patient|participant|subject|first\s+patient|first\s+participant)?\s*"
    r"(?:enrollment|enrolment|recruitment|randomi[sz]ation|inclusion|initiation)\b|"
    r"\b(?:prior\s+to|before)\s+(?:the\s+)?(?:start\s+of\s+)?"
    r"(?:patient|participant|subject|first\s+patient|first\s+participant)?\s*"
    r"(?:enrollment|enrolment|recruitment|randomi[sz]ation)\b[^.;]{0,90}\bregistered\b",
    re.IGNORECASE,
)

PROSPECTIVE_NEGATION_RX = re.compile(
    r"\b(?:not\s+prospectively|never\s+prospectively|retrospectively\s+registered|"
    r"registered\s+retrospectively|retrospective\s+registration|was\s+not\s+registered|"
    r"delayed\s+registration|registered\s+after|should\s+be\s+prospectively|"
    r"must\s+be\s+prospectively|failed\s+to\s+prospectively|unlike\s+prospectively|"
    r"whether\s+prospectively|lack\s+of\s+prospective)\b",
    re.IGNORECASE,
)

OTHER_PRIMARY_REGISTRY_RX = re.compile(
    r"\b(?:ISRCTN\s*\d{6,10}|EudraCT\s*(?:number|no\.?|id|:|#)?\s*\d{4}[-–]\d{6}[-–]\d{2}|"
    r"EUCTR\d{4}-\d{6}-\d{2}|ACTRN\d{10,16}|ANZCTR|ChiCTR[-\w]{6,20}|UMIN\d{6,12}|"
    r"DRKS\d{6,12}|NTR\d{3,6}|NL[- ]?OMON|PACTR\d{8,16}|CTRI/\d{4}/\d{2}/\d{5,8}|"
    r"IRCT\d{8,20}|SLCTR/\d{4}/\d+|TCTR\d{8,14}|JPRN-[\w-]+|KCT\d{5,10}|"
    r"WHO\s+ICTRP|jRCT[\w\d]{6,16})\b",
    re.IGNORECASE,
)

ELIGIBLE_ARTICLE_KINDS = {
    "",
    "research-article",
    "article",
    "brief-report",
    "clinical-trial",
    "original-article",
}


# ---------------------------------------------------------------------------
# Compact CT.gov v2 Bulk Fetch & Local Cache
# ---------------------------------------------------------------------------


def _compact_study(study: dict) -> dict:
    """Keep protocolSection, flow, and PRIMARY outcome measures to minimize cache size."""
    proto = study.get("protocolSection") or {}
    results = study.get("resultsSection") or {}
    oms = (results.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []
    prim_oms = [m for m in oms if m.get("type") == "PRIMARY"]
    compact_results: dict = {}
    if results.get("participantFlowModule"):
        compact_results["participantFlowModule"] = results["participantFlowModule"]
    if prim_oms:
        compact_results["outcomeMeasuresModule"] = {"outcomeMeasures": prim_oms}
    out = {"protocolSection": proto}
    if compact_results:
        out["resultsSection"] = compact_results
    return out


def _fetch_shard(filter_expr: str, *, page_size: int = 1000, timeout: float = 35.0) -> list[dict]:
    """Paginate one CT.gov v2 filter shard with retry/backoff."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "AuditScienceForensics/1.6 (+https://audit.science; bulk-ctgov-reconciler)",
            "Accept-Encoding": "gzip, deflate",
        }
    )
    studies: list[dict] = []
    page_token: str | None = None
    while True:
        params: dict[str, str | int] = {
            "filter.advanced": filter_expr,
            "pageSize": page_size,
            "fields": CTGOV_BULK_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token

        data = None
        for attempt in range(5):
            try:
                resp = session.get(CTGOV_SEARCH_URL, params=params, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                    ra = resp.headers.get("Retry-After", "")
                    delay = max(1.5 * (2**attempt), float(ra) if ra.isdigit() else 0.0)
                    time.sleep(min(delay, 20.0))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"CT.gov bulk fetch failed on shard {filter_expr!r}: {exc}") from exc
                time.sleep(min(1.5 * (2**attempt), 15.0))
        if not data:
            break
        batch = data.get("studies") or []
        for s in batch:
            studies.append(_compact_study(s))
        page_token = data.get("nextPageToken")
        if not page_token or not batch:
            break
    return studies


def fetch_or_load_ctgov_bulk(
    cache_path: Path = DEFAULT_BULK_CACHE,
    *,
    refresh: bool = False,
    max_workers: int = 8,
) -> tuple[list[dict], bool, float]:
    """Load cached CT.gov v2 posted-results JSONL.gz or bulk-download all studies (~10s).

    Returns ``(studies, loaded_from_cache, elapsed_seconds)``.
    """
    t0 = time.monotonic()
    cache_path = Path(cache_path)
    if cache_path.is_file() and not refresh:
        studies: list[dict] = []
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    studies.append(json.loads(line))
        if studies:
            return studies, True, time.monotonic() - t0

    seen_ncts: set[str] = set()
    all_studies: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(CTGOV_DATE_SHARDS))) as pool:
        futs = [pool.submit(_fetch_shard, expr) for expr in CTGOV_DATE_SHARDS]
        for fut in as_completed(futs):
            for s in fut.result():
                nct = (
                    (s.get("protocolSection") or {})
                    .get("identificationModule", {})
                    .get("nctId", "")
                    .upper()
                )
                if nct and nct not in seen_ncts:
                    seen_ncts.add(nct)
                    all_studies.append(s)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=3) as fh:
        for s in all_studies:
            fh.write(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp_path.replace(cache_path)
    return all_studies, False, time.monotonic() - t0


def build_ctgov_indexes(studies: list[dict]) -> tuple[dict[str, dict], dict[str, list[tuple[str, str]]]]:
    """Build deterministic NCT -> study and RESULT/DERIVED PMID -> [(nctId, refType)] maps."""
    nct_to_study: dict[str, dict] = {}
    pmid_to_refs: dict[str, list[tuple[str, str]]] = {}
    for study in studies:
        proto = study.get("protocolSection") or {}
        nct = str((proto.get("identificationModule") or {}).get("nctId", "")).upper().strip()
        if not nct:
            continue
        nct_to_study[nct] = study
        refs = (proto.get("referencesModule") or {}).get("references") or []
        seen_for_nct: set[str] = set()
        for ref in refs:
            rtype = str(ref.get("type", "")).upper().strip()
            if rtype not in ("RESULT", "DERIVED"):
                continue
            pmid = str(ref.get("pmid", "")).strip()
            if not pmid.isdigit() or pmid in seen_for_nct:
                continue
            seen_for_nct.add(pmid)
            pmid_to_refs.setdefault(pmid, []).append((nct, rtype))
    return nct_to_study, pmid_to_refs


# ---------------------------------------------------------------------------
# Conservative Date Parsing (YYYY / YYYY-MM / YYYY-MM-DD)
# ---------------------------------------------------------------------------


def parse_ctgov_date_bounds(
    raw_or_struct: str | dict | None,
    *,
    reject_anticipated: bool = True,
) -> tuple[date, date] | None:
    """Return ``(earliest_possible_date, latest_possible_date)`` conservatively.

    - ``YYYY-MM-DD`` -> ``(d, d)``
    - ``YYYY-MM`` -> ``(YYYY-MM-01, YYYY-MM-<last_day>)``
    - ``YYYY`` -> ``(YYYY-01-01, YYYY-12-31)``
    """
    if raw_or_struct is None:
        return None
    if isinstance(raw_or_struct, dict):
        dtype = str(raw_or_struct.get("type", "")).upper().strip()
        if reject_anticipated and dtype == "ANTICIPATED":
            return None
        raw = str(raw_or_struct.get("date", "")).strip()
    else:
        raw = str(raw_or_struct).strip()

    if not raw:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            d = date.fromisoformat(raw)
            return (d, d)
        except ValueError:
            return None
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        yr, mo = map(int, raw.split("-"))
        if not (1 <= mo <= 12):
            return None
        last_day = calendar.monthrange(yr, mo)[1]
        return (date(yr, mo, 1), date(yr, mo, last_day))
    if re.fullmatch(r"\d{4}", raw):
        yr = int(raw)
        if not (1900 <= yr <= 2100):
            return None
        return (date(yr, 1, 1), date(yr, 12, 31))
    return None


# ---------------------------------------------------------------------------
# Check 1: ctgov_false_prospective_registration
# ---------------------------------------------------------------------------


def _is_eligible_primary_trial_article(article: dict) -> bool:
    kind = str(article.get("kind", "")).lower()
    if kind and kind not in ELIGIBLE_ARTICLE_KINDS:
        return False
    title = article.get("title", "")
    abstract = article.get("abstract", "")
    methods = article.get("methods", "")
    if CTGOV_EXCLUDE_TITLE_RX.search(title):
        return False
    if CTGOV_EXCLUDE_ABSTRACT_RX.search(abstract):
        return False
    if CTGOV_EXCLUDE_ABSTRACT_RX.search(methods[:1500]):
        return False
    return True


def check_false_prospective_registration(
    article: dict,
    study: dict,
) -> dict | None:
    """Flag explicit paper claim of prospective registration contradicted by CT.gov dates.

    Triggers ONLY when:
    - Paper explicitly claims ``prospectively registered`` / ``registered prospectively`` /
      ``prior to enrollment`` (without negation or admitted retrospective registration, and
      without another primary registry ID like ISRCTN/EudraCT/ANZCTR), AND
    - Conservatively accounting for ``YYYY-MM`` date precision:
      ``studyFirstSubmitDate (earliest) > primaryCompletionDate (latest)`` OR
      ``studyFirstSubmitDate (earliest) > startDate (latest) + 180 days``.
    """
    if not _is_eligible_primary_trial_article(article):
        return None
    proto = study.get("protocolSection") or {}
    design = proto.get("designModule") or {}
    if design.get("studyType") != "INTERVENTIONAL":
        return None

    status = proto.get("statusModule") or {}
    nct = str((proto.get("identificationModule") or {}).get("nctId", "")).upper().strip()

    submit_bounds = parse_ctgov_date_bounds(status.get("studyFirstSubmitDate"), reject_anticipated=False)
    if submit_bounds is None:
        return None
    submit_earliest, _ = submit_bounds
    if submit_earliest < date(2000, 1, 1):
        return None

    start_bounds = parse_ctgov_date_bounds(status.get("startDateStruct"), reject_anticipated=True)
    comp_bounds = parse_ctgov_date_bounds(
        status.get("primaryCompletionDateStruct"), reject_anticipated=True
    )

    start_latest = start_bounds[1] if start_bounds else None
    comp_latest = comp_bounds[1] if comp_bounds else None
    if start_latest is not None and start_latest < date(2000, 1, 1):
        start_latest = None
    if comp_latest is not None and comp_latest < date(2000, 1, 1):
        comp_latest = None

    after_primary_completion = bool(comp_latest and submit_earliest > comp_latest)
    days_after_start = (submit_earliest - start_latest).days if start_latest else None
    over_180d_after_start = bool(days_after_start is not None and days_after_start > 180)
    if not (after_primary_completion or over_180d_after_start):
        return None

    # Exclude if trial also registered on another primary registry (could be prospective there!)
    reg_ctx = "\n".join(
        article.get(k, "")
        for k in ("abstract", "registration_section", "metadata", "methods", "other")
    )
    if OTHER_PRIMARY_REGISTRY_RX.search(reg_ctx):
        return None
    if re.search(
        r"\b(?:retrospectively\s+registered|registered\s+retrospectively|retrospective\s+registration)\b",
        reg_ctx,
        re.IGNORECASE,
    ):
        return None

    matched_quote = None
    matched_section = None
    for sec_name in ("registration_section", "abstract", "metadata", "methods", "other"):
        text = article.get(sec_name, "")
        if not text:
            continue
        for sent in _sentences(text):
            if not PROSPECTIVE_CLAIM_RX.search(sent):
                continue
            if PROSPECTIVE_NEGATION_RX.search(sent):
                continue
            if CTGOV_BACKGROUND_NCT_RX.search(sent):
                continue
            sent_ncts = {"NCT" + m for m in NCT_RX.findall(sent)}
            if sent_ncts and nct and nct not in sent_ncts:
                continue
            matched_quote = sent[:500]
            matched_section = sec_name
            break
        if matched_quote:
            break

    if not matched_quote:
        return None

    days_after_comp = (submit_earliest - comp_latest).days if comp_latest else None
    violation_kind = (
        "submitted_after_primary_completion"
        if after_primary_completion
        else "submitted_over_180d_after_start"
    )
    return {
        "subcheck": violation_kind,
        "nct_id": nct,
        "study_first_submit_date": status.get("studyFirstSubmitDate"),
        "start_date": (status.get("startDateStruct") or {}).get("date"),
        "primary_completion_date": (status.get("primaryCompletionDateStruct") or {}).get("date"),
        "days_after_start_conservative": days_after_start,
        "days_after_primary_completion_conservative": days_after_comp,
        "after_primary_completion": after_primary_completion,
        "over_180d_after_start": over_180d_after_start,
        "claim_section": matched_section,
        "quote": matched_quote,
    }


# ---------------------------------------------------------------------------
# Check 2: ctgov_posted_result_flip (p-value / 95% CI / >2x enrollment)
# ---------------------------------------------------------------------------


def _extract_cohort_counts_from_text(text: str) -> tuple[list[tuple[int, str]], set[int]]:
    """Extract (primary_randomized_counts, all_cohort_counts) fixing space thousands separators."""
    people = r"(?:participants|patients|subjects|adults|individuals|children|women|men|infants|volunteers)"
    primary_patterns = [
        re.compile(
            rf"\b(?:a\s+total\s+of\s+|overall,?\s+)?{COUNT_RX}\s+{people}\s+"
            rf"(?:were\s+(?:randomi[sz]ed|randomly\s+(?:assigned|allocated)|enrolled)|"
            rf"underwent\s+randomi[sz]ation)",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\bwe\s+(?:randomi[sz]ed|randomly\s+(?:assigned|allocated)|enrolled)\s+"
            rf"(?:a\s+total\s+of\s+)?{COUNT_RX}\s+{people}\b",
            re.IGNORECASE,
        ),
    ]
    broad_patterns = [
        re.compile(
            rf"\b(?:a\s+total\s+of\s+|overall,?\s+)?{COUNT_RX}\s+{people}\s+"
            rf"(?:were\s+(?:screened|assessed|registered|consented|recruited|enrolled|"
            rf"eligible|included|treated|analy[sz]ed|completed|randomi[sz]ed|"
            rf"randomly\s+(?:assigned|allocated))|underwent|entered|signed|provided)\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:screened|assessed|registered|consented|recruited|enrolled|included|"
            rf"treated|analy[sz]ed|randomi[sz]ed|randomly\s+(?:assigned|allocated))\s+"
            rf"(?:a\s+total\s+of\s+)?{COUNT_RX}\s+{people}\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:n|N)\s*=\s*{COUNT_RX}\b",
        ),
    ]
    skip_primary_rx = re.compile(
        r"\b(?:subset|subgroup|sub[- ]?cohort|site|cohort\s+[a-z0-9]|part\s+[12ab]|"
        r"phase\s+[123]|stage\s+[12]|planned|needed|target|sample\s+size|power|will|would|"
        r"at\s+least|among|of\s+whom|first\s+\d+|remaining|eligible\s+for|screened|assessed\s+for|"
        r"excluded|completed|analy[sz]ed|evaluable|per[- ]?protocol|safety\s+population|"
        r"biomarker|interim|extension|open[- ]?label|pilot|feasibility|"
        r"in\s+(?:study|trial)\s+[12ab])\b",
        re.IGNORECASE,
    )

    primary_counts: list[tuple[int, str]] = []
    all_cohort_counts: set[int] = set()

    for sent in _sentences(text):
        for bpat in broad_patterns:
            for bm in bpat.finditer(sent):
                raw = bm.group(1)
                if " " in raw and _SPACE_THOUSANDS_BAD_PREFIX_RX.search(sent[: bm.start(1)]):
                    continue
                val = parse_int_count(raw)
                if 10 <= val <= 5_000_000:
                    all_cohort_counts.add(val)

        if skip_primary_rx.search(sent):
            continue
        for pat in primary_patterns:
            m = pat.search(sent)
            if not m:
                continue
            raw = m.group(1)
            if " " in raw and _SPACE_THOUSANDS_BAD_PREFIX_RX.search(sent[: m.start(1)]):
                continue
            tail = sent[m.end() :]
            if re.search(
                r"\band\s+\d+|(?:randomi[sz]ed|assigned|allocated)\s+to\s+(?!either|one of|two|three|four|receive\s+(?:either|one))",
                tail,
                re.IGNORECASE,
            ) and not re.search(r"\bn\s*=", sent, re.IGNORECASE):
                continue
            val = parse_int_count(raw)
            if 10 <= val <= 5_000_000:
                primary_counts.append((val, sent[:400]))
                all_cohort_counts.add(val)
                break

    return primary_counts, all_cohort_counts


def _check_v16_enrollment_2x(article: dict, study: dict) -> dict | None:
    """Flag >2x enrollment discrepancy NOT explained by registered-vs-analyzed subset."""
    proto = study.get("protocolSection") or {}
    status = proto.get("statusModule") or {}
    design = proto.get("designModule") or {}
    results = study.get("resultsSection") or {}
    flow = results.get("participantFlowModule") or {}

    if status.get("overallStatus") not in ("COMPLETED", "TERMINATED"):
        return None

    enroll_info = design.get("enrollmentInfo") or {}
    actual_enroll = (
        int(enroll_info["count"])
        if enroll_info.get("type") == "ACTUAL" and str(enroll_info.get("count", "")).isdigit()
        else None
    )
    flow_totals = _flow_milestone_totals(flow)
    flow_started = flow_totals.get("STARTED")
    flow_completed = flow_totals.get("COMPLETED")

    ctgov_refs: list[int] = []
    if actual_enroll and actual_enroll >= 10:
        ctgov_refs.append(actual_enroll)
    if flow_started and flow_started >= 10 and flow_started not in ctgov_refs:
        ctgov_refs.append(flow_started)
    if not ctgov_refs:
        return None

    # Exclude multi-phase / umbrella / cluster / crossover / cohort designs
    pre_assign = str(flow.get("preAssignmentDetails", ""))
    arm_names = " ".join(str(g.get("title", "")) for g in (flow.get("groups") or []))
    if re.search(
        r"\b(?:cohort|clinician|provider|caregiver|physician|part\s+[12ab]|phase\s+[1i]|dose[- ]escalation)\b",
        arm_names,
        re.IGNORECASE,
    ):
        return None
    phases = design.get("phases") or []
    if "PHASE1" in phases and len(phases) >= 2:
        return None

    report = article.get("abstract", "") + "\n" + article.get("results", "")
    broad_text = report + "\n" + article.get("methods", "")[:4000]
    full_ctx = f"{article.get('title', '')}\n{broad_text}\n{pre_assign}"
    if re.search(
        r"\b(?:cluster[- ]?random|cross[- ]?over|run[- ]?in|lead[- ]?in|umbrella\s+trial|"
        r"platform\s+trial|basket\s+trial|adaptive\s+platform|multi[- ]?stage|dose[- ]?escalation|"
        r"phase\s*(?:1/2|i/ii|1b/2))\b",
        full_ctx,
        re.IGNORECASE,
    ):
        return None

    # Collect all CT.gov total & alternative Ns (completed, primary denoms, arm counts)
    ctgov_total_ns: set[int] = set(ctgov_refs)
    if flow_completed and flow_completed >= 10:
        ctgov_total_ns.add(flow_completed)
    for om in (results.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []:
        if om.get("type") == "PRIMARY":
            for denom in om.get("denoms") or []:
                vals = [
                    int(c["value"])
                    for c in denom.get("counts") or []
                    if str(c.get("value", "")).isdigit()
                ]
                if vals:
                    ctgov_total_ns.add(sum(vals))
    ctgov_arm_ns = {v for v in _flow_started_by_group(flow).values() if v >= 10}
    ctgov_all_ns = ctgov_total_ns | ctgov_arm_ns

    primary_counts, _ = _extract_cohort_counts_from_text(report)
    if not primary_counts:
        return None
    _, all_paper_cohort_ns = _extract_cohort_counts_from_text(broad_text)

    # Zero-FP subset guard: if ANY registered/screened/consented/analyzed/completed N
    # in the paper matches ANY CT.gov total N within 25% (or arm N within 15%),
    # it is a cohort-stage or single-arm difference, NOT a contradiction.
    for pn in all_paper_cohort_ns:
        for cn in ctgov_total_ns:
            if abs(pn - cn) / max(pn, cn) <= 0.25:
                return None
        for an in ctgov_arm_ns:
            if abs(pn - an) / max(pn, an) <= 0.15:
                return None

    paper_n, quote = primary_counts[0]
    primary_ctgov_n = flow_started or actual_enroll
    assert primary_ctgov_n is not None

    # Require >2x discrepancy AND >= 30 participants against EVERY CT.gov total reference N
    for cn in ctgov_total_ns:
        ratio = max(paper_n, cn) / max(min(paper_n, cn), 1)
        if ratio <= 2.0 or abs(paper_n - cn) < 30:
            return None

    ratio = max(paper_n, primary_ctgov_n) / max(min(paper_n, primary_ctgov_n), 1)
    return {
        "subcheck": "enrollment_2x_mismatch",
        "paper_n": paper_n,
        "ctgov_enrollment": actual_enroll,
        "ctgov_flow_started": flow_started,
        "ctgov_reference_n": primary_ctgov_n,
        "fold_ratio": round(ratio, 3),
        "abs_diff": abs(paper_n - primary_ctgov_n),
        "quote": quote,
    }


def _check_v16_posted_outcome_flip(article: dict, study: dict) -> dict | None:
    """Flag stark primary-outcome p-value flip (CT.gov p >= 0.10 vs paper p < 0.05) or disjoint 95% CI."""
    results = study.get("resultsSection") or {}
    measures = (results.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []
    prim = [m for m in measures if m.get("type") == "PRIMARY"]
    if not prim:
        return None

    full_ctx = "\n".join(
        str(article.get(k, ""))
        for k in ("title", "abstract", "methods", "results", "other")
    )
    if re.search(
        r"\b(?:non[- ]?inferiority|co[- ]?primary|protocol\s+amendment|amended\s+(?:the\s+)?primary|"
        r"changed\s+(?:the\s+)?primary|revised\s+(?:the\s+)?primary|modified\s+(?:the\s+)?primary|"
        r"original\s+primary|prespecified\s+change)\b",
        full_ctx,
        re.IGNORECASE,
    ):
        return None

    report = article.get("abstract", "") + "\n" + article.get("results", "")
    effect_rx = re.compile(
        rf"\b(hazard\s+ratio|risk\s+ratio|relative\s+risk|odds\s+ratio|mean\s+difference|HR|RR|OR)\b"
        rf"(?:[^.;()=]{{0,45}}?)\s*[=:,]?\s*({SIGNED_NUM_RX})\s*[,;( \[]+\s*"
        rf"95(?:\.0)?\s*%\s*(?:CI|confidence\s+interval)[,: =]*({SIGNED_NUM_RX})\s*(?:to|-|,)\s*({SIGNED_NUM_RX})",
        re.IGNORECASE,
    )
    metric_norm = {
        "hazard ratio": "HR",
        "hr": "HR",
        "risk ratio": "RR",
        "relative risk": "RR",
        "rr": "RR",
        "odds ratio": "OR",
        "or": "OR",
        "mean difference": "MD",
    }

    # Check if the paper reports ANY non-significant primary p-value overall
    # (prevents grabbing an adjacent secondary/within-group p-value in multi-clause prose).
    paper_has_nonsig_primary_p = False
    for sent in _sentences(report):
        if not PRIMARY_PHRASE_RX.search(sent):
            continue
        if re.search(r"\b(?:subgroup|secondary|post[- ]?hoc|sensitivity|interaction|exploratory)\b", sent, re.I):
            continue
        for op, val in re.findall(r"\bp(?:[ -]?value)?\s*" + PV_VALUE_RX, sent, re.IGNORECASE):
            if _p_band(op, val) == "nonsig":
                paper_has_nonsig_primary_p = True
                break

    for sent in _sentences(report):
        if not PRIMARY_PHRASE_RX.search(sent):
            continue
        if re.search(
            r"\b(?:subgroup|secondary|adjusted|post[- ]?hoc|per[- ]?protocol|sensitivity|"
            r"interaction|interim|one[- ]?sided|exploratory|milestone|landmark|safety|"
            r"assumption|proportional\s+(?:odds|hazards)|goodness[- ]of[- ]fit|"
            r"heterogeneity|linearity|normality|sphericity|homogeneity|for\s+trend|"
            r"carryover|futility)\b",
            sent,
            re.IGNORECASE,
        ):
            continue

        matched: list[dict] = []
        sent_terms = _endpoint_terms(sent)
        sent_win = _time_windows(sent)
        for m in prim:
            m_terms = _endpoint_terms(m.get("title", ""))
            m_win = _time_windows(m.get("timeFrame", ""))
            win_ok = (not m_win) or (not sent_win) or (m_win == sent_win)
            if m_terms and (m_terms <= sent_terms or len(m_terms & sent_terms) >= 2) and win_ok:
                matched.append(m)
        if not matched and len(prim) == 1:
            m_win = _time_windows(prim[0].get("timeFrame", ""))
            if not m_win or not sent_win or m_win == sent_win:
                matched = prim
        if len(matched) != 1:
            continue

        outcome = matched[0]
        analyses = outcome.get("analyses") or []
        valid_analyses = [
            a
            for a in analyses
            if not str(a.get("nonInferiorityType", "")).startswith("NON_INFERIORITY")
            and a.get("ciNumSides") != "ONE_SIDED"
            and not a.get("pValueComment")
        ]
        if not valid_analyses:
            continue

        # 1. Stark p-value flip: ALL valid analyses on matched primary outcome have p >= 0.10
        #    while paper reports primary p < 0.05 (and never reports a non-sig primary p).
        if (
            not paper_has_nonsig_primary_p
            and len(valid_analyses) == 1
            and len(outcome.get("groups") or []) <= 2
        ):
            a = valid_analyses[0]
            posted_m = re.fullmatch(PV_VALUE_RX, str(a.get("pValue", "")).strip())
            pub_ps = re.findall(r"\bp(?:[ -]?value)?\s*" + PV_VALUE_RX, sent, re.IGNORECASE)
            if posted_m and len(pub_ps) == 1:
                posted_band = _p_band(*posted_m.groups())
                pub_band = _p_band(*pub_ps[0])
                if pub_band == "sig" and posted_band == "nonsig":
                    return {
                        "subcheck": "outcome_p_value_flip",
                        "outcome_title": outcome.get("title", ""),
                        "time_frame": outcome.get("timeFrame", ""),
                        "paper_p": "".join(pub_ps[0]).strip(),
                        "ctgov_p": str(a.get("pValue", "")).strip(),
                        "ctgov_analysis": {
                            k: a.get(k)
                            for k in (
                                "pValue",
                                "statisticalMethod",
                                "paramType",
                                "paramValue",
                                "ciLowerLimit",
                                "ciUpperLimit",
                            )
                            if k in a
                        },
                        "quote": sent[:500],
                    }

        # 2. Disjoint 95% CI contradiction on matched metric
        effs = list(effect_rx.finditer(sent))
        if len(effs) == 1 and len(valid_analyses) == 1 and len(outcome.get("groups") or []) <= 2:
            a = valid_analyses[0]
            a_metric = metric_norm.get(
                str(a.get("paramType", "")).split("(")[0].strip().lower()
            )
            p_metric = metric_norm.get(
                re.sub(r"\s+", " ", effs[0].group(1).strip().lower())
            )
            if a_metric and a_metric == p_metric and str(a.get("ciPctValue", "")) in ("95", "95.0"):
                try:
                    c_val = float(a["paramValue"])
                    c_lo = float(a["ciLowerLimit"])
                    c_hi = float(a["ciUpperLimit"])
                    p_val, p_lo, p_hi = map(float, effs[0].groups()[1:])
                except (KeyError, TypeError, ValueError):
                    c_val = c_lo = c_hi = p_val = p_lo = p_hi = None  # type: ignore[assignment]
                if (
                    c_val is not None
                    and c_lo <= c_val <= c_hi
                    and p_lo <= p_val <= p_hi
                ):
                    if a_metric == "MD":
                        intervals = [(c_lo, c_hi), (-c_hi, -c_lo)]
                    elif c_lo > 0 and p_lo > 0:
                        intervals = [(c_lo, c_hi), (1.0 / c_hi, 1.0 / c_lo)]
                    else:
                        intervals = []
                    if intervals and all(p_hi < lo or p_lo > hi for lo, hi in intervals):
                        return {
                            "subcheck": "outcome_effect_ci_contradiction",
                            "outcome_title": outcome.get("title", ""),
                            "metric": a_metric,
                            "paper_estimate": [p_val, p_lo, p_hi],
                            "ctgov_estimate": [c_val, c_lo, c_hi],
                            "quote": sent[:500],
                        }

    return None


def check_posted_result_flip(article: dict, study: dict) -> dict | None:
    """Run zero-ambiguity posted-result flip checks (p-value, 95% CI, >2x enrollment)."""
    if not _is_eligible_primary_trial_article(article):
        return None
    proto = study.get("protocolSection") or {}
    design = proto.get("designModule") or {}
    if design.get("studyType") != "INTERVENTIONAL":
        return None

    details: list[dict] = []
    res_out = _check_v16_posted_outcome_flip(article, study)
    if res_out:
        details.append(res_out)
    res_enr = _check_v16_enrollment_2x(article, study)
    if res_enr:
        details.append(res_enr)
    if not details:
        return None
    return {
        "subchecks": [d["subcheck"] for d in details],
        "details": details,
    }


def reconcile_article_with_study(
    article: dict,
    study: dict,
    *,
    asset: str = "article.xml",
    match_meta: dict | None = None,
) -> list[dict]:
    """Run both zero-ambiguity v16 CT.gov checks on a deterministically matched paper + study."""
    proto = study.get("protocolSection") or {}
    nct = str((proto.get("identificationModule") or {}).get("nctId", "")).upper().strip()
    brief_title = str((proto.get("identificationModule") or {}).get("briefTitle", ""))
    overall_status = str((proto.get("statusModule") or {}).get("overallStatus", ""))

    hits: list[dict] = []

    prosp = check_false_prospective_registration(article, study)
    if prosp:
        if prosp["after_primary_completion"]:
            timing_desc = (
                f"submitted {prosp['study_first_submit_date']} AFTER primary completion "
                f"{prosp['primary_completion_date']} (+{prosp['days_after_primary_completion_conservative']}d)"
            )
        else:
            timing_desc = (
                f"submitted {prosp['study_first_submit_date']}, "
                f"+{prosp['days_after_start_conservative']}d after start {prosp['start_date']}"
            )
        hits.append(
            {
                "rule": "ctgov_false_prospective_registration",
                "module": MODULE_NAME,
                "asset": asset,
                "score": 0.97 if prosp["after_primary_completion"] else 0.95,
                "summary": (
                    f"Paper claims prospective registration, but CT.gov ({nct}) was {timing_desc}"
                ),
                "evidence": {
                    "nct_id": nct,
                    "ctgov_url": f"https://clinicaltrials.gov/study/{nct}",
                    "ctgov_title": brief_title,
                    "ctgov_status": overall_status,
                    "match": match_meta or {},
                    **prosp,
                },
            }
        )

    flip = check_posted_result_flip(article, study)
    if flip:
        primary = flip["details"][0]
        if primary["subcheck"] == "outcome_p_value_flip":
            paper_p_disp = primary["paper_p"].lstrip("=")
            ctgov_p_disp = primary["ctgov_p"].lstrip("=")
            summary = (
                f"CT.gov ({nct}) posted primary outcome p={ctgov_p_disp} (non-significant) "
                f"contradicts paper primary p={paper_p_disp}"
            )
            score = 0.97
        elif primary["subcheck"] == "outcome_effect_ci_contradiction":
            summary = (
                f"CT.gov ({nct}) posted primary {primary['metric']} 95% CI "
                f"{primary['ctgov_estimate']} is disjoint from paper {primary['paper_estimate']}"
            )
            score = 0.96
        else:
            summary = (
                f"CT.gov ({nct}) ACTUAL enrollment ({primary['ctgov_reference_n']}) differs "
                f"{primary['fold_ratio']:.2f}x from paper randomized N ({primary['paper_n']})"
            )
            score = 0.95
        hits.append(
            {
                "rule": "ctgov_posted_result_flip",
                "module": MODULE_NAME,
                "asset": asset,
                "score": score,
                "summary": summary,
                "evidence": {
                    "nct_id": nct,
                    "ctgov_url": f"https://clinicaltrials.gov/study/{nct}",
                    "ctgov_title": brief_title,
                    "ctgov_status": overall_status,
                    "match": match_meta or {},
                    "subchecks": flip["subchecks"],
                    "details": flip["details"],
                },
            }
        )

    for h in hits:
        json.dumps(h, allow_nan=False)
    return hits


# ---------------------------------------------------------------------------
# Postgres Deterministic Join, PMC S3 Fetch & Advisory-Locked Insert
# ---------------------------------------------------------------------------


def query_linked_candidates(
    db,
    pmid_to_refs: dict[str, list[tuple[str, str]]],
    nct_to_study: dict[str, dict],
) -> list[dict]:
    """Deterministically join CT.gov RESULT/DERIVED PMIDs against grade_s_candidates."""
    target_pmids = sorted(pmid_to_refs.keys())
    rows = db.execute(
        """
        SELECT pmcid, pmid, doi, title, journal, year, citations,
               predicted_grade, s3_key, citing_ncts
        FROM grade_s_candidates
        WHERE pmcid LIKE 'PMC%%'
          AND (
                pmid = ANY(%s)
                OR (citing_ncts IS NOT NULL AND jsonb_array_length(citing_ncts) > 0)
              )
        ORDER BY
            CASE predicted_grade WHEN 'S' THEN 0 WHEN 'A' THEN 1 WHEN 'B' THEN 2 ELSE 3 END,
            citations DESC NULLS LAST,
            pmcid
        """,
        (target_pmids,),
    ).fetchall()

    matched: list[dict] = []
    for row in rows:
        pmid = str(row.get("pmid") or "").strip()
        if pmid and pmid in pmid_to_refs:
            refs = pmid_to_refs[pmid]
            # Require a single unambiguous linked NCT (avoid pooled multi-trial papers)
            if len(refs) == 1:
                nct, rtype = refs[0]
                matched.append(
                    {
                        **dict(row),
                        "_nct_id": nct,
                        "_ref_type": rtype,
                        "_match_source": "ctgov_reference_pmid",
                    }
                )
            continue

        # Secondary path: missing pmid in DB, check citing_ncts intersection with HasResults
        # (will be verified against XML pmid == ReferencePMID before emitting any hit).
        citing = row.get("citing_ncts") or []
        if not pmid and isinstance(citing, list):
            valid = [str(n).upper().strip() for n in citing if str(n).upper().strip() in nct_to_study]
            if len(valid) == 1:
                matched.append(
                    {
                        **dict(row),
                        "_nct_id": valid[0],
                        "_ref_type": "PENDING_XML_PMID_VERIFY",
                        "_match_source": "citing_ncts_pending_pmid",
                    }
                )
    return matched


def fetch_pmc_xml(
    paper: dict,
    xml_cache_dir: Path,
    session: requests.Session,
) -> bytes | None:
    """Fetch and locally gzip-cache JATS XML for a PMC article from S3 (or EPMC fallback)."""
    pmcid = paper["pmcid"]
    xml_cache = xml_cache_dir / "xml" / f"{pmcid}.xml.gz"
    if xml_cache.is_file():
        try:
            return gzip.decompress(xml_cache.read_bytes())
        except (OSError, EOFError):
            pass

    s3_key = (paper.get("s3_key") or "").strip()
    urls: list[str] = []
    if s3_key.lower().endswith((".xml", ".nxml")):
        urls.append(S3_BASE + quote(s3_key))
    urls.append(f"{S3_BASE}{pmcid}.1/{pmcid}.1.xml")
    urls.append(f"{EPMC_BASE}{pmcid}/fullTextXML")

    for url in urls:
        try:
            resp = session.get(url, timeout=25)
            if resp.status_code == 200 and b"<article" in resp.content[:8192]:
                xml_cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = xml_cache.with_suffix(".xml.gz.tmp")
                tmp.write_bytes(gzip.compress(resp.content, compresslevel=3))
                tmp.replace(xml_cache)
                return resp.content
        except requests.RequestException:
            continue

    try:
        resp = session.get(
            S3_BASE,
            params={"list-type": 2, "prefix": f"{pmcid}."},
            timeout=15,
        )
        if resp.status_code == 200:
            root = etree.fromstring(resp.content)
            keys = [
                el.text
                for el in root.findall("{*}Contents/{*}Key")
                if el.text and el.text.lower().endswith((".xml", ".nxml"))
            ]
            if keys:
                key = sorted(keys)[-1]
                r2 = session.get(S3_BASE + quote(key), timeout=25)
                if r2.status_code == 200 and b"<article" in r2.content[:8192]:
                    xml_cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp = xml_cache.with_suffix(".xml.gz.tmp")
                    tmp.write_bytes(gzip.compress(r2.content, compresslevel=3))
                    tmp.replace(xml_cache)
                    return r2.content
    except (requests.RequestException, etree.XMLSyntaxError):
        pass

    return None


def hit_fingerprint(paper_id: str, hit: dict) -> str:
    payload = {
        "paper_id": paper_id,
        "rule": hit["rule"],
        "evidence": hit["evidence"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def insert_hits(db, records: list[dict]) -> int:
    """Insert verified v16 CT.gov hits into scanner_hits under pg_advisory_xact_lock(99001)."""
    if not records:
        return 0
    inserted = 0
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(99001)")
        next_id = db.execute(
            "SELECT COALESCE(MAX(id), 0) + 1 AS id FROM scanner_hits"
        ).fetchone()["id"]
        for rec in records:
            paper_id = rec["paper_id"]
            scanner_name = "batch_v16/" + rec["rule"]
            fp = rec["fingerprint"]
            exists = db.execute(
                """
                SELECT id FROM scanner_hits
                WHERE paper_id = %s
                  AND scanner_name = %s
                  AND evidence_json->>'fingerprint' = %s
                """,
                (paper_id, scanner_name, fp),
            ).fetchone()
            if exists:
                continue
            evidence_json = {
                "rule": rec["rule"],
                "module": rec["module"],
                "asset": rec["asset"],
                "score": rec["score"],
                "fingerprint": fp,
                "grade": rec.get("grade"),
                "citations": rec.get("citations"),
                "journal": rec.get("journal"),
                "title": rec.get("title"),
                "evidence": rec["evidence"],
            }
            db.execute(
                """
                INSERT INTO scanner_hits
                    (id, paper_id, scanner_name, score, status, summary, evidence_json)
                VALUES (%s, %s, %s, %s, 'new', %s, %s)
                """,
                (
                    next_id,
                    paper_id,
                    scanner_name,
                    float(rec["score"]),
                    rec["summary"][:500],
                    Jsonb(evidence_json),
                ),
            )
            next_id += 1
            inserted += 1
    return inserted


def _process_one_paper(
    paper: dict,
    study: dict,
    xml_cache_dir: Path,
) -> tuple[str, list[dict]]:
    """Fetch XML and run deterministic reconciliation for a single paper."""
    session = requests.Session()
    session.headers["User-Agent"] = (
        "AuditScienceForensics/1.6 (+https://audit.science; bulk-ctgov-reconciler)"
    )
    xml_bytes = fetch_pmc_xml(paper, xml_cache_dir, session)
    if not xml_bytes:
        return "xml_failed", []
    root = _parse_jats(xml_bytes)
    if root is None:
        return "xml_parse_failed", []
    article = extract_article(root)

    # Verify XML PMID against CT.gov ReferencePMID if matched via citing_ncts fallback
    ref_type = paper["_ref_type"]
    if paper["_match_source"] == "citing_ncts_pending_pmid":
        xml_pmid = str(article.get("pmid") or "").strip()
        refs = (
            (study.get("protocolSection") or {})
            .get("referencesModule", {})
            .get("references")
            or []
        )
        matched_ref = [
            r
            for r in refs
            if str(r.get("pmid", "")).strip() == xml_pmid
            and str(r.get("type", "")).upper().strip() in ("RESULT", "DERIVED")
        ]
        if not matched_ref:
            return "unverified_pmid_skipped", []
        ref_type = str(matched_ref[0].get("type", "")).upper().strip()

    hits = reconcile_article_with_study(
        article,
        study,
        asset=f"{paper['pmcid']}.xml",
        match_meta={
            "pmid": paper.get("pmid") or article.get("pmid"),
            "match_source": paper["_match_source"],
            "reference_type": ref_type,
        },
    )
    return "scanned", hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Inspect matches and report candidate hits without writing to Postgres (default)",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Write verified hits into scanner_hits under pg_advisory_xact_lock(99001)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of deterministically matched papers to scan",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_BULK_CACHE,
        help=f"Local gzipped JSONL cache for bulk CT.gov v2 studies (default: {DEFAULT_BULK_CACHE})",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force re-download of bulk CT.gov v2 posted-results dump",
    )
    parser.add_argument(
        "--xml-cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory for PMC JATS XML files",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent worker threads for bulk fetch and PMC XML retrieval (default: 8)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSONL output file for candidate hits",
    )
    args = parser.parse_args(argv)
    apply_writes = bool(args.apply)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    t_total = time.monotonic()

    # 1. Bulk fetch / load CT.gov v2 posted-results studies
    studies, from_cache, dt_ctgov = fetch_or_load_ctgov_bulk(
        args.cache_path,
        refresh=args.refresh_cache,
        max_workers=max(1, args.workers),
    )
    nct_to_study, pmid_to_refs = build_ctgov_indexes(studies)
    print(
        f"CT.gov bulk index: studies={len(studies)} unique_result_derived_pmids={len(pmid_to_refs)} "
        f"source={'cache' if from_cache else 'live_api'} elapsed={dt_ctgov:.2f}s "
        f"cache={args.cache_path}",
        flush=True,
    )

    # 2. Deterministic Postgres join
    t_join = time.monotonic()
    with connect() as db:
        matched_papers = query_linked_candidates(db, pmid_to_refs, nct_to_study)
    dt_join = time.monotonic() - t_join
    to_scan = matched_papers[: args.limit] if args.limit is not None else matched_papers
    print(
        f"Deterministic join: matched_papers={len(matched_papers)} scanning={len(to_scan)} "
        f"mode={'APPLY' if apply_writes else 'DRY-RUN'} join_elapsed={dt_join:.2f}s",
        flush=True,
    )

    # 3. Fetch PMC S3 XML and reconcile
    t_scan = time.monotonic()
    xml_cache_dir = args.xml_cache_dir.expanduser()
    xml_cache_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    all_records: list[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        fut_map = {
            pool.submit(_process_one_paper, p, nct_to_study[p["_nct_id"]], xml_cache_dir): p
            for p in to_scan
        }
        done_count = 0
        for fut in as_completed(fut_map):
            paper = fut_map[fut]
            done_count += 1
            try:
                status_tag, hits = fut.result()
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Paper %s failed: %s", paper["pmcid"], exc)
                stats["error"] += 1
                continue
            stats[status_tag] += 1
            for h in hits:
                fp = hit_fingerprint(paper["pmcid"], h)
                rec = {
                    "paper_id": paper["pmcid"],
                    "pmid": paper.get("pmid"),
                    "doi": paper.get("doi"),
                    "journal": paper.get("journal"),
                    "year": paper.get("year"),
                    "citations": paper.get("citations"),
                    "grade": paper.get("predicted_grade"),
                    "title": paper.get("title"),
                    "fingerprint": fp,
                    **h,
                }
                all_records.append(rec)
                stats[f"hit:{h['rule']}"] += 1
                print(
                    f"  [HIT] {paper['pmcid']} (PMID={paper.get('pmid')}, "
                    f"{paper.get('journal')}, {paper.get('year')}, cit={paper.get('citations')}) "
                    f"batch_v16/{h['rule']}: {h['summary']}",
                    flush=True,
                )
            if done_count % 50 == 0 or done_count == len(to_scan):
                print(
                    f"  progress: {done_count}/{len(to_scan)} scanned={stats['scanned']} "
                    f"hits={len(all_records)} scan_elapsed={time.monotonic() - t_scan:.1f}s",
                    flush=True,
                )

    if args.out:
        out_path = args.out.expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    inserted = 0
    if apply_writes and all_records:
        with connect() as db:
            inserted = insert_hits(db, all_records)

    print(
        f"DONE matched_total={len(matched_papers)} processed={len(to_scan)} "
        f"scanned={stats['scanned']} xml_failed={stats['xml_failed']} "
        f"unverified_pmid={stats['unverified_pmid_skipped']} "
        f"total_hits={len(all_records)} inserted={inserted} "
        f"ctgov_s={dt_ctgov:.2f} join_s={dt_join:.2f} "
        f"scan_s={time.monotonic() - t_scan:.2f} total_s={time.monotonic() - t_total:.2f}",
        flush=True,
    )
    for k, v in sorted(stats.items()):
        if k.startswith("hit:"):
            print(f"  {k}: {v}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
