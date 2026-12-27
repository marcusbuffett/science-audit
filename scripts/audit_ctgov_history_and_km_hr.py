from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pymupdf
import requests
from psycopg.types.json import Jsonb
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_scanner.detectors import km_step_lattice as lattice
from batch_scanner.detectors.clinical_omics_registry import (
    ENDPOINT_DOMAINS,
    extract_own_ncts,
)
from scripts import run_v16_ctgov_reconciler as registry
from scripts.audit_db import connect

CT_RULE = "ctgov_primary_outcome_switch"
KM_RULE = "km_reconstructed_hr_mismatch"
API = "https://clinicaltrials.gov/api"
ARCHIVE = (
    "https://raw.githubusercontent.com/Martin-R-H/InvisibleOutcomeChanges/"
    "0b07747d0ae9cc43ac19cdad3658926969b7d0e6/data/"
)
JOURNALS = [
    "N Engl J Med",
    "Lancet",
    "JAMA",
    "BMJ",
    "Nat Med",
    "J Clin Oncol",
    "Ann Intern Med",
    "Circulation",
    "Lancet Oncol",
    "JAMA Oncol",
    "J Am Coll Cardiol",
]
TRIAL = r"randomi[sz]|phase (?:[23]|iii?)\b|clinical trial|placebo|double.blind|versus"
DISCLOSED = re.compile(
    r"protocol (?:amend|chang)|(?:revised?|changed?|amended?|modified|switched|reduced)\s+"
    r"(?:the |our |its |new )?(?:primary|end.?point|sample size|target enrol)|"
    r"(?:primary outcome|end.?point|sample size|target enrol\w*) (?:was |had been |were )?"
    r"(?:revised|changed|amended|modified|switched|reduced)|stopped early|early terminat|"
    r"slow (?:accrual|enrol|recruit)|(?:trial|study|recruitment) (?:was )?(?:stopped|closed|terminated) prematurely|under.recruit",
    re.IGNORECASE,
)


def _load_checked(path: Path | None) -> set[str]:
    if not path or not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _append_checked(path: Path | None, ids: list[str]) -> None:
    if not path or not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for item in ids:
            fh.write(f"{item}\n")


def candidates(limit, min_citations, links=None, exclude=()):
    excluded = list(exclude)
    params = {
        "limit": limit,
        "min": min_citations,
        "journals": JOURNALS,
        "trial": TRIAL,
        "pmids": list(links or {}),
        "has_exclude": bool(excluded),
        "exclude": excluded,
    }
    if links is None:
        condition = "corpus_source = 'pmc_oa' AND s3_key IS NOT NULL AND title ~* %(trial)s AND title ~* 'survival|cancer|carcinoma|lymphoma|melanoma|mortality'"
    elif links:
        condition = "pmid = ANY(%(pmids)s)"
    else:
        condition = """title ~* 'NCT[0-9]{8}'
            OR (jsonb_array_length(citing_ncts) = 1 AND title ~* %(trial)s)"""
    with connect() as db:
        return db.execute(
            f"""
            SELECT pmcid, pmid, doi, title, journal, citations, year, predicted_grade,
                   s3_key, citing_ncts
            FROM grade_s_candidates
            WHERE NOT is_private AND pmcid LIKE 'PMC%%' AND citations >= %(min)s AND ({condition})
              AND (NOT %(has_exclude)s OR NOT (pmcid = ANY(%(exclude)s)))
              AND title !~* 'protocol|meta.analysis|systematic review|post.hoc|secondary analysis'
            ORDER BY (journal = ANY(%(journals)s)) DESC NULLS LAST, citations DESC, pmcid
            LIMIT %(limit)s
        """,
            params,
        ).fetchall()


def get(session, url):
    response = session.get(url, timeout=35)
    response.raise_for_status()
    return response


def archived_data(session):
    def rows(name):
        data = get(session, ARCHIVE + name + ".csv").content.decode("utf-8-sig")
        return csv.DictReader(io.StringIO(data))

    pmids = defaultdict(set)
    for r in rows("data_IntoValue_extended"):
        if r["pmid"].isdigit() and re.fullmatch(r"NCT\d{8}", r["id"]):
            pmids[r["pmid"]].add(r["id"])
    ids = {next(iter(ns)) for ns in pmids.values() if len(ns) == 1}
    history = defaultdict(list)
    for r in rows("historical_versions_ct"):
        if r["nctid"] in ids:
            history[r["nctid"]].append(
                (
                    int(r["version_number"]),
                    r["version_date"],
                    r["enrolment"],
                    r["enrolment_type"],
                    r["outcome_measures"],
                )
            )
    links = {
        p: next(iter(ns))
        for p, ns in pmids.items()
        if len(ns) == 1 and ns <= history.keys()
    }
    return links, history


def archived_protocol(row):
    _, _, n, kind, raw = row
    outcomes = defaultdict(list)
    for entry in json.loads(raw) if raw not in ("NA", "") else []:
        key = entry["section"].split()[0].lower()
        if key in ("primary", "secondary") and entry.get("content"):
            parts = re.split(
                r"\[\s*Time Frame:\s*([^\]]*)\]", entry["content"], maxsplit=1
            )
            outcomes[key + "Outcomes"].append(
                {
                    "measure": parts[0].strip(),
                    "timeFrame": parts[1].strip() if len(parts) > 1 else "",
                }
            )
    return {
        "outcomesModule": outcomes,
        "designModule": {
            "enrollmentInfo": {
                "count": int(n) if n.isdigit() else None,
                "type": kind.upper(),
            }
        },
    }


def history_index(session, nct):
    obj = get(session, f"{API}/int/studies/{nct}?history=true").json()
    if not obj["history"]["changes"]:
        raise ValueError("Empty history")
    return sorted((int(c["version"]), c["date"]) for c in obj["history"]["changes"])


def baseline(session, nct, latest, archive, index):
    if index:
        versions = index

        def protocol(row):
            result = get(session, f"{API}/int/studies/{nct}/history/{row[0]}").json()
            p = result["study"]["protocolSection"]
            if p["identificationModule"]["nctId"] != nct:
                raise ValueError("Wrong trial version")
            return p

        source = f"{API}/int/studies/{nct}/history/"
        first = 0
    else:
        versions = sorted(archive[nct])
        protocol = archived_protocol
        source = ARCHIVE + "historical_versions_ct.csv"
        first = 1
    if not versions or versions[0][0] != first:
        raise ValueError("Initial revision missing")
    start_record = latest["statusModule"].get("startDateStruct") or {}
    start = (
        registry.parse_ctgov_date_bounds(start_record)
        if start_record.get("type", "ACTUAL") == "ACTUAL"
        else None
    )
    before = versions[0]
    after = None
    if start:
        for i, row in enumerate(versions[1:], 1):
            date = registry.parse_ctgov_date_bounds(row[1])
            if not date or row[0] != i + first:
                break
            if date[0] > start[1]:
                after = row[1]
                break
            before = row
    initial = protocol(versions[0])
    prior = initial if before == versions[0] else protocol(before)
    return (
        initial,
        prior,
        {
            "history_source": source,
            "versions": len(versions),
            "first_date": versions[0][1],
            "baseline_date": before[1],
            "first_possible_change_after_baseline": after,
            "start": latest["statusModule"].get("startDateStruct"),
            "latest_date": latest["statusModule"].get("lastUpdateSubmitDate"),
        },
    )


def primary(protocol):
    return protocol.get("outcomesModule", {}).get("primaryOutcomes", [])


def terms(text):
    text = re.sub(r"\bOS\b", "overall survival", text)
    text = re.sub(
        r"\b(?:QoL|quality of life)\b", "qualityoflife", text, flags=re.IGNORECASE
    )
    text = re.sub(r"\bPFS\b", "progression free survival", text, flags=re.IGNORECASE)
    text = re.sub(r"\bORR\b", "objective response rate", text)
    return registry._endpoint_terms(text) - {
        "objective",
        "assessment",
        "determine",
        "evaluate",
    }


def matches(a, b):
    x, y = terms(a), terms(b)
    if not x or not y:
        return False
    if {"survival"} <= x & y and ("progression" in x) != ("progression" in y):
        return False
    return len(x & y) >= 0.6 * min(len(x), len(y))


def duration(text):
    windows = registry._time_windows(text)
    if len(windows) != 1 or re.search(
        r"\d\s*(?:[-–/]|to)\s*\d|\d[.]\d|follow.up", text, re.IGNORECASE
    ):
        return None
    value, unit = windows.pop()
    return value * {"day": 1, "week": 7, "month": 365.25 / 12, "year": 365.25}[unit]


def outcome_change(initial, latest, published):
    old, new = primary(initial), primary(latest)
    second = latest.get("outcomesModule", {}).get("secondaryOutcomes", [])
    for a in old:
        for b in new:
            original, current = a["measure"], b["measure"]
            if not matches(current, published):
                continue
            if matches(original, current):
                t0, t1, tp = (
                    duration(t)
                    for t in (a.get("timeFrame", ""), b.get("timeFrame", ""), published)
                )
                if (
                    t0
                    and t1
                    and tp
                    and max(t0, t1) >= 2 * min(t0, t1)
                    and math.isclose(t1, tp, rel_tol=0.05)
                    and not any(
                        matches(original, m["measure"])
                        and duration(m.get("timeFrame", "")) == t0
                        for m in new
                    )
                ):
                    return "primary_time_frame_shift", a, b
                continue
            if (
                not terms(original)
                or matches(original, published)
                or any(matches(original, m["measure"]) for m in new)
                or any(matches(current, m["measure"]) for m in old)
            ):
                continue
            if any(matches(original, m["measure"]) for m in second):
                return "primary_demoted", a, b
            x, y = terms(original), terms(current)
            domains = ENDPOINT_DOMAINS | {"qualityoflife"}
            if (
                x & domains
                and y & domains
                and (not x & y or (x & y == {"survival"} and ("progression" in x ^ y)))
            ):
                return "primary_replaced", a, b
    return None


def paper_claims(article):
    text = "\n".join(article.get(k, "") for k in ("abstract", "methods", "results"))
    statements = [
        s[:600]
        for s in registry._sentences(text.replace(";", ".\n"))
        if registry.PRIMARY_PHRASE_RX.search(s)
        and not re.search(r"secondary|power|sample size", s, re.IGNORECASE)
    ]
    counts, _ = registry._extract_cohort_counts_from_text(
        re.sub(r"\benrolled\b", "recruited", text, flags=re.IGNORECASE)
    )
    for sentence in registry._sentences(text):
        subset = re.search(
            r"(?:screened|assessed for eligibility|enrolled.{0,30}?patients)"
            r"[, ]+(?:of (?:whom|which) |and )?"
            + registry.COUNT_RX
            + r"\s+(?:patients |subjects |participants )?were (?:randomi[sz]ed|randomly assigned)\b",
            sentence,
            re.IGNORECASE,
        )
        if subset:
            counts.append((registry.parse_int_count(subset[1]), sentence[:400]))
            continue
        if re.search(
            r"\b(?:subgroup|subset|planned|target|screened|analy[sz]ed|of whom|per arm)\b",
            sentence,
            re.IGNORECASE,
        ):
            continue
        m = re.search(
            r"\b(?:a total of |overall,? |we (?:randomi[sz]ed|randomly assigned) )?"
            + registry.COUNT_RX
            + r"\s+(?:patients? |participants? |subjects? )?"
            r"(?:were (?:randomi[sz]ed|randomly assigned)|underwent randomi[sz]ation)"
            r"(?=\s*(?:[.,;:]|$|in a |between |and \d+ (?:received|completed)|to (?:either|one of) ))",
            sentence,
            re.IGNORECASE,
        )
        if m and not re.search(
            r"\band\s+\d+ (?:patients|participants|subjects)",
            sentence[m.end() :],
            re.IGNORECASE,
        ):
            counts.append((registry.parse_int_count(m[1]), sentence[:400]))
    randomized = counts[0] if len({n for n, _ in counts}) == 1 else (None, None)
    return statements, randomized


def compare_history(initial, prior, latest, dates, article):
    statements, (n, quote) = paper_claims(article)
    old = initial.get("designModule", {}).get("enrollmentInfo", {})
    final = latest.get("designModule", {}).get("enrollmentInfo", {})
    target = (
        old.get("count") if old.get("type") in {"ANTICIPATED", "ESTIMATED"} else None
    )
    actual = final.get("count") if final.get("type") == "ACTUAL" else None
    text = "\n".join(
        article.get(k, "")
        for k in ("abstract", "methods", "results", "other", "excluded")
    )
    disclosed = DISCLOSED.search(text)
    reasons = []
    comparison = {
        "published_randomized": n,
        "randomization_quote": quote,
        "target": target,
        "actual": actual,
        "published_primary": statements[:3],
        "initial_primary": primary(initial),
        "latest_primary": primary(latest),
        "disclosure": disclosed.group() if disclosed else None,
        **dates,
    }
    if disclosed:
        return reasons, comparison
    if dates["first_possible_change_after_baseline"]:
        for s in statements:
            change = outcome_change(initial, latest, s)
            baseline_change = outcome_change(prior, latest, s)
            if (
                change
                and baseline_change
                and change[0] == baseline_change[0]
                and matches(change[1]["measure"], baseline_change[1]["measure"])
            ):
                comparison["baseline_primary"] = primary(prior)
                reasons.append(change[0])
                comparison["published_primary_quote"] = s
                if change[0] == "primary_demoted":
                    comparison["latest_secondary"] = latest["outcomesModule"][
                        "secondaryOutcomes"
                    ]
                break
    if (
        actual
        and n
        and latest["statusModule"].get("overallStatus") == "COMPLETED"
        and latest.get("designModule", {}).get("designInfo", {}).get("allocation")
        == "RANDOMIZED"
    ):
        if target and actual <= 0.6 * target:
            reasons.append("enrollment_collapse")
        _, reported = registry._extract_cohort_counts_from_text(text)
        if (
            abs(n - actual) >= 0.15 * actual
            and actual not in reported
            and not re.search(
                r"run[- ]in|screen failures?|before randomi[sz]ation|not randomi[sz]ed|"
                r"multiple cohorts|lead[- ]in|dose.escalation",
                text,
                re.IGNORECASE,
            )
        ):
            reasons.append("randomized_count_mismatch")
    return reasons, comparison


def paper_xml(session, paper):
    pmc = paper["pmcid"]
    cached = registry.DEFAULT_CACHE_DIR / "xml" / f"{pmc}.xml.gz"
    if cached.exists():
        data = gzip.decompress(cached.read_bytes())
    else:
        key = paper["s3_key"] or f"{pmc}.1/{pmc}.1.xml"
        try:
            data = get(session, registry.S3_BASE + key).content
        except requests.RequestException:
            data = get(session, f"{registry.EPMC_BASE}{pmc}/fullTextXML").content
    root = registry._parse_jats(data)
    if root is None:
        raise ValueError("Invalid JATS")
    for ref in root.xpath('.//xref[@ref-type="bibr"]'):
        ref.clear(keep_tail=True)
    for heading in root.xpath("front/article-meta/abstract//title"):
        heading.tail = "\n" + (heading.tail or "")
    return registry.extract_article(root)


def error_key(e):
    if isinstance(e, requests.HTTPError):
        return f"http_{e.response.status_code}"
    return type(e).__name__


def history_scan(args, session, stats):
    links, archive = {}, {}
    with connect() as db:
        probe = db.execute(
            """
            SELECT citing_ncts->>0 AS nct FROM grade_s_candidates
            WHERE NOT is_private AND citations >= %s AND jsonb_array_length(citing_ncts) = 1
              AND citing_ncts->>0 ~ '^NCT[0-9]{8}$' LIMIT 1
        """,
            (args.min_citations,),
        ).fetchone()
    if not probe:
        return
    probe_id = probe["nct"]
    try:
        index = history_index(session, probe_id)
    except (requests.RequestException, ValueError, KeyError) as e:
        stats["history_index_" + error_key(e)] += 1
        index = None
        try:
            links, archive = archived_data(session)
        except (requests.RequestException, ValueError, KeyError) as exc:
            stats["archive_" + error_key(exc)] += 1
    checked = _load_checked(args.checked_file)
    papers = candidates(max(len(links), 3 * args.limit), args.min_citations, links, checked)
    if archive:
        papers.sort(
            key=lambda paper: links[paper["pmid"]] not in (paper["citing_ncts"] or [])
        )
    seen = set()
    processed_ids = []
    for paper in papers:
        if len(seen) >= args.limit:
            break
        ids = (
            {links[paper["pmid"]]}
            if paper["pmid"] in links
            else (
                {"NCT" + n for n in registry.NCT_RX.findall(paper["title"])}
                or set(paper["citing_ncts"] or [])
            )
        )
        if len(ids) != 1:
            continue
        nct = ids.pop()
        if nct in seen or not re.fullmatch(r"NCT\d{8}", nct):
            continue
        seen.add(nct)
        processed_ids.append(paper["pmcid"])
        stats["trials"] += 1
        stats["database_nct_matches"] += nct in (paper["citing_ncts"] or [])
        stage = "latest"
        try:
            latest = get(
                session, f"{API}/v2/studies/{nct}?fields=protocolSection"
            ).json()["protocolSection"]
            if latest["identificationModule"]["nctId"] != nct:
                raise ValueError("Trial mismatch")
            stats["latest"] += 1
            stage = "history"
            revisions = (
                None
                if nct in archive
                else (
                    index if nct == probe_id and index else history_index(session, nct)
                )
            )
            initial, prior, dates = baseline(session, nct, latest, archive, revisions)
            stats["direct_history" if revisions else "archive_history"] += 1
            stats["versions"] += dates["versions"]
            stats["initial_primary"] += bool(primary(initial))
            stats["initial_enrollment"] += bool(
                initial.get("designModule", {}).get("enrollmentInfo", {}).get("count")
            )
            stage = "xml"
            article = paper_xml(session, paper)
            stats["xml"] += 1
            own, _ = extract_own_ncts(article)
            refs = latest.get("referencesModule", {}).get("references", [])
            linked = any(
                r.get("pmid") == paper["pmid"] and r.get("type") == "RESULT"
                for r in refs
            )
            if (
                not registry._is_eligible_primary_trial_article(article)
                or article["pmid"] != paper["pmid"]
                or not (own == {nct} or (not own and linked))
                or len(set(registry.NCT_RX.findall(article["abstract"]))) > 1
            ):
                stats["unverified_or_ineligible"] += 1
                continue
            stage = "comparison"
            reasons, evidence = compare_history(initial, prior, latest, dates, article)
            stats["compared"] += 1
            stats["published_primary"] += bool(evidence["published_primary"])
            stats["published_randomized"] += bool(evidence["published_randomized"])
            stats["disclosure"] += bool(evidence["disclosure"])
            if reasons:
                yield record(
                    paper,
                    CT_RULE,
                    paper["pmcid"] + ".xml",
                    f"{nct}: {', '.join(reasons)}",
                    {"nct": nct, "reasons": reasons, **evidence},
                )
        except (
            requests.RequestException,
            ValueError,
            OSError,
            KeyError,
            TypeError,
        ) as e:
            stats[stage + "_" + error_key(e)] += 1
    _append_checked(args.checked_file, processed_ids)


def reconstruct_ipd_guyot(times, surv, n_risk_times, n_risk_counts, arm=0):
    t, s, ticks, counts = (
        np.asarray(a, dtype=float) for a in (times, surv, n_risk_times, n_risk_counts)
    )
    if (
        any(
            x.ndim != 1 or not x.size or not np.isfinite(x).all()
            for x in (t, s, ticks, counts)
        )
        or len(t) != len(s)
        or len(ticks) != len(counts)
        or ticks[0] != 0
        or t[0] < 0
        or np.any(np.diff(t) < 0)
        or np.any(np.diff(ticks) <= 0)
        or np.any(np.diff(counts) > 0)
        or counts[-1] < 0
        or not 0 < counts[0] <= 5_000_000
        or np.any(counts != np.floor(counts))
        or not 0 <= s[-1] <= s[0] <= 1
        or np.any(np.diff(s) > 0)
        or arm not in (0, 1)
    ):
        raise ValueError("Invalid survival curve or risk table")
    counts = counts.astype(int)
    last = np.r_[t[1:] != t[:-1], True]
    ends, levels = t[last], s[last]
    drop = np.diff(levels, prepend=1.0) < 0
    events, levels = ends[drop], levels[drop]
    ipd = []
    km = 1.0
    censored = 0
    for i, (left, n) in enumerate(zip(ticks, counts)):
        tail = i == len(ticks) - 1
        right = max(left, t[-1]) if tail else ticks[i + 1]
        lo, hi = np.searchsorted(events, [left, right])
        if tail:
            hi = len(events)
        num = hi - lo
        removed = int(n if tail else n - counts[i + 1])
        if removed < num:
            raise ValueError("More event steps than departures")
        if tail:
            guess = round(censored * (right - left) / left) if left else 0
        else:
            ratio = levels[hi - 1] / km if num and km else 1.0
            guess = round(n * ratio) - counts[i + 1]
        lower, upper = 0, removed - num
        nc = int(np.clip(guess, lower, upper))
        while True:
            censor_times = np.linspace(left, right, nc + 2)[1:-1]
            before = np.searchsorted(censor_times, events[lo:hi])
            fitted, deaths = km, []
            for j, (when, target) in enumerate(zip(events[lo:hi], levels[lo:hi])):
                at_risk = n - len(deaths) - before[j]
                capacity = min(n - nc, removed - lower) - len(deaths) - (num - j - 1)
                previous = levels[lo + j - 1] if lo + j else 1.0
                max_events = round((n - len(deaths)) * (1 - target / previous))
                estimated = round(at_risk * (1 - target / fitted))
                d = min(capacity, max(1, min(estimated, max_events)))
                fitted *= 1 - d / at_risk
                deaths.extend([when] * d)
            residual = removed - len(deaths) - nc
            if tail or residual == 0:
                break
            if residual > 0:
                lower = nc + 1
                upper = max(upper, lower)
            else:
                upper = nc - 1
            nc = int(np.clip(nc + residual, lower, upper))
        ipd.extend((when, 1, arm) for when in deaths)
        ipd.extend((when, 0, arm) for when in censor_times)
        ipd.extend([(right, 0, arm)] * residual)
        censored += nc
        km = fitted
    return np.asarray(ipd, dtype=float)


def risk_sets(ipd):
    times, event, arm = np.asarray(ipd, dtype=float).T
    if (
        not np.isfinite(times).all()
        or np.any(times < 0)
        or not np.isin(event, [0, 1]).all()
        or set(arm) != {0, 1}
        or not event.any()
    ):
        raise ValueError("Expected two arms with binary events")
    failures, inverse = np.unique(times[event == 1], return_inverse=True)
    d = np.bincount(inverse).astype(float)
    d1 = np.bincount(inverse, weights=arm[event == 1])
    risks = []
    for k in (0, 1):
        observed = np.sort(times[arm == k])
        risks.append(len(observed) - np.searchsorted(observed, failures))
    return *risks, d, d1


def cox_ph(ipd):
    r0, r1, d, d1 = risk_sets(ipd)
    beta = 0.0
    for _ in range(50):
        weighted = r1 * math.exp(beta)
        share = weighted / (r0 + weighted)
        score = np.sum(d1 - d * share)
        info = np.sum(d * share * (1 - share))
        if info < 1e-9:
            break
        step = score / info
        beta += float(np.clip(step, -2, 2))
        if abs(step) < 1e-9:
            width = 1.95996398454 / math.sqrt(info)
            return math.exp(beta), math.exp(beta - width), math.exp(beta + width)
    raise ValueError("Cox estimate is not finite")


def logrank(ipd):
    r0, r1, d, d1 = risk_sets(ipd)
    n = r0 + r1
    variance = np.sum(d * (r0 / n) * (r1 / n) * (n - d) / np.maximum(n - 1, 1))
    if variance <= 0:
        raise ValueError("No informative log-rank events")
    statistic = float(np.sum(d1 - d * r1 / n) ** 2 / variance)
    return statistic, float(chi2.sf(statistic, 1))


NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
HR_RX = re.compile(
    rf"\b(?:HR|hazard ratio)\b(?:\s+for\s+[^;,():=]{{1,45}})?\s*[,=:]?\s*({NUMBER})"
    rf"\s*[,;(\[]*\s*95\s*%\s*(?:CI|confidence interval)\s*[,;:=\]]*\s*"
    rf"({NUMBER})\s*(?:to|[-–—−,])\s*({NUMBER})",
    re.IGNORECASE,
)
HR_HEADER_RX = re.compile(
    rf"\b(?:HR|hazard ratio)\s*\(95\s*%\s*(?:CI|confidence interval)\)\s*[:=]?\s*"
    rf"({NUMBER})\s*[(\[]\s*({NUMBER})\s*(?:to|[-–—−,])\s*({NUMBER})",
    re.IGNORECASE,
)
P_AFTER_RX = re.compile(
    rf"\bp\s*([=<>≤≥])\s*({NUMBER})\s*(?:by |from |for |, |\()?\s*(?:the )?log[- ]?rank\b",
    re.IGNORECASE,
)
P_RX = re.compile(
    rf"\blog[- ]?rank\b(?:\s+test)?\s*[,;:(]?\s*p(?:[- ]value)?\s*([=<>≤≥])\s*({NUMBER})",
    re.IGNORECASE,
)
EXCLUDED = re.compile(
    r"\b(?:adjusted|stratified|multivaria\w+|weighted|competing risk|"
    r"propensity|landmark|one[- ]sided|inverse probability)\b",
    re.IGNORECASE,
)


def published_claim(text):
    text = " ".join(text.replace("·", ".").split())
    if EXCLUDED.search(text):
        return {}
    hrs = {
        tuple(map(float, m)) for rx in (HR_RX, HR_HEADER_RX) for m in rx.findall(text)
    }
    ps = {(op, float(p)) for rx in (P_RX, P_AFTER_RX) for op, p in rx.findall(text)}
    result = {}
    if len(hrs) == 1:
        hr, low, high = hrs.pop()
        if 0 < low <= hr <= high and low < high:
            result.update(hr=hr, ci=[low, high])
    if len(ps) == 1:
        op, p = ps.pop()
        if 0 <= p <= 1:
            result.update(logrank_p=p, p_operator=op)
    return result


def discrepancies(hr, p, claim, *, direction_known=True):
    reasons = []
    if "hr" in claim:
        low, high = claim["ci"]
        if not 0 < low <= claim["hr"] <= high or low >= high:
            raise ValueError("Invalid published HR interval")
        if all(
            abs(math.log(value / claim["hr"])) >= 0.25 and not low <= value <= high
            for value in ([hr] if direction_known else [hr, 1 / hr])
        ):
            reasons.append("hr_outside_interval")
    if "logrank_p" in claim:
        op, pub = claim.get("p_operator", "="), claim["logrank_p"]
        if op not in ("<", "≤", "=", ">", "≥") or not 0 <= pub <= 1:
            raise ValueError("Invalid published log-rank p")
        small = (op in ("<", "≤", "=") and pub < 0.01) or (op == "<" and pub == 0.01)
        large = (op in (">", "≥", "=") and pub > 0.15) or (op == ">" and pub == 0.15)
        if (small and p > 0.15) or (large and p < 0.01):
            reasons.append("logrank_discordance")
    return reasons


def vector_arms(panel, supplied):
    if (
        len(panel.curves) != 2
        or panel.is_cumulative_incidence
        or any(c.is_ascending for c in panel.curves)
    ):
        raise ValueError("Expected two survival curves")
    if supplied:
        rows = [
            lattice.RiskRow(a["label"], a["n_risk_counts"], a["n_risk_times"], 0, "")
            for a in supplied
        ]
    else:
        rows = panel.risk_rows
    pairs = lattice._match_lattice_curves_to_risk_rows(panel.curves, rows)
    if not pairs or len({r.arm_label for r in rows}) != 2:
        raise ValueError("Ambiguous risk table")
    arms = []
    for curve, row in sorted(pairs, key=lambda p: rows.index(p[1])):
        other = next(r for r in rows if r != row)
        if lattice._arm_similarity(
            curve.label, row.arm_label
        ) <= lattice._arm_similarity(curve.label, other.arm_label):
            raise ValueError("Ambiguous legend")
        if curve.s_start < 0.99 or len(curve.drops) < 3:
            raise ValueError("Incomplete curve")
        times, surv = [0.0], [1.0]
        for drop in curve.drops:
            if abs(drop.s_before - surv[-1]) > panel.delta_s:
                raise ValueError("Missing step")
            times.append(drop.time)
            surv.append(drop.s_after)
        if abs(curve.s_end - surv[-1]) > panel.delta_s:
            raise ValueError("Incomplete tail")
        arms.append(
            {
                "label": row.arm_label,
                "times": times + [curve.t_end],
                "surv": surv + [surv[-1]],
                "n_risk_times": row.times,
                "n_risk_counts": row.counts,
            }
        )
    return arms


def analyse_arms(arms, claim, *, direction_known):
    if len(arms) != 2:
        raise ValueError("Two arms required")
    data = []
    for i, a in enumerate(arms):
        ipd = reconstruct_ipd_guyot(
            a["times"], a["surv"], a["n_risk_times"], a["n_risk_counts"], i
        )
        times, event, _ = ipd.T
        exits = np.sort(times)
        failures, d = np.unique(times[event == 1], return_counts=True)
        risk = len(times) - np.searchsorted(exits, failures)
        fit = np.r_[1.0, np.cumprod(1 - d / risk)]
        t, s = np.asarray(a["times"]), np.asarray(a["surv"])
        last = np.r_[np.diff(t) > 0, True]
        error = np.abs(fit[np.searchsorted(failures, t[last], side="right")] - s[last])
        if np.max(error) > 0.025:
            raise ValueError("Risk table does not reproduce curve")
        data.append(ipd)
    ipd = np.vstack(data)
    hr, lo, hi = cox_ph(ipd)
    statistic, p = logrank(ipd)
    reasons = discrepancies(hr, p, claim, direction_known=direction_known)
    return {
        "hr": hr,
        "ci": [lo, hi],
        "logrank_chi2": statistic,
        "logrank_p": p,
        "events": [int(x[:, 1].sum()) for x in data],
        "reasons": reasons,
        "direction_known": direction_known,
        "published": claim,
    }


def pdf_panels(document, spec, stats):
    lattice.disable_struct_tree(document)
    for idx in range(min(len(document), lattice.MAX_PDF_PAGES)):
        if spec.get("page", idx + 1) != idx + 1:
            continue
        page = document[idx]
        if not lattice.page_stream_safe(page):
            stats["unsafe_page"] += 1
            continue
        panels = lattice._extract_lattice_panels_from_page(page, idx + 1, {}, [])
        for panel in panels:
            stats["panels"] += 1
            text = panel.panel_text if len(panels) > 1 else page.get_text()
            if EXCLUDED.search(text) or lattice.DELAYED_ENTRY_RX.search(text):
                stats["excluded_model"] += 1
                continue
            if spec and len(panels) > 1:
                stats["ambiguous_panel"] += 1
                continue
            claim = spec.get("published") or published_claim(text)
            if not claim:
                stats["no_unique_claim"] += 1
                continue
            try:
                arms = vector_arms(panel, spec.get("arms"))
            except ValueError as exc:
                stats[str(exc)] += 1
                continue
            yield idx + 1, arms, claim, bool(spec.get("arms"))


def km_scan(args, session, stats):
    spec = json.loads(args.risk_table_json.read_text()) if args.risk_table_json else {}
    local = args.pdf or args.risk_table_json
    if local:
        papers = [{"pmcid": spec.get("paper_id", local.stem)}]
    else:
        papers = candidates(4 * args.limit, args.min_citations, exclude=_load_checked(args.checked_file))
    processed_ids = []
    for paper in papers:
        if stats["pdf"] >= args.limit:
            break
        stats["papers"] += 1
        pmc = paper["pmcid"]
        if not local:
            processed_ids.append(pmc)
        try:
            if local and not args.pdf:
                panels = [
                    (spec.get("page"), spec["arms"], spec.get("published", {}), True)
                ]
                asset = local.name
            else:
                if args.pdf:
                    asset = args.pdf.name
                    document = pymupdf.open(args.pdf)
                else:
                    key = Path(paper["s3_key"] or f"{pmc}.1/{pmc}.1.xml").with_suffix(
                        ".pdf"
                    )
                    pdf = get(session, registry.S3_BASE + str(key)).content
                    asset = key.name
                    document = pymupdf.open(stream=pdf, filetype="pdf")
                stats["pdf"] += 1
                with document:
                    panels = list(pdf_panels(document, spec, stats))
            for page, arms, claim, known in panels:
                try:
                    result = analyse_arms(arms, claim, direction_known=known)
                except ValueError as exc:
                    stats[str(exc)] += 1
                    if local:
                        raise
                    continue
                stats["reconstructed"] += 1
                print(
                    json.dumps(dict(paper_id=pmc, page=page, **result)), file=sys.stderr
                )
                if result["reasons"]:
                    summary = (
                        f"Two-arm KM reconstruction: HR {result['hr']:.3g}, "
                        f"log-rank p {result['logrank_p']:.3g}; {', '.join(result['reasons'])}"
                    )
                    yield record(
                        paper,
                        KM_RULE,
                        asset,
                        summary,
                        dict(page=page, arms=arms, **result),
                    )
        except (
            requests.RequestException,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
        ) as exc:
            if local:
                raise
            stats[error_key(exc)] += 1
        finally:
            lattice.shrink_store()
    if not local:
        _append_checked(args.checked_file, processed_ids)


def record(paper, rule, asset, summary, evidence):
    item = {
        key: paper.get(key)
        for key in ("pmid", "doi", "journal", "year", "citations", "title")
    }
    item.update(
        paper_id=paper["pmcid"],
        grade=paper.get("predicted_grade"),
        scanner_name="batch_v17/" + rule,
        rule=rule,
        module="ctgov_history_and_km_hr",
        score=0.95,
        asset=asset,
        summary=summary,
        evidence=evidence,
    )
    item["fingerprint"] = registry.hit_fingerprint(item["paper_id"], item)
    return item


def enqueue(records):
    if not records:
        return 0
    stored = {}
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(99001)")
        next_id = db.execute(
            "SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits"
        ).fetchone()["id"]
        for r in records:
            if not re.fullmatch(r"PMC\d+", r["paper_id"]):
                raise ValueError("Enqueue requires a PMC paper_id")
            row = db.execute(
                """
                INSERT INTO scanner_hits (id,paper_id,scanner_name,score,status,summary,evidence_json)
                SELECT %s,%s,%s,%s,'new',%s,%s WHERE NOT EXISTS (
                    SELECT 1 FROM scanner_hits WHERE paper_id=%s AND scanner_name=%s
                    AND evidence_json->>'fingerprint'=%s)
                RETURNING id
            """,
                (
                    next_id,
                    r["paper_id"],
                    r["scanner_name"],
                    r["score"],
                    r["summary"],
                    Jsonb(r),
                    r["paper_id"],
                    r["scanner_name"],
                    r["fingerprint"],
                ),
            ).fetchone()
            if row:
                stored[next_id] = r
                next_id += 1
    if stored:
        with connect() as db:
            rows = db.execute(
                "SELECT id,evidence_json FROM scanner_hits WHERE id=ANY(%s)",
                (list(stored),),
            ).fetchall()
            if {r["id"]: r["evidence_json"] for r in rows} != stored:
                raise RuntimeError("Scanner hit readback mismatch")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("check_db_invariants.py")),
                "--strict",
            ],
            check=False,
            stdout=sys.stderr,
        )
    return len(stored)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    for name, scan in (("ctgov-history", history_scan), ("km-hr", km_scan)):
        command = commands.add_parser(name)
        command.set_defaults(scan=scan)
        command.add_argument("--limit", type=int, default=20)
        command.add_argument("--min-citations", type=int, default=10)
        command.add_argument("--out", type=Path, help="Write hits as JSON Lines")
        command.add_argument(
            "--checked-file",
            type=Path,
            help="Persist checked paper IDs to skip on future runs",
        )
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="Read only (default)")
        mode.add_argument(
            "--enqueue", action="store_true", help="Queue for manual review"
        )
        if name == "km-hr":
            command.add_argument("--pdf", type=Path)
            command.add_argument(
                "--risk-table-json",
                type=Path,
                help=(
                    "JSON with two arms in reference, comparison order. Each has label, n_risk_times, "
                    "n_risk_counts and, without --pdf, times and surv (fractions). Optional page, "
                    "paper_id and published object with hr, ci [low, high], logrank_p and p_operator."
                ),
            )
    args = parser.parse_args()
    if args.limit < 1 or args.min_citations < 0:
        parser.error("Expected positive limit and nonnegative citations")
    stats = Counter()
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "AuditScienceForensics/1.7 (+https://audit.science)"
        )
        hits = list(args.scan(args, session, stats))
    report = "".join(
        json.dumps(h, ensure_ascii=False, allow_nan=False) + "\n" for h in hits
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    else:
        sys.stdout.write(report)
    stats["hits"] = len(hits)
    stats["enqueued"] = enqueue(hits) if args.enqueue else 0
    print(json.dumps(stats, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
