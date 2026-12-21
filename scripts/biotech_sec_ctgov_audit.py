#!/usr/bin/env python3
"""Private SEC filing <-> ClinicalTrials.gov <-> Published Paper claim reconciliation engine.

Audits quantitative clinical claims for publicly traded biotech/pharma tickers stored in
`public_biotech_issuers` and writes deduplicated, strictly private leads into
`issuer_clinical_claims`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import requests
from psycopg.types.json import Jsonb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.audit_db import connect
from scripts.biotech_universe import CACHE_DIR, CTGOV_API, CTGOV_PACE, EPMC_API, EPMC_PACE, make_session
from scripts.clinical_trial_registry_audit import (
    EFFECT,
    FLOW,
    NUMBER,
    flow_totals,
    kind as effect_kind,
    reconcile,
    rounded_equal,
)

PVAL_RX = re.compile(
    r"\bp\s*([=<>≤≥])\s*(0?\.\d+|1(?:\.0+)?)\b",
    re.IGNORECASE,
)
POS_PRIMARY_RX = re.compile(
    r"\b(?:met|achieved|demonstrated|showed)\s+(?:its\s+|the\s+)?(?:primary\s+(?:efficacy\s+)?(?:endpoint|outcome)|statistically\s+significant)\b"
    r"|\bstatistically\s+significant\s+(?:improvement|reduction|increase|benefit|difference|efficacy)\b",
    re.IGNORECASE,
)
NEG_PRIMARY_RX = re.compile(
    r"\b(?:did\s+not\s+meet|failed\s+to\s+meet|not\s+meet|did\s+not\s+achieve|not\s+statistically\s+significant|"
    r"no\s+statistically\s+significant|missed\s+(?:its\s+)?primary|futility|discontinued|terminated)\b",
    re.IGNORECASE,
)
SAFETY_FUTILITY_RX = re.compile(
    r"\b(?:safety|adverse|toxicit|futility|lack\s+of\s+efficacy|ineffectiv|death|mortality|clinical\s+hold|fda|dsmb|dmc)\b",
    re.IGNORECASE,
)


def parse_pvalue(raw: Any) -> tuple[str, float] | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(" ", "")
    m = re.match(r"^([=<>≤≥]?)(0?\.\d+|1(?:\.0+)?|\d+(?:\.\d+)?e-?\d+)$", s, re.IGNORECASE)
    if not m:
        return None
    op = m.group(1) or "="
    try:
        val = float(m.group(2))
    except ValueError:
        return None
    if 0.0 <= val <= 1.0:
        return op, val
    return None


def parse_ctgov_date(raw: str | None) -> date | None:
    if not raw:
        return None
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            dt = datetime.strptime(s[: len(fmt.replace("%Y", "2020").replace("%m", "01").replace("%d", "01"))], fmt)
            return dt.date()
        except ValueError:
            continue
    return None


def load_ctgov_study(session: requests.Session, nct_id: str) -> dict[str, Any] | None:
    ct_dir = CACHE_DIR / "ctgov"
    ct_dir.mkdir(parents=True, exist_ok=True)
    p = ct_dir / f"{nct_id}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    try:
        CTGOV_PACE.wait()
        resp = session.get(f"{CTGOV_API}/{nct_id}", timeout=25)
        if resp.status_code == 200:
            data = resp.json()
            p.write_text(json.dumps(data), encoding="utf-8")
            return data
    except Exception:
        pass
    return None


def fetch_epmc_abstract(session: requests.Session, pmid: str | None, pmcid: str | None) -> tuple[str, str]:
    """Return (title, abstract_text) from Europe PMC for a linked paper."""
    q = f"EXT_ID:{pmid} AND SRC:MED" if pmid and pmid.isdigit() else (f"PMCID:{pmcid}" if pmcid and pmcid.startswith("PMC") else "")
    if not q:
        return "", ""
    try:
        EPMC_PACE.wait()
        resp = session.get(
            EPMC_API,
            params={"query": q, "resultType": "core", "format": "json", "pageSize": 1},
            timeout=25,
        )
        resp.raise_for_status()
        rows = ((resp.json().get("resultList") or {}).get("result")) or []
        if not rows:
            return "", ""
        r = rows[0]
        title = str(r.get("title") or "")
        ab = re.sub(r"<[^>]+>", " ", str(r.get("abstractText") or ""))
        ab = re.sub(r"\s+", " ", ab).strip()
        return title, ab
    except Exception:
        return "", ""


def claim_fingerprint(*parts: Any) -> str:
    payload = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:40]


def extract_primary_pvalues(study: dict[str, Any]) -> list[dict[str, Any]]:
    results = study.get("resultsSection") or {}
    measures = (results.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []
    out: list[dict[str, Any]] = []
    for m in measures:
        if m.get("type") != "PRIMARY":
            continue
        title = m.get("title") or ""
        for a in m.get("analyses") or []:
            parsed = parse_pvalue(a.get("pValue"))
            if parsed is None:
                continue
            op, val = parsed
            out.append(
                {
                    "outcome": title,
                    "p_raw": str(a.get("pValue")),
                    "op": op,
                    "val": val,
                    "stat_method": a.get("statisticalMethod") or "",
                    "param_type": a.get("paramType") or "",
                    "param_value": a.get("paramValue"),
                    "ci_lower": a.get("ciLowerLimit"),
                    "ci_upper": a.get("ciUpperLimit"),
                    "ci_pct": a.get("ciPctValue"),
                }
            )
    return out


def audit_sec_vs_ctgov(
    ticker: str,
    nct_id: str,
    study: dict[str, Any],
    mentions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconcile SEC filing quantitative snippets for an NCT trial against official ClinicalTrials.gov data."""
    claims: list[dict[str, Any]] = []
    proto = study.get("protocolSection") or {}
    status_mod = proto.get("statusModule") or {}
    design_mod = proto.get("designModule") or {}
    status = str(status_mod.get("overallStatus") or "")
    why_stopped = str(status_mod.get("whyStopped") or "").strip()
    phases = "/".join(design_mod.get("phases") or [])
    interventions = [
        iv.get("name") for iv in (proto.get("armsInterventionsModule") or {}).get("interventions") or []
        if (iv.get("type") or "").upper() in ("DRUG", "BIOLOGICAL", "GENETIC") and iv.get("name")
    ]
    drug_name = interventions[0] if interventions else ""
    results = study.get("resultsSection") or {}
    has_results = bool(study.get("hasResults") and results)

    # 1. Stopped / terminated / suspended trial with safety/futility reason referenced in SEC filing
    if status in ("TERMINATED", "SUSPENDED", "WITHDRAWN") and why_stopped and SAFETY_FUTILITY_RX.search(why_stopped):
        m0 = mentions[0]
        sev = "high" if ("2" in phases or "3" in phases) else "medium"
        claims.append(
            {
                "ticker": ticker,
                "nct_id": nct_id,
                "filing_accession": m0.get("accession"),
                "form_type": m0.get("form"),
                "filing_date": m0.get("filing_date"),
                "filing_url": m0.get("url"),
                "drug_name": drug_name,
                "phase": phases,
                "claim_kind": "terminated_or_safety_stop",
                "severity": sev,
                "summary": f"{ticker} {nct_id} ({phases or 'trial'}) status is {status} on ClinicalTrials.gov: {why_stopped[:180]}",
                "evidence_json": {
                    "ctgov_status": status,
                    "why_stopped": why_stopped,
                    "sec_mention": m0,
                },
                "fingerprint": claim_fingerprint("terminated_stop", ticker, nct_id, status, why_stopped[:80]),
            }
        )

    if not has_results:
        return claims

    primary_pvals = extract_primary_pvalues(study)
    totals = flow_totals(results)

    for m in mentions:
        snippet = m.get("snippet") or ""
        acc = m.get("accession")
        form = m.get("form")
        fdate = m.get("filing_date")
        furl = m.get("url")

        # 2. Primary endpoint significance conflict: SEC claims met/significant while ALL CT.gov primary p-values >= 0.05
        if primary_pvals:
            min_ctgov_p = min(x["val"] for x in primary_pvals)
            all_nonsig = all(x["val"] >= 0.05 and x["op"] not in ("<", "≤") for x in primary_pvals)
            if all_nonsig and POS_PRIMARY_RX.search(snippet) and not NEG_PRIMARY_RX.search(snippet):
                claims.append(
                    {
                        "ticker": ticker,
                        "nct_id": nct_id,
                        "filing_accession": acc,
                        "form_type": form,
                        "filing_date": fdate,
                        "filing_url": furl,
                        "drug_name": drug_name,
                        "phase": phases,
                        "claim_kind": "sec_vs_ctgov_mismatch",
                        "severity": "high",
                        "summary": (
                            f"{ticker} {form} ({fdate}) describes positive/significant results near {nct_id}, "
                            f"but all {len(primary_pvals)} posted CT.gov primary outcome p-values are >= 0.05 (min p={min_ctgov_p:.4g})"
                        ),
                        "evidence_json": {
                            "check": "primary_endpoint_significance_conflict",
                            "ctgov_primary_pvalues": primary_pvals[:10],
                            "sec_snippet": snippet,
                        },
                        "fingerprint": claim_fingerprint("sec_pos_vs_ctgov_nonsig", ticker, nct_id, acc),
                    }
                )

            # Explicit p-value in SEC snippet < 0.05 vs all CT.gov primary p-values >= 0.05
            sec_pvals = []
            for pm in PVAL_RX.finditer(snippet):
                parsed = parse_pvalue(pm.group(1) + pm.group(2))
                if parsed:
                    sec_pvals.append({"raw": pm.group(0), "op": parsed[0], "val": parsed[1]})
            sig_sec = [p for p in sec_pvals if p["val"] < 0.05]
            if all_nonsig and sig_sec and not NEG_PRIMARY_RX.search(snippet):
                claims.append(
                    {
                        "ticker": ticker,
                        "nct_id": nct_id,
                        "filing_accession": acc,
                        "form_type": form,
                        "filing_date": fdate,
                        "filing_url": furl,
                        "drug_name": drug_name,
                        "phase": phases,
                        "claim_kind": "sec_vs_ctgov_mismatch",
                        "severity": "critical",
                        "summary": (
                            f"{ticker} {form} ({fdate}) cites {sig_sec[0]['raw']} near {nct_id}, "
                            f"whereas all posted CT.gov primary outcome analyses are non-significant (min p={min_ctgov_p:.4g})"
                        ),
                        "evidence_json": {
                            "check": "explicit_pvalue_conflict",
                            "sec_pvalues": sec_pvals,
                            "ctgov_primary_pvalues": primary_pvals[:10],
                            "sec_snippet": snippet,
                        },
                        "fingerprint": claim_fingerprint("sec_pval_vs_ctgov_nonsig", ticker, nct_id, acc, sig_sec[0]["raw"]),
                    }
                )

        # 3. Enrollment / randomized count mismatch between SEC snippet and CT.gov STARTED flow total
        if "STARTED" in totals:
            ctgov_started = totals["STARTED"]
            sec_counts = {
                int((cm[1] or cm[2]).replace(",", ""))
                for cm in FLOW["STARTED"].finditer(snippet)
            }
            if len(sec_counts) == 1:
                sec_n = sec_counts.pop()
                diff = abs(sec_n - ctgov_started)
                if diff >= max(5, int(0.05 * ctgov_started)):
                    claims.append(
                        {
                            "ticker": ticker,
                            "nct_id": nct_id,
                            "filing_accession": acc,
                            "form_type": form,
                            "filing_date": fdate,
                            "filing_url": furl,
                            "drug_name": drug_name,
                            "phase": phases,
                            "claim_kind": "sec_vs_ctgov_mismatch",
                            "severity": "high" if diff >= max(15, int(0.10 * ctgov_started)) else "medium",
                            "summary": (
                                f"{ticker} {form} ({fdate}) states {sec_n} randomized participants for {nct_id}, "
                                f"vs {ctgov_started} STARTED in ClinicalTrials.gov participant flow (diff={diff})"
                            ),
                            "evidence_json": {
                                "check": "randomized_n_mismatch",
                                "sec_n": sec_n,
                                "ctgov_started": ctgov_started,
                                "sec_snippet": snippet,
                            },
                            "fingerprint": claim_fingerprint("sec_n_vs_ctgov", ticker, nct_id, acc, sec_n, ctgov_started),
                        }
                    )

        # 4. Effect size (HR/RR/OR + 95% CI) mismatch between SEC snippet and CT.gov primary outcome
        sec_effects = list(EFFECT.finditer(snippet))
        if len(sec_effects) == 1 and primary_pvals:
            label, est, level, lo, hi = sec_effects[0].groups()
            ek = effect_kind(label)
            candidates = set()
            for a in primary_pvals:
                if effect_kind(a.get("param_type") or "") != ek:
                    continue
                vals = tuple(str(a.get(k)) for k in ("param_value", "ci_lower", "ci_upper"))
                if all(re.fullmatch(NUMBER, v) for v in vals) and re.fullmatch(NUMBER, str(a.get("ci_pct"))):
                    if Decimal(str(a["ci_pct"])) == Decimal(level):
                        candidates.add(vals)
            if len(candidates) == 1:
                ct_est, ct_lo, ct_hi = candidates.pop()
                mismatches = []
                for metric, x, y in ((ek, ct_est, est), ("ci_lower", ct_lo, lo), ("ci_upper", ct_hi, hi)):
                    if not rounded_equal(x, y):
                        mismatches.append({"metric": metric, "ctgov": x, "sec": y})
                if mismatches:
                    claims.append(
                        {
                            "ticker": ticker,
                            "nct_id": nct_id,
                            "filing_accession": acc,
                            "form_type": form,
                            "filing_date": fdate,
                            "filing_url": furl,
                            "drug_name": drug_name,
                            "phase": phases,
                            "claim_kind": "sec_vs_ctgov_mismatch",
                            "severity": "critical",
                            "summary": (
                                f"{ticker} {form} ({fdate}) reports {ek}={est} ({level}% CI {lo}–{hi}) for {nct_id}, "
                                f"disagreeing with CT.gov primary analysis ({ek}={ct_est}, CI {ct_lo}–{ct_hi})"
                            ),
                            "evidence_json": {
                                "check": "effect_size_mismatch",
                                "mismatches": mismatches,
                                "sec_snippet": snippet,
                            },
                            "fingerprint": claim_fingerprint("sec_effect_vs_ctgov", ticker, nct_id, acc, est, ct_est),
                        }
                    )

    return claims


def audit_overdue_results(ticker: str, trial_summaries: list[dict[str, Any]], sec_ncts: set[str]) -> list[dict[str, Any]]:
    """Flag completed Phase 2/3 industry trials > 14 months past primary completion with no posted CT.gov results."""
    today = datetime.now(timezone.utc).date()
    claims: list[dict[str, Any]] = []
    for t in trial_summaries:
        nct = t.get("nct_id") or ""
        status = (t.get("status") or "").upper()
        phase = (t.get("phase") or "").upper()
        if status != "COMPLETED" or t.get("has_results"):
            continue
        if "PHASE2" not in phase and "PHASE3" not in phase:
            continue
        pcd = parse_ctgov_date(t.get("primary_completion"))
        if not pcd:
            continue
        days_overdue = (today - pcd).days - 365
        if days_overdue < 60:  # >= 14 months past primary completion
            continue
        in_sec = nct in sec_ncts
        claims.append(
            {
                "ticker": ticker,
                "nct_id": nct,
                "filing_accession": None,
                "form_type": "CT.gov/FDAAA801",
                "filing_date": pcd.isoformat(),
                "filing_url": f"https://clinicaltrials.gov/study/{nct}",
                "drug_name": "",
                "phase": phase,
                "claim_kind": "unposted_overdue_results",
                "severity": "high" if in_sec else "medium",
                "summary": (
                    f"{ticker} completed {phase} trial {nct} (primary completion {pcd.isoformat()}, "
                    f"{days_overdue}d past 1-year FDAAA window) has no posted CT.gov results"
                    + (" [cited in SEC filing]" if in_sec else "")
                ),
                "evidence_json": {
                    "primary_completion": pcd.isoformat(),
                    "days_past_12m_window": days_overdue,
                    "cited_in_sec_filing": in_sec,
                    "phase": phase,
                },
                "fingerprint": claim_fingerprint("overdue_fdaaa801", ticker, nct, pcd.isoformat()),
            }
        )
    return claims


def audit_ctgov_vs_papers(
    session: requests.Session,
    ticker: str,
    paper_links: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconcile ClinicalTrials.gov posted results against linked trial publications."""
    claims: list[dict[str, Any]] = []
    checked_pairs: set[tuple[str, str]] = set()
    for link in paper_links:
        nct_id = link.get("nct_id")
        paper_id = link.get("paper_id")
        if not nct_id or not paper_id or (nct_id, paper_id) in checked_pairs:
            continue
        checked_pairs.add((nct_id, paper_id))
        study = load_ctgov_study(session, nct_id)
        if not study or not study.get("hasResults"):
            continue
        title, abstract = fetch_epmc_abstract(session, link.get("pmid"), paper_id if paper_id.startswith("PMC") else None)
        if not abstract:
            continue
        checks = reconcile(study, f"{title}. {abstract}")
        mismatches = [c for c in checks if not c.get("match")]
        if not mismatches:
            continue
        proto = study.get("protocolSection") or {}
        phases = "/".join((proto.get("designModule") or {}).get("phases") or [])
        m0 = mismatches[0]
        sev = "critical" if m0["metric"] in ("HR", "RR", "OR", "events") else "high"
        claims.append(
            {
                "ticker": ticker,
                "nct_id": nct_id,
                "filing_accession": None,
                "form_type": "CT.gov vs Paper",
                "filing_date": None,
                "filing_url": f"https://clinicaltrials.gov/study/{nct_id}",
                "drug_name": "",
                "phase": phases,
                "claim_kind": "ctgov_vs_paper_mismatch",
                "severity": sev,
                "summary": (
                    f"{ticker} {nct_id} vs {paper_id}: {len(mismatches)} quantitative mismatch(es) "
                    f"(e.g., {m0['metric']} posted={m0['posted']} vs published={m0['published']})"
                ),
                "linked_paper_id": paper_id,
                "evidence_json": {
                    "paper_id": paper_id,
                    "pmid": link.get("pmid"),
                    "doi": link.get("doi"),
                    "paper_title": title[:300],
                    "mismatches": mismatches,
                    "all_checks": checks,
                },
                "fingerprint": claim_fingerprint("ctgov_vs_paper", ticker, nct_id, paper_id, m0["metric"], m0["posted"], m0["published"]),
            }
        )
    return claims


def upsert_claims(claims: list[dict[str, Any]]) -> int:
    if not claims:
        return 0
    inserted = 0
    with connect() as conn:
        with conn.cursor() as cur:
            for c in claims:
                fdate = parse_ctgov_date(c.get("filing_date"))
                cur.execute(
                    """
                    INSERT INTO issuer_clinical_claims (
                        ticker, nct_id, filing_accession, form_type, filing_date,
                        filing_url, drug_name, phase, claim_kind, severity,
                        status, summary, linked_paper_id, evidence_json, fingerprint, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'new', %s, %s, %s::jsonb, %s, NOW())
                    ON CONFLICT (fingerprint) DO UPDATE SET
                        severity = EXCLUDED.severity,
                        summary = EXCLUDED.summary,
                        evidence_json = EXCLUDED.evidence_json,
                        updated_at = NOW()
                    """,
                    (
                        c["ticker"], c.get("nct_id"), c.get("filing_accession"), c.get("form_type"),
                        fdate, c.get("filing_url"), c.get("drug_name") or "", c.get("phase") or "",
                        c["claim_kind"], c["severity"], c["summary"][:1000],
                        c.get("linked_paper_id"), json.dumps(c.get("evidence_json") or {}), c["fingerprint"],
                    ),
                )
                inserted += 1
        conn.commit()
    return inserted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers", default="", help="Comma-separated ticker filter")
    ap.add_argument("--skip-paper-reconcile", action="store_true")
    args = ap.parse_args()

    session = make_session()
    with connect() as conn:
        if args.tickers.strip():
            tlist = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            issuers = conn.execute(
                "SELECT ticker, company_name, metadata_json FROM public_biotech_issuers WHERE ticker = ANY(%s) ORDER BY ticker",
                (tlist,),
            ).fetchall()
        else:
            issuers = conn.execute(
                "SELECT ticker, company_name, metadata_json FROM public_biotech_issuers ORDER BY ticker"
            ).fetchall()

    total_claims = 0
    per_ticker: list[dict[str, Any]] = []
    for iss in issuers:
        ticker = iss["ticker"]
        meta = iss.get("metadata_json") or {}
        sec_mentions = meta.get("sec_nct_mentions") or {}
        trial_summaries = meta.get("trial_summaries") or []

        issuer_claims: list[dict[str, Any]] = []
        # 1. SEC vs CT.gov
        for nct_id, mentions in sec_mentions.items():
            study = load_ctgov_study(session, nct_id)
            if study:
                issuer_claims.extend(audit_sec_vs_ctgov(ticker, nct_id, study, mentions))

        # 2. Overdue FDAAA 801 unposted results
        issuer_claims.extend(audit_overdue_results(ticker, trial_summaries, set(sec_mentions.keys())))

        # 3. CT.gov vs Linked Papers
        if not args.skip_paper_reconcile:
            with connect() as conn:
                links = conn.execute(
                    """
                    SELECT paper_id, pmid, doi, nct_id
                    FROM issuer_paper_links
                    WHERE ticker = %s AND nct_id IS NOT NULL
                    ORDER BY confidence DESC
                    LIMIT 30
                    """,
                    (ticker,),
                ).fetchall()
            issuer_claims.extend(audit_ctgov_vs_papers(session, ticker, [dict(r) for r in links]))

        n_saved = upsert_claims(issuer_claims)
        total_claims += n_saved
        row = {
            "ticker": ticker,
            "sec_ncts_checked": len(sec_mentions),
            "claims_upserted": n_saved,
            "by_kind": {},
        }
        for c in issuer_claims:
            k = c["claim_kind"]
            row["by_kind"][k] = row["by_kind"].get(k, 0) + 1
        per_ticker.append(row)

    print(
        json.dumps(
            {
                "ok": True,
                "issuers_audited": len(issuers),
                "total_claims_upserted": total_claims,
                "per_ticker": per_ticker,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
