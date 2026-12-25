#!/usr/bin/env python3
"""Standalone bulk bioRxiv/medRxiv preprint-to-published audit sweep (batch_v14).

Paginates the bioRxiv/medRxiv published-mapping API (100 mappings per request)
using automatic year/quarter date-window sharding and a local JSONL shard cache
(``data_tmp/preprint_cache/``) so sweeping multi-year windows (e.g. 2020-2026)
never hits API timeouts and re-runs are instant.

Joins published DOIs against ``grade_s_candidates`` (with PMC OA S3 XML keys),
runs ``preprint_authorship_swap`` and ``preprint_silent_n_or_p_flip``, and
optionally confirms/enriches flagged hits with free Europe PMC full-text
preprint XML Methods/Results N & p-value diffs (``--verify-fulltext``).

Dry-run by default; pass ``--apply`` to insert verified hits into
``scanner_hits`` under ``batch_v14/<rule>`` atomically.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_db import connect  # noqa: E402
from batch_scanner.detectors.preprint_registry_text_forensics import (  # noqa: E402
    _EXCLUDED_BODY_TAGS,
    _N_CHANGE_EXPLANATION_RX,
    _P_FLIP_EXPLANATION_RX,
    _SENT_SPLIT_RX,
    _extract_article_meta,
    _extract_published_authors_from_jats,
    _extract_pvals_from_sentence,
    _extract_sample_sizes,
    _iter_clean_text,
    _jaccard,
    _match_author_lists,
    _norm_ws,
    _parse_jats,
    _plain,
    _sentence_skeleton_words,
    scan_preprint_pair,
)

S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
USER_AGENT = "ScienceAudit/2.0 (https://audit.science)"
FRONT_RANGE_BYTES = 64 * 1024
_THREAD = threading.local()
DEFAULT_CACHE_DIR = ROOT / "data_tmp" / "preprint_cache"

EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_FULLTEXT_XML_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{ppr_id}/fullTextXML"

_METHODS_SEC_RX = re.compile(
    r"\b(?:method|material|patient|cohort|subject|participant|study\s+design|"
    r"population|sample|statistical|data\s+collection|procedure|experiment)\b",
    re.IGNORECASE,
)
_RESULTS_SEC_RX = re.compile(
    r"\b(?:result|finding|outcome|efficacy|primary\s+endpoint|secondary\s+endpoint)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Date-window sharding & local JSONL cache
# ---------------------------------------------------------------------------


def iter_date_windows(
    start_date: str, end_date: str, shard: str = "quarter"
) -> list[tuple[str, str]]:
    """Split ``[start_date, end_date]`` (inclusive YYYY-MM-DD) into date shards.

    Supported ``shard`` modes:
    - ``"quarter"`` (default): calendar quarters (Q1..Q4)
    - ``"year"``: calendar years
    - ``"month"``: calendar months
    - ``"none"``: single unsharded window
    """
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError(f"start_date {start_date} must be <= end_date {end_date}")
    if shard not in ("quarter", "year", "month", "none"):
        raise ValueError(f"Unsupported shard mode: {shard!r}")
    if shard == "none":
        return [(start.isoformat(), end.isoformat())]

    windows: list[tuple[str, str]] = []
    cur = start
    while cur <= end:
        if shard == "year":
            w_end = date(cur.year, 12, 31)
            nxt = date(cur.year + 1, 1, 1)
        elif shard == "quarter":
            q_end_month = ((cur.month - 1) // 3 + 1) * 3
            last_day = calendar.monthrange(cur.year, q_end_month)[1]
            w_end = date(cur.year, q_end_month, last_day)
            if q_end_month == 12:
                nxt = date(cur.year + 1, 1, 1)
            else:
                nxt = date(cur.year, q_end_month + 1, 1)
        else:  # month
            last_day = calendar.monthrange(cur.year, cur.month)[1]
            w_end = date(cur.year, cur.month, last_day)
            if cur.month == 12:
                nxt = date(cur.year + 1, 1, 1)
            else:
                nxt = date(cur.year, cur.month + 1, 1)

        if w_end > end:
            w_end = end
        windows.append((cur.isoformat(), w_end.isoformat()))
        if w_end >= end:
            break
        cur = nxt

    return windows


def _shard_cache_path(cache_dir: Path, server: str, w_start: str, w_end: str) -> Path:
    return cache_dir / f"{server}_{w_start}_{w_end}.jsonl"


def _read_jsonl_cache(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl_cache_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp_path, path)


def _fetch_biorxiv_window(
    server: str,
    w_start: str,
    w_end: str,
    max_records: int | None = None,
    *,
    session: requests.Session | None = None,
    max_retries: int = 3,
    timeout: tuple[float, float] = (8.0, 25.0),
) -> tuple[list[dict[str, Any]], bool]:
    """Paginate one bioRxiv/medRxiv date shard.

    Returns ``(records, is_complete)`` where ``is_complete`` is True iff the API
    was exhausted (not truncated early by ``max_records``).
    """
    records: list[dict[str, Any]] = []
    cursor = 0
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)
    limit = max_records if (max_records is not None and max_records > 0) else None
    complete = False

    while True:
        if limit is not None and len(records) >= limit:
            break
        url = f"https://api.biorxiv.org/pubs/{server}/{w_start}/{w_end}/{cursor}"
        payload: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(max(1, max_retries)):
            try:
                r = sess.get(url, timeout=timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code} for {url}", response=r)
                r.raise_for_status()
                payload = r.json()
                break
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(0.5 * (2**attempt))
        if payload is None:
            raise RuntimeError(f"Failed fetching {url} after {max_retries} attempts: {last_exc}") from last_exc

        coll = payload.get("collection") or []
        if not coll:
            complete = True
            break
        records.extend(coll)
        cursor += len(coll)
        if len(coll) < 100:
            complete = True
            break

    if limit is not None and len(records) > limit:
        return records[:limit], False
    return records, complete


def fetch_biorxiv_published_sharded(
    server: str,
    start_date: str,
    end_date: str,
    *,
    max_records: int | None = None,
    shard: str = "quarter",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    refresh_cache: bool = False,
    session: requests.Session | None = None,
    max_retries: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch bioRxiv/medRxiv published mappings across sharded date windows with JSONL caching."""
    windows = iter_date_windows(start_date, end_date, shard=shard)
    limit = max_records if (max_records is not None and max_records > 0) else None
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)

    all_records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    cache_hits = 0
    cache_misses = 0
    shards_processed = 0

    for w_start, w_end in windows:
        if limit is not None and len(all_records) >= limit:
            break
        remaining = (limit - len(all_records)) if limit is not None else None
        cpath = _shard_cache_path(cache_dir, server, w_start, w_end) if cache_dir is not None else None

        if cpath is not None and not refresh_cache and cpath.is_file():
            shard_recs = _read_jsonl_cache(cpath)
            cache_hits += 1
        else:
            shard_recs, is_complete = _fetch_biorxiv_window(
                server,
                w_start,
                w_end,
                max_records=remaining,
                session=sess,
                max_retries=max_retries,
            )
            cache_misses += 1
            if cpath is not None and is_complete:
                _write_jsonl_cache_atomic(cpath, shard_recs)

        shards_processed += 1
        for rec in shard_recs:
            pub_d = _norm_doi(rec.get("published_doi"))
            pre_d = _norm_doi(rec.get("preprint_doi"))
            key = (pre_d, pub_d)
            if pub_d and key in seen_keys:
                continue
            if pub_d:
                seen_keys.add(key)
            all_records.append(rec)
            if limit is not None and len(all_records) >= limit:
                break

    stats = {
        "shard_mode": shard,
        "shards_total": len(windows),
        "shards_processed": shards_processed,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    return all_records, stats


def _fetch_biorxiv_published_batch(
    server: str,
    start_date: str,
    end_date: str,
    max_records: int,
    *,
    shard: str = "quarter",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    refresh_cache: bool = False,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    records, _ = fetch_biorxiv_published_sharded(
        server,
        start_date,
        end_date,
        max_records=max_records,
        shard=shard,
        cache_dir=cache_dir,
        refresh_cache=refresh_cache,
        session=session,
    )
    return records


# ---------------------------------------------------------------------------
# Europe PMC full-text preprint XML verification
# ---------------------------------------------------------------------------


def _norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.strip()


def lookup_epmc_ppr_id(
    preprint_doi: str,
    *,
    session: requests.Session | None = None,
    timeout: tuple[float, float] = (6.0, 15.0),
) -> tuple[str | None, dict[str, Any]]:
    """Query Europe PMC for a preprint DOI and return its ``PPR*`` id + metadata."""
    doi = _norm_doi(preprint_doi)
    if not doi:
        return None, {"status": "missing_preprint_doi"}
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)
    try:
        r = sess.get(
            EPMC_SEARCH_URL,
            params={
                "query": f'DOI:"{doi}"',
                "format": "json",
                "resultType": "core",
                "pageSize": 5,
            },
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, {"status": "search_http_error", "http_status": r.status_code}
        results = (r.json().get("resultList") or {}).get("result") or []
    except (requests.RequestException, ValueError) as exc:
        return None, {"status": "search_error", "error": str(exc)[:180]}

    ppr_hits = [
        item
        for item in results
        if (item.get("source") == "PPR" or str(item.get("id") or "").startswith("PPR"))
    ]
    if not ppr_hits:
        return None, {"status": "no_ppr_found"}

    # Prefer Open Access / inEPMC preprint record if multiple versions exist
    ppr_hits.sort(
        key=lambda x: (
            1 if str(x.get("isOpenAccess") or "").upper() == "Y" else 0,
            1 if str(x.get("inEPMC") or "").upper() == "Y" else 0,
        ),
        reverse=True,
    )
    best = ppr_hits[0]
    ppr_id = str(best.get("id") or "").strip()
    if not ppr_id:
        return None, {"status": "no_ppr_found"}
    return ppr_id, {
        "ppr_id": ppr_id,
        "is_open_access": best.get("isOpenAccess"),
        "in_epmc": best.get("inEPMC"),
    }


def fetch_epmc_preprint_fulltext_xml(
    preprint_doi: str,
    *,
    session: requests.Session | None = None,
    timeout: tuple[float, float] = (6.0, 20.0),
) -> tuple[str | None, bytes | None, dict[str, Any]]:
    """Fetch free Europe PMC full-text XML for a preprint DOI when available."""
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)
    ppr_id, meta = lookup_epmc_ppr_id(preprint_doi, session=sess, timeout=timeout)
    if not ppr_id:
        return None, None, meta

    xml_url = EPMC_FULLTEXT_XML_URL.format(ppr_id=quote(ppr_id, safe=""))
    try:
        r = sess.get(xml_url, timeout=timeout)
    except requests.RequestException as exc:
        return ppr_id, None, {
            **meta,
            "status": "xml_fetch_error",
            "xml_url": xml_url,
            "error": str(exc)[:180],
        }

    if r.status_code != 200 or not r.content or not r.content.lstrip().startswith(b"<"):
        return ppr_id, None, {
            **meta,
            "status": "xml_unavailable",
            "xml_url": xml_url,
            "http_status": r.status_code,
        }

    return ppr_id, r.content, {
        **meta,
        "status": "fetched",
        "xml_url": xml_url,
        "xml_bytes": len(r.content),
    }


def _extract_methods_results_sections(root: Any) -> tuple[str, str]:
    """Extract concatenated Methods and Results section text from JATS XML."""
    methods_parts: list[str] = []
    results_parts: list[str] = []
    body = root.find("./body")
    if body is not None:
        for sec in body.findall("./sec"):
            sec_type = (sec.get("sec-type") or "").strip()
            title = _plain(sec.find("./title"))
            label = f"{sec_type} {title}".strip()
            txt = _iter_clean_text(sec, _EXCLUDED_BODY_TAGS)
            if not txt:
                continue
            if _METHODS_SEC_RX.search(label):
                methods_parts.append(txt)
            if _RESULTS_SEC_RX.search(label):
                results_parts.append(txt)

    methods_txt = _norm_ws(" ".join(methods_parts))
    results_txt = _norm_ws(" ".join(results_parts))
    if not methods_txt and not results_txt and body is not None:
        fallback = _iter_clean_text(body, _EXCLUDED_BODY_TAGS)
        return fallback, fallback
    return methods_txt, results_txt


def diff_fulltext_methods_results(
    preprint_xml_bytes: bytes,
    published_xml_bytes: bytes,
    hit: dict[str, Any],
) -> dict[str, Any]:
    """Compare preprint vs published full-text JATS XML across Methods & Results."""
    pre_root = _parse_jats(preprint_xml_bytes)
    pub_root = _parse_jats(published_xml_bytes)
    if pre_root is None or pub_root is None:
        return {"status": "parse_error"}

    pre_methods, pre_results = _extract_methods_results_sections(pre_root)
    pub_methods, pub_results = _extract_methods_results_sections(pub_root)
    pre_mr = _norm_ws(f"{pre_methods} {pre_results}")
    pub_mr = _norm_ws(f"{pub_methods} {pub_results}")

    pre_ns = _extract_sample_sizes(pre_mr)
    pub_ns = _extract_sample_sizes(pub_mr)
    pre_n_vals = sorted({x["n"] for x in pre_ns}, reverse=True)
    pub_n_vals = sorted({x["n"] for x in pub_ns}, reverse=True)
    pre_n_set = set(pre_n_vals)
    pub_n_set = set(pub_n_vals)

    # 1) Full-text Methods/Results N drops (>20% drop on matching sentences)
    fulltext_n_diffs: list[dict[str, Any]] = []
    seen_n_pairs: set[tuple[int, int, str]] = set()
    for p_item in pre_ns:
        pw = _sentence_skeleton_words(p_item["sentence"])
        if len(pw) < 5:
            continue
        best_q = None
        best_jac = 0.0
        for q_item in pub_ns:
            if p_item["unit"] != q_item["unit"] or p_item["n"] <= q_item["n"]:
                continue
            drop_frac = (p_item["n"] - q_item["n"]) / p_item["n"]
            if drop_frac <= 0.20:
                continue
            if q_item["n"] in pre_n_set or p_item["n"] in pub_n_set:
                continue
            jac = _jaccard(pw, _sentence_skeleton_words(q_item["sentence"]))
            if jac > best_jac:
                best_jac = jac
                best_q = (q_item, drop_frac)
        if best_q is not None and best_jac >= 0.55:
            q_item, drop_frac = best_q
            key = (p_item["n"], q_item["n"], p_item["unit"])
            if key not in seen_n_pairs:
                seen_n_pairs.add(key)
                fulltext_n_diffs.append(
                    {
                        "unit": p_item["unit"],
                        "preprint_n": p_item["n"],
                        "published_n": q_item["n"],
                        "drop_pct": round(drop_frac * 100.0, 2),
                        "sentence_jaccard": round(best_jac, 3),
                        "explained_in_sentence": bool(
                            _N_CHANGE_EXPLANATION_RX.search(q_item["sentence"])
                        ),
                        "preprint_sentence": p_item["sentence"][:280],
                        "published_sentence": q_item["sentence"][:280],
                    }
                )

    # 2) Full-text Results p-value significance flips (p > 0.06 -> p < 0.04)
    pre_res_sents = _SENT_SPLIT_RX.split(pre_results or pre_mr)
    pub_res_sents = _SENT_SPLIT_RX.split(pub_results or pub_mr)
    pre_p_total = sum(len(_extract_pvals_from_sentence(s)) for s in pre_res_sents)
    pub_p_total = sum(len(_extract_pvals_from_sentence(s)) for s in pub_res_sents)

    fulltext_p_flips: list[dict[str, Any]] = []
    for ps in pre_res_sents:
        p_list = _extract_pvals_from_sentence(ps)
        if len(p_list) != 1:
            continue
        op_pre, val_pre, raw_pre = p_list[0]
        if not (op_pre in ("=", ">", ">=") and val_pre > 0.06):
            continue
        ps_words = _sentence_skeleton_words(ps)
        if len(ps_words) < 5:
            continue
        best_pub = None
        best_jac = 0.0
        for qs in pub_res_sents:
            q_list = _extract_pvals_from_sentence(qs)
            if len(q_list) != 1:
                continue
            jac = _jaccard(ps_words, _sentence_skeleton_words(qs))
            if jac > best_jac:
                best_jac = jac
                best_pub = (qs, q_list[0])
        if best_pub is None or best_jac < 0.50:
            continue
        qs, (op_pub, val_pub, raw_pub) = best_pub
        if op_pub in ("=", "<", "<=") and val_pub < 0.04:
            fulltext_p_flips.append(
                {
                    "preprint_p_raw": raw_pre,
                    "preprint_p": val_pre,
                    "published_p_raw": raw_pub,
                    "published_p": val_pub,
                    "sentence_jaccard": round(best_jac, 3),
                    "explained_in_sentence": bool(_P_FLIP_EXPLANATION_RX.search(qs)),
                    "preprint_sentence": ps[:280],
                    "published_sentence": qs[:280],
                }
            )
            if len(fulltext_p_flips) >= 10:
                break

    # 3) Cross-check the specific abstract/metadata finding in full text
    rule = hit.get("rule", "")
    ev = hit.get("evidence") or {}
    abstract_confirmed: bool | None = None
    explained_in_methods = False

    if rule == "preprint_silent_n_or_p_flip":
        findings = ev.get("findings") or []
        confirmed_any = False
        explained_any = False
        for f in findings:
            st = f.get("subtype")
            if st == "silent_sample_size_drop":
                pre_n = f.get("preprint_n")
                pub_n = f.get("published_n")
                if pre_n in pre_n_set and pub_n in pub_n_set and pre_n not in pub_n_set:
                    confirmed_any = True
                # Check if published Methods explains the exclusion/drop near pub_n
                for q_item in pub_ns:
                    if q_item["n"] == pub_n and _N_CHANGE_EXPLANATION_RX.search(q_item["sentence"]):
                        explained_any = True
            elif st == "p_value_significance_flip":
                if any(not pf["explained_in_sentence"] for pf in fulltext_p_flips):
                    confirmed_any = True
                elif any(pf["explained_in_sentence"] for pf in fulltext_p_flips):
                    explained_any = True
        if fulltext_n_diffs and any(not d["explained_in_sentence"] for d in fulltext_n_diffs):
            confirmed_any = True
        if fulltext_p_flips and any(not pf["explained_in_sentence"] for pf in fulltext_p_flips):
            confirmed_any = True
        abstract_confirmed = confirmed_any
        explained_in_methods = explained_any
    elif rule == "preprint_authorship_swap":
        pre_authors, pre_cons = _extract_published_authors_from_jats(pre_root)
        pub_authors, pub_cons = _extract_published_authors_from_jats(pub_root)
        if pre_authors and pub_authors and not pre_cons and not pub_cons:
            matched_pairs, _, _ = _match_author_lists(pre_authors, pub_authors)
            turnover = 1.0 - (2.0 * len(matched_pairs) / (len(pre_authors) + len(pub_authors)))
            abstract_confirmed = turnover >= 0.40
        else:
            pre_authors = pre_authors or []
            pub_authors = pub_authors or []

    pre_meta = _extract_article_meta(pre_root)
    pre_xml_authors, _ = _extract_published_authors_from_jats(pre_root)

    if explained_in_methods and not abstract_confirmed:
        status = "explained_in_fulltext"
    elif abstract_confirmed or fulltext_n_diffs or fulltext_p_flips:
        status = "confirmed"
    else:
        status = "inconclusive"

    return {
        "status": status,
        "preprint_xml_title": pre_meta.get("title", "")[:200],
        "preprint_xml_authors_count": len(pre_xml_authors),
        "preprint_methods_results_ns": pre_n_vals[:12],
        "published_methods_results_ns": pub_n_vals[:12],
        "preprint_results_pvals_count": pre_p_total,
        "published_results_pvals_count": pub_p_total,
        "fulltext_n_diffs": fulltext_n_diffs[:10],
        "fulltext_p_flips": fulltext_p_flips[:10],
        "abstract_finding_confirmed": abstract_confirmed,
        "explanation_in_published_methods": explained_in_methods,
    }


def enrich_hit_with_epmc_fulltext(
    hit: dict[str, Any],
    published_xml_bytes: bytes,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch Europe PMC preprint full-text XML (if available) and enrich ``hit`` in place."""
    ev = hit.setdefault("evidence", {})
    preprint_doi = ev.get("preprint_doi") or ""
    ppr_id, pre_xml_bytes, fetch_info = fetch_epmc_preprint_fulltext_xml(
        preprint_doi, session=session
    )
    if pre_xml_bytes is None:
        ev["fulltext_verification"] = fetch_info
        hit["fulltext_verified"] = False
        return hit

    diff_info = diff_fulltext_methods_results(pre_xml_bytes, published_xml_bytes, hit)
    ev["fulltext_verification"] = {**fetch_info, **diff_info}
    hit["fulltext_verified"] = diff_info.get("status") == "confirmed"
    return hit


# ---------------------------------------------------------------------------
# Pair scan & DB insertion
# ---------------------------------------------------------------------------


def _thread_session() -> requests.Session:
    session = getattr(_THREAD, "session", None)
    if session is None:
        session = _THREAD.session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
    return session


def _fetch_xml(url: str) -> bytes:
    r = _thread_session().get(url, timeout=(6, 15))
    r.raise_for_status()
    return r.content


def _fetch_front_xml(url: str) -> bytes:
    r = _thread_session().get(
        url, timeout=(6, 15), headers={"Range": f"bytes=0-{FRONT_RANGE_BYTES - 1}"}
    )
    r.raise_for_status()
    if r.status_code != 206 or len(r.content) < FRONT_RANGE_BYTES:
        return r.content
    end = r.content.find(b"</front>")
    if end >= 0:
        front = r.content[:end] + b"</front></article>"
        root = _parse_jats(front)
        if (
            root is not None
            and root.find("./front/article-meta/title-group/article-title") is not None
            and root.find("./front/article-meta/abstract") is not None
        ):
            return front
    return _fetch_xml(url)


def _fetch_and_scan_pair(
    pair: dict[str, Any],
    row: dict[str, Any],
    *,
    verify_fulltext: bool = False,
) -> list[dict[str, Any]]:
    s3_key = row.get("s3_key") or ""
    if not s3_key:
        return []
    url = S3_BASE + quote(s3_key)
    try:
        xml_bytes = _fetch_front_xml(url)
    except Exception:
        return []
    hits = scan_preprint_pair(pair, xml_bytes, file_name=f"{row['pmcid']}.xml")
    published_xml = None
    if hits and verify_fulltext:
        try:
            published_xml = _fetch_xml(url)
        except requests.RequestException:
            pass
    for h in hits:
        h["pmcid"] = row["pmcid"]
        h["grade"] = row.get("predicted_grade")
        if published_xml is not None:
            enrich_hit_with_epmc_fulltext(h, published_xml, session=_thread_session())
        elif verify_fulltext:
            h.setdefault("evidence", {})["fulltext_verification"] = {"status": "published_xml_fetch_error"}
            h["fulltext_verified"] = False
    return hits


def _insert_hits(hits: list[dict[str, Any]], job_id: str) -> int:
    if not hits:
        return 0
    inserted = 0
    with connect() as conn:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(99001)")
            next_id = conn.execute(
                "SELECT COALESCE(MAX(id), 0) + 1 AS id FROM scanner_hits"
            ).fetchone()["id"]
            for h in hits:
                pmcid = h["pmcid"]
                name = "batch_v14/" + h["rule"]
                fp = hashlib.sha256(
                    json.dumps(h, sort_keys=True).encode()
                ).hexdigest()
                exists = conn.execute(
                    """SELECT id FROM scanner_hits
                       WHERE paper_id = %s AND scanner_name = %s
                         AND evidence_json->>'fingerprint' = %s""",
                    (pmcid, name, fp),
                ).fetchone()
                if exists:
                    continue
                ev = dict(h, fingerprint=fp, job=job_id)
                conn.execute(
                    """INSERT INTO scanner_hits
                       (id, paper_id, scanner_name, score, status, summary, evidence_json)
                       VALUES (%s, %s, %s, %s, 'new', %s, %s)""",
                    (
                        next_id,
                        pmcid,
                        name,
                        h.get("score", 0.93),
                        "Review " + h["rule"].replace("_", " "),
                        Jsonb(ev),
                    ),
                )
                next_id += 1
                inserted += 1
    return inserted


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", choices=("biorxiv", "medrxiv"), default="biorxiv")
    ap.add_argument("--start", default="2024-01-01", help="YYYY-MM-DD")
    ap.add_argument("--end", default="2026-12-31", help="YYYY-MM-DD")
    ap.add_argument(
        "--shard",
        choices=("quarter", "year", "month", "none"),
        default="quarter",
        help="Date-window sharding granularity for bioRxiv/medRxiv API fetches",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local JSONL cache directory for completed date shards",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable local JSONL shard cache",
    )
    ap.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore existing shard cache files and refetch from API",
    )
    ap.add_argument(
        "--verify-fulltext",
        action="store_true",
        help="Fetch free Europe PMC preprint full-text XML on flagged hits to enrich with Methods/Results N & p-value diff evidence",
    )
    ap.add_argument(
        "--max-pairs",
        type=int,
        default=2000,
        help="Max preprint-published pairs to fetch (0 = unlimited)",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run sweep without writing to Postgres (default behavior)",
    )
    ap.add_argument("--apply", action="store_true", help="Insert hits into scanner_hits")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    cache_dir = None if args.no_cache else args.cache_dir
    max_records = args.max_pairs if args.max_pairs > 0 else None

    pairs, fetch_stats = fetch_biorxiv_published_sharded(
        server=args.server,
        start_date=args.start,
        end_date=args.end,
        max_records=max_records,
        shard=args.shard,
        cache_dir=cache_dir,
        refresh_cache=args.refresh_cache,
    )
    doi_to_pair: dict[str, dict[str, Any]] = {}
    for p in pairs:
        d = _norm_doi(p.get("published_doi"))
        if d:
            doi_to_pair[d] = p

    if not doi_to_pair:
        print(
            json.dumps(
                {
                    "server": args.server,
                    "window": f"{args.start}..{args.end}",
                    "fetch": fetch_stats,
                    "pairs_fetched": len(pairs),
                    "matched_pmc_oa": 0,
                    "hits": 0,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                },
                indent=2,
            )
        )
        return

    with connect() as conn:
        rows = conn.execute(
            """SELECT pmcid, lower(doi) AS doi, journal, year, predicted_grade, s3_key
               FROM grade_s_candidates
               WHERE lower(doi) = ANY(%s) AND s3_key IS NOT NULL""",
            (list(doi_to_pair.keys()),),
        ).fetchall()

    matched = [(doi_to_pair[r["doi"]], dict(r)) for r in rows if r["doi"] in doi_to_pair]
    all_hits: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(_fetch_and_scan_pair, p, r, verify_fulltext=args.verify_fulltext)
            for p, r in matched
        ]
        for fut in as_completed(futs):
            all_hits.extend(fut.result())

    do_apply = bool(args.apply and not args.dry_run)
    inserted = 0
    if do_apply and all_hits:
        job_id = f"v14_preprint_{args.server}_{args.start}_{args.end}"
        inserted = _insert_hits(all_hits, job_id)

    rule_counts: dict[str, int] = {}
    ft_status_counts: dict[str, int] = {}
    for h in all_hits:
        rule_counts[h["rule"]] = rule_counts.get(h["rule"], 0) + 1
        ft = (h.get("evidence") or {}).get("fulltext_verification")
        if isinstance(ft, dict):
            st = str(ft.get("status") or "unknown")
            ft_status_counts[st] = ft_status_counts.get(st, 0) + 1

    summary = {
        "server": args.server,
        "window": f"{args.start}..{args.end}",
        "dry_run": not do_apply,
        "verify_fulltext": args.verify_fulltext,
        "fetch": fetch_stats,
        "pairs_fetched": len(pairs),
        "unique_published_dois": len(doi_to_pair),
        "matched_pmc_oa": len(matched),
        "db_join_rate_pct": round(100.0 * len(matched) / max(1, len(doi_to_pair)), 2),
        "hits": len(all_hits),
        "hits_by_rule": rule_counts,
        "fulltext_verification_counts": ft_status_counts if args.verify_fulltext else None,
        "inserted": inserted,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "examples": [
            {
                "pmcid": h["pmcid"],
                "grade": h.get("grade"),
                "rule": h["rule"],
                "score": h.get("score"),
                "preprint_doi": h.get("evidence", {}).get("preprint_doi"),
                "published_doi": h.get("evidence", {}).get("published_doi"),
                "fulltext_status": (
                    (h.get("evidence", {}).get("fulltext_verification") or {}).get("status")
                    if args.verify_fulltext
                    else None
                ),
            }
            for h in all_hits[:20]
        ],
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "hits": all_hits}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
