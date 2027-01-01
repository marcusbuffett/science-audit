#!/usr/bin/env python3
"""Standing High-FP Rule-Repair Watchdog & Escalation Reporter for Audit Science.

Monitors quarantined / high-false-positive scanner rules, clusters recent dismissal
failure modes, maps rules to detector source files, writes structured repair tickets
under ``data_tmp/rule_repair/tickets/<slug>.json``, enforces a strict max-2 automated
repair attempt guardrail, and renders concise 3-bullet plain-English decision cards
for Marcus in ``data_tmp/rule_repair/escalations.md``.

Safe by default: ``run`` operates in read-only DB / report + ticket-sync mode and
never spawns repair agents unless ``--dispatch`` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts import audit_queue_cli as qcli
from scripts.audit_db import connect

DEFAULT_STATE_DIR = REPO_ROOT / "data_tmp" / "rule_repair"
MAX_REPAIR_ATTEMPTS = 2
IN_PROGRESS_STALE_HOURS = 4
VALID_STATES: tuple[str, ...] = (
    "open",
    "in_progress",
    "fixed",
    "retired",
    "escalated_to_marcus",
)

GENERIC_DISMISS_CODES = {
    "",
    "fp",
    "false_positive",
    "benign",
    "benign_fp",
    "not_an_issue",
    "no_issue",
    "dismissed",
    "other",
    "unknown",
    "none",
    "n/a",
}

EDITORIAL_CODE_RE = re.compile(
    r"(?:out_of_scope|editorial|policy|minor_reporting|low_impact|not_headline|below_bar|patient_privacy|phi)",
    re.IGNORECASE,
)

# Ordered taxonomy for clustering generic or free-text dismissal notes.
FAILURE_MODE_PATTERNS: tuple[tuple[str, str, re.Pattern[str], bool], ...] = (
    (
        "editorial_or_scope_judgment",
        "Editorial or publication-scope judgment",
        re.compile(
            r"\b(?:out[\s_-]+of[\s_-]+scope|editorial|policy|minor[\s_-]+reporting|not[\s_-]+headline|"
            r"below[\s_-]+(?:the[\s_-]+)?(?:bar|threshold)|borderline|patient[\s_-]+privacy|hipaa|phi|"
            r"inconsequential|cosmetic|too[\s_-]+minor)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "unfetchable_or_missing_source",
        "Missing or unfetchable primary source files",
        re.compile(
            r"\b(?:unfetchable|404|403|paywall|missing[\s_-]+source|cannot[\s_-]+(?:download|fetch|access)|"
            r"no[\s_-]+(?:pdf|workbook|source[\s_-]+data)|corrupt(?:ed)?[\s_-]+file|dead[\s_-]+link)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "cover_or_boilerplate_template",
        "Journal boilerplate, cover pages, or template artwork",
        re.compile(
            r"\b(?:boilerplate|journal[\s_-]+logo|cover[\s_-]+page|template|header|footer|watermark|"
            r"orcid|creative[\s_-]+commons|license[\s_-]+badge|publisher[\s_-]+banner|journal[\s_-]+badge)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "same_specimen_or_legitimate_replot",
        "Legitimate replot, zoom inset, or explicitly shared control",
        re.compile(
            r"\b(?:same[\s_-]+(?:sample|specimen|control|experiment|cohort|panel|figure)|"
            r"shared[\s_-]+control|common[\s_-]+control|zoom(?:ed)?|inset|magnif\w*|replot\w*|"
            r"overview|explicitly[\s_-]+(?:stated|noted|disclosed|labeled)|intended[\s_-]+(?:overlap|reuse)|"
            r"reference[\s_-]+panel|split[\s_-]+channel|merged[\s_-]+channel)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "axis_scale_bar_or_annotation",
        "Axis ticks, scale bars, legends, or figure annotations",
        re.compile(
            r"\b(?:scale[\s_-]+bar|axis|axes|tick[\s_-]+marks?|legend|gridline|text[\s_-]+overlay|"
            r"annotation|arrow|label[\s_-]+overlap|frame[\s_-]+border|plot[\s_-]+border)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "rounding_or_quantization_artifact",
        "Rounding, decimal precision, or integer-grid quantization",
        re.compile(
            r"\b(?:round(?:ed|ing)|decimal|significant[\s_-]+digits?|precision|integer[\s_-]+grid|"
            r"quantiz\w*|truncat\w*|discret\w*|coarse[\s_-]+step|binning)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "legitimate_normalization_or_formula",
        "Legitimate normalization, baseline scaling, or derived formula",
        re.compile(
            r"\b(?:normaliz\w*|relative[\s_-]+to|fold[\s_-]+change|percentage|100%|control\s*=\s*1|"
            r"baseline|derived[\s_-]+column|standard[\s_-]+formula|calibration|ratio|mean[\s_-]+column|"
            r"summary[\s_-]+row|expected[\s_-]+formula|excel[\s_-]+formula)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "low_information_or_sparse_signal",
        "Low-information, blank, sparse, or saturated region",
        re.compile(
            r"\b(?:low[\s_-]+contrast|blank|empty|saturated|uniform|sparse|few[\s_-]+(?:pixels|points|rows)|"
            r"too[\s_-]+small|background[\s_-]+noise|flat[\s_-]+signal|all[\s_-]+zeros?)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "parser_or_extraction_artifact",
        "File parsing, OCR, or panel-splitting error",
        re.compile(
            r"\b(?:ocr|parse|parser|misread|column[\s_-]+shift|wrong[\s_-]+table|merged[\s_-]+cell|"
            r"cropped[\s_-]+wrong|split[\s_-]+panel|xml[\s_-]+extract\w*|bad[\s_-]+crop|misaligned[\s_-]+header)\b",
            re.IGNORECASE,
        ),
        False,
    ),
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "not", "of", "on", "or", "that",
    "the", "their", "this", "to", "was", "were", "with", "same", "only", "just",
    "hit", "rule", "paper", "figure", "data", "table", "file", "shows", "show",
    "false", "positive", "benign", "dismissed", "fp", "none", "null", "true",
}

DETECTOR_SEARCH_SPECS: tuple[tuple[str, str], ...] = (
    ("blood_scanner/src/*.blood", "implementation"),
    ("crates/scanners/src/*.rs", "implementation"),
    ("scripts/sweep_*.py", "implementation"),
    ("scripts/cross_paper_*.py", "implementation"),
    ("batch_scanner/detectors/*.py", "implementation"),
    ("scripts/lib/blood_runner.py", "registry"),
)

REGISTRY_ONLY_FILES = {
    "blood_scanner/src/review.blood",
    "scripts/lib/blood_runner.py",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def rule_slug(rule_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", rule_name.strip()).strip("_")
    return slug or "unnamed_rule"


def humanize_rule_name(rule_name: str) -> str:
    bare = rule_name.split("/", 1)[-1] if "/" in rule_name else rule_name
    text = bare.replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else rule_name


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, default=str) + "\n")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _normalize_code(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return s


def _extract_dismiss_fields(meta: Any) -> tuple[str, str]:
    """Extract (reason_code, combined_note) from scanner_hits.source_metadata."""
    if not isinstance(meta, dict):
        return "", ""
    dismiss_reason = str(meta.get("dismiss_reason") or "").strip()
    reason = str(meta.get("reason") or "").strip()
    triage_note = str(meta.get("triage_note") or "").strip()
    dismiss_note = str(meta.get("dismiss_note") or "").strip()

    code = dismiss_reason
    notes: list[str] = []
    if not code and reason and len(reason) <= 48 and " " not in reason:
        code = reason
    elif reason and reason != code:
        notes.append(reason)
    if triage_note and triage_note not in notes:
        notes.append(triage_note)
    if dismiss_note and dismiss_note not in notes:
        notes.append(dismiss_note)

    return code, " | ".join(notes).strip()


def _fallback_phrase_cluster(note: str) -> tuple[str, str]:
    tokens = [
        tok
        for tok in re.findall(r"[a-z][a-z0-9]{2,}", note.lower())
        if tok not in STOPWORDS
    ]
    if not tokens:
        return "unclassified_false_positive", "Unclassified false positive"
    top = list(dict.fromkeys(tokens))[:3]
    cid = "note_" + "_".join(top)
    label = "Recurring dismissal note: " + " ".join(top)
    return cid, label


def classify_dismissal(meta: Any) -> tuple[str, str, bool, str]:
    """Return (cluster_id, human_label, is_editorial, combined_note) for one dismissal."""
    raw_code, note = _extract_dismiss_fields(meta)
    norm_code = _normalize_code(raw_code)

    # 1. Explicit non-generic structured reason code
    if norm_code and norm_code not in GENERIC_DISMISS_CODES:
        is_ed = bool(EDITORIAL_CODE_RE.search(norm_code))
        if not is_ed and note:
            for cid, label, pat, pat_ed in FAILURE_MODE_PATTERNS:
                if pat.search(note) and pat_ed:
                    is_ed = True
                    break
        label = norm_code.replace("_", " ").capitalize()
        return norm_code, label, is_ed, note

    # 2. Match note text against canonical forensic FP taxonomy
    if note:
        for cid, label, pat, is_ed in FAILURE_MODE_PATTERNS:
            if pat.search(note):
                return cid, label, is_ed, note
        cid, label = _fallback_phrase_cluster(note)
        return cid, label, False, note

    return "unclassified_false_positive", "Unclassified false positive (no note)", False, ""


def cluster_dismissals(dismissed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster dismissed scanner_hits by failure mode."""
    total = len(dismissed_rows)
    if total == 0:
        return []

    buckets: dict[str, dict[str, Any]] = {}
    for row in dismissed_rows:
        meta = row.get("source_metadata")
        cid, label, is_ed, note = classify_dismissal(meta)
        b = buckets.get(cid)
        if b is None:
            b = {
                "cluster_id": cid,
                "label": label,
                "count": 0,
                "is_editorial": is_ed,
                "sample_notes": [],
                "sample_hit_ids": [],
                "sample_paper_ids": [],
            }
            buckets[cid] = b
        b["count"] += 1
        b["is_editorial"] = b["is_editorial"] or is_ed
        if note:
            short_note = re.sub(r"\s+", " ", note).strip()[:220]
            if short_note and short_note not in b["sample_notes"] and len(b["sample_notes"]) < 3:
                b["sample_notes"].append(short_note)
        hid = row.get("id")
        if hid is not None and len(b["sample_hit_ids"]) < 5:
            b["sample_hit_ids"].append(int(hid))
        pid = row.get("paper_id")
        if pid and pid not in b["sample_paper_ids"] and len(b["sample_paper_ids"]) < 5:
            b["sample_paper_ids"].append(str(pid))

    clusters = list(buckets.values())
    for c in clusters:
        c["share_pct"] = round(100.0 * c["count"] / total, 1)
    clusters.sort(key=lambda c: (-c["count"], c["cluster_id"]))
    return clusters


def select_diverse_dismissed_samples(
    dismissed_rows: list[dict[str, Any]],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Select representative dismissed hits spread across failure-mode clusters."""
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cluster_counts: Counter[str] = Counter()
    for row in dismissed_rows:
        cid, _label, _ed, note = classify_dismissal(row.get("source_metadata"))
        cluster_counts[cid] += 1
        raw_code, _ = _extract_dismiss_fields(row.get("source_metadata"))
        ev = row.get("evidence_json")
        ev_preview = ""
        if isinstance(ev, dict) and ev:
            ev_preview = json.dumps(ev, default=str)[:320]
        by_cluster[cid].append(
            {
                "hit_id": int(row["id"]),
                "paper_id": str(row.get("paper_id") or ""),
                "score": float(row.get("score") or 0.0),
                "summary": str(row.get("summary") or "")[:240],
                "cluster_id": cid,
                "dismiss_reason": raw_code,
                "note": note[:260],
                "dismissed_at": str(
                    (row.get("source_metadata") or {}).get("dismissed_at")
                    if isinstance(row.get("source_metadata"), dict)
                    else ""
                )
                or str(row.get("created_at") or ""),
                "evidence_preview": ev_preview,
            }
        )

    ordered_cids = [cid for cid, _ in cluster_counts.most_common()]
    samples: list[dict[str, Any]] = []
    idx = 0
    while len(samples) < limit:
        added = False
        for cid in ordered_cids:
            items = by_cluster[cid]
            if idx < len(items):
                samples.append(items[idx])
                added = True
                if len(samples) >= limit:
                    break
        if not added:
            break
        idx += 1
    return samples


def locate_detector_sources(
    rule_name: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Map a scanner_name to its detector implementation and registry source files."""
    bare = rule_name.split("/", 1)[-1] if "/" in rule_name else rule_name
    needles = [n for n in dict.fromkeys((rule_name.strip(), bare.strip())) if n]
    if not needles:
        return []

    seen_paths: set[str] = set()
    results: list[dict[str, Any]] = []

    for glob_pat, default_role in DETECTOR_SEARCH_SPECS:
        for path in sorted(repo_root.glob(glob_pat)):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if rel in seen_paths:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not any(needle in text for needle in needles):
                continue

            seen_paths.add(rel)
            line_numbers: list[int] = []
            snippets: list[str] = []
            for lineno, line in enumerate(text.splitlines(), start=1):
                if any(needle in line for needle in needles):
                    line_numbers.append(lineno)
                    if len(snippets) < 5:
                        snippets.append(f"L{lineno}: {line.strip()[:120]}")

            role = "registry" if rel in REGISTRY_ONLY_FILES else default_role
            results.append(
                {
                    "path": rel,
                    "role": role,
                    "match_count": len(line_numbers),
                    "line_numbers": line_numbers[:20],
                    "snippets": snippets,
                }
            )

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        role_rank = 0 if item["role"] == "implementation" else 1
        p = item["path"]
        if p.startswith("blood_scanner/src/"):
            area_rank = 0
        elif p.startswith("crates/scanners/src/"):
            area_rank = 1
        elif p.startswith("scripts/sweep_"):
            area_rank = 2
        elif p.startswith("scripts/cross_paper_"):
            area_rank = 3
        elif p.startswith("batch_scanner/"):
            area_rank = 4
        else:
            area_rank = 5
        return (role_rank, area_rank, p)

    results.sort(key=_sort_key)
    return results


def fetch_rule_context(
    conn,
    rule_name: str,
    *,
    dismiss_fetch_limit: int = 200,
    sample_dismissed_limit: int = 12,
    confirmed_limit: int = 10,
) -> dict[str, Any]:
    """Fetch recent dismissed hits, historical confirmed findings, and pending count for a rule."""
    reset_after = qcli.CIRCUIT_BREAKER_RESET_AFTER.get(rule_name)

    dismiss_sql = """
        SELECT sh.id, sh.paper_id, sh.score, sh.summary, sh.evidence_json,
               sh.source_metadata, sh.created_at
        FROM scanner_hits sh
        WHERE sh.scanner_name = %s
          AND sh.status = 'dismissed'
          AND NOT (
              COALESCE(sh.source_metadata->>'dismiss_reason', '') LIKE 'prescreen%%'
              OR COALESCE(sh.source_metadata->>'dismiss_reason', '') IN ('rule_retired', 'zero_tp_rule_archived')
          )
    """
    params: list[Any] = [rule_name]
    if reset_after:
        dismiss_sql += """
          AND COALESCE(
              (sh.source_metadata->>'dismissed_at')::timestamptz,
              sh.claimed_at,
              sh.created_at
          ) >= %s::timestamptz
        """
        params.append(reset_after)
    dismiss_sql += """
        ORDER BY COALESCE(
            (sh.source_metadata->>'dismissed_at')::timestamptz,
            sh.claimed_at,
            sh.created_at
        ) DESC, sh.id DESC
        LIMIT %s
    """
    params.append(dismiss_fetch_limit)
    dismissed_rows = [dict(r) for r in conn.execute(dismiss_sql, params).fetchall()]

    # Fallback if reset_after returned 0 rows (e.g. old timestamps in metadata)
    if not dismissed_rows and reset_after:
        fallback_sql = """
            SELECT sh.id, sh.paper_id, sh.score, sh.summary, sh.evidence_json,
                   sh.source_metadata, sh.created_at
            FROM scanner_hits sh
            WHERE sh.scanner_name = %s
              AND sh.status = 'dismissed'
              AND NOT (
                  COALESCE(sh.source_metadata->>'dismiss_reason', '') LIKE 'prescreen%%'
                  OR COALESCE(sh.source_metadata->>'dismiss_reason', '') IN ('rule_retired', 'zero_tp_rule_archived')
              )
            ORDER BY sh.created_at DESC, sh.id DESC
            LIMIT %s
        """
        dismissed_rows = [dict(r) for r in conn.execute(fallback_sql, (rule_name, dismiss_fetch_limit)).fetchall()]

    confirmed_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT f.id AS finding_id,
                   f.paper_id,
                   f.title,
                   f.effective_severity,
                   f.conclusion_impact,
                   f.summary,
                   f.created_at,
                   COALESCE(p.journal_canonical, '') AS journal,
                   COALESCE(p.citations, 0) AS citations
            FROM findings f
            JOIN scanner_hits sh ON sh.id = f.source_hit_id
            LEFT JOIN papers p ON p.pmcid = f.paper_id
            WHERE sh.scanner_name = %s
              AND f.effective_verdict = 'confirmed'
            ORDER BY COALESCE(p.citations, 0) DESC, f.id DESC
            LIMIT %s
            """,
            (rule_name, confirmed_limit),
        ).fetchall()
    ]

    pending_row = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM scanner_hits
        WHERE scanner_name = %s
          AND status = 'new'
          AND NOT COALESCE(is_private, FALSE)
        """,
        (rule_name,),
    ).fetchone()
    pending_new = int(pending_row["n"]) if pending_row else 0

    clusters = cluster_dismissals(dismissed_rows)
    samples = select_diverse_dismissed_samples(dismissed_rows, limit=sample_dismissed_limit)

    return {
        "pending_new": pending_new,
        "dismissed_analyzed": len(dismissed_rows),
        "failure_clusters": clusters,
        "sample_dismissed_hits": samples,
        "historical_confirmed_findings": [
            {
                "finding_id": int(r["finding_id"]),
                "paper_id": str(r["paper_id"]),
                "title": str(r.get("title") or "")[:200],
                "effective_severity": str(r.get("effective_severity") or ""),
                "conclusion_impact": str(r.get("conclusion_impact") or ""),
                "journal": str(r.get("journal") or ""),
                "citations": int(r.get("citations") or 0),
                "summary": str(r.get("summary") or "")[:240],
                "created_at": str(r.get("created_at") or ""),
            }
            for r in confirmed_rows
        ],
    }


def evaluate_escalation_need(
    *,
    attempt_count: int,
    detector_sources: list[dict[str, Any]],
    failure_clusters: list[dict[str, Any]],
    dismissed_analyzed: int,
    max_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> tuple[str | None, str | None]:
    """Determine if a quarantined rule must be escalated to Marcus.

    Returns ``(escalation_code, human_reason)`` or ``(None, None)``.
    """
    hard_cap = min(max_attempts, MAX_REPAIR_ATTEMPTS)
    if attempt_count >= hard_cap:
        return (
            "max_attempts_exceeded",
            f"Automated repair hit the maximum of {hard_cap} attempts and the rule is still quarantined.",
        )

    has_impl = any(src.get("role") == "implementation" for src in detector_sources)
    if not has_impl:
        return (
            "no_detector_source_mapped",
            "No detector implementation file was found in the repository for this rule.",
        )

    if failure_clusters and dismissed_analyzed >= 5:
        top = failure_clusters[0]
        if top.get("is_editorial") and float(top.get("share_pct") or 0.0) >= 50.0:
            return (
                "editorial_judgment_required",
                f"Most recent dismissals ({top['share_pct']:.0f}%) reflect an editorial or scope judgment "
                f"({top['label']}) rather than a clear code bug.",
            )

    return None, None


def compute_recommendation(
    *,
    confirmed_total: int,
    reviewed_total: int,
    detector_sources: list[dict[str, Any]],
    escalation_code: str | None,
) -> dict[str, str]:
    impl_files = [s["path"] for s in detector_sources if s.get("role") == "implementation"]
    primary_file = impl_files[0] if impl_files else ""

    if escalation_code == "editorial_judgment_required":
        return {
            "action": "clarify_scope_or_retire",
            "summary": (
                "Decide whether these alerts belong in the public review queue; if not, retire the rule "
                "or narrow its scope threshold."
            ),
        }
    if confirmed_total == 0 and reviewed_total >= 60:
        if escalation_code in ("max_attempts_exceeded", "no_detector_source_mapped"):
            return {
                "action": "retire",
                "summary": (
                    "Retire the rule and clear its waiting alerts, since it has produced zero confirmed "
                    "findings across 60+ reviews."
                ),
            }
        return {
            "action": "repair_or_retire",
            "summary": (
                f"Attempt a targeted precision fix in {primary_file} or retire the rule if the signal "
                "cannot be separated from benign cases."
            ),
        }
    if primary_file:
        return {
            "action": "repair",
            "summary": (
                f"Fix the dominant false-positive failure mode in {primary_file} while preserving recall "
                f"on the {confirmed_total} historical confirmed finding(s)."
            ),
        }
    return {
        "action": "escalate",
        "summary": "Review manually to locate the source generator or retire the rule.",
    }


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _is_in_progress_stale(ticket: dict[str, Any], now: datetime) -> bool:
    attempts = ticket.get("attempts") or []
    if not attempts:
        return True
    last = attempts[-1]
    if last.get("finished_at"):
        return True
    started = _parse_iso(last.get("started_at"))
    if started is None:
        return True
    return (now - started) >= timedelta(hours=IN_PROGRESS_STALE_HOURS)


def render_escalations_md(
    tickets: list[dict[str, Any]],
    *,
    generated_at: str | None = None,
) -> str:
    """Render concise, plain-English 3-bullet decision cards for Marcus."""
    ts = generated_at or utc_now_iso()
    escalated = [t for t in tickets if t.get("state") == "escalated_to_marcus"]
    escalated.sort(
        key=lambda t: (
            -int((t.get("metrics") or {}).get("pending_new") or 0),
            0 if t.get("quarantine_tier") == "hard" else 1,
            str(t.get("rule_name") or ""),
        )
    )

    lines: list[str] = [
        "# Rule-Repair Decisions Needed",
        "",
        f"_Updated: {ts}_",
        "",
    ]
    if not escalated:
        lines.append("No scanner rules currently need a human decision.")
        lines.append("")
        return "\n".join(lines)

    lines.append(
        f"{len(escalated)} quarantined rule(s) need a decision before any more alerts are reviewed or retired."
    )
    lines.append("")

    for ticket in escalated:
        rule_name = str(ticket["rule_name"])
        friendly = humanize_rule_name(rule_name)
        m = ticket.get("metrics") or {}
        rev_14d = int(m.get("reviewed_14d") or 0)
        prom_14d = int(m.get("promoted_14d") or 0)
        rev_all = int(m.get("reviewed") or 0)
        prom_all = int(m.get("promoted") or 0)
        confirmed = int(m.get("confirmed_total") or 0)
        pending = int(m.get("pending_new") or 0)
        clusters = ticket.get("failure_clusters") or []
        attempts = int(ticket.get("attempt_count") or 0)
        max_att = int(ticket.get("max_attempts") or MAX_REPAIR_ATTEMPTS)
        esc_code = str(ticket.get("escalation_code") or "")
        esc_reason = str(ticket.get("escalation_reason") or "").strip()
        impl_files = [
            s["path"]
            for s in (ticket.get("detector_sources") or [])
            if s.get("role") == "implementation"
        ]

        if rev_14d > 0:
            rate_str = f"{prom_14d} of {rev_14d} recent reviews ({100.0 * prom_14d / rev_14d:.1f}%) led to findings"
        else:
            rate_str = f"{prom_all} of {rev_all} overall reviews led to findings"

        if clusters:
            top = clusters[0]
            top_clause = f"most dismissals ({top['share_pct']:.0f}%) are due to {top['label'].lower()}"
            if len(clusters) > 1 and clusters[1]["share_pct"] >= 15.0:
                top_clause += f", followed by {clusters[1]['label'].lower()} ({clusters[1]['share_pct']:.0f}%)"
        else:
            top_clause = "dismissal notes did not point to a single technical pattern"

        bullet_1 = (
            f"- **What is happening:** {rate_str}, with {pending:,} waiting alerts in the queue; {top_clause}."
        )

        if esc_code == "max_attempts_exceeded":
            why_prefix = f"Two automated repair attempts ({attempts}/{max_att}) did not resolve the false-positive rate"
        elif esc_code == "no_detector_source_mapped":
            why_prefix = "Automation could not locate a detector implementation file to patch"
        elif esc_code == "editorial_judgment_required":
            why_prefix = "Reviewers are mainly dismissing alerts on editorial scope rather than a software bug"
        elif esc_reason:
            why_prefix = esc_reason.rstrip(".")
        else:
            why_prefix = "Automated triage flagged this rule for human judgment"

        hist_clause = (
            "it has produced 0 confirmed findings overall"
            if confirmed == 0
            else f"it has produced {confirmed} confirmed finding(s) historically"
        )
        bullet_2 = f"- **Why it needs your call:** {why_prefix}, and {hist_clause}."

        if confirmed == 0:
            bullet_3 = (
                f"- **Recommended action:** Retire the rule and clear its {pending:,} waiting alerts with "
                f"`uv run scripts/audit_queue_cli.py retire-rule {rule_name} --apply`, then add `{rule_name}` "
                "to `RETIRED_RULES`."
            )
        elif esc_code == "editorial_judgment_required":
            bullet_3 = (
                f"- **Recommended action:** Decide whether to narrow the review threshold or retire `{rule_name}` "
                f"(`uv run scripts/audit_queue_cli.py retire-rule {rule_name} --apply`); full evidence is in "
                f"`tickets/{ticket['slug']}.json`."
            )
        elif impl_files:
            bullet_3 = (
                f"- **Recommended action:** Either authorize a targeted redesign of `{impl_files[0]}` "
                f"(using the {confirmed} confirmed finding(s) in `tickets/{ticket['slug']}.json` as recall checks) "
                f"or retire `{rule_name}` if the remaining yield is not worth review capacity."
            )
        else:
            bullet_3 = (
                f"- **Recommended action:** Confirm whether this rule is from a retired/legacy scanner and clear its "
                f"queue with `uv run scripts/audit_queue_cli.py retire-rule {rule_name} --apply`."
            )

        lines.extend(
            [
                f"## {friendly} (`{rule_name}`)",
                bullet_1,
                bullet_2,
                bullet_3,
                "",
            ]
        )

    return "\n".join(lines)


def _load_existing_tickets(state_dir: Path) -> dict[str, dict[str, Any]]:
    tickets_dir = state_dir / "tickets"
    loaded: dict[str, dict[str, Any]] = {}
    if not tickets_dir.is_dir():
        return loaded
    for path in sorted(tickets_dir.glob("*.json")):
        data = _load_json(path)
        if data and isinstance(data.get("rule_name"), str) and data["rule_name"].strip():
            loaded[data["rule_name"].strip()] = data
    return loaded


def _write_state_index(state_dir: Path, tickets_by_rule: dict[str, dict[str, Any]], now_iso: str) -> dict[str, Any]:
    summary_rules: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    for rname in sorted(tickets_by_rule):
        t = tickets_by_rule[rname]
        st = str(t.get("state") or "open")
        counts[st] += 1
        m = t.get("metrics") or {}
        summary_rules[rname] = {
            "slug": t["slug"],
            "state": st,
            "quarantine_tier": t.get("quarantine_tier"),
            "attempt_count": int(t.get("attempt_count") or 0),
            "max_attempts": int(t.get("max_attempts") or MAX_REPAIR_ATTEMPTS),
            "pending_new": int(m.get("pending_new") or 0),
            "confirmed_total": int(m.get("confirmed_total") or 0),
            "detected_at": t.get("detected_at"),
            "updated_at": t.get("updated_at"),
            "escalation_code": t.get("escalation_code"),
            "escalation_reason": t.get("escalation_reason"),
            "ticket_path": str(state_dir / "tickets" / f"{t['slug']}.json"),
        }
    state_doc = {
        "version": 1,
        "updated_at": now_iso,
        "max_repair_attempts": MAX_REPAIR_ATTEMPTS,
        "counts": dict(counts),
        "rules": summary_rules,
    }
    _atomic_write_json(state_dir / "state.json", state_doc)
    return state_doc


def sync_rules(
    conn,
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    repo_root: Path = REPO_ROOT,
    rule_filter: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Scan DB quarantine tiers, sync tickets + state, and write escalations.md."""
    now_dt = now or utc_now()
    now_iso = now_dt.isoformat()
    tickets_dir = state_dir / "tickets"
    tickets_dir.mkdir(parents=True, exist_ok=True)

    existing = _load_existing_tickets(state_dir)
    hard_q, soft_q = qcli._quarantine_tiers(conn)
    quarantined = {**hard_q, **soft_q}
    if rule_filter:
        quarantined = {k: v for k, v in quarantined.items() if k == rule_filter}

    all_tickets: dict[str, dict[str, Any]] = dict(existing)
    transitions: list[dict[str, str]] = []

    # 1. Reconcile previously tracked rules that are now retired or no longer quarantined.
    for rname, prev in list(all_tickets.items()):
        if rule_filter and rname != rule_filter:
            continue
        prev_state = str(prev.get("state") or "open")
        if rname in qcli.EXCLUDED_STATIC_RULES:
            if prev_state != "retired":
                prev["state"] = "retired"
                prev["escalation_code"] = None
                prev["escalation_reason"] = None
                prev["resolved_at"] = now_iso
                prev["updated_at"] = now_iso
                _atomic_write_json(tickets_dir / f"{prev['slug']}.json", prev)
                transitions.append({"rule": rname, "from": prev_state, "to": "retired"})
        elif rname not in quarantined and prev_state in ("open", "in_progress", "escalated_to_marcus"):
            prev["state"] = "fixed"
            prev["escalation_code"] = None
            prev["escalation_reason"] = None
            prev["resolved_at"] = now_iso
            prev["updated_at"] = now_iso
            _atomic_write_json(tickets_dir / f"{prev['slug']}.json", prev)
            transitions.append({"rule": rname, "from": prev_state, "to": "fixed"})

    # 2. Create/update tickets for every currently quarantined rule.
    for rname, qinfo in sorted(quarantined.items()):
        prev = all_tickets.get(rname) or {}
        prev_state = str(prev.get("state") or "")
        slug = prev.get("slug") or rule_slug(rname)
        attempts = list(prev.get("attempts") or [])
        attempt_count = max(int(prev.get("attempt_count") or 0), len(attempts))

        ctx = fetch_rule_context(conn, rname)
        detector_sources = locate_detector_sources(rname, repo_root=repo_root)

        reviewed = int(qinfo["reviewed"])
        promoted = int(qinfo["promoted"])
        reviewed_14d = int(qinfo["reviewed_14d"])
        promoted_14d = int(qinfo["promoted_14d"])
        reviewed_48h = int(qinfo.get("reviewed_48h") or 0)
        promoted_48h = int(qinfo.get("promoted_48h") or 0)
        confirmed_total = int(qinfo["confirmed"])

        metrics = {
            "reviewed": reviewed,
            "promoted": promoted,
            "reviewed_14d": reviewed_14d,
            "promoted_14d": promoted_14d,
            "reviewed_48h": reviewed_48h,
            "promoted_48h": promoted_48h,
            "confirmed_total": confirmed_total,
            "pending_new": ctx["pending_new"],
            "dismissed_analyzed": ctx["dismissed_analyzed"],
            "promotion_rate_14d": round(100.0 * promoted_14d / reviewed_14d, 2) if reviewed_14d else None,
            "promotion_rate_all": round(100.0 * promoted / reviewed, 2) if reviewed else None,
            "reset_after": qcli.CIRCUIT_BREAKER_RESET_AFTER.get(rname),
        }

        # State transition logic
        escalation_code = prev.get("escalation_code")
        escalation_reason = prev.get("escalation_reason")

        if prev_state == "retired":
            new_state = "retired"
        elif prev_state == "in_progress" and not _is_in_progress_stale(prev, now_dt):
            new_state = "in_progress"
        else:
            if prev_state == "in_progress" and attempts and not attempts[-1].get("finished_at"):
                attempts[-1]["status"] = "stale_timeout"
                attempts[-1]["finished_at"] = now_iso

            auto_code, auto_reason = evaluate_escalation_need(
                attempt_count=attempt_count,
                detector_sources=detector_sources,
                failure_clusters=ctx["failure_clusters"],
                dismissed_analyzed=ctx["dismissed_analyzed"],
                max_attempts=MAX_REPAIR_ATTEMPTS,
            )
            if auto_code is not None:
                new_state = "escalated_to_marcus"
                escalation_code = auto_code
                escalation_reason = auto_reason
            elif prev_state == "escalated_to_marcus":
                new_state = "escalated_to_marcus"
            else:
                new_state = "open"
                escalation_code = None
                escalation_reason = None

        if prev_state and prev_state != new_state:
            transitions.append({"rule": rname, "from": prev_state, "to": new_state})
        elif not prev_state:
            transitions.append({"rule": rname, "from": "new", "to": new_state})

        recommendation = compute_recommendation(
            confirmed_total=confirmed_total,
            reviewed_total=reviewed,
            detector_sources=detector_sources,
            escalation_code=escalation_code,
        )

        ticket: dict[str, Any] = {
            "schema_version": 1,
            "rule_name": rname,
            "slug": slug,
            "state": new_state,
            "quarantine_tier": qinfo["quarantine_tier"],
            "quarantine_reason": qinfo["reason"],
            "detected_at": prev.get("detected_at") or now_iso,
            "updated_at": now_iso,
            "metrics": metrics,
            "failure_clusters": ctx["failure_clusters"],
            "sample_dismissed_hits": ctx["sample_dismissed_hits"],
            "historical_confirmed_findings": ctx["historical_confirmed_findings"],
            "detector_sources": detector_sources,
            "recommendation": recommendation,
            "attempt_count": attempt_count,
            "max_attempts": MAX_REPAIR_ATTEMPTS,
            "attempts": attempts,
            "escalation_code": escalation_code,
            "escalation_reason": escalation_reason,
        }
        if prev.get("resolved_at") and new_state in ("fixed", "retired"):
            ticket["resolved_at"] = prev["resolved_at"]

        _atomic_write_json(tickets_dir / f"{slug}.json", ticket)
        all_tickets[rname] = ticket

    # 3. Render escalations.md and update state.json
    esc_md = render_escalations_md(list(all_tickets.values()), generated_at=now_iso)
    _atomic_write_text(state_dir / "escalations.md", esc_md)
    state_doc = _write_state_index(state_dir, all_tickets, now_iso)

    return {
        "ok": True,
        "updated_at": now_iso,
        "quarantined_count": len(quarantined),
        "tracked_count": len(all_tickets),
        "counts": state_doc["counts"],
        "transitions": transitions,
        "escalations_path": str(state_dir / "escalations.md"),
        "state_path": str(state_dir / "state.json"),
        "tickets": all_tickets,
    }


def build_repair_prompt(ticket: dict[str, Any], ticket_path: Path, attempt_number: int) -> str:
    rname = ticket["rule_name"]
    m = ticket.get("metrics") or {}
    impl_files = [
        s["path"] for s in (ticket.get("detector_sources") or []) if s.get("role") == "implementation"
    ]
    top_clusters = (ticket.get("failure_clusters") or [])[:4]
    cluster_lines = "\n".join(
        f"  - {c['label']} ({c['count']} hits, {c['share_pct']}%): {'; '.join(c.get('sample_notes') or ['no notes'])}"
        for c in top_clusters
    ) or "  - No structured clusters recorded."
    source_lines = "\n".join(f"  - {p}" for p in impl_files) or "  - (none mapped)"
    return f"""You are a bounded automated Rule-Repair Agent (attempt {attempt_number}/{MAX_REPAIR_ATTEMPTS}) for Audit Science.

### Target Rule
- Rule: `{rname}` (quarantine_tier=`{ticket.get('quarantine_tier')}`, reason=`{ticket.get('quarantine_reason')}`)
- Recent yield: {m.get('promoted_14d', 0)}/{m.get('reviewed_14d', 0)} over 14d; {m.get('confirmed_total', 0)} historical confirmed findings; {m.get('pending_new', 0)} waiting alerts.
- Full structured ticket (read this first): `{ticket_path}`

### Dominant Dismissal Failure Modes
{cluster_lines}

### Mapped Detector Sources
{source_lines}

### Bounded Repair Protocol
1. Read `{ticket_path}` carefully, including `sample_dismissed_hits` and `historical_confirmed_findings` (which are regression anchors you MUST NOT break).
2. Work on a dedicated feature branch (never push directly to `main`, never write to the live production DB).
3. If the false-positive failure mode has a clean, generalizable technical fix in the mapped detector source(s), implement it, add a targeted unit test covering both the dismissed FP case and a true-positive anchor, and run pytest/cargo/blood verification.
4. If the rule is fundamentally non-viable or requires an editorial/product policy decision, DO NOT apply hacks — stop and report `"needs_retirement"` or `"needs_escalation"`.
5. End your final line with a single JSON object:
   `{{"status": "fixed|needs_retirement|needs_escalation", "summary": "...", "files_changed": [...], "tests_run": "..."}}`
"""


def _parse_agent_json_outcome(output: str) -> dict[str, Any]:
    for line in reversed((output or "").splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict) and "status" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue
    return {}


def _default_dispatch_runner(
    provider: str,
    prompt: str,
    timeout_sec: int,
    log_path: Path,
    repo_root: Path,
) -> tuple[int, str, str]:
    """Invoke a headless coding agent CLI with bounded timeout. Returns (exit_code, output, model)."""
    from scripts import audit_worker_pool as pool

    chosen = provider
    if chosen == "auto":
        for cand in ("claude", "codex", "agy"):
            pcfg = pool.DEFAULT_PROVIDERS.get(cand) or {}
            if pcfg.get("bin") and Path(str(pcfg["bin"])).exists():
                chosen = cand
                break
    if chosen not in pool.DEFAULT_PROVIDERS:
        raise RuntimeError(f"No supported dispatch provider available (requested={provider!r})")

    pcfg = dict(pool.DEFAULT_PROVIDERS[chosen])
    if not pcfg.get("bin") or not Path(str(pcfg["bin"])).exists():
        raise RuntimeError(f"Provider binary not found for {chosen!r}: {pcfg.get('bin')!r}")

    cmd, env = pool.build_provider_cmd(chosen, pcfg, prompt, timeout_sec=timeout_sec, workdir=repo_root)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        combined = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
        _atomic_write_text(log_path, combined)
        return proc.returncode, combined, str(pcfg.get("model") or chosen)
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        combined = f"TIMEOUT after {timeout_sec}s\n{out}\n{err}"
        _atomic_write_text(log_path, combined)
        return 124, combined, str(pcfg.get("model") or chosen)


def dispatch_repair_agents(
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    repo_root: Path = REPO_ROOT,
    max_dispatches: int = 1,
    provider: str = "auto",
    timeout_sec: int = 1200,
    rule_filter: str | None = None,
    runner: Callable[[str, str, int, Path, Path], tuple[int, str, str]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Opt-in bounded dispatch of repair agents for eligible ``open`` tickets.

    Strictly enforces MAX_REPAIR_ATTEMPTS (2) per rule before auto-escalating.
    """
    bounded_max = max(1, min(int(max_dispatches), 3))
    run_fn = runner or _default_dispatch_runner
    tickets = _load_existing_tickets(state_dir)
    tickets_dir = state_dir / "tickets"
    logs_dir = state_dir / "logs"

    candidates = [
        t
        for t in tickets.values()
        if (not rule_filter or t["rule_name"] == rule_filter)
        and t.get("state") == "open"
    ]
    candidates.sort(
        key=lambda t: (
            -int((t.get("metrics") or {}).get("pending_new") or 0),
            0 if t.get("quarantine_tier") == "hard" else 1,
            -int((t.get("metrics") or {}).get("reviewed_14d") or 0),
            str(t.get("rule_name") or ""),
        )
    )

    dispatched: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for ticket in candidates:
        if len(dispatched) >= bounded_max:
            break
        rname = ticket["rule_name"]
        slug = ticket["slug"]
        ticket_path = tickets_dir / f"{slug}.json"
        attempt_count = max(int(ticket.get("attempt_count") or 0), len(ticket.get("attempts") or []))

        # Hard anti-thrash guardrail: NEVER exceed MAX_REPAIR_ATTEMPTS (2).
        if attempt_count >= MAX_REPAIR_ATTEMPTS:
            now_iso = (now or utc_now()).isoformat()
            ticket["state"] = "escalated_to_marcus"
            ticket["attempt_count"] = attempt_count
            ticket["escalation_code"] = "max_attempts_exceeded"
            ticket["escalation_reason"] = (
                f"Automated repair hit the maximum of {MAX_REPAIR_ATTEMPTS} attempts and the rule is still quarantined."
            )
            ticket["updated_at"] = now_iso
            _atomic_write_json(ticket_path, ticket)
            tickets[rname] = ticket
            skipped.append({"rule_name": rname, "reason": "max_attempts_exceeded"})
            continue

        attempt_num = attempt_count + 1
        started_iso = (now or utc_now()).isoformat()
        log_path = logs_dir / f"{slug}-attempt-{attempt_num}.log"
        attempt_rec: dict[str, Any] = {
            "attempt_number": attempt_num,
            "started_at": started_iso,
            "finished_at": None,
            "provider": provider,
            "model": "",
            "status": "in_progress",
            "exit_code": None,
            "log_path": str(log_path),
            "summary": "",
        }
        ticket.setdefault("attempts", []).append(attempt_rec)
        ticket["attempt_count"] = attempt_num
        ticket["state"] = "in_progress"
        ticket["updated_at"] = started_iso
        _atomic_write_json(ticket_path, ticket)
        _write_state_index(state_dir, tickets, started_iso)

        prompt = build_repair_prompt(ticket, ticket_path, attempt_num)
        try:
            exit_code, output, model_used = run_fn(provider, prompt, timeout_sec, log_path, repo_root)
        except Exception as exc:
            exit_code, output, model_used = 1, f"dispatch_error: {exc}", provider

        finished_iso = (now or utc_now()).isoformat()
        parsed = _parse_agent_json_outcome(output)
        agent_status = str(parsed.get("status") or "").strip().lower()
        agent_summary = str(parsed.get("summary") or "").strip()[:400]

        attempt_rec["finished_at"] = finished_iso
        attempt_rec["model"] = model_used
        attempt_rec["exit_code"] = exit_code
        attempt_rec["summary"] = agent_summary

        if exit_code == 124:
            attempt_rec["status"] = "timeout"
        elif agent_status in ("fixed", "needs_retirement", "needs_escalation"):
            attempt_rec["status"] = agent_status
        elif exit_code == 0:
            attempt_rec["status"] = "completed"
        else:
            attempt_rec["status"] = "failed"

        if agent_status in ("needs_retirement", "needs_escalation"):
            ticket["state"] = "escalated_to_marcus"
            ticket["escalation_code"] = f"agent_{agent_status}"
            ticket["escalation_reason"] = (
                agent_summary
                or f"Repair agent reported {agent_status} on attempt {attempt_num}/{MAX_REPAIR_ATTEMPTS}."
            )
        elif attempt_num >= MAX_REPAIR_ATTEMPTS and attempt_rec["status"] in ("failed", "timeout"):
            ticket["state"] = "escalated_to_marcus"
            ticket["escalation_code"] = "max_attempts_exceeded"
            ticket["escalation_reason"] = (
                f"Automated repair failed on attempt {attempt_num}/{MAX_REPAIR_ATTEMPTS} "
                f"(status={attempt_rec['status']}, exit_code={exit_code})."
            )
        else:
            # Return to open so next sync cycle either observes quarantine cleared -> fixed,
            # schedules attempt 2, or auto-escalates if still quarantined after attempt 2.
            ticket["state"] = "open"

        ticket["updated_at"] = finished_iso
        _atomic_write_json(ticket_path, ticket)
        tickets[rname] = ticket
        dispatched.append(
            {
                "rule_name": rname,
                "attempt_number": attempt_num,
                "status": attempt_rec["status"],
                "exit_code": exit_code,
                "new_state": ticket["state"],
                "log_path": str(log_path),
            }
        )

    final_iso = (now or utc_now()).isoformat()
    _atomic_write_text(state_dir / "escalations.md", render_escalations_md(list(tickets.values()), generated_at=final_iso))
    _write_state_index(state_dir, tickets, final_iso)

    return {
        "ok": True,
        "dispatched_count": len(dispatched),
        "dispatched": dispatched,
        "skipped": skipped,
    }


def mark_rule_state(
    rule_name: str,
    new_state: str,
    *,
    reason: str = "",
    state_dir: Path = DEFAULT_STATE_DIR,
    now: datetime | None = None,
) -> dict[str, Any]:
    if new_state not in VALID_STATES:
        raise ValueError(f"Invalid state {new_state!r}; expected one of {VALID_STATES}")
    tickets = _load_existing_tickets(state_dir)
    if rule_name not in tickets:
        raise KeyError(f"Rule {rule_name!r} has no ticket in {state_dir / 'tickets'}")
    now_iso = (now or utc_now()).isoformat()
    ticket = tickets[rule_name]
    prev_state = ticket.get("state")
    ticket["state"] = new_state
    ticket["updated_at"] = now_iso
    if new_state == "escalated_to_marcus":
        ticket["escalation_code"] = "manual_escalation"
        ticket["escalation_reason"] = reason.strip() or "Escalated manually for human review."
    elif new_state in ("fixed", "retired"):
        ticket["escalation_code"] = None
        ticket["escalation_reason"] = None
        ticket["resolved_at"] = now_iso
    elif new_state == "open":
        ticket["escalation_code"] = None
        ticket["escalation_reason"] = None

    _atomic_write_json(state_dir / "tickets" / f"{ticket['slug']}.json", ticket)
    tickets[rule_name] = ticket
    _atomic_write_text(state_dir / "escalations.md", render_escalations_md(list(tickets.values()), generated_at=now_iso))
    _write_state_index(state_dir, tickets, now_iso)
    return {"ok": True, "rule_name": rule_name, "from": prev_state, "to": new_state}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir) if args.state_dir else DEFAULT_STATE_DIR
    with connect() as conn:
        sync_res = sync_rules(
            conn,
            state_dir=state_dir,
            repo_root=REPO_ROOT,
            rule_filter=(args.rule or "").strip() or None,
        )

    dispatch_res: dict[str, Any] | None = None
    if args.dispatch:
        dispatch_res = dispatch_repair_agents(
            state_dir=state_dir,
            repo_root=REPO_ROOT,
            max_dispatches=args.max_dispatches,
            provider=args.provider,
            timeout_sec=args.timeout_sec,
            rule_filter=(args.rule or "").strip() or None,
        )

    summary = {
        "ok": True,
        "mode": "dispatch" if args.dispatch else "report",
        "quarantined_count": sync_res["quarantined_count"],
        "tracked_count": sync_res["tracked_count"],
        "counts": sync_res["counts"],
        "transitions": sync_res["transitions"],
        "escalations_path": sync_res["escalations_path"],
        "state_path": sync_res["state_path"],
    }
    if dispatch_res is not None:
        summary["dispatch"] = dispatch_res

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
        return 0

    print(
        f"Rule-repair watchdog ({summary['mode']}): "
        f"{summary['quarantined_count']} quarantined, "
        f"{summary['tracked_count']} tracked, counts={summary['counts']}"
    )
    if summary["transitions"]:
        for tr in summary["transitions"]:
            print(f"  transition: {tr['rule']} ({tr['from']} -> {tr['to']})")
    if dispatch_res:
        for d in dispatch_res["dispatched"]:
            print(
                f"  dispatched: {d['rule_name']} attempt {d['attempt_number']}/{MAX_REPAIR_ATTEMPTS} "
                f"-> {d['status']} (state={d['new_state']})"
            )
    print(f"Escalations card file: {summary['escalations_path']}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir) if args.state_dir else DEFAULT_STATE_DIR
    state_doc = _load_json(state_dir / "state.json") or {"counts": {}, "rules": {}}
    if args.json:
        print(json.dumps(state_doc, indent=2, default=str))
        return 0
    rules = state_doc.get("rules") or {}
    if not rules:
        print(f"No tracked rule-repair tickets in {state_dir}.")
        return 0
    width = max([len("Rule"), *(len(r) for r in rules)])
    print(f"{'Rule':<{width}}  {'State':20}  {'Attempts':8}  {'Pending':>7}  {'Confirmed':>9}  Escalation")
    for rname, info in sorted(rules.items(), key=lambda kv: (-int(kv[1].get("pending_new") or 0), kv[0])):
        att = f"{info.get('attempt_count', 0)}/{info.get('max_attempts', MAX_REPAIR_ATTEMPTS)}"
        print(
            f"{rname:<{width}}  {str(info.get('state') or ''):20}  {att:8}  "
            f"{int(info.get('pending_new') or 0):7}  {int(info.get('confirmed_total') or 0):9}  "
            f"{info.get('escalation_code') or ''}"
        )
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir) if args.state_dir else DEFAULT_STATE_DIR
    res = mark_rule_state(args.rule_name, args.state, reason=args.reason, state_dir=state_dir)
    print(json.dumps(res, indent=2))
    return 0


def cmd_escalate(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir) if args.state_dir else DEFAULT_STATE_DIR
    res = mark_rule_state(args.rule_name, "escalated_to_marcus", reason=args.reason, state_dir=state_dir)
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit Science High-FP Rule-Repair Watchdog")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Sync quarantined rules, tickets, and escalations.md (safe report mode by default)")
    r.add_argument("--dispatch", action="store_true", help="Opt-in: dispatch bounded repair agents for open tickets")
    r.add_argument("--max-dispatches", type=int, default=1, help="Maximum repair agents to dispatch per run (1-3)")
    r.add_argument("--provider", choices=("auto", "claude", "codex", "agy"), default="auto")
    r.add_argument("--timeout-sec", type=int, default=1200, help="Per-agent subprocess timeout in seconds")
    r.add_argument("--rule", default="", help="Optional single scanner_name to target")
    r.add_argument("--state-dir", default="", help="Override state directory (default: data_tmp/rule_repair)")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="Show current tracked rule-repair ticket states")
    st.add_argument("--state-dir", default="")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    esc = sub.add_parser("escalate", help="Manually escalate a tracked rule to Marcus and refresh escalations.md")
    esc.add_argument("rule_name")
    esc.add_argument("--reason", default="Flagged for human decision")
    esc.add_argument("--state-dir", default="")
    esc.set_defaults(func=cmd_escalate)

    mk = sub.add_parser("mark", help="Set a tracked rule's repair state explicitly")
    mk.add_argument("rule_name")
    mk.add_argument("--state", choices=VALID_STATES, required=True)
    mk.add_argument("--reason", default="")
    mk.add_argument("--state-dir", default="")
    mk.set_defaults(func=cmd_mark)

    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except (ValueError, KeyError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
