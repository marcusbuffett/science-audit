"""Read-only Stage 4 queue. Use --next-batches N --json for one parallel wave.

A wave reserves each template file once. Rerun after integrating the scenes.
Template tails below three findings stay in the summary until a batch is ready.
"""

import argparse
import json
import re
from pathlib import Path

if __package__:
    from .audit_db import connect
    from .explainer_spec_builder import KINDS as SPEC_KINDS
else:
    from audit_db import connect
    from explainer_spec_builder import KINDS as SPEC_KINDS

FEATURED = Path("web/src/components/featured")
ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZES = {
    "PairedCrops": 5,
    "PairedCrops_needs_crops": 3,
    "Streams": 3,
    "Averages": 4,
    "Offsets": 4,
    "Series": 3,
    "VolatileFormula": 4,
    "Bespoke": 1,
}


def registered_ids(directory=ROOT / FEATURED):
    """Read only literal entries in the named exported maps. Fail closed on drift."""
    result = set()
    for name in ("ListScene", "Averages", "Series", "Streams", "PairedCrops", "Offsets"):
        bespoke = name == "ListScene"
        catalog = ("bespoke" if bespoke else name[0].lower() + name[1:]) + "Catalog"
        text = (directory / f"{name}.tsx").read_text()
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)
        match = re.search(
            rf"^export const {catalog}\b[^=]*=\s*\{{([^{{}}]*)\}}", text, re.MULTILINE
        )
        if not match:
            raise ValueError(f"Missing or malformed {catalog}")
        value = r"""['"](?:PMC\d+|PMID\d+|(?:DV|DOI)_[A-Za-z0-9_.-]+)['"]"""
        if bespoke:
            value = rf"\[\s*{value}\s*,\s*\w+\s*\]"
        body = match[1].strip()
        entry = re.compile(rf"(\d+)\s*:\s*{value}\s*(?:,|$)\s*")
        while body:
            item = entry.match(body)
            if not item:
                raise ValueError(f"Malformed entry in {catalog}: {body[:60]}")
            finding_id = int(item[1])
            if finding_id in result:
                raise ValueError(f"Duplicate scene for {finding_id}")
            result.add(finding_id)
            body = body[item.end():]
    return result


PUBLISHED = """
SELECT f.id, p.pmcid, COALESCE(NULLIF(p.journal_canonical, ''), p.journal_raw) AS journal,
       p.year, COALESCE(p.citations, 0) AS citations, f.effective_severity AS severity,
       f.conclusion_impact AS impact, f.title, f.issue_type,
       f.lay_title, f.summary, f.lay_summary, f.category_raw, f.has_visual_proof,
       f.evidence_json -> 'reader_brief' -> 'image_compare' ->> 'panel_a_url' AS panel_a_url,
       f.evidence_json -> 'reader_brief' -> 'image_compare' ->> 'panel_b_url' AS panel_b_url,
       f.evidence_json -> 'reader_brief' -> 'explainer_spec' ->> 'kind' AS explainer_kind
FROM findings f JOIN papers p ON f.paper_id = p.pmcid
WHERE f.effective_verdict = 'confirmed' AND f.cross_model_verified
  AND f.effective_severity IN ('critical', %s) AND p.impact_grade IS NOT NULL
  AND NOT p.is_retracted AND NOT p.has_expression_of_concern
  AND (NOT p.has_correction OR
       f.evidence_json -> 'reader_brief' ->> 'correction_status' = 'separate_issue')
"""

STREAM = re.compile(
    r"\b(seed(?:ed|s)?|mt19937|matlab|numpy|python|prng|lcg|random (?:number )?sequences?)\b",
    re.IGNORECASE,
)
VOLATILE_FORMULA = re.compile(
    r"(?:\brand\s*\(\)|\brandbetween\b|\bvolatile[\s_]+rand(?:[\s_]+formula)?\b)",
    re.IGNORECASE,
)
AVERAGE = re.compile(
    r"\b(midpoints?|averages? of (?:the )?(?:two|other|first|both)|halfway between|mean of (?:the )?(?:other|two|first|both|replicates))\b",
    re.IGNORECASE,
)
OFFSET = re.compile(
    r"\b((?:fractional|decimal) (?:carry ?over|tails?|endings?|digits?|parts?)|"
    r"(?:whole (?:number|point|percentage point)|(?:round |fixed |discrete )?integer) "
    r"(?:offsets?|shifts?|differences?|steps?)|"
    r"differ by (?:exactly )?whole (?:numbers|percentage points))\b",
    re.IGNORECASE,
)
SERIES = re.compile(
    r"\b(traces?|curves?|spectra|spectrum|cycles?|profiles?|rows?|columns?|series|sequences?)\b", re.IGNORECASE
)
REUSE = re.compile(
    r"\b(clon\w*|repeat\w*|duplicat\w*|shift\w*|(?:re)?scal(?:e[ds]?|ing)|"
    r"identical|cop(?:y|ied|ies)|recur\w*|same|share[ds]?|overlap\w*|proportional)\b", re.IGNORECASE
)


def classify(row):
    issue = row["issue_type"]
    if issue == "unexplained_image_duplication":
        if row["has_visual_proof"] and all(
            (row[key] or "").strip() for key in ("panel_a_url", "panel_b_url")
        ):
            return "PairedCrops"
        return "PairedCrops_needs_crops"

    fields = ("title", "lay_title", "summary", "lay_summary", "category_raw")
    text = " ".join(row.get(k) or "" for k in fields)
    text = re.sub(r"[_‐‑–-]+", " ", text)
    if issue == "synthetic_or_prng_data" and (STREAM.search(text) or re.search(r"\bR\b", text)):
        return "Streams"
    if VOLATILE_FORMULA.search(text):
        return "VolatileFormula"
    # Mentioning the published average curve in a summary does not make
    # the underlying discrepancy a midpoint relationship.
    titles = " ".join(row.get(k) or "" for k in ("title", "lay_title"))
    if AVERAGE.search(text) or re.search(r"\baverage[ds]?\b", titles, re.IGNORECASE):
        return "Averages"
    if OFFSET.search(text):
        return "Offsets"
    if SERIES.search(text) and REUSE.search(text):
        return "Series"
    return "Bespoke"


def priority(row):
    impact = {"changes_or_invalidates_outcome": 2, "undermines_key_figure": 1}
    return (row["severity"] == "critical", impact.get(row["impact"], 0), row["citations"], row["id"])


def buckets(rows, registered, template=None):
    grouped = {k: [] for k in BATCH_SIZES if template is None or k == template}
    for row in rows:
        # A data-driven spec in the database already explains the finding.
        if row["id"] in registered or row.get("explainer_kind") in SPEC_KINDS:
            continue
        route = classify(row)
        if route in grouped:
            grouped[route].append(row)
    for items in grouped.values():
        items.sort(key=priority, reverse=True)
    return grouped


def batches(grouped, limit=None):
    fields = ("id", "pmcid", "journal", "year", "citations", "severity", "impact", "title", "issue_type")
    ready = []
    for name, rows in grouped.items():
        size = BATCH_SIZES[name]
        bespoke = name == "Bespoke"
        for i in range(0, len(rows), size):
            chunk = rows[i:i + size]
            if not bespoke and len(chunk) < 3:
                break
            component = f"Finding{chunk[0]['id']}" if bespoke else name.split("_")[0]
            ready.append({
                "template": name,
                "recommended_batch_size": size,
                "target_file": str(FEATURED / f"{component}.tsx"),
                "findings": [{k: row[k] for k in fields} for row in chunk],
                "spawn_mode": "bespoke_single" if bespoke else "template_batch",
            })
    ready.sort(key=lambda b: priority(b["findings"][0]), reverse=True)
    if limit is None:
        return ready
    wave = {}
    for batch in ready:
        if len(wave) == limit:
            break
        wave.setdefault(batch["target_file"], batch)
    return list(wave.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-severity", choices=("critical", "high"), default="critical")
    parser.add_argument("--template", choices=BATCH_SIZES)
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--next-batches", type=int, metavar="N")
    args = parser.parse_args()
    if args.next_batches is not None and args.next_batches < 0:
        parser.error("--next-batches must be nonnegative")

    registered = registered_ids()
    with connect() as conn:
        conn.read_only = True
        rows = conn.execute(PUBLISHED, (args.min_severity,)).fetchall()
    grouped = buckets(rows, registered, args.template)
    if args.summary:
        counts = {k: len(v) for k, v in grouped.items()}
        if args.json:
            print(json.dumps(counts))
        else:
            for name, count in counts.items():
                print(f"{name:25} {count:5}")
            print(f"{'Total':25} {sum(counts.values()):5}")
        return
    result = batches(grouped, args.next_batches)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for batch in result:
            print(f"{batch['template']} ({batch['recommended_batch_size']}, {batch['spawn_mode']}) "
                  f"{batch['target_file']}")
            for f in batch["findings"]:
                print(f"  #{f['id']} {f['pmcid']} · {f['journal']} {f['year']} · {f['citations']} cites "
                      f"· {f['severity']} · {f['impact']} · {f['issue_type']} · {f['title']}")


if __name__ == "__main__":
    main()
