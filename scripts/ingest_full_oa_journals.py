# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb>=1.4", "psycopg[binary]>=3.2"]
# ///
"""Ingest 100% of open-access full-data journals from the PMC OA S3 inventory.

Every paper in s3://pmc-oa-opendata has full XML, PDFs, figures, and supplementary
spreadsheets downloadable at $0 with zero rate limits. This script ingests 100% of
unseen articles (no citation floor, no PMID requirement) in deterministic priority
bands so PLOS ONE drains first, followed by PLOS sister journals, flagship OA
journals, Scientific Reports, and broad OA megajournals.

Usage:
  uv run scripts/ingest_full_oa_journals.py --preset plos_one --dry-run
  uv run scripts/ingest_full_oa_journals.py --preset plos_one --apply
  uv run scripts/ingest_full_oa_journals.py --preset tier1_to_3 --apply
  uv run scripts/ingest_full_oa_journals.py --preset megajournals_oa --apply
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import connect

BUCKET = "pmc-oa-opendata"
S3 = f"https://{BUCKET}.s3.amazonaws.com/"
DEFAULT_DUCKDB = ROOT / "data_tmp/corpus_expansion_v3/pmc.duckdb"

FLAGSHIP_OA_EXACT = (
    "Nat Commun",
    "eLife",
    "Sci Adv",
    "Cell Rep",
    "Cell Rep Med",
    "Cell Rep Methods",
    "Cell Rep Phys Sci",
    "iScience",
    "Adv Sci (Weinh)",
    "Nucleic Acids Res",
    "Proc Natl Acad Sci U S A",
    "J Exp Med",
    "J Cell Biol",
    "Br J Cancer",
    "Oncotarget",
    "Cell Death Dis",
    "Cell Death Discov",
    "Mol Cancer",
    "Theranostics",
    "Signal Transduct Target Ther",
    "J Exp Clin Cancer Res",
    "PeerJ",
    "BMC Cancer",
    "BMC Biol",
    "BMC Med",
    "BMC Genomics",
    "EMBO J",
    "EMBO Mol Med",
    "EMBO Rep",
    "Mol Syst Biol",
    "Genome Biol",
    "Genome Res",
    "Redox Biol",
    "Crit Care",
    "Alzheimers Dement",
    "Nat Protoc",
    "Nat Methods",
    "Nat Biotechnol",
    "Nat Med",
    "Nat Neurosci",
    "Nat Cancer",
    "Nat Genet",
    "Nat Immunol",
    "Nat Cell Biol",
    "Nat Metab",
    "Nat Aging",
    "Nat Microbiol",
    "Nature",
    "Science",
    "Cell",
)

MDPI_TOP = (
    "Int J Mol Sci",
    "Sensors (Basel)",
    "Int J Environ Res Public Health",
    "Molecules",
    "Materials (Basel)",
    "J Clin Med",
    "Nutrients",
    "Cancers (Basel)",
    "Polymers (Basel)",
    "Foods",
    "Animals (Basel)",
    "Plants (Basel)",
    "Nanomaterials (Basel)",
    "Cells",
    "Diagnostics (Basel)",
    "Microorganisms",
    "Healthcare (Basel)",
    "Biomedicines",
    "Viruses",
    "Genes (Basel)",
)

# Each tier: (name, sql_predicate_on_i, base_priority, priority_span, default_grade)
TIERS = {
    "plos_one": (
        "i.journal = 'PLoS One'",
        90.0,
        8.0,
        "A",
    ),
    "plos_sisters": (
        "lower(i.journal) LIKE 'plos%' AND i.journal <> 'PLoS One'",
        82.0,
        7.0,
        "A",
    ),
    "flagship_oa": (
        "("
        "i.journal IN (" + ",".join(f"'{j}'" for j in FLAGSHIP_OA_EXACT) + ") "
        "OR i.journal LIKE 'Commun %' "
        "OR lower(i.journal) LIKE 'npj %'"
        ")",
        74.0,
        7.5,
        "A",
    ),
    "sci_rep": (
        "i.journal = 'Sci Rep'",
        64.0,
        8.0,
        "B",
    ),
    "megajournals_oa": (
        "("
        "i.journal LIKE 'Front %' "
        "OR i.journal LIKE 'BMC %' "
        "OR i.journal IN (" + ",".join(f"'{j}'" for j in MDPI_TOP) + ") "
        "OR i.journal IN ('Heliyon', 'RSC Adv', 'ACS Omega', 'BMJ Open', 'Cureus', 'Medicine (Baltimore)', 'Biomed Res Int')"
        ")",
        50.0,
        12.0,
        "B",
    ),
    "wiley_elsevier_oup_oa": (
        "("
        "lower(i.doi) LIKE '10.1016/%' "
        "OR lower(i.doi) LIKE '10.1002/%' "
        "OR lower(i.doi) LIKE '10.1111/%' "
        "OR lower(i.doi) LIKE '10.1093/%' "
        "OR lower(i.doi) LIKE '10.1038/%'"
        ")",
        58.0,
        5.5,
        "B",
    ),
    "bmc_all": (
        "lower(i.doi) LIKE '10.1186/%'",
        52.0,
        5.5,
        "B",
    ),
    "remaining_pmc_oa": (
        "i.yr >= 2000",
        46.0,
        5.5,
        "B",
    ),
    "frontiers_all": (
        "lower(i.doi) LIKE '10.3389/%'",
        40.0,
        5.5,
        "B",
    ),
    "mdpi_all": (
        "lower(i.doi) LIKE '10.3390/%'",
        34.0,
        5.5,
        "B",
    ),
    "hindawi_dove_spandidos": (
        "("
        "lower(i.doi) LIKE '10.1155/%' "
        "OR lower(i.doi) LIKE '10.2147/%' "
        "OR lower(i.doi) LIKE '10.3892/%'"
        ")",
        28.0,
        5.5,
        "B",
    ),
}

PRESETS = {
    "plos_one": ["plos_one"],
    "plos_all": ["plos_one", "plos_sisters"],
    "flagship_oa": ["flagship_oa"],
    "sci_rep": ["sci_rep"],
    "tier1_to_3": ["plos_one", "plos_sisters", "flagship_oa", "sci_rep"],
    "megajournals_oa": ["megajournals_oa"],
    "hindawi_dove_spandidos": ["hindawi_dove_spandidos"],
    "mdpi_all": ["mdpi_all"],
    "frontiers_all": ["frontiers_all"],
    "bmc_all": ["bmc_all"],
    "wiley_elsevier_oup_oa": ["wiley_elsevier_oup_oa"],
    "remaining_pmc_oa": ["remaining_pmc_oa"],
    "all": [
        "plos_one",
        "plos_sisters",
        "flagship_oa",
        "sci_rep",
        "wiley_elsevier_oup_oa",
        "bmc_all",
        "remaining_pmc_oa",
        "frontiers_all",
        "mdpi_all",
        "hindawi_dove_spandidos",
    ],
}


def load_seen_from_pg() -> tuple[set[str], set[str]]:
    seen_pmc: set[str] = set()
    seen_doi: set[str] = set()
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pmcid, lower(doi) AS doi FROM grade_s_candidates")
            for row in cur:
                if row["pmcid"]:
                    seen_pmc.add(row["pmcid"])
                if row["doi"]:
                    seen_doi.add(row["doi"])
    return seen_pmc, seen_doi


def priority_for(base: float, span: float, yr: int | None, has_doi: bool) -> float:
    year = yr if yr and 1990 <= yr <= 2030 else 2015
    recency = max(0.0, min(1.0, (year - 2005) / 21.0))
    bonus = 0.25 if has_doi else 0.0
    return round(min(98.5, base + span * recency + bonus), 4)


def fetch_tier_rows(
    duck: duckdb.DuckDBPyConnection,
    tier_name: str,
    seen_pmc: set[str],
    seen_doi: set[str],
    limit: int | None = None,
) -> list[tuple]:
    predicate, base_prio, span, grade = TIERS[tier_name]
    rows = duck.execute(
        f"""
        SELECT i.pmcid, i.pmid, i.doi, i.journal, i.yr, i.mid, inv.ver
        FROM ids i
        JOIN inventory inv USING(pmcid)
        WHERE {predicate}
        ORDER BY i.yr DESC NULLS LAST, i.pmcid DESC
        """
    ).fetchall()

    out = []
    for pmcid, pmid, doi, journal, yr, mid, ver in rows:
        if not pmcid or pmcid in seen_pmc:
            continue
        doi_norm = doi.strip().lower() if isinstance(doi, str) and doi.strip() else None
        if doi_norm and doi_norm in seen_doi:
            continue
        seen_pmc.add(pmcid)
        if doi_norm:
            seen_doi.add(doi_norm)

        key = f"{pmcid}.{ver}/{pmcid}.{ver}.xml"
        urls = {
            "xml": S3 + key,
            "metadata": f"{S3}metadata/{pmcid}.{ver}.json",
            "pmc": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        }
        signals = {
            "wave": f"full_oa_{tier_name}",
            "cohort": tier_name,
            "full_journal_download": True,
        }
        if mid:
            signals["manuscript_id"] = mid
        score = priority_for(base_prio, span, yr, bool(doi_norm))
        corpus_source = "nih_author_manuscript" if mid else "pmc_oa"
        out.append(
            (
                pmcid,
                str(pmid) if pmid is not None else None,
                doi.strip() if isinstance(doi, str) and doi.strip() else None,
                "",
                journal or "",
                int(yr) if yr is not None else None,
                0,
                corpus_source,
                BUCKET,
                key,
                json.dumps(urls),
                "[]",
                "[]",
                "[]",
                "[]",
                grade,
                score,
                json.dumps(signals),
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def bulk_insert(rows: list[tuple], chunk_size: int = 50_000) -> int:
    if not rows:
        return 0
    cols = (
        "pmcid, pmid, doi, title, journal, year, citations, "
        "corpus_source, s3_bucket, s3_key, source_urls, "
        "fda_clearances, citing_ncts, guideline_pmids, wikipedia_articles, "
        "predicted_grade, priority_score, impact_signals"
    )
    total_inserted = 0
    with connect() as conn:
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        "CREATE TEMP TABLE stage_full_oa (LIKE grade_s_candidates INCLUDING DEFAULTS) ON COMMIT DROP"
                    )
                    with cur.copy(f"COPY stage_full_oa ({cols}) FROM STDIN") as copy:
                        for row in chunk:
                            copy.write_row(row)
                    cur.execute(
                        f"""
                        INSERT INTO grade_s_candidates ({cols})
                        SELECT {cols} FROM stage_full_oa
                        ON CONFLICT (pmcid) DO NOTHING
                        """
                    )
                    total_inserted += cur.rowcount
            print(
                f"  committed chunk {start:,}..{start + len(chunk):,} (cumulative inserted={total_inserted:,})",
                flush=True,
            )
    return total_inserted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="plos_one")
    parser.add_argument("--duckdb", type=Path, default=DEFAULT_DUCKDB)
    parser.add_argument("--limit-per-tier", type=int)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    print(f"Loading existing PMCIDs/DOIs from Cloud SQL...", flush=True)
    seen_pmc, seen_doi = load_seen_from_pg()
    print(f"Loaded {len(seen_pmc):,} existing PMCIDs and {len(seen_doi):,} DOIs in {time.monotonic() - t0:.1f}s", flush=True)

    tiers = PRESETS[args.preset]
    duck = duckdb.connect(str(args.duckdb), read_only=True)
    duck.execute("SET threads=6")

    all_rows: list[tuple] = []
    for tier in tiers:
        t1 = time.monotonic()
        rows = fetch_tier_rows(duck, tier, seen_pmc, seen_doi, limit=args.limit_per_tier)
        print(f"Tier {tier:18s}: {len(rows):9,d} new unseen articles ({time.monotonic() - t1:.1f}s)", flush=True)
        all_rows.extend(rows)

    print(f"Total new candidates across preset '{args.preset}': {len(all_rows):,}", flush=True)
    if args.apply:
        inserted = bulk_insert(all_rows)
        print(f"DONE: inserted {inserted:,} new rows into grade_s_candidates in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        print("Dry run only (pass --apply to commit).", flush=True)


if __name__ == "__main__":
    main()
