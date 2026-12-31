#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["requests>=2.32", "psycopg[binary]>=3.2"]
# ///
"""Resumable Top-25 Big Pharma Open Access / PMC corpus seeder for Audit Science.

Usage:
  uv run scripts/seed_big_pharma_corpus.py --dry-run --limit 200
  uv run scripts/seed_big_pharma_corpus.py --min-year 2015 --apply
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import requests
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_db  # noqa: E402

OPENALEX_BASE_URL = "https://api.openalex.org"
OPENALEX_MAILTO = "audit@audit.science"
USER_AGENT = "ScienceAudit-BigPharmaSeeder/1.0 (https://audit.science; mailto:audit@audit.science)"
OPENALEX_WORK_SELECT = (
    "id,doi,ids,title,type,publication_year,cited_by_count,"
    "primary_location,open_access,authorships"
)
OPENALEX_INST_SELECT = "id,display_name,country_code,type,lineage,works_count"
DEFAULT_CACHE_FILE = ROOT / "data_tmp" / "big_pharma_corpus" / "openalex_works.jsonl"
ADVISORY_LOCK_ID = 99001
PRIORITY_MIN = 15000.0
PRIORITY_MAX = 25000.0
LINEAGE_CHUNK_SIZE = 50


@dataclass(frozen=True)
class PharmaCompany:
    brand: str
    openalex_lineage_ids: tuple[str, ...]
    search_terms: tuple[str, ...]
    name_patterns: tuple[re.Pattern[str], ...]
    extra_known_ids: tuple[str, ...] = ()


def _rx(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


PHARMA_ROSTER: tuple[PharmaCompany, ...] = (
    PharmaCompany(
        brand="Pfizer",
        openalex_lineage_ids=("I180857899", "I99319750", "I4210101899", "I4210093361"),
        extra_known_ids=("I4403928396",),
        search_terms=("Pfizer", "Seagen", "Array BioPharma", "Biohaven Pharmaceuticals"),
        name_patterns=_rx(
            r"\bpfizer\b",
            r"\bseagen\b(?!\s+aquaculture)",
            r"\bseattle\s+genetics\b",
            r"\bwyeth\b",
            r"\bhospira\b",
            r"\barray\s+biopharma\b",
            r"\bbiohaven\s+pharmaceutical",
            r"\bglobal\s+blood\s+therapeutics\b",
            r"\barena\s+pharmaceuticals\b",
            r"\bparke[-\s]davis\b",
            r"\bpharmacia\b",
        ),
    ),
    PharmaCompany(
        brand="Roche",
        openalex_lineage_ids=("I118019719", "I4405254473", "I4210102540"),
        extra_known_ids=("I183934855", "I129302853"),
        search_terms=("Hoffmann-La Roche", "Genentech", "Chugai Pharmaceutical", "Spark Therapeutics"),
        name_patterns=_rx(
            r"\bhoffmann[-\s]la\s+roche\b",
            r"\broche\b(?:\s*(?:ag|inc|ltd|pharma|diagnostics|molecular|sequencing|innovation|palo\s+alto|glycart|holding|basel|switzerland|united\s+states|uk|germany|france|japan|china|canada|italy|spain|netherlands|belgium|india|\([a-z]))",
            r"\bf\.\s*hoffmann[-\s]la\s+roche\b",
            r"\bgenentech\b(?!\s+foundation)",
            r"\bchugai\s+pharmaceutical",
            r"\bspark\s+therapeutics\b",
            r"\bfoundation\s+medicine\b",
            r"\bflatiron\s+health\b",
            r"\bventana\s+medical\s+systems\b",
        ),
    ),
    PharmaCompany(
        brand="Merck & Co",
        openalex_lineage_ids=("I1285764155", "I4210112018"),
        search_terms=("Merck & Co", "Merck Sharp & Dohme", "Acceleron Pharma"),
        name_patterns=_rx(
            r"\bmerck\s*&\s*co\b",
            r"\bmerck\s+sharp\s*(?:&|and)\s*dohme\b",
            r"\bmerck\s+research\s+laborator",
            r"\bmerck\s+canada\b",
            r"\bmerck\b[^;\n]{0,50}\b(?:rahway|kenilworth|west\s+point|upper\s+gwynedd|north\s+wales|whitehouse\s+station)\b",
            r"\bmsd\b\s*(?:\((?:uk|united\s+kingdom|france|germany|spain|italy|netherlands|belgium|switzerland|sweden|norway|finland|singapore|mexico|china|japan|australia|korea|taiwan|brazil|canada|austria|denmark|ireland|israel|poland|portugal|czechia|latvia|lithuania|hungary|greece)\)|k\.?\s*k\.?|r&d|research|pharma|oncology|sharp|animal|inc\.?|llc|ltd\.?|gmbh|s\.?\s*a\.?|b\.?\s*v\.?|france|germany|uk|china|japan|switzerland|netherlands|spain|italy|belgium|sweden|norway|singapore|australia|canada|mexico)",
            r"\bschering[-\s]plough\b",
            r"\bacceleron\s+pharma",
            r"\bprometheus\s+biosciences\b",
            r"\bcubist\s+pharmaceuticals\b",
        ),
    ),
    PharmaCompany(
        brand="Eli Lilly",
        openalex_lineage_ids=("I168537998", "I4210132618"),
        search_terms=("Eli Lilly", "Loxo Oncology"),
        name_patterns=_rx(
            r"\beli\s+lilly\b",
            r"\blilly\s+research\s+laborator",
            r"\blilly\s+corporate\s+center\b",
            r"\bloxo\s+oncology\b",
            r"\bimclone\b",
            r"\bavid\s+radiopharmaceuticals\b",
            r"\bdermira\b",
        ),
    ),
    PharmaCompany(
        brand="Novartis",
        openalex_lineage_ids=("I1283582996",),
        extra_known_ids=("I4400600974", "I127128434", "I4388891806"),
        search_terms=("Novartis", "Sandoz"),
        name_patterns=_rx(
            r"\bnovartis\b",
            r"\bsandoz\b",
            r"\bavexis\b",
            r"\badvanced\s+accelerator\s+applications\b",
        ),
    ),
    PharmaCompany(
        brand="AstraZeneca",
        openalex_lineage_ids=("I105036370", "I4210125492"),
        search_terms=("AstraZeneca", "Alexion Pharmaceuticals"),
        name_patterns=_rx(
            r"\bastrazeneca\b",
            r"\bmedimmune\b",
            r"\balexion\s+pharma",
            r"\balexion\b\s*(?:\(|inc\.?|ltd\.?|gmbh|s\.?\s*a\.?)",
            r"\bacerta\s+pharma\b",
        ),
    ),
    PharmaCompany(
        brand="Johnson & Johnson",
        openalex_lineage_ids=("I1330063522", "I95056601"),
        extra_known_ids=("I137982388", "I4405282460", "I4210151386"),
        search_terms=("Johnson & Johnson", "Janssen", "Actelion"),
        name_patterns=_rx(
            r"\bjohnson\s*(?:&|and)\s*johnson\b",
            r"\bjanssen\b",
            r"\bactelion\b",
            r"\bcentocor\b",
            r"\btibotec\b",
        ),
    ),
    PharmaCompany(
        brand="AbbVie",
        openalex_lineage_ids=("I2948539688", "I2948728702", "I4210133061"),
        extra_known_ids=("I4210139498",),
        search_terms=("AbbVie", "Allergan", "Pharmacyclics"),
        name_patterns=_rx(
            r"\babbvie\b",
            r"\ballergan\b",
            r"\bpharmacyclics\b",
            r"\bimmunogen\b",
            r"\bstemcentrx\b",
            r"\bcerevel\s+therapeutics\b",
        ),
    ),
    PharmaCompany(
        brand="Bristol Myers Squibb",
        openalex_lineage_ids=("I4210091812",),
        extra_known_ids=("I4387155837", "I4405280080"),
        search_terms=("Bristol-Myers Squibb", "Celgene"),
        name_patterns=_rx(
            r"\bbristol[-\s]myers\s+squibb\b",
            r"\bcelgene\b",
            r"\bjuno\s+therapeutics\b",
            r"\bmyokardia\b",
            r"\bmirati\s+therapeutics\b",
            r"\bkaruna\s+therapeutics\b",
            r"\bturning\s+point\s+therapeutics\b",
        ),
    ),
    PharmaCompany(
        brand="Sanofi",
        openalex_lineage_ids=("I3018075036",),
        search_terms=("Sanofi",),
        name_patterns=_rx(
            r"\bsanofi\b",
            r"\bgenzyme\b",
            r"\bablynx\b",
            r"\bbioverativ\b",
            r"\bprincipia\s+biopharma\b",
            r"\bsynthorx\b",
            r"\bkadmon\b",
            r"\bprovention\s+bio\b",
        ),
    ),
    PharmaCompany(
        brand="GSK",
        openalex_lineage_ids=("I188950975", "I4405268060", "I4210103149"),
        search_terms=("GlaxoSmithKline", "ViiV Healthcare"),
        name_patterns=_rx(
            r"\bglaxosmithkline\b",
            r"\bgsk\b",
            r"\bglaxo\s+wellcome\b",
            r"\bsmithkline\s+beecham\b",
            r"\bviiv\s+healthcare\b",
            r"\btesaro\b",
            r"\bsierra\s+oncology\b",
        ),
    ),
    PharmaCompany(
        brand="Amgen",
        openalex_lineage_ids=("I1320553840", "I4405291293", "I4210094550"),
        search_terms=("Amgen", "Horizon Therapeutics"),
        name_patterns=_rx(
            r"\bamgen\b",
            r"\bhorizon\s+therapeutics\b",
            r"\bimmunex\b",
            r"\bonyx\s+pharmaceuticals\b",
            r"\bfive\s+prime\s+therapeutics\b",
            r"\bchemocentryx\b",
        ),
    ),
    PharmaCompany(
        brand="Gilead",
        openalex_lineage_ids=("I4210140816", "I4405261804", "I4210126919"),
        search_terms=("Gilead Sciences", "Kite Pharma", "Immunomedics"),
        name_patterns=_rx(
            r"\bgilead\s+sciences\b",
            r"\bgilead\b\s*(?:\(|inc\.?|ltd\.?|pharma|biopharm)",
            r"\bkite\s+pharma\b",
            r"\bkite,\s*a\s+gilead\s+company\b",
            r"\bimmunomedics\b",
            r"\bpharmasset\b",
        ),
    ),
    PharmaCompany(
        brand="Novo Nordisk",
        openalex_lineage_ids=("I189090001",),
        search_terms=("Novo Nordisk",),
        name_patterns=_rx(
            r"\bnovo\s+nordisk\b(?!\s+foundation)",
            r"\bdicerna\s+pharmaceuticals\b",
            r"\bforma\s+therapeutics\b",
        ),
    ),
    PharmaCompany(
        brand="Vertex",
        openalex_lineage_ids=("I61970326",),
        search_terms=("Vertex Pharmaceuticals",),
        name_patterns=_rx(
            r"\bvertex\s+pharma",
            r"\balpine\s+immune\s+sciences\b",
        ),
    ),
    PharmaCompany(
        brand="Regeneron",
        openalex_lineage_ids=("I186523950",),
        search_terms=("Regeneron",),
        name_patterns=_rx(
            r"\bregeneron\b",
        ),
    ),
    PharmaCompany(
        brand="Biogen",
        openalex_lineage_ids=("I1297540436",),
        search_terms=("Biogen",),
        name_patterns=_rx(
            r"\bbiogen\b",
            r"\breata\s+pharmaceuticals\b",
        ),
    ),
    PharmaCompany(
        brand="Takeda",
        openalex_lineage_ids=("I44892455", "I4405270001"),
        extra_known_ids=("I4387155000",),
        search_terms=("Takeda", "Takeda Oncology", "Shire"),
        name_patterns=_rx(
            r"\btakeda\b",
            r"\bmillennium\s+pharmaceuticals\b",
            r"\bshire\b\s*(?:\(|pharmaceutical|pharma|inc\.?|plc|ltd\.?|human\s+genetic|development|us|uk|switzerland|canada)",
            r"\bbaxalta\b",
            r"\bariad\s+pharmaceuticals\b",
        ),
    ),
    PharmaCompany(
        brand="Bayer",
        openalex_lineage_ids=("I67348948",),
        search_terms=("Bayer",),
        name_patterns=_rx(
            r"\bbayer\b\s*(?:ag\b|pharma|healthcare|pharmaceuticals|schering|vital|us\b|inc\.?|llc|gmbh|s\.?\s*a\.?\s*s\.?|ltd\.?|s\.?\s*p\.?\s*a\.?|cropscience|consumer|research|\([a-z])",
            r"\basklepios\s+biopharmaceutical\b",
            r"\bbluerock\s+therapeutics\b",
            r"\bvividion\s+therapeutics\b",
        ),
    ),
    PharmaCompany(
        brand="Boehringer Ingelheim",
        openalex_lineage_ids=("I1330995197",),
        search_terms=("Boehringer Ingelheim",),
        name_patterns=_rx(
            r"\bboehringer\s+ingelheim\b",
        ),
    ),
    PharmaCompany(
        brand="Moderna",
        openalex_lineage_ids=("I4210108601",),
        search_terms=("Moderna Therapeutics",),
        name_patterns=_rx(
            r"\bmoderna\s+therapeutics\b",
            r"\bmodernatx\b",
            r"\bmoderna,?\s*(?:inc\.?|llc|us\b|cambridge\b|\(united\s+states\))",
        ),
    ),
    PharmaCompany(
        brand="Astellas",
        openalex_lineage_ids=("I142395110",),
        search_terms=("Astellas Pharma",),
        name_patterns=_rx(
            r"\bastellas\b",
            r"\biveric\s+bio\b",
            r"\baudentes\s+therapeutics\b",
        ),
    ),
    PharmaCompany(
        brand="Daiichi Sankyo",
        openalex_lineage_ids=("I4210104626",),
        search_terms=("Daiichi Sankyo",),
        name_patterns=_rx(
            r"\bdaiichi[-\s]sankyo\b",
            r"\bplexxikon\b",
        ),
    ),
    PharmaCompany(
        brand="Eisai",
        openalex_lineage_ids=("I55881946",),
        search_terms=("Eisai",),
        name_patterns=_rx(
            r"\beisai\b",
            r"\bh3\s+biomedicine\b",
        ),
    ),
    PharmaCompany(
        brand="UCB",
        openalex_lineage_ids=("I85722119",),
        search_terms=("UCB Pharma",),
        name_patterns=_rx(
            r"\bucb\s+(?:pharma|biopharma|biosciences|celltech|s\.?\s*a\.?|inc\.?|nv\b|group\b|research\b)",
            r"\bra\s+pharmaceuticals\b",
            r"\bzogenix\b",
        ),
    ),
)

BRAND_BY_LOWER: dict[str, PharmaCompany] = {
    c.brand.lower(): c for c in PHARMA_ROSTER
}

# Explicit non-pharma / German Merck KGaA & non-corporate Foundation exclusions.
EXCLUDED_INSTITUTION_IDS: frozenset[str] = frozenset(
    {
        "I164928964",   # Merck KGaA, Darmstadt (Germany)
        "I4405266695",  # Merck Healthcare KGaA, Darmstadt (Germany)
        "I4405266614",  # Merck Healthcare Germany GmbH
        "I4405272585",  # MilliporeSigma (United States)
        "I4387155949",  # Sigma-Aldrich (United States)
        "I4210111614",  # EMD Serono, Inc. (United States)
        "I4210111620",  # EMD Inc. (Canada)
        "I4210123531",  # Merck Biopharma Co., Ltd. (Japan)
        "I4210086951",  # Merck Serono Ltd. (United Kingdom)
        "I4210096289",  # Merck Serono S.A.S. (France)
        "I4210113211",  # Merck Serono S.A. (Switzerland)
        "I862255436",   # Merck Serono S.p.A. (Italy)
        "I4210100089",  # Merck B.V. (Netherlands)
        "I4210134737",  # Merck, S.L.U. (Spain)
        "I4210165871",  # Merck Specialities Pvt. Ltd. (India)
        "I4405291570",  # SeaGen Aquaculture (Australia)
        "I4391767726",  # Genentech Foundation
        "I4391767703",  # Novo Nordisk Foundation Center for Basic Metabolic Research
    }
)

# Novo Nordisk Foundation (I2801134892) appears in the lineage of Novo Nordisk US
# alongside I189090001; exclude it only when corporate Novo Nordisk is absent.
NOVO_FOUNDATION_ID = "I2801134892"
NOVO_CORPORATE_ID = "I189090001"

EXCLUDED_AFFILIATION_RE = re.compile(
    r"(?:"
    r"\bmerck\s*(?:healthcare\s*)?kgaa\b"
    r"|\bmerck\b[^;\n]{0,60}\bdarmstadt\b"
    r"|\bdarmstadt\b[^;\n]{0,60}\bmerck\b"
    r"|\bmerck\s+serono\b"
    r"|\bmerck\s+biopharma\b"
    r"|\bmerck\s+healthcare\b"
    r"|\bmerck\s+millipore\b"
    r"|\bmerck\s+life\s+science\b"
    r"|\bmerck\s+electronics\b"
    r"|\bmerck\s+specialities\b"
    r"|\bmerck\s+b\.?\s*v\.?\b"
    r"|\bmerck,?\s*s\.?\s*l\.?\s*u\.?\b"
    r"|\bmillipore\s*sigma\b"
    r"|\bemd\s+millipore\b"
    r"|\bemd\s+serono\b"
    r"|\bsigma[-\s]?aldrich\b"
    r"|\bnovo\s+nordisk\s+foundation\b"
    r"|\bgenentech\s+foundation\b"
    r"|\bseagen\s+aquaculture\b"
    r")",
    re.IGNORECASE,
)

NON_RESEARCH_TITLE_RE = re.compile(
    r"^\s*(?:"
    r"author\s+correction|publisher\s+correction|correction(?:\s+to|:|\b)|"
    r"erratum|corrigendum|retraction(?:\s+note|\s+notice|:|\b)|retracted:|"
    r"expression\s+of\s+concern|editorial(?:\s*:|$)|comment(?:\s+on|:|$)|"
    r"reply\s+to|author\s+reply|matters\s+arising|correspondence(?:\s*:|$)|"
    r"news\s*(?:&|and)\s*views|research\s+highlight|in\s+brief|world\s+view|"
    r"obituary|book\s+review|letter(?:\s+to\s+the\s+editor|:|$)"
    r")",
    re.IGNORECASE,
)

SOURCE_DATA_DOI_PREFIXES: tuple[str, ...] = (
    "10.1038/",
    "10.7554/elife.",
    "10.1371/",
    "10.15252/",
    "10.26508/",
    "10.1083/jcb.",
    "10.1084/jem.",
)

SOURCE_DATA_JOURNAL_RE = re.compile(
    r"^(?:"
    r"nature(?:\s|$)|scientific\s+(?:reports|data)|communications\s+(?:biology|medicine|chemistry|materials|earth|physics|engineering)|"
    r"npj\s+|elife$|plos\s+|the\s+embo\s+journal|embo\s+(?:reports|molecular\s+medicine)|"
    r"molecular\s+systems\s+biology|life\s+science\s+alliance|"
    r"journal\s+of\s+(?:cell\s+biology|experimental\s+medicine)"
    r")",
    re.IGNORECASE,
)

FLAGSHIP_VENUES_NORM: frozenset[str] = frozenset(
    {
        "nature",
        "science",
        "cell",
        "new england journal of medicine",
        "the new england journal of medicine",
        "n engl j med",
        "nejm",
        "lancet",
        "the lancet",
        "jama",
        "bmj",
        "the bmj",
        "british medical journal",
        "nature medicine",
        "nat med",
        "nature biotechnology",
        "nat biotechnol",
        "science translational medicine",
        "sci transl med",
        "nature genetics",
        "nat genet",
        "nature immunology",
        "nat immunol",
        "nature cancer",
        "nat cancer",
        "nature cell biology",
        "nat cell biol",
        "nature neuroscience",
        "nat neurosci",
        "nature methods",
        "nat methods",
        "nature microbiology",
        "nat microbiol",
        "nature chemical biology",
        "nat chem biol",
        "nature structural & molecular biology",
        "nat struct mol biol",
        "nature biomedical engineering",
        "nat biomed eng",
        "nature metabolism",
        "nat metab",
        "nature aging",
        "nat aging",
        "nature reviews drug discovery",
        "nat rev drug discov",
        "science immunology",
        "sci immunol",
        "cancer cell",
        "immunity",
        "cell metabolism",
        "cell metab",
        "cell stem cell",
        "molecular cell",
        "mol cell",
        "neuron",
        "the lancet oncology",
        "lancet oncology",
        "lancet oncol",
        "the lancet neurology",
        "lancet neurology",
        "lancet neurol",
        "the lancet infectious diseases",
        "lancet infectious diseases",
        "lancet infect dis",
        "the lancet diabetes & endocrinology",
        "lancet diabetes endocrinol",
        "the lancet respiratory medicine",
        "lancet respir med",
        "the lancet haematology",
        "jama oncology",
        "jama oncol",
        "jama internal medicine",
        "jama intern med",
        "jama cardiology",
        "jama neurology",
        "jama psychiatry",
        "annals of internal medicine",
        "ann intern med",
        "journal of clinical oncology",
        "j clin oncol",
        "blood",
    }
)

SPRINGER_NATURE_ISSNS: tuple[str, ...] = (
    "0028-0836",  # Nature
    "1078-8956",  # Nature Medicine
    "1087-0156",  # Nature Biotechnology
    "1061-4036",  # Nature Genetics
    "1465-7392",  # Nature Cell Biology
    "1529-2908",  # Nature Immunology
    "1097-6256",  # Nature Neuroscience
    "1548-7091",  # Nature Methods
    "2041-1723",  # Nature Communications
    "2662-1347",  # Nature Cancer
    "2522-5812",  # Nature Metabolism
    "2662-8465",  # Nature Aging
    "2157-846X",  # Nature Biomedical Engineering
    "2058-5276",  # Nature Microbiology
    "1552-4450",  # Nature Chemical Biology
    "1545-9985",  # Nature Structural & Molecular Biology
    "1474-1776",  # Nature Reviews Drug Discovery
    "2399-3642",  # Communications Biology
    "2730-664X",  # Communications Medicine
)


def default_id_to_brand(roster: Iterable[PharmaCompany] = PHARMA_ROSTER) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for company in roster:
        for iid in (*company.openalex_lineage_ids, *company.extra_known_ids):
            mapping[iid] = company.brand
    return mapping


DEFAULT_ID_TO_BRAND: dict[str, str] = default_id_to_brand(PHARMA_ROSTER)
_DEFAULT_PREFILTER_RE = re.compile(
    "|".join(f"(?:{rx.pattern})" for c in PHARMA_ROSTER for rx in c.name_patterns),
    re.IGNORECASE,
)


@lru_cache(maxsize=16384)
def _match_default_text_brands(text: str) -> frozenset[str]:
    if not _DEFAULT_PREFILTER_RE.search(text):
        return frozenset()
    matched: set[str] = set()
    for seg in re.split(r"[;\n]+", text):
        seg = seg.strip()
        if not seg or EXCLUDED_AFFILIATION_RE.search(seg) or not _DEFAULT_PREFILTER_RE.search(seg):
            continue
        for company in PHARMA_ROSTER:
            if any(rx.search(seg) for rx in company.name_patterns):
                matched.add(company.brand)
    return frozenset(matched)


def short_openalex_id(raw: str | None) -> str:
    return (raw or "").strip().rstrip("/").split("/")[-1]


def normalize_pmcid(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.search(r"(?:^|/|\b)(?:PMC)?(\d+)/?$", text, re.IGNORECASE)
    if not m:
        return None
    return f"PMC{m.group(1)}"


def normalize_pmid(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.search(r"(?:^|/|\b)(\d+)/?$", text)
    return m.group(1) if m else None


def normalize_doi(raw: str | None) -> str | None:
    cleaned = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)",
        "",
        (raw or "").strip().lower(),
    )
    if not cleaned or not re.fullmatch(r"10\.\d{4,9}/\S+", cleaned):
        return None
    return cleaned


def clean_title(raw: str | None) -> str:
    return " ".join(
        html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", raw or "")).split()
    )


def is_research_article(
    doi: str | None,
    title: str,
    *,
    openalex_type: str | None = None,
) -> bool:
    if openalex_type and openalex_type not in ("article",):
        return False
    if doi and re.match(r"^10\.1038/d\d+", doi):
        return False
    cleaned = clean_title(title)
    if len(cleaned) < 12:
        return False
    if NON_RESEARCH_TITLE_RE.search(cleaned):
        return False
    return True


def is_known_source_data_venue(doi: str | None, journal: str | None) -> bool:
    doi_l = (doi or "").strip().lower()
    if doi_l and not re.match(r"^10\.1038/d\d+", doi_l):
        if doi_l.startswith(SOURCE_DATA_DOI_PREFIXES):
            return True
    j = " ".join((journal or "").strip().split())
    return bool(j and SOURCE_DATA_JOURNAL_RE.search(j))


def is_flagship_venue(doi: str | None, journal: str | None) -> bool:
    norm = " ".join(re.sub(r"[.:]", " ", (journal or "").lower()).split())
    if norm in FLAGSHIP_VENUES_NORM:
        return True
    doi_l = (doi or "").strip().lower()
    if doi_l.startswith("10.1056/nejmoa"):
        return True
    return False


def is_excluded_institution(inst: dict[str, Any]) -> bool:
    iid = short_openalex_id(inst.get("id"))
    lineage = {short_openalex_id(x) for x in (inst.get("lineage") or ())}
    if iid:
        lineage.add(iid)
    if lineage & EXCLUDED_INSTITUTION_IDS:
        return True
    if NOVO_FOUNDATION_ID in lineage and NOVO_CORPORATE_ID not in lineage:
        return True
    name = inst.get("display_name") or ""
    if name and EXCLUDED_AFFILIATION_RE.search(name):
        return True
    return False


def match_text_brands(
    text: str,
    roster: Iterable[PharmaCompany] = PHARMA_ROSTER,
) -> set[str]:
    if not text or not text.strip():
        return set()
    if roster is PHARMA_ROSTER:
        return set(_match_default_text_brands(text))
    matched: set[str] = set()
    segments = [seg.strip() for seg in re.split(r"[;\n]+", text) if seg.strip()]
    for seg in segments:
        if EXCLUDED_AFFILIATION_RE.search(seg):
            continue
        for company in roster:
            if any(rx.search(seg) for rx in company.name_patterns):
                matched.add(company.brand)
    return matched


def match_institution_brand(
    inst: dict[str, Any],
    id_to_brand: dict[str, str] | None = None,
    roster: Iterable[PharmaCompany] = PHARMA_ROSTER,
) -> str | None:
    if not isinstance(inst, dict) or is_excluded_institution(inst):
        return None
    lookup = (
        id_to_brand
        if id_to_brand is not None
        else (DEFAULT_ID_TO_BRAND if roster is PHARMA_ROSTER else default_id_to_brand(roster))
    )
    iid = short_openalex_id(inst.get("id"))
    if iid in lookup:
        return lookup[iid]
    for anc in inst.get("lineage") or ():
        anc_id = short_openalex_id(anc)
        if anc_id in lookup:
            return lookup[anc_id]
    inst_type = (inst.get("type") or "").lower()
    if inst_type in ("education", "healthcare", "government", "archive", "museum"):
        return None
    name = inst.get("display_name") or ""
    if not name:
        return None
    brands = match_text_brands(name, roster=roster)
    return sorted(brands)[0] if brands else None


def classify_authorships(
    authorships: list[dict[str, Any]] | None,
    *,
    id_to_brand: dict[str, str] | None = None,
    roster: Iterable[PharmaCompany] = PHARMA_ROSTER,
) -> dict[str, Any]:
    lookup = (
        id_to_brand
        if id_to_brand is not None
        else (DEFAULT_ID_TO_BRAND if roster is PHARMA_ROSTER else default_id_to_brand(roster))
    )
    all_brands: set[str] = set()
    lead_brands: set[str] = set()
    is_us = False

    for entry in authorships or ():
        if not isinstance(entry, dict):
            continue
        countries = {
            str(c).strip().upper()
            for c in (entry.get("countries") or ())
            if c
        }
        entry_brands: set[str] = set()
        for inst in entry.get("institutions") or ():
            if not isinstance(inst, dict):
                continue
            cc = str(inst.get("country_code") or "").strip().upper()
            if cc == "US":
                is_us = True
            brand = match_institution_brand(inst, id_to_brand=lookup, roster=roster)
            if brand:
                entry_brands.add(brand)

        if "US" in countries:
            is_us = True

        for raw_aff in entry.get("raw_affiliation_strings") or ():
            if isinstance(raw_aff, str) and raw_aff.strip():
                entry_brands.update(match_text_brands(raw_aff, roster=roster))

        if entry_brands:
            all_brands.update(entry_brands)
            pos = (entry.get("author_position") or "").lower()
            if pos in ("first", "last") or bool(entry.get("is_corresponding")):
                lead_brands.update(entry_brands)

    return {
        "brands": sorted(all_brands),
        "lead_brands": sorted(lead_brands),
        "is_pharma_led": bool(lead_brands),
        "is_us": is_us,
    }


def recent_year_bonus(year: int | None) -> float:
    if not year:
        return 0.0
    if year >= 2025:
        return 250.0
    if year == 2024:
        return 200.0
    if year == 2023:
        return 150.0
    if year == 2022:
        return 100.0
    if year >= 2020:
        return 50.0
    return 0.0


def compute_priority_score(
    *,
    is_pharma_led: bool,
    has_source_data: bool,
    is_us: bool,
    is_flagship: bool,
    citations: int,
    year: int | None,
) -> float:
    score = PRIORITY_MIN
    if is_pharma_led:
        score += 3000.0
    if has_source_data:
        score += 2500.0
    if is_us:
        score += 2000.0
    if is_flagship:
        score += 1500.0
    cite_and_recency = min(
        1000.0,
        200.0 * math.log10(1.0 + max(0, int(citations or 0))) + recent_year_bonus(year),
    )
    score += cite_and_recency
    return max(PRIORITY_MIN, min(PRIORITY_MAX, round(score, 2)))


def predict_grade(
    *,
    is_flagship: bool,
    is_pharma_led: bool,
    has_source_data: bool,
    citations: int,
) -> str:
    if (
        is_flagship
        or (is_pharma_led and (has_source_data or citations >= 50))
        or citations >= 150
    ):
        return "S"
    return "A"


def synthetic_non_pmc_id(doi: str, pmid: str | None) -> str:
    if pmid:
        return f"PMID{pmid}"
    return "DOI_" + re.sub(r"[^A-Za-z0-9._-]+", "_", doi)


@dataclass
class SeedCandidate:
    pmcid: str
    pmid: str | None
    doi: str | None
    title: str
    journal: str
    year: int | None
    citations: int
    corpus_source: str
    source_urls: dict[str, str]
    has_source_data: bool
    predicted_grade: str
    priority_score: float
    brands: list[str]
    lead_brands: list[str]
    is_pharma_led: bool
    is_us: bool
    is_flagship: bool
    seeded_at: str

    def impact_signals(self) -> dict[str, Any]:
        return {
            "big_pharma": {
                "cohort": "top25_big_pharma",
                "brands": self.brands,
                "lead_brands": self.lead_brands,
                "is_pharma_led": self.is_pharma_led,
                "is_us": self.is_us,
                "seeded_at": self.seeded_at,
            }
        }

    def to_db_record(self) -> dict[str, Any]:
        return {
            "pmcid": self.pmcid,
            "pmid": self.pmid,
            "doi": self.doi,
            "title": self.title,
            "journal": self.journal,
            "year": self.year,
            "citations": self.citations,
            "corpus_source": self.corpus_source,
            "source_urls": self.source_urls,
            "has_source_data": self.has_source_data,
            "predicted_grade": self.predicted_grade,
            "priority_score": self.priority_score,
            "impact_signals": self.impact_signals(),
        }


def work_to_candidate(
    work: dict[str, Any],
    *,
    seeded_at: str,
    allow_non_pmc_springer: bool = False,
    us_only: bool = False,
    id_to_brand: dict[str, str] | None = None,
    roster: Iterable[PharmaCompany] = PHARMA_ROSTER,
) -> SeedCandidate | None:
    if not isinstance(work, dict):
        return None
    ids = work.get("ids") or {}
    doi = normalize_doi(work.get("doi") or ids.get("doi"))
    title = clean_title(work.get("title"))
    if not is_research_article(doi, title, openalex_type=work.get("type")):
        return None

    pmcid = normalize_pmcid(ids.get("pmcid"))
    pmid = normalize_pmid(ids.get("pmid"))

    if pmcid:
        key = pmcid
        source = "pmc_oa"
    elif allow_non_pmc_springer and doi and doi.startswith("10.1038/"):
        key = synthetic_non_pmc_id(doi, pmid)
        if len(key) > 255:
            return None
        source = "springer_nature"
    else:
        return None

    classified = classify_authorships(
        work.get("authorships"),
        id_to_brand=id_to_brand,
        roster=roster,
    )
    if not classified["brands"]:
        return None
    if us_only and not classified["is_us"]:
        return None

    src = (work.get("primary_location") or {}).get("source") or {}
    journal = " ".join(str(src.get("display_name") or "").split())
    year_raw = work.get("publication_year")
    year = int(year_raw) if isinstance(year_raw, int) else None
    citations = max(0, int(work.get("cited_by_count") or 0))

    has_sd = is_known_source_data_venue(doi, journal)
    flagship = is_flagship_venue(doi, journal)
    score = compute_priority_score(
        is_pharma_led=classified["is_pharma_led"],
        has_source_data=has_sd,
        is_us=classified["is_us"],
        is_flagship=flagship,
        citations=citations,
        year=year,
    )
    grade = predict_grade(
        is_flagship=flagship,
        is_pharma_led=classified["is_pharma_led"],
        has_source_data=has_sd,
        citations=citations,
    )

    urls: dict[str, str] = {}
    if pmcid:
        urls["pmc"] = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    if doi:
        urls["doi"] = f"https://doi.org/{doi}"
        if source == "springer_nature" and doi.startswith("10.1038/"):
            urls["publisher"] = f"https://www.nature.com/articles/{doi.split('/', 1)[1]}"
    if oa_id := work.get("id"):
        urls["openalex"] = str(oa_id)

    return SeedCandidate(
        pmcid=key,
        pmid=pmid,
        doi=doi,
        title=title,
        journal=journal,
        year=year,
        citations=citations,
        corpus_source=source,
        source_urls=urls,
        has_source_data=has_sd,
        predicted_grade=grade,
        priority_score=score,
        brands=classified["brands"],
        lead_brands=classified["lead_brands"],
        is_pharma_led=classified["is_pharma_led"],
        is_us=classified["is_us"],
        is_flagship=flagship,
        seeded_at=seeded_at,
    )


def merge_candidates(a: SeedCandidate, b: SeedCandidate) -> SeedCandidate:
    brands = sorted(set(a.brands) | set(b.brands))
    lead_brands = sorted(set(a.lead_brands) | set(b.lead_brands))
    is_pharma_led = bool(lead_brands)
    is_us = a.is_us or b.is_us
    has_sd = a.has_source_data or b.has_source_data
    is_flagship = a.is_flagship or b.is_flagship
    citations = max(a.citations, b.citations)
    year = a.year or b.year
    score = compute_priority_score(
        is_pharma_led=is_pharma_led,
        has_source_data=has_sd,
        is_us=is_us,
        is_flagship=is_flagship,
        citations=citations,
        year=year,
    )
    grade = "S" if ("S" in (a.predicted_grade, b.predicted_grade)) else "A"
    return SeedCandidate(
        pmcid=a.pmcid,
        pmid=a.pmid or b.pmid,
        doi=a.doi or b.doi,
        title=a.title or b.title,
        journal=a.journal or b.journal,
        year=year,
        citations=citations,
        corpus_source=a.corpus_source if a.corpus_source == "pmc_oa" else b.corpus_source,
        source_urls={**b.source_urls, **a.source_urls},
        has_source_data=has_sd,
        predicted_grade=grade,
        priority_score=max(a.priority_score, b.priority_score, score),
        brands=brands,
        lead_brands=lead_brands,
        is_pharma_led=is_pharma_led,
        is_us=is_us,
        is_flagship=is_flagship,
        seeded_at=max(a.seeded_at, b.seeded_at),
    )


def slim_work_for_cache(work: dict[str, Any]) -> dict[str, Any]:
    authorships = []
    for entry in work.get("authorships") or ():
        if not isinstance(entry, dict):
            continue
        insts = [
            {
                "id": inst.get("id"),
                "display_name": inst.get("display_name"),
                "country_code": inst.get("country_code"),
                "type": inst.get("type"),
                "lineage": inst.get("lineage") or [],
            }
            for inst in (entry.get("institutions") or ())
            if isinstance(inst, dict)
        ]
        authorships.append(
            {
                "author_position": entry.get("author_position"),
                "is_corresponding": bool(entry.get("is_corresponding")),
                "countries": entry.get("countries") or [],
                "institutions": insts,
                "raw_affiliation_strings": entry.get("raw_affiliation_strings") or [],
            }
        )
    src = (work.get("primary_location") or {}).get("source") or {}
    return {
        "id": work.get("id"),
        "doi": work.get("doi"),
        "ids": work.get("ids") or {},
        "title": work.get("title"),
        "type": work.get("type"),
        "publication_year": work.get("publication_year"),
        "cited_by_count": work.get("cited_by_count") or 0,
        "primary_location": {
            "source": {
                "display_name": src.get("display_name"),
                "issn_l": src.get("issn_l"),
            }
        },
        "authorships": authorships,
    }


@contextmanager
def atomic_write(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as fh:
        tmp = Path(fh.name)
        try:
            yield fh
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class OpenAlexClient:
    def __init__(self, *, api_key: str | None = None, mailto: str = OPENALEX_MAILTO) -> None:
        self.api_key = api_key if api_key is not None else audit_db.get_env("OPENALEX_API_KEY")
        self.mailto = mailto
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.min_interval = 0.12 if self.api_key else 0.35
        self._next_at = 0.0
        self.stats: Counter[str] = Counter()

    def close(self) -> None:
        self.session.close()

    def get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        req_params = {"mailto": self.mailto, **params}
        if self.api_key:
            req_params["api_key"] = self.api_key
        url = f"{OPENALEX_BASE_URL}/{endpoint.lstrip('/')}"

        last_err = "unknown"
        for attempt in range(6):
            wait = max(0.0, self._next_at - time.monotonic())
            if wait:
                time.sleep(wait)
            self._next_at = time.monotonic() + self.min_interval
            self.stats["requests"] += 1
            if attempt:
                self.stats["retries"] += 1
            delay = min(30.0, float(2**attempt))
            try:
                with self.session.get(
                    url,
                    params=req_params,
                    timeout=(10, 60),
                    allow_redirects=False,
                ) as resp:
                    status = resp.status_code
                    if status == 200:
                        return resp.json()
                    last_err = f"HTTP {status}"
                    if status != 429 and status < 500:
                        break
                    retry_after = resp.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, float(retry_after))
            except requests.RequestException as exc:
                last_err = type(exc).__name__
            if attempt < 5:
                time.sleep(delay)
        raise RuntimeError(f"OpenAlex {endpoint} failed ({last_err})") from None

    def resolve_institution_ids(
        self,
        roster: Iterable[PharmaCompany],
    ) -> tuple[list[str], dict[str, str]]:
        roster_list = list(roster)
        id_to_brand = default_id_to_brand(roster_list)
        root_ids: list[str] = []
        seen_roots: set[str] = set()
        for company in roster_list:
            for iid in company.openalex_lineage_ids:
                if iid not in seen_roots:
                    seen_roots.add(iid)
                    root_ids.append(iid)

        for company in roster_list:
            company_roots = set(company.openalex_lineage_ids)
            for term in company.search_terms:
                try:
                    page = self.get(
                        "institutions",
                        {
                            "search": term,
                            "filter": "type:company",
                            "per-page": 10,
                            "select": OPENALEX_INST_SELECT,
                        },
                    )
                except RuntimeError:
                    continue
                for inst in page.get("results") or ():
                    if is_excluded_institution(inst):
                        continue
                    iid = short_openalex_id(inst.get("id"))
                    if not iid or not re.fullmatch(r"I\d+", iid):
                        continue
                    name = inst.get("display_name") or ""
                    if not any(rx.search(name) for rx in company.name_patterns):
                        continue
                    lineage = {short_openalex_id(x) for x in (inst.get("lineage") or ())}
                    id_to_brand[iid] = company.brand
                    if not (lineage & company_roots) and iid not in seen_roots:
                        seen_roots.add(iid)
                        root_ids.append(iid)
        return root_ids, id_to_brand


def _state_path(cache_file: Path) -> Path:
    return cache_file.with_suffix(cache_file.suffix + ".state.json")


def _query_signature(
    *,
    lineage_ids: list[str],
    min_year: int,
    max_year: int,
    us_only: bool,
    include_non_pmc_springer: bool,
    sort: str,
) -> str:
    payload = {
        "lineage_ids": sorted(lineage_ids),
        "min_year": min_year,
        "max_year": max_year,
        "us_only": us_only,
        "include_non_pmc_springer": include_non_pmc_springer,
        "sort": sort,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_query_specs(
    lineage_ids: list[str],
    *,
    min_year: int,
    max_year: int,
    us_only: bool,
    include_non_pmc_springer: bool,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    year_filter = f"publication_year:{min_year}-{max_year}"
    us_clause = ",authorships.countries:US" if us_only else ""
    for idx, group in enumerate(chunks(lineage_ids, LINEAGE_CHUNK_SIZE)):
        inst_clause = "authorships.institutions.lineage:" + "|".join(group)
        specs.append(
            {
                "name": f"pmc_oa_chunk_{idx}",
                "filter": f"{inst_clause},is_oa:true,type:article,has_pmcid:true,{year_filter}{us_clause}",
                "allow_non_pmc_springer": False,
            }
        )
        if include_non_pmc_springer:
            issn_clause = "primary_location.source.issn:" + "|".join(SPRINGER_NATURE_ISSNS)
            specs.append(
                {
                    "name": f"springer_chunk_{idx}",
                    "filter": f"{inst_clause},type:article,has_pmcid:false,{issn_clause},{year_filter}{us_clause}",
                    "allow_non_pmc_springer": True,
                }
            )
    return specs


def fetch_and_classify_works(
    client: OpenAlexClient,
    *,
    roster: list[PharmaCompany],
    min_year: int,
    max_year: int,
    limit: int,
    us_only: bool,
    include_non_pmc_springer: bool,
    sort: str,
    cache_file: Path,
    refresh_cache: bool,
    skip_resolve_institutions: bool,
    seeded_at: str,
) -> tuple[list[SeedCandidate], dict[str, Any]]:
    state_file = _state_path(cache_file)
    state: dict[str, Any] = {}
    if not refresh_cache and state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = {}

    if (
        not refresh_cache
        and state.get("lineage_ids")
        and state.get("id_to_brand")
        and state.get("brands") == sorted(c.brand for c in roster)
    ):
        lineage_ids = list(state["lineage_ids"])
        id_to_brand = dict(state["id_to_brand"])
    elif skip_resolve_institutions:
        id_to_brand = default_id_to_brand(roster)
        lineage_ids = list(
            dict.fromkeys(iid for c in roster for iid in c.openalex_lineage_ids)
        )
    else:
        lineage_ids, id_to_brand = client.resolve_institution_ids(roster)

    sig = _query_signature(
        lineage_ids=lineage_ids,
        min_year=min_year,
        max_year=max_year,
        us_only=us_only,
        include_non_pmc_springer=include_non_pmc_springer,
        sort=sort,
    )
    specs = build_query_specs(
        lineage_ids,
        min_year=min_year,
        max_year=max_year,
        us_only=us_only,
        include_non_pmc_springer=include_non_pmc_springer,
    )

    candidates: dict[str, SeedCandidate] = {}
    cached_loaded = 0
    resuming = (
        not refresh_cache
        and cache_file.is_file()
        and state.get("signature") == sig
    )

    if resuming:
        with cache_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                work = json.loads(line)
                cached_loaded += 1
                cand = work_to_candidate(
                    work,
                    seeded_at=seeded_at,
                    allow_non_pmc_springer=include_non_pmc_springer,
                    us_only=us_only,
                    id_to_brand=id_to_brand,
                    roster=roster,
                )
                if cand:
                    prev = candidates.get(cand.pmcid)
                    candidates[cand.pmcid] = merge_candidates(prev, cand) if prev else cand
        spec_index = int(state.get("spec_index", 0))
        cursor = state.get("cursor", "*")
        completed = bool(state.get("completed", False))
        meta_counts = dict(state.get("meta_counts") or {})
    else:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("", encoding="utf-8")
        spec_index = 0
        cursor = "*"
        completed = False
        meta_counts = {}

    def save_state() -> None:
        payload = {
            "signature": sig,
            "brands": sorted(c.brand for c in roster),
            "lineage_ids": lineage_ids,
            "id_to_brand": id_to_brand,
            "spec_index": spec_index,
            "cursor": cursor,
            "completed": completed,
            "meta_counts": meta_counts,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with atomic_write(state_file) as out:
            json.dump(payload, out, indent=2)

    fetched_now = 0
    pages_fetched = 0
    if not completed and (limit <= 0 or len(candidates) < limit):
        with cache_file.open("a", encoding="utf-8") as cache_out:
            while spec_index < len(specs):
                spec = specs[spec_index]
                while cursor:
                    if limit > 0 and len(candidates) >= limit:
                        save_state()
                        break
                    page = client.get(
                        "works",
                        {
                            "filter": spec["filter"],
                            "sort": sort,
                            "per-page": 200,
                            "cursor": cursor,
                            "select": OPENALEX_WORK_SELECT,
                        },
                    )
                    pages_fetched += 1
                    meta = page.get("meta") or {}
                    if cursor == "*":
                        meta_counts[spec["name"]] = int(meta.get("count") or 0)
                    results = page.get("results") or []
                    if not results:
                        cursor = None
                        break
                    for work in results:
                        slim = slim_work_for_cache(work)
                        cache_out.write(json.dumps(slim, ensure_ascii=False) + "\n")
                        fetched_now += 1
                        cand = work_to_candidate(
                            slim,
                            seeded_at=seeded_at,
                            allow_non_pmc_springer=spec["allow_non_pmc_springer"],
                            us_only=us_only,
                            id_to_brand=id_to_brand,
                            roster=roster,
                        )
                        if cand:
                            prev = candidates.get(cand.pmcid)
                            candidates[cand.pmcid] = (
                                merge_candidates(prev, cand) if prev else cand
                            )
                    cache_out.flush()
                    nxt = meta.get("next_cursor")
                    if not nxt or nxt == cursor:
                        cursor = None
                    else:
                        cursor = nxt
                    save_state()
                    if limit > 0 and len(candidates) >= limit:
                        break
                if limit > 0 and len(candidates) >= limit:
                    break
                spec_index += 1
                cursor = "*"
                if spec_index >= len(specs):
                    completed = True
                save_state()

    ranked = sorted(
        candidates.values(),
        key=lambda c: (-c.priority_score, -c.citations, c.pmcid),
    )
    if limit > 0:
        ranked = ranked[:limit]

    stats = {
        "lineage_ids_count": len(lineage_ids),
        "meta_counts": meta_counts,
        "cached_works_loaded": cached_loaded,
        "works_fetched_now": fetched_now,
        "pages_fetched": pages_fetched,
        "completed": completed,
        "requests": client.stats["requests"],
        "retries": client.stats["retries"],
    }
    return ranked, stats


UPSERT_SQL = """
INSERT INTO grade_s_candidates AS g (
    pmcid, pmid, doi, title, journal, year, citations,
    corpus_source, source_urls, has_source_data,
    predicted_grade, priority_score, impact_signals, scan_status
)
SELECT
    pmcid, pmid, doi, title, journal, year, citations,
    corpus_source, source_urls, has_source_data,
    predicted_grade, priority_score, impact_signals, 'pending'
FROM jsonb_to_recordset(%s) AS incoming(
    pmcid text,
    pmid text,
    doi text,
    title text,
    journal text,
    year int,
    citations int,
    corpus_source text,
    source_urls jsonb,
    has_source_data boolean,
    predicted_grade text,
    priority_score float8,
    impact_signals jsonb
)
ON CONFLICT (pmcid) DO UPDATE SET
    pmid = COALESCE(NULLIF(TRIM(g.pmid), ''), EXCLUDED.pmid),
    doi = COALESCE(NULLIF(TRIM(g.doi), ''), EXCLUDED.doi),
    title = COALESCE(NULLIF(TRIM(g.title), ''), EXCLUDED.title),
    journal = COALESCE(NULLIF(TRIM(g.journal), ''), EXCLUDED.journal),
    year = COALESCE(g.year, EXCLUDED.year),
    citations = GREATEST(COALESCE(g.citations, 0), COALESCE(EXCLUDED.citations, 0)),
    has_source_data = COALESCE(g.has_source_data, FALSE) OR COALESCE(EXCLUDED.has_source_data, FALSE),
    source_urls = CASE
        WHEN jsonb_typeof(g.source_urls) = 'object' AND jsonb_typeof(EXCLUDED.source_urls) = 'object'
            THEN EXCLUDED.source_urls || g.source_urls
        WHEN g.source_urls IS NULL OR g.source_urls = '{}'::jsonb
            THEN EXCLUDED.source_urls
        ELSE g.source_urls
    END,
    predicted_grade = CASE
        WHEN g.predicted_grade = 'S' OR EXCLUDED.predicted_grade = 'S' THEN 'S'
        WHEN g.predicted_grade = 'A' OR EXCLUDED.predicted_grade = 'A' THEN 'A'
        ELSE COALESCE(NULLIF(TRIM(g.predicted_grade), ''), EXCLUDED.predicted_grade)
    END,
    priority_score = GREATEST(COALESCE(g.priority_score, 0), EXCLUDED.priority_score),
    impact_signals = COALESCE(g.impact_signals, '{}'::jsonb) || EXCLUDED.impact_signals,
    updated_at = NOW()
RETURNING pmcid, scan_status, (xmax = 0) AS inserted
"""


def upsert_candidates(
    conn,
    candidates: list[SeedCandidate],
    *,
    batch_size: int = 500,
) -> dict[str, Any]:
    deduped: dict[str, SeedCandidate] = {}
    for cand in candidates:
        prev = deduped.get(cand.pmcid)
        deduped[cand.pmcid] = merge_candidates(prev, cand) if prev else cand

    records = [c.to_db_record() for c in deduped.values()]
    inserted = 0
    updated = 0
    status_counts: Counter[str] = Counter()

    for batch in chunks(records, batch_size):
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADVISORY_LOCK_ID,))
            rows = conn.execute(UPSERT_SQL, (Jsonb(batch),)).fetchall()
            if len(rows) != len(batch):
                raise RuntimeError(
                    f"Incomplete upsert batch: expected {len(batch)}, got {len(rows)}"
                )
            for row in rows:
                if row["inserted"]:
                    inserted += 1
                else:
                    updated += 1
                status_counts[row["scan_status"]] += 1

    return {
        "total": len(records),
        "inserted": inserted,
        "updated": updated,
        "by_scan_status": dict(status_counts),
    }


def verify_upserts(candidates: list[SeedCandidate]) -> None:
    if not candidates:
        return
    by_id = {c.pmcid: c for c in candidates}
    ids = list(by_id.keys())
    with audit_db.connect() as conn:
        conn.read_only = True
        found: dict[str, dict[str, Any]] = {}
        for batch in chunks(ids, 1000):
            rows = conn.execute(
                """
                SELECT pmcid, priority_score, impact_signals->'big_pharma' AS big_pharma
                FROM grade_s_candidates
                WHERE pmcid = ANY(%s)
                """,
                (batch,),
            ).fetchall()
            for r in rows:
                found[r["pmcid"]] = dict(r)
        for pmcid, cand in by_id.items():
            row = found.get(pmcid)
            if not row:
                raise RuntimeError(f"Post-commit readback missing {pmcid}")
            if float(row["priority_score"]) < cand.priority_score:
                raise RuntimeError(
                    f"Readback priority_score too low for {pmcid}: "
                    f"{row['priority_score']} < {cand.priority_score}"
                )
            bp = row.get("big_pharma") or {}
            if bp.get("cohort") != "top25_big_pharma":
                raise RuntimeError(f"Readback missing big_pharma signal for {pmcid}")


def select_roster(brands_arg: str | None) -> tuple[PharmaCompany, ...]:
    if not brands_arg:
        return PHARMA_ROSTER
    tokens = [tok.strip().lower() for tok in brands_arg.split(",") if tok.strip()]
    selected: list[PharmaCompany] = []
    unknown: list[str] = []
    for tok in tokens:
        company = BRAND_BY_LOWER.get(tok)
        if not company:
            unknown.append(tok)
        elif company not in selected:
            selected.append(company)
    if unknown:
        valid = ", ".join(c.brand for c in PHARMA_ROSTER)
        raise ValueError(f"Unknown --brands value(s): {', '.join(unknown)}. Valid: {valid}")
    return tuple(selected)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Seed Top-25 Big Pharma Open Access / PMC papers into grade_s_candidates."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Write candidates to PostgreSQL.")
    mode.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Fetch, classify, and score without writing to PostgreSQL (default).",
    )
    ap.set_defaults(apply=False)
    ap.add_argument("--min-year", type=int, default=2015, help="Minimum publication year (default: 2015).")
    ap.add_argument("--max-year", type=int, default=2026, help="Maximum publication year (default: 2026).")
    ap.add_argument("--limit", type=int, default=0, help="Maximum candidates to process (0 = all).")
    ap.add_argument("--us-only", action="store_true", help="Restrict to US-affiliated papers only.")
    ap.add_argument(
        "--include-non-pmc-springer",
        action="store_true",
        help="Also fetch non-PMC Nature Portfolio articles (corpus_source='springer_nature').",
    )
    ap.add_argument(
        "--brands",
        type=str,
        default=None,
        help="Optional comma-separated subset of Top-25 brand names.",
    )
    ap.add_argument(
        "--sort",
        type=str,
        default="cited_by_count:desc",
        help="OpenAlex sort order (default: cited_by_count:desc).",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="PostgreSQL upsert batch size (default: 500).",
    )
    ap.add_argument(
        "--cache-file",
        type=Path,
        default=DEFAULT_CACHE_FILE,
        help=f"Resumable local JSONL cache file (default: {DEFAULT_CACHE_FILE}).",
    )
    ap.add_argument("--refresh-cache", action="store_true", help="Ignore existing cache and re-fetch.")
    ap.add_argument(
        "--skip-resolve-institutions",
        action="store_true",
        help="Use built-in verified OpenAlex lineage IDs without querying /institutions.",
    )
    args = ap.parse_args(argv)
    if args.min_year < 1900 or args.max_year < args.min_year or args.max_year > 2030:
        ap.error("Expected valid ascending --min-year and --max-year")
    if args.limit < 0:
        ap.error("--limit must be nonnegative")
    if not (1 <= args.batch_size <= 2000):
        ap.error("--batch-size must be between 1 and 2000")
    return args


def print_summary(
    candidates: list[SeedCandidate],
    fetch_stats: dict[str, Any],
    *,
    applied: bool,
    db_stats: dict[str, Any] | None,
    elapsed: float,
) -> None:
    mode_label = "APPLIED" if applied else "DRY RUN"
    brand_counts: Counter[str] = Counter()
    lead_brand_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    grade_counts: Counter[str] = Counter()
    pharma_led_n = 0
    us_n = 0
    sd_n = 0
    flagship_n = 0

    for c in candidates:
        for b in c.brands:
            brand_counts[b] += 1
        for b in c.lead_brands:
            lead_brand_counts[b] += 1
        source_counts[c.corpus_source] += 1
        grade_counts[c.predicted_grade] += 1
        pharma_led_n += int(c.is_pharma_led)
        us_n += int(c.is_us)
        sd_n += int(c.has_source_data)
        flagship_n += int(c.is_flagship)

    scores = [c.priority_score for c in candidates]
    score_range = (
        f"min={min(scores):.2f} median={sorted(scores)[len(scores)//2]:.2f} max={max(scores):.2f}"
        if scores
        else "n/a"
    )

    print(f"=== Big Pharma Corpus Seeder ({mode_label}) ===")
    print(
        f"candidates={len(candidates):,} pharma_led={pharma_led_n:,} us={us_n:,} "
        f"source_data={sd_n:,} flagship={flagship_n:,}"
    )
    print(
        f"corpus_source={dict(source_counts)} grades={dict(grade_counts)} "
        f"priority_score({score_range})"
    )
    print(
        f"openalex: lineage_ids={fetch_stats['lineage_ids_count']} "
        f"meta_counts={fetch_stats['meta_counts']} "
        f"cached_loaded={fetch_stats['cached_works_loaded']:,} "
        f"fetched_now={fetch_stats['works_fetched_now']:,} "
        f"requests={fetch_stats['requests']} retries={fetch_stats['retries']} "
        f"completed={fetch_stats['completed']}"
    )
    if db_stats:
        print(
            f"db_upsert: total={db_stats['total']:,} inserted={db_stats['inserted']:,} "
            f"updated={db_stats['updated']:,} by_scan_status={db_stats['by_scan_status']}"
        )
    print("Top brands (all / pharma-led):")
    for brand, count in brand_counts.most_common(15):
        print(f"  {brand:22s} {count:6,d}  (led: {lead_brand_counts[brand]:,d})")
    print("Top 15 candidates by priority_score:")
    for c in candidates[:15]:
        flags = "".join(
            [
                "L" if c.is_pharma_led else "-",
                "S" if c.has_source_data else "-",
                "U" if c.is_us else "-",
                "F" if c.is_flagship else "-",
            ]
        )
        brands_str = ",".join(c.brands[:3]) + ("+" if len(c.brands) > 3 else "")
        print(
            f"  {c.priority_score:8.2f} [{flags}] {c.predicted_grade} "
            f"{c.pmcid:12s} ({c.year or '----'}) cites={c.citations:6,d} "
            f"[{brands_str}] {c.journal[:28]} :: {c.title[:60]}"
        )
    print(f"elapsed={elapsed:.2f}s")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    roster = select_roster(args.brands)
    seeded_at = datetime.now(timezone.utc).date().isoformat()
    t0 = time.monotonic()

    client = OpenAlexClient()
    try:
        candidates, fetch_stats = fetch_and_classify_works(
            client,
            roster=roster,
            min_year=args.min_year,
            max_year=args.max_year,
            limit=args.limit,
            us_only=args.us_only,
            include_non_pmc_springer=args.include_non_pmc_springer,
            sort=args.sort,
            cache_file=args.cache_file,
            refresh_cache=args.refresh_cache,
            skip_resolve_institutions=args.skip_resolve_institutions,
            seeded_at=seeded_at,
        )
    finally:
        client.close()

    db_stats = None
    if args.apply and candidates:
        with audit_db.connect() as conn:
            db_stats = upsert_candidates(conn, candidates, batch_size=args.batch_size)
        verify_upserts(candidates)

    print_summary(
        candidates,
        fetch_stats,
        applied=args.apply,
        db_stats=db_stats,
        elapsed=time.monotonic() - t0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
