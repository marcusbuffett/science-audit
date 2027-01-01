#!/usr/bin/env python3
"""Automated FCA Case Intelligence & Lab-Pattern Pipeline.

Strictly READ-ONLY against PostgreSQL. All live confidential caches, exclusion
lists, deep-screen artifacts, and leaderboards are written strictly to the
gitignored data directory (default: data_tmp/fca_pipeline).

Subcommands:
  run          Execute Stages 1-4 (vault ingestion, OpenAlex disambiguation,
               NIH RePORTER RPPR/damages math, scienter/bar/exclusion tagging,
               optional --deep-scan-top N, and leaderboard report generation).
  deep-screen  Run Stage 4 automated deep pattern hunt on top clean available
               private-institution whales using blood_scanner.
  report       Regenerate leaderboard.md and leaderboard.json from cached data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data_tmp" / "fca_pipeline"
DEFAULT_BLOOD_BIN = REPO_ROOT / "blood_scanner" / "blood_scanner"
DEFAULT_DEEP_SCAN_TMP = Path("/tmp/fca_pattern_scan")

OPENALEX_API = "https://api.openalex.org"
REPORTER_PUBS_API = "https://api.reporter.nih.gov/v2/publications/search"
REPORTER_PROJECTS_API = "https://api.reporter.nih.gov/v2/projects/search"
EPMC_SEARCH_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PUBPEER_API = "https://pubpeer.com/v3/publications?devkey=PubMedChrome"
CROSSREF_API = "https://api.crossref.org/works/"
PUBPEER_CONTROL_DOI = "10.1038/s41419-019-1320-z"

UMBRELLA_CAP_ANNUAL_USD = 5_000_000
SOL_CUTOFF_DATE = "2021-01-01"
FISCAL_YEARS = list(range(2018, 2028))

LOG = logging.getLogger("fca_case_pipeline")

# ---------------------------------------------------------------------------
# Entity classification patterns (generic U.S. institutional taxonomy)
# ---------------------------------------------------------------------------

FEDERAL_PATTERNS = (
    r"\bnational institutes? of health\b",
    r"\bnih\b",
    r"\bnational cancer institute\b",
    r"\bnational institute of ",
    r"\bnational institute on ",
    r"\bnational Institute for ",
    r"\bnational heart, lung",
    r"\bnational human genome research institute\b",
    r"\bnational eye institute\b",
    r"\bnational library of medicine\b",
    r"\bcenters? for disease control\b",
    r"\bfood and drug administration\b",
    r"\bveterans affairs\b",
    r"\bveterans?\s+health\b",
    r"\bva\s+[a-z\s-]{0,30}medical center\b",
    r"\bva\s+[a-z\s-]{0,30}health\s*care\b",
    r"\bva\s+puget sound\b",
    r"\bva\s+boston\b",
    r"\bva\s+san diego\b",
    r"\bva\s+greater los angeles\b",
    r"\bva\s+palo alto\b",
    r"\bdepartment of defense\b",
    r"\bu\.s\. department of\b",
    r"\bunited states department of\b",
    r"\bu\.s\. army\b",
    r"\bu\.s\. navy\b",
    r"\bu\.s\. air force\b",
    r"\bwalter reed\b",
    r"\buniformed services university\b",
    r"\bnaval medical\b",
    r"\bnaval research laboratory\b",
    r"\bair force research laboratory\b",
    r"\barmy research laboratory\b",
    r"\bnasa\b",
    r"\bnational aeronautics and space\b",
    r"\benvironmental protection agency\b",
    r"\bnational institute of standards\b",
    r"\bnational oceanic and atmospheric\b",
    r"\busda\b",
    r"\bagricultural research service\b",
    r"\bforest service\b",
    r"\bgeological survey\b",
    r"\blawrence berkeley national laboratory\b",
    r"\blawrence livermore national laboratory\b",
    r"\bargonne national laboratory\b",
    r"\boak ridge national laboratory\b",
    r"\blos alamos national laboratory\b",
    r"\bsandia national laboratories\b",
    r"\bbrookhaven national laboratory\b",
    r"\bpacific northwest national laboratory\b",
    r"\bfermi national accelerator\b",
    r"\bslac national accelerator\b",
    r"\bnational renewable energy laboratory\b",
    r"\bfrederick national laboratory\b",
    r"\bidaho national laboratory\b",
    r"\bames national laboratory\b",
    r"\bthomas jefferson national accelerator\b",
    r"\bnational science foundation\b",
)

# Private 501(c)(3) universities & medical schools checked BEFORE generic
# "University of <X>" public-state heuristics.
PRIVATE_UNIVERSITY_PATTERNS = (
    r"\bharvard\b",
    r"\bmassachusetts institute of technology\b",
    r"\bstanford university\b",
    r"\bstanford medicine\b",
    r"\byale university\b",
    r"\byale school of medicine\b",
    r"\bcolumbia university\b",
    r"\bcornell university\b",
    r"\bweill cornell\b",
    r"\buniversity of pennsylvania\b",
    r"\bperelman school of medicine\b",
    r"\bpenn medicine\b",
    r"\bjohns hopkins\b",
    r"\bduke university\b",
    r"\bduke-nus\b",
    r"\bwashington university in st\.?\s*louis\b",
    r"\bwashington university school of medicine\b",
    r"\bnorthwestern university\b",
    r"\buniversity of chicago\b",
    r"\bvanderbilt university\b",
    r"\bemory university\b",
    r"\bnew york university\b",
    r"\bnyu langone\b",
    r"\bnyu grossman\b",
    r"\buniversity of southern california\b",
    r"\bkeck school of medicine\b",
    r"\bcalifornia institute of technology\b",
    r"\bcaltech\b",
    r"\bprinceton university\b",
    r"\bbrown university\b",
    r"\bdartmouth college\b",
    r"\bgeisel school of medicine\b",
    r"\brice university\b",
    r"\btufts university\b",
    r"\bgeorgetown university\b",
    r"\bgeorge washington university\b",
    r"\bcase western reserve\b",
    r"\buniversity of rochester\b",
    r"\buniversity of miami\b",
    r"\buniversity of notre dame\b",
    r"\bbaylor college of medicine\b",
    r"\bbaylor university\b",
    r"\byeshiva university\b",
    r"\balbert einstein college of medicine\b",
    r"\bicahn school of medicine\b",
    r"\bmount sinai\b",
    r"\bthomas jefferson university\b",
    r"\bdrexel university\b",
    r"\btulane university\b",
    r"\bboston university\b",
    r"\bbrandeis university\b",
    r"\bnortheastern university\b",
    r"\bcarnegie mellon\b",
    r"\blehigh university\b",
    r"\bsyracuse university\b",
    r"\bwake forest\b",
    r"\brush university\b",
    r"\bloyola university\b",
    r"\bcreighton university\b",
    r"\bsaint louis university\b",
    r"\bloma linda university\b",
    r"\brosalind franklin university\b",
    r"\balbany medical college\b",
    r"\bnew york medical college\b",
    r"\bmedical college of wisconsin\b",
    r"\bmorehouse school of medicine\b",
    r"\bmeharry medical college\b",
    r"\bhofstra university\b",
    r"\bzucker school of medicine\b",
    r"\brockefeller university\b",
    r"\buniversity of denver\b",
    r"\buniversity of dayton\b",
    r"\buniversity of tulsa\b",
    r"\buniversity of san diego\b",
    r"\buniversity of san francisco\b",
    r"\bsanta clara university\b",
    r"\bsouthern methodist university\b",
    r"\btexas christian university\b",
    r"\bmarquette university\b",
    r"\bvillanova university\b",
    r"\bfordham university\b",
    r"\bclark university\b",
    r"\bworcester polytechnic\b",
    r"\brensselaer polytechnic\b",
    r"\bstevens institute of technology\b",
    r"\billinois institute of technology\b",
    r"\bhoward university\b",
    r"\bamerican university\b",
    r"\bchapman university\b",
    r"\bnova southeastern university\b",
    r"\bduquesne university\b",
    r"\bseton hall university\b",
    r"\bpace university\b",
    r"\badelphi university\b",
    r"\bpepperdine university\b",
    r"\bbrigham young university\b",
    r"\bwellesley college\b",
    r"\bsmith college\b",
    r"\bamherst college\b",
    r"\bwilliams college\b",
    r"\bswarthmore college\b",
    r"\bpomona college\b",
    r"\bharvey mudd\b",
    r"\boberlin college\b",
    r"\bmacalester college\b",
    r"\bcarleton college\b",
    r"\bvassar college\b",
    r"\bbarnard college\b",
    r"\bscripps research\b",
    r"\bkeck graduate institute\b",
    r"\bclaremont graduate\b",
    r"\bmerc[ey]y?hurst\b",
    r"\bdes moines university\b",
    r"\bwestern university of health sciences\b",
    r"\bmidwestern university\b",
    r"\btouro university\b",
    r"\bphiladelphia college of osteopathic\b",
    r"\batsu\b|\ba\.?\s*t\.?\s*still university\b",
    r"\buniversity of the pacific\b",
    r"\buniversity of health sciences and pharmacy\b",
)

PRIVATE_INSTITUTE_OR_HOSPITAL_PATTERNS = (
    r"\bscripps research\b",
    r"\bsalk institute\b",
    r"\bbroad institute\b",
    r"\bwhitehead institute\b",
    r"\bcold spring harbor\b",
    r"\bmemorial sloan kettering\b",
    r"\bsloan kettering\b",
    r"\bdana-farber\b",
    r"\bdana farber\b",
    r"\bmassachusetts general hospital\b",
    r"\bmass general brigham\b",
    r"\bbrigham and women'?s\b",
    r"\bbeth israel deaconess\b",
    r"\bboston children'?s hospital\b",
    r"\bchildren'?s hospital of philadelphia\b",
    r"\bst\.?\s*jude children'?s\b",
    r"\bfred hutch",
    r"\bcedars-sinai\b",
    r"\bcedars sinai\b",
    r"\bmontefiore\b",
    r"\bcity of hope\b",
    r"\bsanford burnham\b",
    r"\bla jolla institute\b",
    r"\bstowers institute\b",
    r"\bjackson laboratory\b",
    r"\bgladstone institutes?\b",
    r"\ballen institute\b",
    r"\bcleveland clinic\b",
    r"\bmayo clinic\b",
    r"\bcincinnati children'?s\b",
    r"\bnationwide children'?s\b",
    r"\bseattle children'?s\b",
    r"\btexas children'?s\b",
    r"\bchildren'?s national\b",
    r"\bluri[ea] children'?s\b",
    r"\brady children'?s\b",
    r"\bnemours\b",
    r"\bhouston methodist\b",
    r"\bhenry ford health\b",
    r"\bgeisinger\b",
    r"\bintermountain health",
    r"\bkaiser permanente\b",
    r"\bsutter health\b",
    r"\bnorthwell health\b",
    r"\bfeinstein institutes?\b",
    r"\bfox chase cancer\b",
    r"\bwistar institute\b",
    r"\bvan andel\b",
    r"\bhudsonalpha\b",
    r"\bj\.?\s*craig venter\b",
    r"\bbuck institute\b",
    r"\boklahoma medical research foundation\b",
    r"\btrudeau institute\b",
    r"\bmdi biological\b",
    r"\bmarine biological laboratory\b",
    r"\bwoods hole oceanographic\b",
    r"\bboyce thompson\b",
    r"\bdonald danforth\b",
    r"\brti international\b",
    r"\bsri international\b",
    r"\bbattelle\b",
    r"\bsouthwest research institute\b",
    r"\btexas biomedical research\b",
    r"\blovelace biomedical\b",
    r"\bbloodworks northwest\b",
    r"\bversiti\b",
    r"\bnew york blood center\b",
    r"\bschepens eye\b",
    r"\bjoslin diabetes\b",
    r"\bforsyth institute\b",
    r"\bragon institute\b",
    r"\bwyss institute\b",
    r"\bchan zuckerberg\b",
    r"\barc institute\b",
    r"\bcarnegie institution for science\b",
    r"\bcarnegie science\b",
    r"\bmac[ao]rthur\b",
    r"\bmonell chemical\b",
    r"\bmorgridge institute\b",
    r"\bsanford research\b",
    r"\bbaylor scott & white\b",
    r"\bbaylor research institute\b",
    r"\bbenaroya research\b",
    r"\bseattle biomedical\b",
    r"\binstitute for systems biology\b",
    r"\bkessler foundation\b",
    r"\bkennedy krieger\b",
    r"\bhospital for special surgery\b",
    r"\bnew york genome center\b",
    r"\bludwig institute\b",
    r"\btranslational genomics research institute\b",
    r"\btgen\b",
    r"\bbarrow neurological\b",
    r"\bbanner health\b|\bbanner alzheimer\b|\bbanner sun health\b",
    r"\bscripps clinic\b|\bscripps health\b",
    r"\bprovidence health\b|\bprovidence saint john\b",
    r"\bswedish medical center\b",
    r"\bmethodist hospital\b",
    r"\bsaint luke'?s\b",
    r"\bmount sinai health\b",
    r"\bnyu winthrop\b",
    r"\blenox hill hospital\b",
    r"\bhartford healthcare\b",
    r"\bmassachusetts eye and ear\b",
    r"\bmclean hospital\b",
    r"\bspaulding rehabilitation\b",
    r"\bchildren'?s hospital los angeles\b",
    r"\bchildren'?s hospital colorado\b",
    r"\bchildren'?s mercy\b",
    r"\bchildren'?s health\b",
    r"\bnemours children\b",
    r"\bphoenix children'?s\b",
    r"\bstanford children'?s\b",
    r"\blucile packard\b",
    r"\bann & robert h\.?\s*lurie\b",
    r"\bduke clinical research institute\b",
    r"\bharvard pilgrim\b",
    r"\bframingham heart\b",
    r"\bmassachusetts biomedical\b",
    r"\bhoward hughes medical institute\b",
)

PUBLIC_STATE_PATTERNS = (
    r"\buniversity of california\b",
    r"\bucla\b|\bucsf\b|\bucsd\b|\buc davis\b|\buc irvine\b|\buc berkeley\b",
    r"\bcalifornia state university\b",
    r"\bsan diego state\b|\bsan francisco state\b|\bsan jose state\b",
    r"\buniversity of michigan\b|\bmichigan state university\b|\bwayne state\b",
    r"\buniversity of texas\b|\but southwestern\b|\bmd anderson\b|\buthealth\b|\butmb\b",
    r"\btexas a&m\b|\btexas tech\b|\buniversity of houston\b|\buniversity of north texas\b",
    r"\btexas state university\b",
    r"\buniversity of washington\b|\bwashington state university\b",
    r"\buniversity of north carolina\b|\bnorth carolina state\b|\beast carolina\b",
    r"\buniversity of wisconsin\b|\buw-madison\b",
    r"\buniversity of florida\b|\bflorida state\b|\buniversity of south florida\b",
    r"\buniversity of central florida\b|\bflorida atlantic\b|\bflorida international\b",
    r"\bmof?fitt cancer center\b",
    r"\bohio state university\b|\buniversity of cincinnati\b|\buniversity of toledo\b",
    r"\bwright state\b|\bkent state\b|\bmiami university\b|\buniversity of akron\b|\bohio university\b",
    r"\bpennsylvania state\b|\bpenn state\b|\buniversity of pittsburgh\b|\btemple university\b",
    r"\buniversity of minnesota\b",
    r"\buniversity of colorado\b|\bcolorado state\b|\bcu anschutz\b",
    r"\buniversity of virginia\b|\bvirginia tech\b|\bvirginia polytechnic\b",
    r"\bvirginia commonwealth\b|\bgeorge mason\b|\bold dominion\b|\bwilliam & mary\b|\bjames madison\b",
    r"\brutgers\b|\browan university\b|\bnew jersey institute of technology\b|\bmontclair state\b",
    r"\bstate university of new york\b|\bsuny\b|\bstony brook\b|\buniversity at buffalo\b",
    r"\bbinghamton university\b|\buniversity at albany\b|\bupstate medical\b|\bdownstate health\b",
    r"\broswell park\b",
    r"\bcity university of new york\b|\bcuny\b|\bhunter college\b|\bqueens college\b|\bbaruch college\b",
    r"\bgeorgia institute of technology\b|\bgeorgia tech\b|\buniversity of georgia\b",
    r"\bgeorgia state\b|\baugusta university\b|\bmedical college of georgia\b",
    r"\buniversity of massachusetts\b|\bumass\b",
    r"\buniversity of maryland\b",
    r"\buniversity of illinois\b|\bnorthern illinois\b|\bsouthern illinois\b|\billinois state\b",
    r"\bindiana university\b|\bpurdue university\b|\bball state\b",
    r"\buniversity of iowa\b|\biowa state\b",
    r"\buniversity of arizona\b|\barizona state\b|\bnorthern arizona\b",
    r"\buniversity of utah\b|\butah state\b",
    r"\boregon health\b|\bohsu\b|\buniversity of oregon\b|\boregon state\b",
    r"\buniversity of kentucky\b|\buniversity of louisville\b",
    r"\buniversity of alabama\b|\bauburn university\b|\buniversity of south alabama\b",
    r"\buniversity of south carolina\b|\bclemson\b|\bmedical university of south carolina\b",
    r"\buniversity of tennessee\b|\buniversity of memphis\b|\beast tennessee state\b",
    r"\buniversity of kansas\b|\bkansas state\b|\bwichita state\b",
    r"\buniversity of missouri\b|\bmissouri university of science\b",
    r"\buniversity of nebraska\b",
    r"\buniversity of oklahoma\b|\boklahoma state\b",
    r"\buniversity of new mexico\b|\bnew mexico state\b",
    r"\buniversity of connecticut\b|\buconn\b",
    r"\buniversity of vermont\b",
    r"\buniversity of maine\b",
    r"\buniversity of new hampshire\b",
    r"\buniversity of rhode island\b",
    r"\buniversity of delaware\b",
    r"\blouisiana state\b|\blsu\b|\bpennington biomedical\b|\buniversity of louisiana\b",
    r"\buniversity of mississippi\b|\bmississippi state\b|\buniversity of southern mississippi\b",
    r"\buniversity of arkansas\b",
    r"\buniversity of hawai",
    r"\buniversity of alaska\b",
    r"\buniversity of nevada\b",
    r"\buniversity of wyoming\b",
    r"\buniversity of idaho\b|\bboise state\b",
    r"\buniversity of montana\b|\bmontana state\b",
    r"\bnorth dakota state\b|\buniversity of north dakota\b",
    r"\bsouth dakota state\b|\buniversity of south dakota\b",
    r"\bwest virginia university\b|\bmarshall university\b",
    r"\bcollege of charleston\b",
    r"\bpublic health\b",
    r"\bcounty health\b|\bcounty hospital\b|\bhealth and hospitals\b",
)

US_STATES_RX = re.compile(
    r"\b(?:alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|"
    r"florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|"
    r"maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|montana|"
    r"nebraska|nevada|new hampshire|new jersey|new mexico|new york|north carolina|"
    r"north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island|south carolina|"
    r"south dakota|tennessee|texas|utah|vermont|virginia|washington|west virginia|"
    r"wisconsin|wyoming)\b",
    re.IGNORECASE,
)

PRIVATE_COMPANY_SUFFIX_RX = re.compile(
    r"(?:\b(?:inc|llc|ltd|corp|corporation|therapeutics|pharmaceuticals|biosciences|"
    r"biotech|biotechnology|diagnostics|genomics|pharma|laboratories,?\s*inc)\b\.?)",
    re.IGNORECASE,
)

# Umbrella employer / funder institutions that should not shadow the PI's host institution
SHADOW_INSTITUTIONS = {
    "howard hughes medical institute",
    "national institutes of health",
}

FEDERAL_RE = re.compile("|".join(FEDERAL_PATTERNS), re.IGNORECASE)
PRIVATE_UNIV_RE = re.compile("|".join(PRIVATE_UNIVERSITY_PATTERNS), re.IGNORECASE)
PRIVATE_INST_RE = re.compile("|".join(PRIVATE_INSTITUTE_OR_HOSPITAL_PATTERNS), re.IGNORECASE)
PUBLIC_STATE_RE = re.compile("|".join(PUBLIC_STATE_PATTERNS), re.IGNORECASE)

# Mechanisms that are institutional cores / training / equipment (excluded from
# Tier 1/2 damages unless the flagged PI is literally a PI/Subproject PI on it)
INSTITUTIONAL_CORE_MECHANISMS = {
    "P30", "UL1", "TL1", "KL2", "T32", "T35", "T90", "S10", "P40",
    "G20", "C06", "F31", "F32", "F30", "F99", "R25", "R13", "U13",
    "K12", "D43", "R90", "RL9",
}

# Multi-project umbrella/consortium mechanisms capped at $5M/yr unless specific subproject
UMBRELLA_MECHANISMS = {
    "P01", "P30", "P41", "P50", "P51", "P60", "U19", "U24", "U54",
    "UM1", "UL1", "U42", "U2C", "UG1", "OT2", "N01",
}

SINGLE_LAB_MECHANISMS = {
    "R01", "R35", "R37", "R21", "R03", "R15", "R33", "R34", "R56",
    "R61", "R41", "R42", "R43", "R44", "RF1", "RM1", "DP1", "DP2",
    "DP5", "U01", "UG3", "UH3", "UH2", "K01", "K08", "K22", "K23",
    "K24", "K25", "K99", "R00", "SC1", "SC2", "SC3",
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "this", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "using", "used", "use", "can",
    "may", "will", "their", "these", "those", "such", "than", "then", "also",
    "between", "within", "through", "during", "after", "before", "under", "over",
    "both", "each", "more", "most", "other", "some", "many", "well", "while",
    "where", "when", "which", "who", "how", "what", "study", "studies", "results",
    "data", "analysis", "methods", "method", "background", "conclusions", "conclusion",
    "objective", "objectives", "purpose", "aim", "aims", "project", "research",
    "proposal", "proposed", "investigate", "determine", "understand", "identify",
    "characterize", "evaluate", "examine", "novel", "new", "role", "roles",
    "mechanism", "mechanisms", "function", "functions", "effect", "effects",
    "human", "mouse", "mice", "model", "models", "cell", "cells", "cellular",
    "gene", "genes", "protein", "proteins", "expression", "levels", "activity",
    "pathway", "pathways", "system", "systems", "patient", "patients", "clinical",
    "disease", "diseases", "treatment", "therapy", "therapeutic", "specific",
    "associated", "mediated", "induced", "dependent", "regulated", "regulation",
    "development", "response", "responses", "signaling", "signal", "control",
    "increased", "decreased", "reduced", "enhanced", "significant", "significantly",
    "demonstrate", "demonstrated", "show", "shown", "reveal", "revealed", "suggest",
    "potential", "important", "critical", "essential", "including", "based", "vivo",
    "vitro", "two", "three", "one", "first", "second", "year", "years", "grant",
    "abstract", "summary", "health", "public", "relevance", "narrative", "core",
}

HIGH_FP_RULES = {
    "vertical_splice",
    "sub_band_clone",
    "dots_clone",
    "facs_constellation",
    "raw_replicate_formula",
}

ZERO_TP_RULES = {
    "symmetric_triplicate_progression",
    "pdf_whitebox_occluded_text",
    "cross_modal_consort_table_closure",
    "pdf_clipped_xobject_overhang",
    "prism_duplicate_fit_stats",
    "offset_modes",
    "pdf_incremental_save_revision",
    "keyed_offset_pool",
    "formula_breakpoint_splice",
    "keyboard_step_runs",
    "vector_pdf_occluded_na_polygon_overlay",
    "bh_rank_inversion",
    "omics_cloned_expression_samples",
}


# ---------------------------------------------------------------------------
# Environment & Disk Cache Helpers
# ---------------------------------------------------------------------------

def load_env_file(env_file: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from .env.local without logging secrets."""
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.append(REPO_ROOT / ".env.local")
    # Support git worktrees whose main repo holds .env.local
    git_dir = REPO_ROOT / ".git"
    if git_dir.is_file():
        text = git_dir.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"gitdir:\s*(.+)", text)
        if m:
            gd = Path(m.group(1).strip())
            if not gd.is_absolute():
                gd = (REPO_ROOT / gd).resolve()
            # .../<main>/.git/worktrees/<name> -> <main>/.env.local
            if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                candidates.append(gd.parent.parent.parent / ".env.local")
    parsed: dict[str, str] = {}
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                parsed.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return parsed


def get_setting(name: str, env_file: Path | None = None) -> str | None:
    val = os.environ.get(name)
    if val:
        return val
    return load_env_file(env_file).get(name)


class JsonCache:
    """Atomic JSON file cache for resumable external API lookups."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {}
        self._dirty = False
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = loaded
            except (OSError, json.JSONDecodeError):
                LOG.warning("Could not parse cache %s; starting fresh", path)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self._dirty = True

    def save(self) -> None:
        if not self._dirty and self.path.is_file():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)
        self._dirty = False


def build_http_session(user_agent: str = "ScienceAudit-FCA-Pipeline/1.0") -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------

def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip().lower()).strip()


def normalize_pmid(pmid: str | int | None) -> str:
    if pmid is None:
        return ""
    m = re.search(r"(\d+)", str(pmid))
    return m.group(1) if m else ""


def normalize_pmcid(pmcid: str | None) -> str:
    if not pmcid:
        return ""
    text = str(pmcid).strip()
    m = re.search(r"(PMC\d+)", text.upper())
    if m:
        return m.group(1)
    m_url = re.search(r"pmc/articles/(?:PMC)?(\d+)", text, re.IGNORECASE)
    if m_url:
        return f"PMC{m_url.group(1)}"
    if text.isdigit():
        return f"PMC{text}"
    return text.upper()


def normalize_person_name(name: str | None) -> str:
    if not name:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_org_name(name: str | None) -> str:
    if not name:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_person_parts(name: str | None) -> tuple[str, str]:
    """Return (first_initial, last_name) normalized lowercase."""
    norm = normalize_person_name(name)
    if not norm:
        return "", ""
    parts = norm.split()
    if len(parts) == 1:
        return "", parts[0]
    return parts[0][0], parts[-1]


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            m = max(positions)
            if m > max_pos:
                max_pos = m
    if max_pos < 0 or max_pos > 10000:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = token
    return " ".join(w for w in words if w)


def tokenize_science_text(text: str | None) -> list[str]:
    if not text:
        return []
    raw = re.findall(r"[a-z][a-z0-9-]{2,}", text.lower())
    return [t for t in raw if t not in STOPWORDS and not t.isdigit()]


def compute_topic_similarity(text_a: str, text_b: str) -> float:
    """Compute max(Jaccard, TF-weighted cosine) on domain tokens."""
    toks_a = tokenize_science_text(text_a)
    toks_b = tokenize_science_text(text_b)
    if not toks_a or not toks_b:
        return 0.0
    set_a = set(toks_a)
    set_b = set(toks_b)
    inter = set_a & set_b
    if not inter:
        return 0.0
    jaccard = len(inter) / len(set_a | set_b)
    cnt_a = Counter(toks_a)
    cnt_b = Counter(toks_b)
    dot = sum(cnt_a[t] * cnt_b[t] for t in inter)
    norm_a = math.sqrt(sum(v * v for v in cnt_a.values()))
    norm_b = math.sqrt(sum(v * v for v in cnt_b.values()))
    cosine = dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0
    # Weight Jaccard and cosine smoothly; Jaccard catches shared rare terms,
    # cosine handles length disparity between short titles and full NIH abstracts.
    return round(max(jaccard, 0.75 * cosine), 4)


def parse_iso_date(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(value))
    if m:
        return m.group(1)
    m_yr = re.search(r"\b((?:19|20)\d{2})\b", str(value))
    if m_yr:
        return f"{m_yr.group(1)}-07-01"
    return None


# ---------------------------------------------------------------------------
# Stage 1: Private U.S. Entity Classifier & OpenAlex Disambiguation
# ---------------------------------------------------------------------------

def classify_us_entity(
    display_name: str | None,
    country_code: str | None = None,
    inst_type: str | None = None,
) -> tuple[str, str, str]:
    """Classify an institution for FCA 11th-Amendment / federal jurisdiction.

    Returns (classification, subtype, reason):
      - ('private_us', subtype, reason)
      - ('public_state_excluded', 'public_state', reason)
      - ('federal_excluded', 'federal', reason)
      - ('non_us_excluded', 'foreign', reason)
      - ('unknown_us', 'unknown', reason)
    """
    name = (display_name or "").strip()
    cc = (country_code or "").strip().upper()
    itype = (inst_type or "").strip().lower()

    if cc and cc != "US":
        return "non_us_excluded", "foreign", f"country_code={cc}"
    if not name:
        return "unknown_us", "unknown", "missing_institution_name"

    if FEDERAL_RE.search(name) or itype == "government":
        return "federal_excluded", "federal", "federal_or_government_entity"

    # Explicit private allowlist BEFORE public heuristics (catches UPenn, UChicago,
    # USC, UMiami, URochester, WashU, GWU, etc.)
    if PRIVATE_UNIV_RE.search(name):
        return "private_us", "private_university", "matched_private_university_allowlist"

    if PRIVATE_INST_RE.search(name):
        return "private_us", "nonprofit_hospital_or_institute", "matched_private_institute_or_hospital"

    if PUBLIC_STATE_RE.search(name):
        return "public_state_excluded", "public_state", "matched_public_state_system"

    # Generic state-university heuristic after private allowlist
    low = name.lower()
    if (
        re.search(r"\buniversity of [a-z\s]+\b", low)
        and US_STATES_RX.search(low)
    ) or re.search(r"\bstate university\b", low):
        return "public_state_excluded", "public_state", "generic_state_university_pattern"

    if itype == "company" or PRIVATE_COMPANY_SUFFIX_RX.search(name):
        return "private_us", "private_company_biotech", "private_company_or_biotech"

    if itype in ("nonprofit", "healthcare", "facility"):
        if not re.search(r"\b(state|county|municipal|city|public)\b", low):
            return "private_us", "nonprofit_hospital_or_institute", f"openalex_type={itype}"
        return "public_state_excluded", "public_state", f"public_{itype}"

    return "unknown_us", "unknown", f"unclassified_us_entity(type={itype or 'none'})"


def is_private_us_entity(
    display_name: str | None,
    country_code: str | None = None,
    inst_type: str | None = None,
) -> bool:
    cls, _, _ = classify_us_entity(display_name, country_code, inst_type)
    return cls == "private_us"


def _pick_primary_institution(institutions: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, bool]:
    """Choose the host institution over funding umbrellas like HHMI."""
    if not institutions:
        return None, False
    has_hhmi = any(
        (inst.get("display_name") or "").strip().lower() == "howard hughes medical institute"
        for inst in institutions
    )
    non_shadow = [
        inst for inst in institutions
        if (inst.get("display_name") or "").strip().lower() not in SHADOW_INSTITUTIONS
    ]
    pool = non_shadow or institutions
    # Prefer US institutions if dual-affiliated with a US host
    us_pool = [i for i in pool if (i.get("country_code") or "").upper() == "US"]
    chosen = (us_pool or pool)[0]
    return chosen, has_hhmi


def extract_senior_and_institution(oa_work: dict[str, Any] | None) -> dict[str, Any]:
    """Extract senior/corresponding PI and host institution from an OpenAlex work."""
    if not isinstance(oa_work, dict):
        return {
            "senior_pi_id": "",
            "senior_pi_name": "",
            "senior_pi_orcid": "",
            "corresponding_pis": [],
            "all_authors": [],
            "institution_id": "",
            "institution_name": "",
            "institution_country": "",
            "institution_type": "",
            "institution_ror": "",
            "institution_source": "none",
            "has_hhmi": False,
            "entity_class": "unknown_us",
            "entity_subtype": "unknown",
            "entity_reason": "missing_openalex",
        }

    authorships = oa_work.get("authorships") or []
    all_authors: list[dict[str, Any]] = []
    corresponding_entries: list[dict[str, Any]] = []
    last_entry: dict[str, Any] | None = None

    for idx, entry in enumerate(authorships):
        author = entry.get("author") or {}
        insts = entry.get("institutions") or []
        pos = entry.get("author_position") or ("last" if idx == len(authorships) - 1 else "middle")
        is_corr = bool(entry.get("is_corresponding"))
        rec = {
            "id": author.get("id") or "",
            "name": author.get("display_name") or "",
            "orcid": author.get("orcid") or "",
            "position": pos,
            "is_corresponding": is_corr,
            "institutions": [
                {
                    "id": i.get("id") or "",
                    "display_name": i.get("display_name") or "",
                    "country_code": i.get("country_code") or "",
                    "type": i.get("type") or "",
                    "ror": i.get("ror") or "",
                }
                for i in insts
                if isinstance(i, dict)
            ],
        }
        all_authors.append(rec)
        if is_corr:
            corresponding_entries.append(rec)
        if pos == "last":
            last_entry = rec

    if last_entry is None and all_authors:
        last_entry = all_authors[-1]

    # Pick senior PI: prefer last author; if last author lacks a name, fallback to last corresponding
    senior = last_entry or (corresponding_entries[-1] if corresponding_entries else None)

    # Pick host institution: senior last -> corresponding -> first -> any US -> any
    chosen_inst: dict[str, Any] | None = None
    has_hhmi = False
    inst_source = "none"

    candidates: list[tuple[str, list[dict[str, Any]]]] = []
    if senior:
        candidates.append(("senior_last", senior["institutions"]))
    for c in reversed(corresponding_entries):
        if c is not senior:
            candidates.append(("corresponding", c["institutions"]))
    if all_authors:
        candidates.append(("first_author", all_authors[0]["institutions"]))
    for a in reversed(all_authors):
        candidates.append(("coauthor", a["institutions"]))

    for src, inst_list in candidates:
        if inst_list:
            inst, hhmi = _pick_primary_institution(inst_list)
            has_hhmi = has_hhmi or hhmi
            if inst is not None:
                chosen_inst = inst
                inst_source = src
                break

    inst_name = (chosen_inst or {}).get("display_name", "")
    inst_cc = (chosen_inst or {}).get("country_code", "")
    inst_type = (chosen_inst or {}).get("type", "")
    ent_cls, ent_sub, ent_reason = classify_us_entity(inst_name, inst_cc, inst_type)

    return {
        "senior_pi_id": (senior or {}).get("id", ""),
        "senior_pi_name": (senior or {}).get("name", ""),
        "senior_pi_orcid": (senior or {}).get("orcid", ""),
        "corresponding_pis": [
            {"id": c["id"], "name": c["name"], "orcid": c["orcid"]}
            for c in corresponding_entries
        ],
        "all_authors": all_authors,
        "institution_id": (chosen_inst or {}).get("id", ""),
        "institution_name": inst_name,
        "institution_country": inst_cc,
        "institution_type": inst_type,
        "institution_ror": (chosen_inst or {}).get("ror", ""),
        "institution_source": inst_source,
        "has_hhmi": has_hhmi,
        "entity_class": ent_cls,
        "entity_subtype": ent_sub,
        "entity_reason": ent_reason,
    }


def compact_openalex_work(work: dict[str, Any]) -> dict[str, Any]:
    ids = work.get("ids") or {}
    concepts = [
        c.get("display_name", "")
        for c in (work.get("concepts") or [])[:8]
        if isinstance(c, dict) and c.get("display_name")
    ]
    topics = [
        t.get("display_name", "")
        for t in (work.get("topics") or [])[:5]
        if isinstance(t, dict) and t.get("display_name")
    ]
    return {
        "id": work.get("id") or "",
        "doi": normalize_doi(work.get("doi") or ids.get("doi")),
        "pmid": normalize_pmid(ids.get("pmid")),
        "pmcid": normalize_pmcid(ids.get("pmcid")),
        "title": work.get("title") or work.get("display_name") or "",
        "publication_date": work.get("publication_date") or "",
        "publication_year": work.get("publication_year"),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
        "concepts": concepts,
        "topics": topics,
        "authorships": [
            {
                "author_position": a.get("author_position"),
                "is_corresponding": bool(a.get("is_corresponding")),
                "author": {
                    "id": (a.get("author") or {}).get("id") or "",
                    "display_name": (a.get("author") or {}).get("display_name") or "",
                    "orcid": (a.get("author") or {}).get("orcid") or "",
                },
                "institutions": [
                    {
                        "id": i.get("id") or "",
                        "display_name": i.get("display_name") or "",
                        "country_code": i.get("country_code") or "",
                        "type": i.get("type") or "",
                        "ror": i.get("ror") or "",
                    }
                    for i in (a.get("institutions") or [])
                    if isinstance(i, dict)
                ],
            }
            for a in (work.get("authorships") or [])
            if isinstance(a, dict)
        ],
    }


def batch_resolve_openalex(
    session: requests.Session,
    papers: list[dict[str, Any]],
    cache: JsonCache,
    api_key: str | None = None,
    mailto: str | None = None,
    batch_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Batch-resolve papers via OpenAlex /works (50 DOIs or PMIDs per call)."""
    select_fields = (
        "id,doi,ids,title,display_name,publication_date,publication_year,"
        "cited_by_count,abstract_inverted_index,concepts,topics,authorships"
    )
    base_params: dict[str, str] = {"select": select_fields, "per-page": str(batch_size)}
    if api_key:
        base_params["api_key"] = api_key
    if mailto:
        base_params["mailto"] = mailto

    missing_dois: list[str] = []
    missing_pmids: list[str] = []
    for p in papers:
        d = normalize_doi(p.get("doi"))
        pm = normalize_pmid(p.get("pmid"))
        if d and f"doi:{d}" not in cache:
            missing_dois.append(d)
        elif not d and pm and f"pmid:{pm}" not in cache:
            missing_pmids.append(pm)

    missing_dois = list(dict.fromkeys(missing_dois))
    missing_pmids = list(dict.fromkeys(missing_pmids))
    LOG.info("OpenAlex resolve: %d uncached DOIs, %d uncached PMIDs", len(missing_dois), len(missing_pmids))

    for i in range(0, len(missing_dois), batch_size):
        chunk = missing_dois[i : i + batch_size]
        filter_val = "doi:" + "|".join(f"https://doi.org/{d}" for d in chunk)
        params = {**base_params, "filter": filter_val}
        try:
            resp = session.get(f"{OPENALEX_API}/works", params=params, timeout=30)
            if resp.ok:
                found: set[str] = set()
                for work in resp.json().get("results") or []:
                    cw = compact_openalex_work(work)
                    if cw["doi"]:
                        cache.set(f"doi:{cw['doi']}", cw)
                        found.add(cw["doi"])
                    if cw["pmid"]:
                        cache.set(f"pmid:{cw['pmid']}", cw)
                for d in chunk:
                    if d not in found:
                        cache.set(f"doi:{d}", None)
            else:
                LOG.warning("OpenAlex DOI batch %d HTTP %d", i, resp.status_code)
        except requests.RequestException as exc:
            LOG.warning("OpenAlex DOI batch %d error: %s", i, type(exc).__name__)
        if (i // batch_size) % 5 == 4:
            cache.save()
        time.sleep(0.12)

    # Fallback by PMID for any paper whose DOI missed in OpenAlex
    fallback_pmids: list[str] = list(missing_pmids)
    for p in papers:
        d = normalize_doi(p.get("doi"))
        pm = normalize_pmid(p.get("pmid"))
        if pm and (not d or cache.get(f"doi:{d}") is None) and f"pmid:{pm}" not in cache:
            fallback_pmids.append(pm)
    fallback_pmids = list(dict.fromkeys(fallback_pmids))

    for i in range(0, len(fallback_pmids), batch_size):
        chunk = fallback_pmids[i : i + batch_size]
        filter_val = "pmid:" + "|".join(chunk)
        params = {**base_params, "filter": filter_val}
        try:
            resp = session.get(f"{OPENALEX_API}/works", params=params, timeout=30)
            if resp.ok:
                found_pm: set[str] = set()
                for work in resp.json().get("results") or []:
                    cw = compact_openalex_work(work)
                    if cw["pmid"]:
                        cache.set(f"pmid:{cw['pmid']}", cw)
                        found_pm.add(cw["pmid"])
                    if cw["doi"] and not cache.get(f"doi:{cw['doi']}"):
                        cache.set(f"doi:{cw['doi']}", cw)
                for pm in chunk:
                    if pm not in found_pm:
                        cache.set(f"pmid:{pm}", None)
        except requests.RequestException as exc:
            LOG.warning("OpenAlex PMID batch %d error: %s", i, type(exc).__name__)
        time.sleep(0.12)

    cache.save()

    resolved: dict[str, dict[str, Any]] = {}
    for p in papers:
        pmcid = normalize_pmcid(p.get("pmcid"))
        d = normalize_doi(p.get("doi"))
        pm = normalize_pmid(p.get("pmid"))
        work = (cache.get(f"doi:{d}") if d else None) or (cache.get(f"pmid:{pm}") if pm else None)
        if work:
            resolved[pmcid] = work
    return resolved


# ---------------------------------------------------------------------------
# Stage 2: Europe PMC Live Dates, NIH RePORTER Links & Realistic Damages Math
# ---------------------------------------------------------------------------

def batch_fetch_epmc_dates(
    session: requests.Session,
    pmcids: list[str],
    cache: JsonCache,
    batch_size: int = 40,
) -> dict[str, dict[str, Any]]:
    """Fetch exact PMCID firstIndexDate / publication dates from Europe PMC."""
    todo = [normalize_pmcid(p) for p in pmcids if normalize_pmcid(p) and normalize_pmcid(p) not in cache]
    todo = list(dict.fromkeys(todo))
    LOG.info("Europe PMC dates: %d uncached PMCIDs", len(todo))

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        query = " OR ".join(f"PMCID:{c}" for c in chunk)
        try:
            resp = session.get(
                EPMC_SEARCH_API,
                params={"query": query, "format": "json", "resultType": "core", "pageSize": str(batch_size + 5)},
                timeout=30,
            )
            if resp.ok:
                seen: set[str] = set()
                for item in (resp.json().get("resultList") or {}).get("result") or []:
                    pmc = normalize_pmcid(item.get("pmcid"))
                    if not pmc:
                        continue
                    seen.add(pmc)
                    cache.set(
                        pmc,
                        {
                            "pmcid": pmc,
                            "pmid": normalize_pmid(item.get("pmid")),
                            "doi": normalize_doi(item.get("doi")),
                            "first_index_date": parse_iso_date(item.get("firstIndexDate")),
                            "first_pub_date": parse_iso_date(item.get("firstPublicationDate")),
                            "epub_date": parse_iso_date(item.get("electronicPublicationDate")),
                            "pub_year": item.get("pubYear"),
                        },
                    )
                for c in chunk:
                    if c not in seen:
                        cache.set(c, {"pmcid": c, "first_index_date": None, "first_pub_date": None})
        except requests.RequestException as exc:
            LOG.warning("Europe PMC batch %d error: %s", i, type(exc).__name__)
        if (i // batch_size) % 5 == 4:
            cache.save()
        time.sleep(0.15)
    cache.save()
    return {normalize_pmcid(p): cache.get(normalize_pmcid(p)) or {} for p in pmcids}


def batch_fetch_reporter_publications(
    session: requests.Session,
    pmids: list[str],
    cache: JsonCache,
    batch_size: int = 80,
) -> dict[str, list[dict[str, Any]]]:
    """Batch-query NIH RePORTER v2 Publications API for PMID -> coreproject links."""
    todo = [normalize_pmid(pm) for pm in pmids if normalize_pmid(pm) and normalize_pmid(pm) not in cache]
    todo = list(dict.fromkeys(todo))
    LOG.info("NIH RePORTER publications: %d uncached PMIDs", len(todo))

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        int_pmids = [int(x) for x in chunk if x.isdigit()]
        if not int_pmids:
            continue
        grouped: dict[str, list[dict[str, Any]]] = {str(x): [] for x in int_pmids}
        offset = 0
        while True:
            try:
                resp = session.post(
                    REPORTER_PUBS_API,
                    json={"criteria": {"pmids": int_pmids}, "offset": offset, "limit": 500},
                    timeout=30,
                )
                if not resp.ok:
                    LOG.warning("RePORTER pubs batch %d HTTP %d", i, resp.status_code)
                    break
                payload = resp.json()
                results = payload.get("results") or []
                for item in results:
                    pm_str = str(item.get("pmid") or "")
                    core = (item.get("coreproject") or "").strip().upper()
                    appl = item.get("applid")
                    if pm_str in grouped and core:
                        grouped[pm_str].append({"coreproject": core, "applid": appl})
                total = int((payload.get("meta") or {}).get("total") or 0)
                offset += len(results)
                if not results or offset >= total:
                    break
            except requests.RequestException as exc:
                LOG.warning("RePORTER pubs batch %d error: %s", i, type(exc).__name__)
                break
            time.sleep(0.15)
        for pm_str, links in grouped.items():
            # Deduplicate (coreproject, applid)
            dedup = list({(x["coreproject"], x["applid"]): x for x in links}.values())
            cache.set(pm_str, dedup)
        if (i // batch_size) % 3 == 2:
            cache.save()
        time.sleep(0.25)

    cache.save()
    return {normalize_pmid(pm): cache.get(normalize_pmid(pm)) or [] for pm in pmids}


def compact_reporter_project(proj: dict[str, Any]) -> dict[str, Any]:
    org = proj.get("organization") or {}
    pis = proj.get("principal_investigators") or []
    pnum = (proj.get("project_num") or "").strip().upper()
    award_type = str(proj.get("award_type") or proj.get("appl_type_code") or "").strip()
    if not award_type and pnum and pnum[0].isdigit():
        award_type = pnum[0]
    return {
        "appl_id": proj.get("appl_id"),
        "project_num": pnum,
        "core_project_num": (proj.get("core_project_num") or "").strip().upper(),
        "activity_code": (proj.get("activity_code") or "").strip().upper(),
        "award_type": award_type,
        "fiscal_year": proj.get("fiscal_year"),
        "award_amount": int(proj.get("award_amount") or 0),
        "award_notice_date": parse_iso_date(proj.get("award_notice_date")),
        "budget_start": parse_iso_date(proj.get("budget_start")),
        "project_start_date": parse_iso_date(proj.get("project_start_date")),
        "project_end_date": parse_iso_date(proj.get("project_end_date")),
        "is_active": bool(proj.get("is_active")),
        "subproject_id": proj.get("subproject_id"),
        "project_title": proj.get("project_title") or "",
        "abstract_text": (proj.get("abstract_text") or "")[:2000],
        "org_name": org.get("org_name") or "",
        "org_country": org.get("org_country") or "",
        "org_state": org.get("org_state") or "",
        "principal_investigators": [
            {
                "profile_id": pi.get("profile_id"),
                "full_name": (pi.get("full_name") or "").strip(),
                "first_name": (pi.get("first_name") or "").strip(),
                "last_name": (pi.get("last_name") or "").strip(),
                "is_contact_pi": bool(pi.get("is_contact_pi")),
            }
            for pi in pis
            if isinstance(pi, dict)
        ],
    }


def _post_reporter_projects(
    session: requests.Session,
    criteria: dict[str, Any],
    max_results: int = 500,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    offset = 0
    page_size = min(200, max_results)
    while offset < max_results:
        try:
            resp = session.post(
                REPORTER_PROJECTS_API,
                json={"criteria": criteria, "offset": offset, "limit": page_size},
                timeout=35,
            )
            if not resp.ok:
                LOG.warning("RePORTER projects HTTP %d", resp.status_code)
                break
            payload = resp.json()
            results = payload.get("results") or []
            for p in results:
                collected.append(compact_reporter_project(p))
            total = int((payload.get("meta") or {}).get("total") or 0)
            offset += len(results)
            if not results or offset >= total:
                break
        except requests.RequestException as exc:
            LOG.warning("RePORTER projects error: %s", type(exc).__name__)
            break
        time.sleep(0.2)
    return collected


def batch_fetch_projects_by_cores(
    session: requests.Session,
    core_projects: list[str],
    cache: JsonCache,
    batch_size: int = 40,
) -> None:
    """Fetch FY2018-FY2027 NIH RePORTER project rows for a list of core_project_nums."""
    todo = [c.strip().upper() for c in core_projects if c and f"core:{c.strip().upper()}" not in cache]
    todo = list(dict.fromkeys(todo))
    LOG.info("NIH RePORTER core projects: %d uncached core_project_nums", len(todo))

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        rows = _post_reporter_projects(
            session,
            {"project_nums": chunk, "fiscal_years": FISCAL_YEARS},
            max_results=1000,
        )
        by_core: dict[str, list[dict[str, Any]]] = {c: [] for c in chunk}
        for r in rows:
            c = r["core_project_num"]
            if c in by_core:
                by_core[c].append(r)
        for c, items in by_core.items():
            cache.set(f"core:{c}", items)
        if (i // batch_size) % 3 == 2:
            cache.save()
        time.sleep(0.25)
    cache.save()


def fetch_pi_projects(
    session: requests.Session,
    pi_profile_ids: list[int],
    pi_name: str,
    org_name: str,
    cache: JsonCache,
) -> list[dict[str, Any]]:
    """Fetch all FY2018-FY2027 awards for a PI via profile_id (preferred) or name+org."""
    results: list[dict[str, Any]] = []
    if pi_profile_ids:
        for pid in sorted(set(pi_profile_ids)):
            key = f"pi:{pid}"
            if key not in cache:
                rows = _post_reporter_projects(
                    session,
                    {"pi_profile_ids": [pid], "fiscal_years": FISCAL_YEARS},
                    max_results=300,
                )
                cache.set(key, rows)
                time.sleep(0.2)
            results.extend(cache.get(key) or [])
        return results

    first_init, last = parse_person_parts(pi_name)
    if not last or len(last) < 2:
        return []
    key = f"name:{last}|{first_init}|{normalize_org_name(org_name)[:40]}"
    if key not in cache:
        pi_filter: dict[str, str] = {"last_name": last}
        if first_init:
            pi_filter["first_name"] = first_init
        criteria: dict[str, Any] = {
            "pi_names": [pi_filter],
            "fiscal_years": FISCAL_YEARS,
        }
        # Restrict by organization keyword so common surnames don't explode
        org_tokens = [
            t for t in normalize_org_name(org_name).split()
            if len(t) >= 4 and t not in {"university", "college", "school", "medicine", "medical", "center", "hospital", "institute", "health", "system"}
        ]
        if org_tokens:
            criteria["org_names"] = [org_tokens[0]]
        rows = _post_reporter_projects(session, criteria, max_results=200)
        cache.set(key, rows)
        time.sleep(0.2)
    return list(cache.get(key) or [])


def batch_fetch_core_grant_pmids(
    session: requests.Session,
    core_projects: list[str],
    cache: JsonCache,
    batch_size: int = 10,
) -> dict[str, list[str]]:
    """Fetch all PMIDs linked to each core_project_num for Grant Citation Share."""
    # Re-fetch any previously cached empty list that may have been truncated by a large batch
    todo = [
        c.strip().upper()
        for c in core_projects
        if c and (c.strip().upper() not in cache or not cache.get(c.strip().upper()))
    ]
    todo = list(dict.fromkeys(todo))
    LOG.info("NIH RePORTER core->PMIDs: %d uncached/empty core grants", len(todo))

    def _fetch_group(chunk: list[str], max_offset: int) -> dict[str, set[str]]:
        grouped: dict[str, set[str]] = {c: set() for c in chunk}
        offset = 0
        while offset < max_offset:
            try:
                resp = session.post(
                    REPORTER_PUBS_API,
                    json={"criteria": {"core_project_nums": chunk}, "offset": offset, "limit": 500},
                    timeout=30,
                )
                if not resp.ok:
                    break
                payload = resp.json()
                results = payload.get("results") or []
                for item in results:
                    core = (item.get("coreproject") or "").strip().upper()
                    pm = normalize_pmid(item.get("pmid"))
                    if core in grouped and pm:
                        grouped[core].add(pm)
                total = int((payload.get("meta") or {}).get("total") or 0)
                offset += len(results)
                if not results or offset >= total:
                    break
            except requests.RequestException:
                break
            time.sleep(0.12)
        return grouped

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        grouped = _fetch_group(chunk, max_offset=3000)
        # Fallback single-grant query for any core that got starved in a crowded batch
        for c, pmset in grouped.items():
            if not pmset and len(chunk) > 1:
                solo = _fetch_group([c], max_offset=1500)
                pmset = solo.get(c, set())
            cache.set(c, sorted(pmset))
        if (i // batch_size) % 3 == 2:
            cache.save()
        time.sleep(0.15)
    cache.save()
    return {c.strip().upper(): cache.get(c.strip().upper()) or [] for c in core_projects}


def batch_fetch_pmid_citations(
    session: requests.Session,
    pmids: list[str],
    cache: JsonCache,
    api_key: str | None = None,
    mailto: str | None = None,
    batch_size: int = 50,
) -> dict[str, int]:
    """Batch-fetch OpenAlex cited_by_count for a set of PMIDs."""
    todo = [normalize_pmid(pm) for pm in pmids if normalize_pmid(pm) and normalize_pmid(pm) not in cache]
    todo = list(dict.fromkeys(todo))
    if todo:
        LOG.info("OpenAlex citation counts: %d uncached PMIDs", len(todo))
    base_params: dict[str, str] = {"select": "ids,cited_by_count", "per-page": str(batch_size)}
    if api_key:
        base_params["api_key"] = api_key
    if mailto:
        base_params["mailto"] = mailto

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        params = {**base_params, "filter": "pmid:" + "|".join(chunk)}
        try:
            resp = session.get(f"{OPENALEX_API}/works", params=params, timeout=30)
            if resp.ok:
                found: set[str] = set()
                for w in resp.json().get("results") or []:
                    pm = normalize_pmid((w.get("ids") or {}).get("pmid"))
                    if pm:
                        cache.set(pm, int(w.get("cited_by_count") or 0))
                        found.add(pm)
                for pm in chunk:
                    if pm not in found:
                        cache.set(pm, 0)
        except requests.RequestException:
            pass
        if (i // batch_size) % 10 == 9:
            cache.save()
        time.sleep(0.1)
    cache.save()
    return {normalize_pmid(pm): int(cache.get(normalize_pmid(pm)) or 0) for pm in pmids}


def _pi_matches_project(
    proj: dict[str, Any],
    pi_profile_ids: set[int],
    pi_names: list[str],
) -> bool:
    pis = proj.get("principal_investigators") or []
    for p in pis:
        pid = p.get("profile_id")
        if pid is not None and pid in pi_profile_ids:
            return True
    name_keys = {parse_person_parts(n) for n in pi_names if n}
    name_keys = {(fi, ln) for fi, ln in name_keys if ln}
    for p in pis:
        full = p.get("full_name") or f"{p.get('first_name', '')} {p.get('last_name', '')}"
        p_fi, p_ln = parse_person_parts(full)
        if not p_ln:
            continue
        for fi, ln in name_keys:
            if p_ln == ln and (not fi or not p_fi or p_fi == fi):
                return True
    return False


def _orgs_match_private(org_name: str, cluster_institution: str) -> bool:
    if not org_name:
        return False
    cls, _, _ = classify_us_entity(org_name, "US")
    if cls in ("public_state_excluded", "federal_excluded", "non_us_excluded"):
        return False
    if cls == "private_us":
        return True
    # Fallback token match against the cluster's verified private institution
    a = set(tokenize_science_text(org_name))
    b = set(tokenize_science_text(cluster_institution))
    return bool(a and b and (a & b))


def _effective_award_date(proj: dict[str, Any]) -> str:
    return (
        parse_iso_date(proj.get("award_notice_date"))
        or parse_iso_date(proj.get("budget_start"))
        or (f"{proj['fiscal_year']}-07-01" if proj.get("fiscal_year") else "1900-01-01")
    )


def _apply_umbrella_cap(proj: dict[str, Any]) -> tuple[int, bool]:
    raw = int(proj.get("award_amount") or 0)
    if raw <= 0:
        return 0, False
    act = (proj.get("activity_code") or "").upper()
    pnum = (proj.get("project_num") or "").upper()
    is_contract = pnum.startswith(("HHSN", "75N", "N01"))
    is_umbrella = (act in UMBRELLA_MECHANISMS or is_contract) and not proj.get("subproject_id")
    if is_umbrella and raw > UMBRELLA_CAP_ANNUAL_USD:
        return UMBRELLA_CAP_ANNUAL_USD, True
    if raw > UMBRELLA_CAP_ANNUAL_USD and proj.get("subproject_id"):
        return UMBRELLA_CAP_ANNUAL_USD, True
    return raw, False


def _deduplicate_parent_subprojects(
    projects: list[dict[str, Any]],
    pi_profile_ids: set[int],
    pi_names: list[str],
) -> list[dict[str, Any]]:
    """Eliminate NIH RePORTER parent+subproject double-counting on P01/U54/U19/P50.

    When both a parent row (subproject_id is None) and child subproject rows exist
    for the same (project_num, fiscal_year):
      - If the cluster PI is a PI on the parent award, keep ONLY the parent row
        (which already sums all subprojects and will be umbrella-capped at $5M/yr).
      - Otherwise, drop the parent row and keep ONLY child subproject rows where
        the cluster PI is a listed subproject PI.
    """
    by_pf: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    for proj in projects:
        by_pf[(proj.get("project_num") or "", proj.get("fiscal_year"))].append(proj)

    resolved: list[dict[str, Any]] = []
    for _, group in by_pf.items():
        parents = [p for p in group if not p.get("subproject_id")]
        children = [p for p in group if p.get("subproject_id")]
        if parents and children:
            pi_parents = [p for p in parents if _pi_matches_project(p, pi_profile_ids, pi_names)]
            if pi_parents:
                resolved.extend(pi_parents)
            else:
                pi_children = [p for p in children if _pi_matches_project(p, pi_profile_ids, pi_names)]
                resolved.extend(pi_children)
        else:
            resolved.extend(group)
    return resolved


def compute_realistic_damages(
    cluster_papers: list[dict[str, Any]],
    projects: list[dict[str, Any]],
    pi_profile_ids: set[int],
    pi_names: list[str],
    cluster_institution: str,
    topic_threshold: float = 0.15,
    sol_cutoff_date: str = SOL_CUTOFF_DATE,
) -> dict[str, Any]:
    """Compute Tier-1 (100%), Tier-2 (50%), Tier-3 (0%) realistic recoverable damages.

    Enforces:
      - Exact post-PMCID timing (award_notice_date > paper pmcid_live_date),
      - Strict PI ownership on Tier-1 grants (collaborator-only grants tracked separately),
      - Zero parent+subproject double-counting on P01/U54/U19/P50 awards,
      - Scienter gate: Tier-C reporting typos do not inflate damages when stronger
        fabrication/duplication papers exist in the cluster,
      - No institutional core (P30/UL1/T32) inflation unless PI leads a subproject,
      - Umbrella cap <= $5M/yr on multi-project/contract awards,
      - Statute-of-limitations breakdown (post-2021 FCA 6-year window).
    """
    # Use strong/moderate scienter papers (>=40) for damages when any exist in cluster
    qualifying_papers = [
        p for p in cluster_papers
        if int(p.get("paper_scienter_score", 80)) >= 40
    ]
    active_papers = qualifying_papers or cluster_papers

    # Map each officially linked core_project_num -> earliest PMCID live date among linked papers
    core_earliest_date: dict[str, str] = {}
    paper_dates: list[str] = []
    cluster_text_parts: list[str] = []

    for p in active_papers:
        pdate = (
            parse_iso_date(p.get("pmcid_live_date"))
            or parse_iso_date(p.get("publication_date"))
            or (f"{p['year']}-07-01" if p.get("year") else None)
        )
        if pdate:
            paper_dates.append(pdate)
        cluster_text_parts.append(
            " ".join(
                filter(
                    None,
                    [
                        p.get("title") or "",
                        p.get("abstract") or "",
                        " ".join(p.get("concepts") or []),
                        " ".join(p.get("topics") or []),
                    ],
                )
            )
        )
        for core in p.get("official_core_projects") or []:
            c = core.strip().upper()
            if not c or not pdate:
                continue
            if c not in core_earliest_date or pdate < core_earliest_date[c]:
                core_earliest_date[c] = pdate

    earliest_cluster_date = min(paper_dates) if paper_dates else "9999-12-31"
    cluster_corpus_text = " ".join(cluster_text_parts)

    # Deduplicate project rows by appl_id, then resolve parent/subproject double-counting
    dedup_raw: list[dict[str, Any]] = []
    seen_keys: set[Any] = set()
    for proj in projects:
        k = proj.get("appl_id") or (
            proj.get("project_num"),
            proj.get("fiscal_year"),
            proj.get("subproject_id"),
            proj.get("award_amount"),
        )
        if k in seen_keys:
            continue
        seen_keys.add(k)
        dedup_raw.append(proj)

    dedup_projects = _deduplicate_parent_subprojects(dedup_raw, pi_profile_ids, pi_names)

    # First pass: identify Tier-2 qualifying follow-on core_project_nums
    tier2_followon_cores: dict[str, float] = {}
    for proj in dedup_projects:
        core = (proj.get("core_project_num") or "").upper()
        if not core or core in core_earliest_date:
            continue
        award_date = _effective_award_date(proj)
        if award_date <= earliest_cluster_date:
            continue
        atype = str(proj.get("award_type") or "")
        if atype not in ("1", "2"):
            continue
        act = (proj.get("activity_code") or "").upper()
        pi_match = _pi_matches_project(proj, pi_profile_ids, pi_names)
        if not pi_match:
            continue
        if act in INSTITUTIONAL_CORE_MECHANISMS and not proj.get("subproject_id"):
            continue
        if not _orgs_match_private(proj.get("org_name") or "", cluster_institution):
            continue
        proj_text = f"{proj.get('project_title') or ''} {proj.get('abstract_text') or ''}"
        sim = compute_topic_similarity(cluster_corpus_text, proj_text)
        if sim >= topic_threshold:
            tier2_followon_cores[core] = max(tier2_followon_cores.get(core, 0.0), sim)

    tier1_awards: list[dict[str, Any]] = []
    tier2_awards: list[dict[str, Any]] = []
    tier3_awards: list[dict[str, Any]] = []
    excluded_core_awards: list[dict[str, Any]] = []
    coauthor_tier1_usd = 0

    tier1_usd = 0
    tier2_raw_usd = 0
    tier3_usd = 0
    sol_tier1_usd = 0
    sol_tier2_raw_usd = 0
    umbrella_capped_any = False

    for proj in dedup_projects:
        core = (proj.get("core_project_num") or "").upper()
        act = (proj.get("activity_code") or "").upper()
        atype = str(proj.get("award_type") or "")
        award_date = _effective_award_date(proj)
        counted_usd, was_capped = _apply_umbrella_cap(proj)
        if counted_usd <= 0:
            continue
        pi_match = _pi_matches_project(proj, pi_profile_ids, pi_names)
        private_org_ok = _orgs_match_private(proj.get("org_name") or "", cluster_institution)
        in_sol = award_date >= sol_cutoff_date

        # Tier 1: Exact officially linked core_project_num post-PMCID continuation/renewal
        if core in core_earliest_date and award_date > core_earliest_date[core]:
            if not private_org_ok:
                continue
            if atype not in ("2", "3", "4", "5", "7", "9"):
                continue
            # Institutional core/training grants excluded unless PI leads a specific subproject
            if act in INSTITUTIONAL_CORE_MECHANISMS and (
                not pi_match or (not proj.get("subproject_id") and act in ("P30", "UL1", "T32", "T35", "S10", "P40"))
            ):
                excluded_core_awards.append(
                    {
                        "project_num": proj.get("project_num"),
                        "core_project_num": core,
                        "activity_code": act,
                        "fiscal_year": proj.get("fiscal_year"),
                        "award_amount": proj.get("award_amount"),
                        "reason": "institutional_core_or_non_pi",
                    }
                )
                continue
            # Strict PI ownership: collaborator-only grants are tracked separately, NOT in PI Tier-1
            if not pi_match:
                if act in SINGLE_LAB_MECHANISMS:
                    coauthor_tier1_usd += counted_usd
                excluded_core_awards.append(
                    {
                        "project_num": proj.get("project_num"),
                        "core_project_num": core,
                        "activity_code": act,
                        "fiscal_year": proj.get("fiscal_year"),
                        "award_amount": proj.get("award_amount"),
                        "reason": "coauthor_not_cluster_pi",
                    }
                )
                continue

            umbrella_capped_any = umbrella_capped_any or was_capped
            tier1_usd += counted_usd
            if in_sol:
                sol_tier1_usd += counted_usd
            tier1_awards.append(
                {
                    "appl_id": proj.get("appl_id"),
                    "project_num": proj.get("project_num"),
                    "core_project_num": core,
                    "activity_code": act,
                    "award_type": atype,
                    "fiscal_year": proj.get("fiscal_year"),
                    "award_notice_date": award_date,
                    "raw_amount": int(proj.get("award_amount") or 0),
                    "counted_amount": counted_usd,
                    "umbrella_capped": was_capped,
                    "in_sol_window": in_sol,
                    "org_name": proj.get("org_name"),
                    "is_active": proj.get("is_active"),
                }
            )
            continue

        # Tier 2: Post-pub same-topic follow-on Type 1/2 (and their Type 5 continuations)
        if core in tier2_followon_cores and award_date > earliest_cluster_date and private_org_ok:
            if atype in ("1", "2", "3", "4", "5", "7", "9"):
                umbrella_capped_any = umbrella_capped_any or was_capped
                tier2_raw_usd += counted_usd
                if in_sol:
                    sol_tier2_raw_usd += counted_usd
                tier2_awards.append(
                    {
                        "appl_id": proj.get("appl_id"),
                        "project_num": proj.get("project_num"),
                        "core_project_num": core,
                        "activity_code": act,
                        "award_type": atype,
                        "fiscal_year": proj.get("fiscal_year"),
                        "award_notice_date": award_date,
                        "raw_amount": int(proj.get("award_amount") or 0),
                        "counted_amount": counted_usd,
                        "umbrella_capped": was_capped,
                        "in_sol_window": in_sol,
                        "topic_similarity": tier2_followon_cores[core],
                        "org_name": proj.get("org_name"),
                        "is_active": proj.get("is_active"),
                    }
                )
                continue

        # Tier 3: Other post-pub PI grants (0% weight, context only)
        if pi_match and award_date > earliest_cluster_date:
            tier3_usd += counted_usd
            tier3_awards.append(
                {
                    "project_num": proj.get("project_num"),
                    "core_project_num": core,
                    "activity_code": act,
                    "award_type": atype,
                    "fiscal_year": proj.get("fiscal_year"),
                    "award_notice_date": award_date,
                    "counted_amount": counted_usd,
                    "org_name": proj.get("org_name"),
                }
            )

    tier2_weighted_usd = round(0.5 * tier2_raw_usd)
    realistic_single_usd = tier1_usd + tier2_weighted_usd
    realistic_treble_usd = 3 * realistic_single_usd
    sol_realistic_single_usd = sol_tier1_usd + round(0.5 * sol_tier2_raw_usd)
    sol_realistic_treble_usd = 3 * sol_realistic_single_usd

    treble_low = 3 * (sol_tier1_usd if sol_tier1_usd > 0 else sol_realistic_single_usd)
    treble_high = realistic_treble_usd
    if treble_low > treble_high:
        treble_low = treble_high

    return {
        "tier1_usd": tier1_usd,
        "tier2_raw_usd": tier2_raw_usd,
        "tier2_weighted_usd": tier2_weighted_usd,
        "tier3_usd": tier3_usd,
        "coauthor_tier1_usd": coauthor_tier1_usd,
        "realistic_single_usd": realistic_single_usd,
        "realistic_treble_usd": realistic_treble_usd,
        "sol_tier1_usd": sol_tier1_usd,
        "sol_tier2_raw_usd": sol_tier2_raw_usd,
        "sol_realistic_single_usd": sol_realistic_single_usd,
        "sol_realistic_treble_usd": sol_realistic_treble_usd,
        "treble_range_usd": [treble_low, treble_high],
        "has_active_post2021_sol": sol_realistic_single_usd > 0,
        "umbrella_capped": umbrella_capped_any,
        "tier1_core_grants": sorted({a["core_project_num"] for a in tier1_awards}),
        "tier2_core_grants": sorted({a["core_project_num"] for a in tier2_awards}),
        "tier1_awards": sorted(tier1_awards, key=lambda x: (x["fiscal_year"] or 0, x["project_num"] or "")),
        "tier2_awards": sorted(tier2_awards, key=lambda x: (x["fiscal_year"] or 0, x["project_num"] or "")),
        "tier3_award_count": len(tier3_awards),
        "excluded_core_award_count": len(excluded_core_awards),
    }


# ---------------------------------------------------------------------------
# Stage 3: Scienter Scoring, Public-Disclosure Bar & Exclusion Tagging
# ---------------------------------------------------------------------------

def score_finding_scienter(finding: dict[str, Any]) -> tuple[int, str, str]:
    """Return (score_0_100, tier_label, proof_tag) for FCA scienter strength."""
    cat = (finding.get("category_canonical") or "").lower()
    issue = (finding.get("issue_type") or "").lower()
    sev = (finding.get("effective_severity") or "").lower()
    impact = (finding.get("conclusion_impact") or "").lower()
    scanner = (finding.get("scanner_name") or "").lower()
    rule = (finding.get("scanner_rule") or "").lower()
    text_blob = " ".join(
        str(finding.get(k) or "")
        for k in ("title", "lay_title", "summary", "lay_what_happened")
    ).lower()
    signal = f"{cat} {issue} {scanner} {rule}"

    # Tier S (95-100): Unmistakable Fabrication
    if (
        "synthetic_or_prng_data" in signal
        or "prng" in signal
        or "seeded_stream" in signal
        or "volatile_rand" in signal
        or "=rand(" in text_blob
        or "=randbetween(" in text_blob
        or "mersenne twister" in text_blob
        or "mt19937" in text_blob
    ):
        score = 99 if sev == "critical" or impact == "changes_or_invalidates_outcome" else 96
        tag = "PRNG / Volatile =RAND() Synthetic Data"
        if "volatile_rand" in signal or "=rand" in text_blob:
            tag = "Live =RAND()/=RANDBETWEEN() Formula"
        return score, "S", tag

    if (
        "digit_edit_replicate_clone" in signal
        or "digit-edit" in text_blob
        or "digit edit" in text_blob
        or "whole-integer edit" in text_blob
        or "clone_stamp" in signal
        or "clone-stamp" in text_blob
        or "clone stamp" in text_blob
        or "edit_mask" in signal
        or "partial_edit_and_liquify" in signal
        or "plaque removal" in text_blob
        or "feature removal" in text_blob
        or "eraser" in text_blob
    ):
        score = 98 if sev == "critical" else 95
        return score, "S", "Targeted Edit / Clone-Stamp Fabrication"

    # Multi-panel manipulation bonus inside text or visual manipulation
    multi_panel = bool(
        re.search(
            r"\b(?:across\s+(?:[2-9]|\d{2,})\s+panels|multiple\s+(?:figures|panels|experiments)|"
            r"[3-9]\s+duplicated\s+panels|[2-9]\s+separate\s+figures)\b",
            text_blob,
        )
    )

    # Tier A (75-90): Strong Duplication / Manipulation
    if (
        "unexplained_image_duplication" in signal
        or "sift_overlap" in signal
        or "small_patch_cross_panel_clone" in signal
        or "asift_stretched_reuse" in signal
        or "cross_paper_image" in signal
        or "panel_reuse" in signal
    ):
        manipulated = bool(
            re.search(
                r"\b(rotat|mirror|flip|crop|stretch|rescal|bright|contrast|cross-condition|"
                r"different\s+(?:treatment|condition|group|genotype|drug|dose|mouse|mice)|"
                r"cross-paper|different\s+paper)\b",
                text_blob,
            )
        )
        base = 88 if manipulated else 82
        if sev == "critical":
            base += 5
        if impact == "changes_or_invalidates_outcome":
            base += 3
        if multi_panel:
            base += 4
        score = min(97 if (manipulated and multi_panel and sev == "critical") else 92, base)
        tier = "S" if score >= 95 else "A"
        tag = "Manipulated/Cross-Condition Image Reuse" if manipulated else "Image Panel Duplication"
        return score, tier, tag

    if (
        "offset_clone_splice" in signal
        or "partial_column_affine" in signal
        or "partial_column_scale" in signal
        or "cross_sheet_column_scale" in signal
        or "noisy_rescaled_copy" in signal
        or "cross_paper_column_affine" in signal
        or "exact_midpoint" in signal
        or "midpoint" in signal
        or "lagged_piecewise" in signal
        or "interior_cohort" in signal
        or "cross_sheet_fractional_tail" in signal
        or "cross_column_tail_family" in signal
        or "fractional_tail" in signal
    ):
        base = 87 if ("offset_clone" in signal or "affine" in signal or "midpoint" in signal or "noisy_rescaled" in signal) else 83
        if sev == "critical":
            base += 6
        if impact == "changes_or_invalidates_outcome":
            base += 3
        if multi_panel:
            base += 3
        score = min(96 if (sev == "critical" and multi_panel) else 92, base)
        tier = "S" if score >= 95 else "A"
        tag = "Offset/Scaled/Affine Data Fabrication"
        if "midpoint" in signal:
            tag = "Fabricated Exact Midpoint Series"
        elif "fractional_tail" in signal or "tail_family" in signal:
            tag = "Cloned Fractional-Tail / Offset Series"
        return score, tier, tag

    if (
        "vector_or_data_duplication" in signal
        or "duplicate_column" in signal
        or "trace_clone" in signal
        or "row_window_duplicate" in signal
        or "multiset_permutation_clone" in signal
        or "dots_clone" in signal
    ):
        base = 82 if ("trace_clone" in signal or "duplicate_column" in signal) else 78
        if sev == "critical":
            base += 6
        if impact == "changes_or_invalidates_outcome":
            base += 4
        if multi_panel:
            base += 4
        score = min(92, base)
        tag = "Duplicated Vector Trace" if "trace_clone" in signal else "Duplicated Source-Data Series"
        return score, "A", tag

    # Tier B (40-65): Moderate / Needs Deeper Scienter
    if (
        "impossible_statistics" in signal
        or "vector_dot_phantom_pvalue" in signal
        or "effect_outside_ci" in signal
        or "accuracy_outside_sens_spec" in signal
    ):
        base = 58 if impact == "changes_or_invalidates_outcome" else 50
        if sev == "critical":
            base += 7
        return min(65, base), "B", "Impossible Statistics / Phantom p-Value"

    if "wrong_target_reagent" in signal or "wrong_gene" in signal or "duplicate_reagent" in signal:
        base = 55 if sev == "critical" else 48
        return base, "B", "Wrong-Target / Mislabeled Reagent"

    if "legacy_cell_line" in signal or "misidentified_cell_line" in signal:
        return 45, "B", "Contaminated / Misidentified Cell Line"

    if "retracted_source_dependency" in signal:
        return 44, "B", "Retracted-Source Dependency"

    if "code_error" in signal or "code_leakage" in signal:
        return 42, "B", "Analysis Code Error / Leakage"

    # Tier C (15-30): Weak FCA Scienter (reporting / calculation errors)
    if "miscalculation_or_reporting" in signal or "statcheck" in signal or "fraction_pct" in signal:
        base = 28 if impact == "changes_or_invalidates_outcome" else 20
        return base, "C", "Statistical Miscalculation / Reporting Error"

    return 40, "B", cat or "Other Confirmed Anomaly"


def batch_check_pubpeer_and_crossref(
    session: requests.Session,
    papers: list[dict[str, Any]],
    cache: JsonCache,
    refresh_crossref: bool = True,
) -> dict[str, dict[str, Any]]:
    """Batch-check PubPeer v3 API and Crossref correction/retraction notices."""
    dois = list(dict.fromkeys(normalize_doi(p.get("doi")) for p in papers if normalize_doi(p.get("doi"))))
    todo = [d for d in dois if d not in cache]
    LOG.info("PubPeer/Crossref bar check: %d uncached DOIs", len(todo))

    # 1. Batch PubPeer v3 (25 DOIs per request + positive control)
    pubpeer_results: dict[str, tuple[int, str | None]] = {}
    for i in range(0, len(todo), 25):
        chunk = todo[i : i + 25]
        try:
            resp = session.post(
                PUBPEER_API,
                json={"dois": list(dict.fromkeys([*chunk, PUBPEER_CONTROL_DOI]))},
                timeout=(8, 25),
            )
            if resp.ok:
                data = resp.json()
                feedbacks = data.get("feedbacks") if isinstance(data, dict) else None
                if data.get("status") == "good" and isinstance(feedbacks, list):
                    found_map: dict[str, tuple[int, str | None]] = {}
                    for item in feedbacks:
                        d = normalize_doi(item.get("id"))
                        cnt = int(item.get("total_comments") or 0)
                        url = item.get("url") if cnt > 0 else None
                        if d:
                            found_map[d] = (cnt, url)
                    if found_map.get(PUBPEER_CONTROL_DOI, (0, None))[0] > 0:
                        for d in chunk:
                            pubpeer_results[d] = found_map.get(d, (0, None))
        except (requests.RequestException, ValueError) as exc:
            LOG.warning("PubPeer batch %d error: %s", i, type(exc).__name__)
        time.sleep(0.25)

    # 2. Crossref notice check for uncached DOIs
    for idx, d in enumerate(todo):
        pp_cnt, pp_url = pubpeer_results.get(d, (-1, None))
        is_retracted = False
        has_correction = False
        has_eoc = False
        crossref_ok = False
        if refresh_crossref:
            try:
                resp = session.get(CROSSREF_API + quote(d, safe="/"), timeout=(8, 20))
                if resp.ok:
                    msg = (resp.json() or {}).get("message") or {}
                    if normalize_doi(msg.get("DOI")) == d:
                        crossref_ok = True
                        types = {
                            str(x.get("type", "")).lower().replace("-", "_")
                            for x in (msg.get("updated-by") or [])
                            if isinstance(x, dict)
                        }
                        for rel_k, entries in (msg.get("relation") or {}).items():
                            if not entries:
                                continue
                            if rel_k in ("is-retracted-by", "has-retraction"):
                                types.add("retraction")
                            elif rel_k in ("is-corrected-by", "has-correction"):
                                types.add("correction")
                            elif rel_k == "has-expression-of-concern":
                                types.add("expression_of_concern")
                        is_retracted = bool(types & {"retraction", "withdrawal"})
                        has_correction = bool(types & {"erratum", "correction", "corrigendum", "partial_retraction"})
                        has_eoc = "expression_of_concern" in types
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.12)

        cache.set(
            d,
            {
                "doi": d,
                "pubpeer_comments": pp_cnt,
                "pubpeer_url": pp_url,
                "pubpeer_checked": pp_cnt >= 0,
                "is_retracted": is_retracted,
                "has_correction": has_correction,
                "has_eoc": has_eoc,
                "crossref_checked": crossref_ok,
                "checked_at": datetime.now(UTC).isoformat(),
            },
        )
        if idx % 20 == 19:
            cache.save()
    cache.save()
    return {d: cache.get(d) or {} for d in dois}


def load_exclusions(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return list(raw.get("entries") or [])
    if isinstance(raw, list):
        return raw
    return []


def match_cluster_exclusion(
    cluster: dict[str, Any],
    exclusions: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return (status, note) such as ('AVAILABLE', '') or ('CONFLICT_COUNSEL', '...')."""
    if not exclusions:
        return "AVAILABLE", ""

    cluster_pmcids = {normalize_pmcid(p.get("pmcid")) for p in cluster.get("papers") or []}
    cluster_dois = {normalize_doi(p.get("doi")) for p in cluster.get("papers") or []}
    inst_norm = normalize_org_name(cluster.get("institution_name"))
    pi_norms = {normalize_person_name(n) for n in (cluster.get("pi_names") or []) if n}
    pi_parts = {parse_person_parts(n) for n in (cluster.get("pi_names") or []) if n}
    # Also include all senior/corresponding authors on cluster papers
    for p in cluster.get("papers") or []:
        for key in ("senior_pi_name",):
            if p.get(key):
                pi_norms.add(normalize_person_name(p[key]))
                pi_parts.add(parse_person_parts(p[key]))
        for c in p.get("corresponding_pis") or []:
            if c.get("name"):
                pi_norms.add(normalize_person_name(c["name"]))
                pi_parts.add(parse_person_parts(c["name"]))

    for entry in exclusions:
        status = str(entry.get("status") or "EXCLUDED")
        notes = str(entry.get("notes") or "")
        e_pmcids = {normalize_pmcid(x) for x in (entry.get("pmcids") or []) if x}
        e_dois = {normalize_doi(x) for x in (entry.get("dois") or []) if x}
        e_insts = [normalize_org_name(x) for x in (entry.get("institutions") or []) if x]
        e_pis = [normalize_person_name(x) for x in (entry.get("pi_names") or []) if x]

        if e_pmcids and (cluster_pmcids & e_pmcids):
            return status, notes
        if e_dois and (cluster_dois & e_dois):
            return status, notes

        inst_hit = any(ei and (ei in inst_norm or inst_norm in ei) for ei in e_insts) if e_insts else False
        if entry.get("institution_wide") and inst_hit:
            return status, notes

        if e_pis:
            pi_hit = False
            for ep in e_pis:
                if ep in pi_norms:
                    pi_hit = True
                    break
                ep_parts = parse_person_parts(ep)
                if ep_parts[1] and ep_parts in pi_parts:
                    pi_hit = True
                    break
            if pi_hit and (not e_insts or inst_hit):
                return status, notes

    return "AVAILABLE", ""


# ---------------------------------------------------------------------------
# Stage 4: Lab-Cluster Grouping & Composite FCA Whale Ranking
# ---------------------------------------------------------------------------

def _canonical_institution_key(inst_id: str, inst_name: str) -> str:
    if inst_id:
        return inst_id.strip().lower()
    return "org:" + normalize_org_name(inst_name)


def cluster_private_us_papers(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group private_us papers by (Senior/Corresponding PI, Private Institution),
    and merge co-author clusters within the same private institution when two
    papers share a senior/corresponding author or when one paper's senior PI
    appears as an author on another paper at the same private institution.
    """
    private_papers = [p for p in papers if p.get("entity_class") == "private_us"]
    if not private_papers:
        return []

    # Union-Find over private_papers indices
    parent = list(range(len(private_papers)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Index by (inst_key, author_key)
    senior_by_inst: dict[tuple[str, str], list[int]] = defaultdict(list)
    all_authors_by_inst: dict[tuple[str, str], list[int]] = defaultdict(list)

    for idx, p in enumerate(private_papers):
        ikey = _canonical_institution_key(p.get("institution_id", ""), p.get("institution_name", ""))
        senior_keys: set[str] = set()
        if p.get("senior_pi_id"):
            senior_keys.add(p["senior_pi_id"].lower())
        elif p.get("senior_pi_name"):
            senior_keys.add("name:" + normalize_person_name(p["senior_pi_name"]))
        for c in p.get("corresponding_pis") or []:
            if c.get("id"):
                senior_keys.add(c["id"].lower())
            elif c.get("name"):
                senior_keys.add("name:" + normalize_person_name(c["name"]))

        for sk in senior_keys:
            senior_by_inst[(ikey, sk)].append(idx)

        for a in p.get("all_authors") or []:
            ak = (a.get("id") or "").lower() or (
                "name:" + normalize_person_name(a.get("name")) if a.get("name") else ""
            )
            if ak:
                all_authors_by_inst[(ikey, ak)].append(idx)

    # Rule 1: Merge papers sharing a senior/corresponding author at the same institution
    for _, idxs in senior_by_inst.items():
        if len(idxs) > 1:
            for other in idxs[1:]:
                union(idxs[0], other)

    # Rule 2: Merge co-author clusters at the same institution ONLY when both papers
    # are non-consortium lab papers (<=15 authors) and one paper's senior PI is
    # first/second-to-last/corresponding author on the other paper.
    for (ikey, sk), s_idxs in senior_by_inst.items():
        anchor = s_idxs[0]
        if len(private_papers[anchor].get("all_authors") or []) > 15:
            continue
        for other_idx in all_authors_by_inst.get((ikey, sk), []):
            if other_idx == anchor:
                continue
            other_authors = private_papers[other_idx].get("all_authors") or []
            if len(other_authors) > 15:
                continue
            # Require senior PI to be first, second-to-last, or last author on the other paper
            key_positions = {0, max(0, len(other_authors) - 2), max(0, len(other_authors) - 1)}
            for pos_i in key_positions:
                a = other_authors[pos_i]
                ak = (a.get("id") or "").lower() or (
                    "name:" + normalize_person_name(a.get("name")) if a.get("name") else ""
                )
                if ak == sk:
                    union(anchor, other_idx)
                    break

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, p in enumerate(private_papers):
        groups[find(idx)].append(p)

    clusters: list[dict[str, Any]] = []
    for member_papers in groups.values():
        member_papers.sort(key=lambda x: (-(x.get("paper_scienter_score") or 0), x.get("pmcid") or ""))
        # Pick primary PI = most frequent senior PI in cluster (tie-break: highest scienter paper)
        pi_counts = Counter(p.get("senior_pi_name") or "Unknown PI" for p in member_papers)
        primary_pi_name = pi_counts.most_common(1)[0][0]
        primary_pi_id = ""
        primary_pi_orcid = ""
        for p in member_papers:
            if (p.get("senior_pi_name") or "Unknown PI") == primary_pi_name:
                primary_pi_id = p.get("senior_pi_id") or primary_pi_id
                primary_pi_orcid = p.get("senior_pi_orcid") or primary_pi_orcid
                if primary_pi_id:
                    break

        pi_names = list(
            dict.fromkeys(
                n
                for p in member_papers
                for n in [p.get("senior_pi_name"), *(c.get("name") for c in (p.get("corresponding_pis") or []))]
                if n
            )
        )
        inst_name = member_papers[0].get("institution_name") or "Unknown US Private Institution"
        inst_id = member_papers[0].get("institution_id") or ""
        inst_subtype = member_papers[0].get("entity_subtype") or "private_us"
        cluster_key_raw = f"{primary_pi_id or normalize_person_name(primary_pi_name)}|{inst_id or normalize_org_name(inst_name)}"
        cluster_id = hashlib.sha1(cluster_key_raw.encode("utf-8")).hexdigest()[:12]

        clusters.append(
            {
                "cluster_id": cluster_id,
                "primary_pi_name": primary_pi_name,
                "primary_pi_id": primary_pi_id,
                "primary_pi_orcid": primary_pi_orcid,
                "pi_names": pi_names,
                "institution_name": inst_name,
                "institution_id": inst_id,
                "institution_subtype": inst_subtype,
                "has_hhmi": any(p.get("has_hhmi") for p in member_papers),
                "papers": member_papers,
                "paper_count": len(member_papers),
                "strong_paper_count": sum(1 for p in member_papers if int(p.get("paper_scienter_score") or 0) >= 70),
                "finding_count": sum(len(p.get("findings") or []) for p in member_papers),
            }
        )

    return clusters


def compute_fca_whale_score(
    paper_count: float,
    scienter_score: float,
    realistic_single_usd: float,
    sol_realistic_single_usd: float,
    grant_citation_share: float,
    clean_bar: bool,
) -> float:
    """Composite FCA Whale Score balancing pattern, scienter, realistic dollars, SOL, and clean bar."""
    if paper_count <= 1:
        paper_mult = 1.0
    elif paper_count < 2:
        paper_mult = 1.0 + 1.6 * (paper_count - 1.0)
    elif paper_count < 3:
        paper_mult = 2.6 + 1.4 * (paper_count - 2.0)
    else:
        paper_mult = 4.0 + 0.35 * (paper_count - 3.0)

    scienter_factor = (max(0.0, min(100.0, scienter_score)) / 100.0) ** 2.2

    d = max(0.0, float(realistic_single_usd))
    if d <= 0:
        dollar_factor = 0.05
    elif d < 250_000:
        dollar_factor = 0.12 * (d / 250_000.0)
    elif d < 1_000_000:
        dollar_factor = 0.12 + 0.28 * ((d - 250_000.0) / 750_000.0)
    elif d <= 20_000_000:
        dollar_factor = 1.0 + 2.2 * (math.log10(d / 1_000_000.0) / math.log10(20.0))
    else:
        # Log-damped above $20M so umbrella giants don't drown $5M-$15M airtight R01 renewals
        dollar_factor = 3.2 + 0.45 * math.log10(d / 20_000_000.0)

    sol_ratio = (min(max(0.0, sol_realistic_single_usd), d) / d) if d > 0 else 0.0
    sol_factor = 0.45 + 0.55 * sol_ratio
    cit_share_factor = 1.0 + 0.45 * min(max(0.0, grant_citation_share), 1.0)
    bar_factor = 1.0 if clean_bar else 0.20

    return round(
        100.0 * paper_mult * scienter_factor * dollar_factor * sol_factor * cit_share_factor * bar_factor,
        2,
    )


# ---------------------------------------------------------------------------
# Database Ingestion (STRICTLY READ-ONLY)
# ---------------------------------------------------------------------------

def fetch_embargoed_findings_readonly(env_file: Path | None = None) -> list[dict[str, Any]]:
    """Read confirmed critical/high embargoed findings from PostgreSQL (READ-ONLY)."""
    import psycopg
    from psycopg.rows import dict_row

    db_url = get_setting("DATABASE_URL", env_file=env_file)
    if not db_url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")

    sql = """
        SELECT
            f.id AS finding_id,
            f.paper_id AS pmcid,
            f.category_canonical,
            f.issue_type,
            f.effective_severity,
            f.conclusion_impact,
            f.title AS finding_title,
            f.lay_title,
            f.summary AS finding_summary,
            f.lay_what_happened,
            f.has_visual_proof,
            f.has_image_compare,
            f.source_hit_id,
            sh.scanner_name,
            sh.evidence_json->>'rule' AS scanner_rule,
            p.doi,
            p.pmid,
            p.title AS paper_title,
            p.journal_canonical,
            p.year,
            p.citations,
            p.impact_grade,
            p.impact_score,
            p.is_on_pubpeer,
            p.pubpeer_comment_count,
            p.pubpeer_url,
            p.is_retracted,
            p.has_correction,
            p.has_expression_of_concern,
            COALESCE(p.embargo_reason, f.embargo_reason) AS embargo_reason
        FROM findings f
        JOIN papers p ON p.pmcid = f.paper_id
        LEFT JOIN scanner_hits sh ON sh.id = f.source_hit_id
        WHERE f.effective_verdict = 'confirmed'
          AND f.effective_severity IN ('critical', 'high')
          AND (f.is_embargoed = TRUE OR p.is_embargoed = TRUE)
        ORDER BY f.id ASC
    """
    with psycopg.connect(db_url, row_factory=dict_row, connect_timeout=20) as conn:
        conn.read_only = True
        rows = conn.execute(sql).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Stage 4B: Automated Deep Pattern Screen via blood_scanner
# ---------------------------------------------------------------------------

def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "lab"


def fetch_pi_other_oa_papers(
    session: requests.Session,
    pi_openalex_id: str,
    exclude_pmcids: set[str],
    exclude_dois: set[str],
    limit: int = 15,
    api_key: str | None = None,
    mailto: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch up to `limit` other recent OA papers with PMCIDs for a PI."""
    if not pi_openalex_id:
        return []
    author_short = pi_openalex_id.rstrip("/").split("/")[-1]
    params: dict[str, str] = {
        "filter": f"authorships.author.id:{author_short},open_access.is_oa:true,from_publication_date:2018-01-01",
        "sort": "publication_date:desc",
        "per-page": "50",
        "select": "id,doi,ids,title,publication_date,publication_year,cited_by_count,authorships",
    }
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto

    senior_candidates: list[dict[str, Any]] = []
    other_candidates: list[dict[str, Any]] = []
    try:
        resp = session.get(f"{OPENALEX_API}/works", params=params, timeout=30)
        if not resp.ok:
            return []
        for w in resp.json().get("results") or []:
            ids = w.get("ids") or {}
            pmcid = normalize_pmcid(ids.get("pmcid"))
            doi = normalize_doi(w.get("doi") or ids.get("doi"))
            pmid = normalize_pmid(ids.get("pmid"))
            if not pmcid or not pmcid.startswith("PMC"):
                continue
            if pmcid in exclude_pmcids or (doi and doi in exclude_dois):
                continue
            authorships = w.get("authorships") or []
            is_senior = any(
                ((a.get("author") or {}).get("id") or "").rstrip("/").split("/")[-1] == author_short
                and (a.get("author_position") == "last" or bool(a.get("is_corresponding")))
                for a in authorships
                if isinstance(a, dict)
            )
            rec = {
                "pmcid": pmcid,
                "doi": doi,
                "pmid": pmid,
                "title": w.get("title") or "",
                "publication_date": w.get("publication_date") or "",
                "year": w.get("publication_year"),
                "cited_by_count": int(w.get("cited_by_count") or 0),
                "is_senior_author": is_senior,
            }
            if is_senior:
                senior_candidates.append(rec)
            else:
                other_candidates.append(rec)
    except requests.RequestException as exc:
        LOG.warning("OpenAlex PI works error for %s: %s", author_short, type(exc).__name__)
    return (senior_candidates + other_candidates)[:limit]


def _download_paper_for_scan(paper: dict[str, Any], out_dir: Path) -> bool:
    """Download PMC XML/PDF/figures + publisher Source Data into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse existing assets if already downloaded
    if any(out_dir.iterdir()):
        return True
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from scripts.lib.fetch import Package

        pkg = Package(out_dir)
        pkg.fetch(
            {"pmcid": paper["pmcid"], "doi": paper.get("doi") or "", "pmid": paper.get("pmid") or ""},
            xml_only=False,
            fetch_publisher_books=True,
        )
        return any(out_dir.iterdir())
    except Exception as exc:
        LOG.warning("Fetch failed for %s: %s", paper.get("pmcid"), exc)
        return False


def run_blood_scanner_on_dir(blood_bin: Path, paper_dir: Path, mode: str = "all") -> list[dict[str, Any]]:
    """Run blood_scanner scan-paper and filter out ZERO_TP / HIGH_FP rules."""
    if not blood_bin.is_file():
        raise FileNotFoundError(f"blood_scanner binary not found at {blood_bin}")
    env = {**os.environ, "BLOOD_THREADS": os.environ.get("BLOOD_THREADS", "4")}
    try:
        proc = subprocess.run(
            [str(blood_bin), "scan-paper", str(paper_dir), "--mode", mode],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        LOG.warning("blood_scanner timed out on %s", paper_dir)
        return []
    stdout = proc.stdout.strip()
    if not stdout:
        return []
    # Parse JSON (may be single JSON object or JSON lines)
    hits: list[dict[str, Any]] = []
    try:
        parsed = json.loads(stdout)
        if isinstance(parsed, dict):
            raw_hits = parsed.get("hits") or parsed.get("findings") or parsed.get("leads") or []
        elif isinstance(parsed, list):
            raw_hits = parsed
        else:
            raw_hits = []
    except json.JSONDecodeError:
        raw_hits = []
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        if "hits" in obj and isinstance(obj["hits"], list):
                            raw_hits.extend(obj["hits"])
                        else:
                            raw_hits.append(obj)
                except json.JSONDecodeError:
                    continue
    for h in raw_hits:
        if not isinstance(h, dict):
            continue
        rule = str(h.get("rule") or h.get("detector") or h.get("scanner_name") or "").lower()
        base_rule = rule.split("/")[-1]
        if base_rule in ZERO_TP_RULES or base_rule in HIGH_FP_RULES:
            continue
        hits.append(h)
    return hits


def run_deep_pattern_screen(
    session: requests.Session,
    ranked_clusters: list[dict[str, Any]],
    deep_cache: JsonCache,
    blood_bin: Path,
    tmp_root: Path,
    top_n: int = 5,
    papers_per_pi: int = 15,
    api_key: str | None = None,
    mailto: str | None = None,
) -> dict[str, Any]:
    """Select top N clean, available, high-scienter private whales and scan sibling OA papers."""
    eligible = [
        c for c in ranked_clusters
        if c.get("exclusion_status") == "AVAILABLE"
        and c.get("clean_bar")
        and (c.get("max_scienter_score") or 0) >= 75
        and (c.get("damages", {}).get("realistic_single_usd") or 0) >= 1_000_000
        and c.get("primary_pi_id")
    ]
    targets = eligible[:top_n]
    LOG.info("Deep pattern screen targeting %d clean available whales", len(targets))

    summary: dict[str, Any] = {}
    for cluster in targets:
        cid = cluster["cluster_id"]
        if cid in deep_cache and deep_cache.get(cid, {}).get("completed"):
            summary[cid] = deep_cache.get(cid)
            continue

        pi_name = cluster["primary_pi_name"]
        pi_slug = _safe_slug(f"{pi_name}_{cid}")
        exclude_pmcids = {normalize_pmcid(p.get("pmcid")) for p in cluster["papers"]}
        exclude_dois = {normalize_doi(p.get("doi")) for p in cluster["papers"]}

        sibling_papers = fetch_pi_other_oa_papers(
            session,
            cluster["primary_pi_id"],
            exclude_pmcids=exclude_pmcids,
            exclude_dois=exclude_dois,
            limit=papers_per_pi,
            api_key=api_key,
            mailto=mailto,
        )
        LOG.info("Deep screen [%s @ %s]: found %d sibling OA papers", pi_name, cluster["institution_name"], len(sibling_papers))

        scanned_results: list[dict[str, Any]] = []
        for sp in sibling_papers:
            pdir = tmp_root / pi_slug / sp["pmcid"]
            ok = _download_paper_for_scan(sp, pdir)
            if not ok:
                scanned_results.append({**sp, "downloaded": False, "hits": []})
                continue
            hits = run_blood_scanner_on_dir(blood_bin, pdir, mode="all")
            scanned_results.append(
                {
                    **sp,
                    "downloaded": True,
                    "dir": str(pdir),
                    "hit_count": len(hits),
                    "hits": hits[:25],
                }
            )

        rec = {
            "cluster_id": cid,
            "primary_pi_name": pi_name,
            "institution_name": cluster["institution_name"],
            "sibling_papers_found": len(sibling_papers),
            "sibling_papers_downloaded": sum(1 for x in scanned_results if x["downloaded"]),
            "sibling_papers_with_hits": sum(1 for x in scanned_results if x.get("hit_count", 0) > 0),
            "results": scanned_results,
            "verified_hits": [],
            "completed": True,
            "scanned_at": datetime.now(UTC).isoformat(),
        }
        deep_cache.set(cid, rec)
        deep_cache.save()
        summary[cid] = rec
    return summary


# ---------------------------------------------------------------------------
# Report Generation (leaderboard.json & leaderboard.md)
# ---------------------------------------------------------------------------

def _fmt_usd(amount: float | int) -> str:
    val = float(amount or 0)
    if val >= 1_000_000:
        return f"${val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"${val / 1_000:.0f}K"
    return f"${val:.0f}"


def render_leaderboard_markdown(payload: dict[str, Any], top_n: int = 25) -> str:
    stats = payload["vault_summary"]
    clusters = payload["clusters"]
    available = [c for c in clusters if c["exclusion_status"] == "AVAILABLE"]
    excluded = [c for c in clusters if c["exclusion_status"] != "AVAILABLE"]

    lines: list[str] = [
        "# Automated FCA Case Intelligence Leaderboard (CONFIDENTIAL)",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "## Vault Scan Summary",
        "",
        f"- **Total confirmed critical/high embargoed findings:** {stats['total_findings']} across **{stats['distinct_papers']}** papers",
        f"- **OpenAlex resolved:** {stats['openalex_resolved']} / {stats['distinct_papers']}",
        f"- **Entity breakdown:** `{stats['entity_counts'].get('private_us', 0)}` Private U.S. 501(c)(3)/Biotech | "
        f"`{stats['entity_counts'].get('public_state_excluded', 0)}` Public State (excluded) | "
        f"`{stats['entity_counts'].get('federal_excluded', 0)}` Federal/NIH (excluded) | "
        f"`{stats['entity_counts'].get('non_us_excluded', 0)}` Non-U.S. (excluded) | "
        f"`{stats['entity_counts'].get('unknown_us', 0)}` Unknown",
        f"- **Private U.S. lab clusters:** {stats['private_cluster_count']} total "
        f"(**{stats['multi_paper_private_clusters']}** multi-paper labs already in vault; "
        f"**{stats['available_clean_clusters']}** clean-bar & unconflicted/unpitched)",
        "",
        f"## Top {top_n} Clean & Available Private-Institution FCA Whales (Counsel-Ready)",
        "",
        "| Rank | Score | Institution | Senior PI | Papers | Scienter | Exact Proof Summary | Tier-1 RPPR ($) | Tier-2 Follow-On (50% wt) | Realistic Treble Range | Post-2021 SOL | Grant Cit. Share | Bar (PubPeer/Notices) |",
        "|---:|---:|---|---|---:|---|---|---:|---:|---|---:|---:|---|",
    ]

    for idx, c in enumerate(available[:top_n], 1):
        d = c["damages"]
        t_low, t_high = d["treble_range_usd"]
        treble_str = f"{_fmt_usd(t_low)}–{_fmt_usd(t_high)}" if t_low != t_high else _fmt_usd(t_high)
        bar_str = "CLEAN (0 PP)" if c["clean_bar"] else f"TAINTED ({c['pubpeer_total_comments']} PP / {c['notice_flags']})"
        cit_str = f"{c['grant_citation_share'] * 100:.1f}%" if c["grant_citation_share"] is not None else "n/a"
        papers_label = f"{c['paper_count']}"
        if c.get("verified_pattern_hits"):
            papers_label += f" (+{len(c['verified_pattern_hits'])} new)"
        elif (c.get("deep_screen") or {}).get("verified_hits"):
            papers_label += f" (+{len(c['deep_screen']['verified_hits'])} new)"
        lines.append(
            f"| {idx} | {c['whale_score']:.1f} | {c['institution_name']} | {c['primary_pi_name']} | "
            f"{papers_label} | {c['max_scienter_score']} (Tier {c['scienter_tier']}) | {c['proof_summary']} | "
            f"{_fmt_usd(d['tier1_usd'])} | {_fmt_usd(d['tier2_weighted_usd'])} | {treble_str} | "
            f"{_fmt_usd(d['sol_realistic_single_usd'])} | {cit_str} | {bar_str} |"
        )

    lines.extend(
        [
            "",
            "## Detailed Profiles — Top 15 Clean & Available Whales",
            "",
        ]
    )
    for idx, c in enumerate(available[:15], 1):
        d = c["damages"]
        lines.append(f"### {idx}. {c['primary_pi_name']} — {c['institution_name']} (Score: {c['whale_score']:.1f})")
        lines.append(
            f"- **Tier-1 RPPR:** {_fmt_usd(d['tier1_usd'])} ({', '.join(d['tier1_core_grants']) or 'none'}) | "
            f"**Tier-2 Follow-On (raw/weighted):** {_fmt_usd(d['tier2_raw_usd'])} / {_fmt_usd(d['tier2_weighted_usd'])} "
            f"({', '.join(d['tier2_core_grants']) or 'none'}) | **Realistic Single:** {_fmt_usd(d['realistic_single_usd'])} | "
            f"**Treble:** {_fmt_usd(d['realistic_treble_usd'])} | **Post-2021 SOL Single:** {_fmt_usd(d['sol_realistic_single_usd'])}"
        )
        lines.append(
            f"- **Bar Check:** {'CLEAN (PubPeer=0, no retraction/correction)' if c['clean_bar'] else 'TAINTED'} | "
            f"**Grant Citation Share:** {c['grant_citation_share'] * 100:.1f}% | "
            f"**Umbrella Capped:** {'Yes' if d['umbrella_capped'] else 'No'}"
        )
        for p in c["papers"]:
            lines.append(
                f"  - `{p['pmcid']}` (PMID `{p.get('pmid') or 'n/a'}`, DOI `{p.get('doi') or 'n/a'}`, "
                f"PMCID live `{p.get('pmcid_live_date') or 'n/a'}`, cites `{p.get('citations', 0)}`, "
                f"Scienter `{p['paper_scienter_score']}`): {p.get('proof_summary') or p.get('title', '')[:120]} "
                f"[Grants: {', '.join(p.get('official_core_projects') or []) or 'none'}]"
            )
        for vh in (c.get("deep_screen") or {}).get("verified_hits") or []:
            lines.append(
                f"  - **[NEW VERIFIED PATTERN HIT]** `{vh['pmcid']}` (PMID `{vh.get('pmid') or 'n/a'}`, "
                f"DOI `{vh.get('doi') or 'n/a'}`, PubPeer `{vh.get('pubpeer_comments', 0)}`): "
                f"{vh.get('proof_summary', '')} [Grants: {', '.join(vh.get('official_core_projects') or []) or 'none'}]"
            )
        lines.append("")

    lines.extend(
        [
            "## Previously Pitched / Conflicted Private-Institution Clusters",
            "",
            "| Status | Score | Institution | Senior PI | Papers | Scienter | Realistic Single ($) | Realistic Treble ($) | Notes |",
            "|---|---:|---|---|---:|---|---:|---:|---|",
        ]
    )
    for c in excluded[:25]:
        d = c["damages"]
        lines.append(
            f"| `{c['exclusion_status']}` | {c['whale_score']:.1f} | {c['institution_name']} | "
            f"{c['primary_pi_name']} | {c['paper_count']} | {c['max_scienter_score']} (Tier {c['scienter_tier']}) | "
            f"{_fmt_usd(d['realistic_single_usd'])} | {_fmt_usd(d['realistic_treble_usd'])} | {c['exclusion_notes']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    data_dir: Path,
    env_file: Path | None = None,
    exclusions_path: Path | None = None,
    deep_scan_top: int = 0,
    deep_scan_papers: int = 15,
    blood_bin: Path = DEFAULT_BLOOD_BIN,
    deep_scan_tmp: Path = DEFAULT_DEEP_SCAN_TMP,
    skip_crossref: bool = False,
) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    oa_cache = JsonCache(data_dir / "openalex_cache.json")
    epmc_cache = JsonCache(data_dir / "epmc_dates_cache.json")
    rep_pubs_cache = JsonCache(data_dir / "reporter_pubs_cache.json")
    rep_core_pubs_cache = JsonCache(data_dir / "reporter_core_pubs_cache.json")
    rep_proj_cache = JsonCache(data_dir / "reporter_projects_cache.json")
    bar_cache = JsonCache(data_dir / "pubpeer_crossref_cache.json")
    cit_cache = JsonCache(data_dir / "openalex_citations_cache.json")
    deep_cache = JsonCache(data_dir / "deep_screen_cache.json")

    api_key = get_setting("OPENALEX_API_KEY", env_file=env_file)
    mailto = get_setting("UNPAYWALL_EMAIL", env_file=env_file)
    session = build_http_session(f"ScienceAudit-FCA-Pipeline/1.0 ({mailto or 'research'})")

    # Stage 1: DB Read-Only Ingestion
    LOG.info("Stage 1: Reading confirmed critical/high embargoed findings (READ-ONLY)...")
    raw_rows = fetch_embargoed_findings_readonly(env_file=env_file)
    LOG.info("Loaded %d findings", len(raw_rows))

    # Group findings per paper
    papers_by_pmcid: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        pmcid = normalize_pmcid(row["pmcid"])
        if pmcid not in papers_by_pmcid:
            papers_by_pmcid[pmcid] = {
                "pmcid": pmcid,
                "doi": normalize_doi(row.get("doi")),
                "pmid": normalize_pmid(row.get("pmid")),
                "title": row.get("paper_title") or "",
                "journal": row.get("journal_canonical") or "",
                "year": row.get("year"),
                "db_citations": int(row.get("citations") or 0),
                "impact_grade": row.get("impact_grade") or "",
                "impact_score": row.get("impact_score"),
                "db_is_on_pubpeer": bool(row.get("is_on_pubpeer")),
                "db_pubpeer_comments": int(row.get("pubpeer_comment_count") or 0),
                "db_is_retracted": bool(row.get("is_retracted")),
                "db_has_correction": bool(row.get("has_correction")),
                "db_has_eoc": bool(row.get("has_expression_of_concern")),
                "embargo_reason": row.get("embargo_reason") or "",
                "findings": [],
            }
        sc_score, sc_tier, sc_tag = score_finding_scienter(row)
        papers_by_pmcid[pmcid]["findings"].append(
            {
                "finding_id": row["finding_id"],
                "category_canonical": row.get("category_canonical"),
                "issue_type": row.get("issue_type"),
                "effective_severity": row.get("effective_severity"),
                "conclusion_impact": row.get("conclusion_impact"),
                "scanner_name": row.get("scanner_name"),
                "scanner_rule": row.get("scanner_rule"),
                "title": row.get("finding_title") or "",
                "lay_title": row.get("lay_title") or "",
                "scienter_score": sc_score,
                "scienter_tier": sc_tier,
                "proof_tag": sc_tag,
            }
        )

    paper_list = list(papers_by_pmcid.values())

    # Batch OpenAlex Disambiguation
    oa_map = batch_resolve_openalex(session, paper_list, oa_cache, api_key=api_key, mailto=mailto)

    entity_counts: Counter[str] = Counter()
    for p in paper_list:
        oa_work = oa_map.get(p["pmcid"])
        info = extract_senior_and_institution(oa_work)
        p.update(info)
        if oa_work:
            p["publication_date"] = oa_work.get("publication_date") or ""
            p["citations"] = max(p["db_citations"], int(oa_work.get("cited_by_count") or 0))
            p["abstract"] = oa_work.get("abstract") or ""
            p["concepts"] = oa_work.get("concepts") or []
            p["topics"] = oa_work.get("topics") or []
            if not p["pmid"] and oa_work.get("pmid"):
                p["pmid"] = oa_work["pmid"]
        else:
            p["publication_date"] = f"{p['year']}-07-01" if p.get("year") else ""
            p["citations"] = p["db_citations"]
            p["abstract"] = ""
            p["concepts"] = []
            p["topics"] = []

        # Paper-level scienter score (multi-finding boost within same paper!)
        f_scores = [f["scienter_score"] for f in p["findings"]]
        max_f = max(f_scores) if f_scores else 0
        if len(p["findings"]) >= 2 and max_f >= 75:
            max_f = min(99, max_f + 5)
        p["paper_scienter_score"] = max_f
        p["paper_scienter_tier"] = "S" if max_f >= 95 else ("A" if max_f >= 75 else ("B" if max_f >= 40 else "C"))
        best_f = max(p["findings"], key=lambda x: x["scienter_score"])
        p["proof_summary"] = f"{best_f['proof_tag']}: {(best_f['lay_title'] or best_f['title'])[:95]}"
        entity_counts[p["entity_class"]] += 1

    private_papers = [p for p in paper_list if p["entity_class"] == "private_us"]
    LOG.info(
        "Stage 1 complete: %d papers (%d private_us, %d public_state, %d federal, %d non_us, %d unknown)",
        len(paper_list),
        entity_counts["private_us"],
        entity_counts["public_state_excluded"],
        entity_counts["federal_excluded"],
        entity_counts["non_us_excluded"],
        entity_counts["unknown_us"],
    )

    # Stage 2: Europe PMC PMCID live dates & NIH RePORTER Publications + Projects for private_us
    LOG.info("Stage 2: Fetching PMCID live dates and NIH RePORTER links for %d private_us papers...", len(private_papers))
    epmc_map = batch_fetch_epmc_dates(session, [p["pmcid"] for p in private_papers], epmc_cache)
    rep_pubs_map = batch_fetch_reporter_publications(session, [p["pmid"] for p in private_papers if p.get("pmid")], rep_pubs_cache)

    all_official_cores: set[str] = set()
    for p in private_papers:
        ep = epmc_map.get(p["pmcid"]) or {}
        p["pmcid_live_date"] = ep.get("first_index_date") or ep.get("first_pub_date") or p.get("publication_date") or ""
        links = rep_pubs_map.get(p.get("pmid") or "", [])
        cores = sorted({x["coreproject"] for x in links if x.get("coreproject")})
        p["official_core_projects"] = cores
        all_official_cores.update(cores)

    # Fetch all FY2018-FY2027 project records for officially linked core grants
    batch_fetch_projects_by_cores(session, sorted(all_official_cores), rep_proj_cache)

    # Cluster private_us papers before fetching full PI grant portfolios
    clusters = cluster_private_us_papers(private_papers)
    LOG.info(
        "Clustered %d private_us papers into %d lab clusters (%d multi-paper labs)",
        len(private_papers),
        len(clusters),
        sum(1 for c in clusters if c["paper_count"] >= 2),
    )

    # Stage 3A: Live Public-Disclosure Bar check for all private_us papers
    LOG.info("Stage 3: Running PubPeer + Crossref public-disclosure bar check...")
    bar_map = batch_check_pubpeer_and_crossref(session, private_papers, bar_cache, refresh_crossref=not skip_crossref)

    exclusions = load_exclusions(exclusions_path or (data_dir / "exclusions.json"))

    # Discover PI profile IDs from officially linked core projects, then pull PI portfolios
    LOG.info("Stage 2B: Pulling NIH RePORTER PI grant portfolios & computing realistic damages...")
    tier1_all_cores: set[str] = set()
    for idx, cluster in enumerate(clusters):
        c_papers = cluster["papers"]
        c_cores = sorted({core for p in c_papers for core in p.get("official_core_projects") or []})

        core_projects_rows: list[dict[str, Any]] = []
        for core in c_cores:
            core_projects_rows.extend(rep_proj_cache.get(f"core:{core}") or [])

        # Infer PI profile_ids from officially linked grants matching cluster PI names
        pi_profile_ids: set[int] = set()
        for proj in core_projects_rows:
            for pi in proj.get("principal_investigators") or []:
                full = pi.get("full_name") or f"{pi.get('first_name', '')} {pi.get('last_name', '')}"
                if _pi_matches_project({"principal_investigators": [pi]}, set(), cluster["pi_names"]):
                    if pi.get("profile_id") is not None:
                        pi_profile_ids.add(int(pi["profile_id"]))

        # Only fetch broader PI portfolio for multi-paper clusters OR scienter >= 65 OR linked grants
        max_sc = max(p["paper_scienter_score"] for p in c_papers)
        pi_projects_rows: list[dict[str, Any]] = []
        if cluster["paper_count"] >= 2 or max_sc >= 65 or bool(c_cores):
            pi_projects_rows = fetch_pi_projects(
                session,
                sorted(pi_profile_ids),
                cluster["primary_pi_name"],
                cluster["institution_name"],
                rep_proj_cache,
            )
        if idx % 20 == 19:
            rep_proj_cache.save()

        damages = compute_realistic_damages(
            cluster_papers=c_papers,
            projects=core_projects_rows + pi_projects_rows,
            pi_profile_ids=pi_profile_ids,
            pi_names=cluster["pi_names"],
            cluster_institution=cluster["institution_name"],
        )
        cluster["pi_profile_ids"] = sorted(pi_profile_ids)
        cluster["damages"] = damages
        tier1_all_cores.update(damages["tier1_core_grants"])

        # Scienter & Bar aggregation
        cluster["max_scienter_score"] = max_sc
        cluster["scienter_tier"] = "S" if max_sc >= 95 else ("A" if max_sc >= 75 else ("B" if max_sc >= 40 else "C"))
        best_paper = max(c_papers, key=lambda p: p["paper_scienter_score"])
        cluster["proof_summary"] = best_paper["proof_summary"]

        pp_total = 0
        notices: list[str] = []
        for p in c_papers:
            b = bar_map.get(p.get("doi") or "") or {}
            pp_live = int(b.get("pubpeer_comments", -1))
            pp_cnt = max(p["db_pubpeer_comments"], pp_live if pp_live >= 0 else 0)
            p["live_pubpeer_comments"] = pp_cnt
            p["live_is_retracted"] = bool(p["db_is_retracted"] or b.get("is_retracted"))
            p["live_has_correction"] = bool(p["db_has_correction"] or b.get("has_correction"))
            p["live_has_eoc"] = bool(p["db_has_eoc"] or b.get("has_eoc"))
            pp_total += pp_cnt
            if p["live_is_retracted"]:
                notices.append("RETRACTED")
            if p["live_has_correction"]:
                notices.append("CORRECTED")
            if p["live_has_eoc"]:
                notices.append("EOC")
        cluster["pubpeer_total_comments"] = pp_total
        cluster["notice_flags"] = ",".join(sorted(set(notices))) or "none"
        cluster["clean_bar"] = (pp_total == 0) and (not notices)

        excl_status, excl_notes = match_cluster_exclusion(cluster, exclusions)
        cluster["exclusion_status"] = excl_status
        cluster["exclusion_notes"] = excl_notes

    rep_proj_cache.save()

    # Grant Citation Share for top clusters with Tier-1 grants (so we don't fetch 50k citations for low-tier clusters)
    # Pre-score with grant_citation_share=0 to identify top ~120 clusters with Tier-1 grants
    for c in clusters:
        c["grant_citation_share"] = 0.0
        eff_paper_count = max(1, c.get("strong_paper_count", 0)) if c["max_scienter_score"] >= 70 else c["paper_count"]
        c["whale_score"] = compute_fca_whale_score(
            paper_count=eff_paper_count,
            scienter_score=c["max_scienter_score"],
            realistic_single_usd=c["damages"]["realistic_single_usd"],
            sol_realistic_single_usd=c["damages"]["sol_realistic_single_usd"],
            grant_citation_share=0.0,
            clean_bar=c["clean_bar"],
        )
    clusters.sort(key=lambda c: (-c["whale_score"], -c["damages"]["realistic_single_usd"]))

    top_tier1_cores = sorted(
        {
            core
            for c in clusters[:120]
            for core in c["damages"]["tier1_core_grants"]
        }
    )
    if top_tier1_cores:
        LOG.info("Stage 2C: Computing Grant Citation Share for %d Tier-1 core grants...", len(top_tier1_cores))
        core_pmids_map = batch_fetch_core_grant_pmids(session, top_tier1_cores, rep_core_pubs_cache)
        # Cap per-grant PMID list at 150 to avoid giant consortium citation fan-out
        sample_pmids: set[str] = set()
        for core, pm_list in core_pmids_map.items():
            if len(pm_list) <= 200:
                sample_pmids.update(pm_list)
        cit_map = batch_fetch_pmid_citations(
            session, sorted(sample_pmids), cit_cache, api_key=api_key, mailto=mailto
        )

        for c in clusters[:120]:
            t1_cores = c["damages"]["tier1_core_grants"]
            if not t1_cores:
                continue
            best_share = 0.0
            for core in t1_cores:
                grant_pmids = core_pmids_map.get(core) or []
                if not grant_pmids:
                    continue
                flagged_pmids = {
                    p["pmid"] for p in c["papers"]
                    if p.get("pmid") and core in (p.get("official_core_projects") or [])
                }
                flagged_cites = sum(
                    p.get("citations", 0) for p in c["papers"]
                    if p.get("pmid") in flagged_pmids
                )
                if len(grant_pmids) <= 200:
                    total_cites = sum(cit_map.get(pm, 0) for pm in grant_pmids)
                    total_cites = max(total_cites, flagged_cites)
                    share = (flagged_cites / total_cites) if total_cites > 0 else (len(flagged_pmids) / len(grant_pmids))
                else:
                    # Large multi-hundred paper core grant: approximate by paper share
                    share = len(flagged_pmids) / len(grant_pmids)
                if share > best_share:
                    best_share = share
            c["grant_citation_share"] = round(min(best_share, 1.0), 4)
            eff_paper_count = max(1, c.get("strong_paper_count", 0)) if c["max_scienter_score"] >= 70 else c["paper_count"]
            c["whale_score"] = compute_fca_whale_score(
                paper_count=eff_paper_count,
                scienter_score=c["max_scienter_score"],
                realistic_single_usd=c["damages"]["realistic_single_usd"],
                sol_realistic_single_usd=c["damages"]["sol_realistic_single_usd"],
                grant_citation_share=c["grant_citation_share"],
                clean_bar=c["clean_bar"],
            )

    clusters.sort(key=lambda c: (-c["whale_score"], -c["damages"]["realistic_single_usd"]))

    # Optional Stage 4B Deep Pattern Screen
    deep_results: dict[str, Any] = {}
    if deep_scan_top > 0:
        deep_results = run_deep_pattern_screen(
            session=session,
            ranked_clusters=clusters,
            deep_cache=deep_cache,
            blood_bin=blood_bin,
            tmp_root=deep_scan_tmp,
            top_n=deep_scan_top,
            papers_per_pi=deep_scan_papers,
            api_key=api_key,
            mailto=mailto,
        )
        for c in clusters:
            ds = deep_results.get(c["cluster_id"])
            if ds:
                c["deep_screen"] = {
                    "sibling_papers_found": ds.get("sibling_papers_found", 0),
                    "sibling_papers_downloaded": ds.get("sibling_papers_downloaded", 0),
                    "sibling_papers_with_hits": ds.get("sibling_papers_with_hits", 0),
                    "verified_hits": ds.get("verified_hits", []),
                }

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "vault_summary": {
            "total_findings": len(raw_rows),
            "distinct_papers": len(paper_list),
            "openalex_resolved": len(oa_map),
            "entity_counts": dict(entity_counts),
            "private_cluster_count": len(clusters),
            "multi_paper_private_clusters": sum(1 for c in clusters if c["paper_count"] >= 2),
            "available_clusters": sum(1 for c in clusters if c["exclusion_status"] == "AVAILABLE"),
            "available_clean_clusters": sum(
                1 for c in clusters if c["exclusion_status"] == "AVAILABLE" and c["clean_bar"]
            ),
        },
        "clusters": clusters,
    }

    lb_json = data_dir / "leaderboard.json"
    lb_md = data_dir / "leaderboard.md"
    lb_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lb_md.write_text(render_leaderboard_markdown(payload, top_n=25), encoding="utf-8")
    LOG.info("Wrote %s and %s", lb_json, lb_md)
    return payload


def cmd_report(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    lb_json = data_dir / "leaderboard.json"
    if not lb_json.is_file():
        raise FileNotFoundError(f"{lb_json} not found; run `run` subcommand first")
    payload = json.loads(lb_json.read_text(encoding="utf-8"))
    # Re-apply exclusions and incorporate any verified deep-screen pattern hits
    exclusions = load_exclusions(Path(args.exclusions) if args.exclusions else (data_dir / "exclusions.json"))
    deep_cache = JsonCache(data_dir / "deep_screen_cache.json")
    for c in payload.get("clusters") or []:
        st, notes = match_cluster_exclusion(c, exclusions)
        c["exclusion_status"] = st
        c["exclusion_notes"] = notes
        ds = deep_cache.get(c["cluster_id"])
        if isinstance(ds, dict):
            vh = ds.get("verified_hits") or []
            c["deep_screen"] = {
                "sibling_papers_found": ds.get("sibling_papers_found", 0),
                "sibling_papers_downloaded": ds.get("sibling_papers_downloaded", 0),
                "sibling_papers_with_hits": ds.get("sibling_papers_with_hits", 0),
                "verified_hits": vh,
            }
            if vh:
                clean_new = sum(1 for h in vh if int(h.get("pubpeer_comments") or 0) == 0)
                eff_count = max(1, c.get("strong_paper_count", c["paper_count"])) + len(vh)
                # Keep cluster clean_bar based on primary clean_bar; only clean_new boosts full clean pattern
                c["whale_score"] = compute_fca_whale_score(
                    paper_count=eff_count if clean_new > 0 else max(1, c.get("strong_paper_count", c["paper_count"])) + 0.5 * len(vh),
                    scienter_score=c["max_scienter_score"],
                    realistic_single_usd=c["damages"]["realistic_single_usd"],
                    sol_realistic_single_usd=c["damages"]["sol_realistic_single_usd"],
                    grant_citation_share=c["grant_citation_share"],
                    clean_bar=c["clean_bar"],
                )
    payload["clusters"].sort(key=lambda c: (-c["whale_score"], -c["damages"]["realistic_single_usd"]))
    lb_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lb_md = data_dir / "leaderboard.md"
    lb_md.write_text(render_leaderboard_markdown(payload, top_n=args.top), encoding="utf-8")
    LOG.info("Regenerated %s and %s", lb_json, lb_md)


def cmd_deep_screen(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    lb_json = data_dir / "leaderboard.json"
    if not lb_json.is_file():
        raise FileNotFoundError(f"{lb_json} not found; run `run` subcommand first")
    payload = json.loads(lb_json.read_text(encoding="utf-8"))
    env_file = Path(args.env_file) if args.env_file else None
    api_key = get_setting("OPENALEX_API_KEY", env_file=env_file)
    mailto = get_setting("UNPAYWALL_EMAIL", env_file=env_file)
    session = build_http_session(f"ScienceAudit-FCA-Pipeline/1.0 ({mailto or 'research'})")
    deep_cache = JsonCache(data_dir / "deep_screen_cache.json")
    run_deep_pattern_screen(
        session=session,
        ranked_clusters=payload.get("clusters") or [],
        deep_cache=deep_cache,
        blood_bin=Path(args.blood_bin),
        tmp_root=Path(args.tmp_dir),
        top_n=args.top,
        papers_per_pi=args.papers_per_pi,
        api_key=api_key,
        mailto=mailto,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Confidential cache/output dir (gitignored)")
    parser.add_argument("--env-file", default=None, help="Optional path to .env.local")
    parser.add_argument("--exclusions", default=None, help="Optional path to exclusions.json")
    parser.add_argument("--verbose", action="store_true")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run Stages 1-4 and write leaderboard outputs")
    p_run.add_argument("--deep-scan-top", type=int, default=0, help="Run deep pattern scan on top N available whales")
    p_run.add_argument("--papers-per-pi", type=int, default=15, help="Max sibling OA papers per PI in deep scan")
    p_run.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN), help="Path to blood_scanner binary")
    p_run.add_argument("--tmp-dir", default=str(DEFAULT_DEEP_SCAN_TMP), help="Scratch dir for deep scan downloads")
    p_run.add_argument("--skip-crossref", action="store_true", help="Skip live Crossref calls (use DB notices + PubPeer)")

    p_deep = sub.add_parser("deep-screen", help="Run deep pattern screen on cached leaderboard")
    p_deep.add_argument("--top", type=int, default=5, help="Number of top clean available whales to deep-screen")
    p_deep.add_argument("--papers-per-pi", type=int, default=15)
    p_deep.add_argument("--blood-bin", default=str(DEFAULT_BLOOD_BIN))
    p_deep.add_argument("--tmp-dir", default=str(DEFAULT_DEEP_SCAN_TMP))

    p_rep = sub.add_parser("report", help="Regenerate leaderboard.md from cached leaderboard.json")
    p_rep.add_argument("--top", type=int, default=25)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.command == "run":
        run_pipeline(
            data_dir=Path(args.data_dir),
            env_file=Path(args.env_file) if args.env_file else None,
            exclusions_path=Path(args.exclusions) if args.exclusions else None,
            deep_scan_top=args.deep_scan_top,
            deep_scan_papers=args.papers_per_pi,
            blood_bin=Path(args.blood_bin),
            deep_scan_tmp=Path(args.tmp_dir),
            skip_crossref=args.skip_crossref,
        )
    elif args.command == "deep-screen":
        cmd_deep_screen(args)
    elif args.command == "report":
        cmd_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
