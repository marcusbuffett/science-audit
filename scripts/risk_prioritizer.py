#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "httpx>=0.27",
#   "joblib>=1.4",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "psycopg[binary]>=3.2",
#   "scikit-learn>=1.5",
# ]
# ///
"""Expected-Impact Risk-Marker Prioritizer for Audit Science.

Trains calibrated GBDT models from the 44,986-paper exposure-controlled risk study
and live confirmed-author contagion graph, enriches queued papers in batches via
OpenAlex, persists paper-level risk profiles in `paper_risk_profiles`, and
materializes modality-aware `expected_impact` onto `scanner_hits` (and pre-scan
expected impact for Stage-5 Discovery / unscanned candidates).

Usage:
  uv run scripts/risk_prioritizer.py init-schema
  uv run scripts/risk_prioritizer.py train
  uv run scripts/risk_prioritizer.py seed-cache
  uv run scripts/risk_prioritizer.py enrich-queue --limit 45000
  uv run scripts/risk_prioritizer.py score-queue
  uv run scripts/risk_prioritizer.py score-discovery --limit 50000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
import psycopg
from psycopg.rows import dict_row
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_queue_cli import (
    ALL_ACTIVE_RULES,
    CROSS_PAPER_RULES,
    HIGH_PRECISION_OPEN_DATA_RULES,
    LOW_IMPACT_REPORTING_RULES,
    ZERO_TP_RULES,
    _rule_reviews,
)

MODEL_DIR = REPO_ROOT / "data_tmp" / "risk_model"
MODEL_PATH = MODEL_DIR / "scorer.joblib"
DEFAULT_STUDY_DIR = Path(
    "/home/marcus/.t3/userdata/providers/antigravity/"
    "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
    "antigravity-acp/brain/cc69d153-a88b-4a57-b498-5c0240a607f6/scratch/risk_markers"
)

HOSP_RE = re.compile(
    r"\b(hospital|medical center|medical centre|clinic|infirmary|cancer center|"
    r"cancer centre|health center|health centre|sanatorium|polyclinic|hopital|"
    r"hôpital|klinikum|krankenhaus)\b",
    re.I,
)
NIH_RE = re.compile(
    r"\b(national institutes of health|nih|national cancer institute|"
    r"national science foundation|nsf|department of defense|darpa|cdc|va |veterans affairs)\b",
    re.I,
)
NSFC_RE = re.compile(
    r"\b(national natural science foundation of china|nsfc|national key r&d|"
    r"national key research and development|china postdoctoral|"
    r"ministry of science and technology of the people)\b",
    re.I,
)
EU_RE = re.compile(
    r"\b(european research council|horizon 2020|horizon europe|european commission|"
    r"wellcome trust|medical research council|ukri|deutsche forschungsgemeinschaft|"
    r"dfg|anr|inserm|cnrs|swiss national science|swedish research council|cancer research uk)\b",
    re.I,
)
CORP_RE = re.compile(
    r"\b(pfizer|novartis|roche|merck|astrazeneca|sanofi|glaxosmithkline|gsk|"
    r"johnson & johnson|janssen|eli lilly|abbvie|bristol[- ]myers|amgen|gilead|"
    r"biogen|moderna|regeneron|bayer|boehringer|takeda|genentech|novo nordisk|"
    r"inc\.|corp\.|ltd\.|pharma|therapeutics|biosciences|biotech)\b",
    re.I,
)

OA_SELECT = (
    "id,doi,publication_year,cited_by_count,referenced_works_count,type,"
    "authorships,primary_topic,funders,open_access,countries_distinct_count,"
    "institutions_distinct_count"
)

JOURNAL_ALIASES: dict[str, str] = {
    "sci rep": "Scientific Reports",
    "scientific reports": "Scientific Reports",
    "nat commun": "Nature Communications",
    "nature communications": "Nature Communications",
    "plos one": "PLOS ONE",
    "nat med": "Nature Medicine",
    "nature medicine": "Nature Medicine",
    "nat biotechnol": "Nature Biotechnology",
    "nature biotechnology": "Nature Biotechnology",
    "nat genet": "Nature Genetics",
    "nature genetics": "Nature Genetics",
    "nat neurosci": "Nature Neuroscience",
    "nature neuroscience": "Nature Neuroscience",
    "nat immunol": "Nature Immunology",
    "nature immunology": "Nature Immunology",
    "nat cell biol": "Nature Cell Biology",
    "nature cell biology": "Nature Cell Biology",
    "nat chem biol": "Nature Chemical Biology",
    "nature chemical biology": "Nature Chemical Biology",
    "nat methods": "Nature Methods",
    "nature methods": "Nature Methods",
    "nat metab": "Nature Metabolism",
    "nature metabolism": "Nature Metabolism",
    "nat cancer": "Nature Cancer",
    "nature cancer": "Nature Cancer",
    "nat aging": "Nature Aging",
    "nature aging": "Nature Aging",
    "nat microbiol": "Nature Microbiology",
    "nature microbiology": "Nature Microbiology",
    "nat biomed eng": "Nature Biomedical Engineering",
    "nature biomedical engineering": "Nature Biomedical Engineering",
    "nat struct mol biol": "Nature Structural & Molecular Biology",
    "nature structural & molecular biology": "Nature Structural & Molecular Biology",
    "cell death dis": "Cell Death & Disease",
    "cell death & disease": "Cell Death & Disease",
    "cell death and disease": "Cell Death & Disease",
    "cell rep": "Cell Reports",
    "cell reports": "Cell Reports",
    "cell metab": "Cell Metabolism",
    "cell metabolism": "Cell Metabolism",
    "cell stem cell": "Cell Stem Cell",
    "mol cell": "Molecular Cell",
    "molecular cell": "Molecular Cell",
    "sci adv": "Science Advances",
    "science advances": "Science Advances",
    "plos biol": "PLOS Biology",
    "plos biology": "PLOS Biology",
    "plos genet": "PLOS Genetics",
    "plos genetics": "PLOS Genetics",
    "plos pathog": "PLOS Pathogens",
    "plos pathogens": "PLOS Pathogens",
    "embo j": "EMBO Journal",
    "the embo journal": "EMBO Journal",
    "embo mol med": "EMBO Molecular Medicine",
    "embo rep": "EMBO Reports",
    "nucleic acids res": "Nucleic Acids Research",
    "nucleic acids research": "Nucleic Acids Research",
    "genome biol": "Genome Biology",
    "genome biology": "Genome Biology",
    "j clin invest": "Journal of Clinical Investigation",
    "journal of clinical investigation": "Journal of Clinical Investigation",
    "proc natl acad sci u s a": "PNAS",
    "pnas": "PNAS",
    "oncotarget": "Oncotarget",
    "theranostics": "Theranostics",
    "elife": "eLife",
    "nature": "Nature",
    "science": "Science",
    "science translational medicine": "Science Translational Medicine",
    "sci transl med": "Science Translational Medicine",
    "science immunology": "Science Immunology",
    "sci immunol": "Science Immunology",
    "cell": "Cell",
    "cancer cell": "Cancer Cell",
    "immunity": "Immunity",
    "neuron": "Neuron",
    "new england journal of medicine": "New England Journal of Medicine",
    "the new england journal of medicine": "New England Journal of Medicine",
    "n engl j med": "New England Journal of Medicine",
    "nejm": "New England Journal of Medicine",
    "the lancet": "The Lancet",
    "lancet": "The Lancet",
    "the lancet oncology": "The Lancet Oncology",
    "lancet oncol": "The Lancet Oncology",
    "the lancet neurology": "The Lancet Neurology",
    "lancet neurol": "The Lancet Neurology",
    "the lancet infectious diseases": "The Lancet Infectious Diseases",
    "lancet infect dis": "The Lancet Infectious Diseases",
    "jama": "JAMA",
    "oncogene": "Oncogene",
    "mol cancer": "Molecular Cancer",
    "molecular cancer": "Molecular Cancer",
    "j exp clin cancer res": "Journal of Experimental & Clinical Cancer Research",
    "front oncol": "Frontiers in Oncology",
    "front immunol": "Frontiers in Immunology",
    "int j mol sci": "International Journal of Molecular Sciences",
    "cancers (basel)": "Cancers",
    "cancers": "Cancers",
}

PRESTIGIOUS_NORM: set[str] = {
    "Nature",
    "Nature Medicine",
    "Nature Biotechnology",
    "Nature Genetics",
    "Nature Neuroscience",
    "Nature Immunology",
    "Nature Cell Biology",
    "Nature Chemical Biology",
    "Nature Methods",
    "Nature Metabolism",
    "Nature Cancer",
    "Nature Aging",
    "Nature Microbiology",
    "Nature Biomedical Engineering",
    "Nature Structural & Molecular Biology",
    "Nature Communications",
    "Cell",
    "Cell Reports",
    "Cell Metabolism",
    "Cell Stem Cell",
    "Cell Death & Disease",
    "Cancer Cell",
    "Immunity",
    "Neuron",
    "Molecular Cell",
    "Science",
    "Science Translational Medicine",
    "Science Immunology",
    "Science Advances",
    "New England Journal of Medicine",
    "The Lancet",
    "The Lancet Oncology",
    "The Lancet Neurology",
    "The Lancet Infectious Diseases",
    "JAMA",
    "eLife",
    "PLOS Biology",
    "PLOS Genetics",
    "PLOS Pathogens",
    "EMBO Journal",
    "EMBO Molecular Medicine",
    "EMBO Reports",
    "Nucleic Acids Research",
    "Genome Biology",
    "Journal of Clinical Investigation",
    "PNAS",
    "Oncogene",
    "Molecular Cancer",
    "Theranostics",
}

FLAGSHIP_VENUES_NORM: set[str] = {
    "Nature",
    "Science",
    "Cell",
    "New England Journal of Medicine",
    "The Lancet",
    "JAMA",
    "Nature Medicine",
    "Nature Biotechnology",
    "Nature Genetics",
    "Nature Immunology",
    "Nature Neuroscience",
    "Nature Cell Biology",
    "Nature Cancer",
    "Cancer Cell",
    "Immunity",
    "Neuron",
    "Molecular Cell",
    "Cell Metabolism",
    "Cell Stem Cell",
    "Science Translational Medicine",
    "Science Immunology",
    "The Lancet Oncology",
    "The Lancet Neurology",
    "The Lancet Infectious Diseases",
}

CROSS_PAPER_PREFIXES = ("batch_v17/cross_paper_", "batch_v16/cross_paper_")
CROSS_PAPER_MULTIPLIER = 3.5

IMAGE_PREFIXES = ("batch_v21/", "batch_v12/", "batch_v13/", "batch_v17/cross_paper_image")
IMAGE_EXACT = {
    "batch_v3/sift_overlap",
    "batch_v3/sub_band_clone",
    "batch_v3/panel_reuse",
    "batch_v3/vertical_splice",
    "batch_v3/fluorescence",
    "batch_v3/blot_speckle",
    "batch_v3/facs_constellation",
    "batch_v3/pdf_duplicate_xobject_image",
    "batch_v3/pdf_duplicate_trace",
    "batch_v3/pdf_duplicate_dot_cloud",
    "batch_v16/supp_pdf_sift_overlap",
    "batch_v16/supp_pdf_phash_overlap",
}
REAGENT_RULES = {
    "batch_v3/wrong_gene_primers",
    "batch_v3/wrong_gene_knockdown",
    "batch_v3/identical_fwd_rev_primer",
    "batch_v5/duplicate_reagent_sequence",
    "batch_v14/misidentified_cell_line_claim",
    "batch_v14/mouse_wrong_gene_primer_or_shrna",
}
STAT_RULES = {
    "batch_v7/fraction_pct_mismatch",
    "batch_v7/arm_sum_mismatch",
    "batch_v7/youden_mismatch",
    "batch_v7/pooled_outside_subgroups",
    "batch_v7/tp_fp_tn_fn_rate_mismatch",
    "batch_v3/prevalence",
    "batch_v3/accuracy_outside_sens_spec",
    "batch_v3/effect_outside_ci",
    "batch_v4/statcheck_p",
    "batch_v4/regression_exp_beta",
    "batch_v4/f1_exceeds_harmonic_bound",
    "batch_v4/regression_ratio_ci",
    "batch_v5/repeated_stat_collision",
    "batch_v11/fig_vs_sd_phantom_significance",
    "batch_v11/vector_dot_phantom_pvalue",
    "batch_v11/rct_bolland_categorical_and_variance_balance",
    "batch_v16/km_impossible_step_lattice",
}
SD_PREFIXES = ("batch_v8/", "batch_v9/", "batch_v10/", "batch_v15/", "batch_v16/cross_paper_", "batch_v19/", "batch_v20/")
SD_EXACT = {
    "batch_v3/duplicate_column",
    "batch_v3/trace_clone",
    "batch_v3/raw_replicate_formula",
    "batch_v3/additive_offset",
    "batch_v3/multiplicative_offset",
    "batch_v3/exact_midpoint",
    "batch_v3/identical_difference_vectors",
    "batch_v3/precision_cliff_splice",
    "batch_v3/duplicate_replicate_block",
    "batch_v3/fractional_tail_clone",
    "batch_v3/multiset_permutation_clone",
    "batch_v3/microdata_duplicate_rows",
    "batch_v5/affine_replicate_formula",
    "batch_v6/seeded_stream_affine",
    "batch_v14/xlsx_hidden_row_pvalue_flip",
    "batch_v14/xlsx_very_hidden_sheet",
    "batch_v14/ipd_verbatim_patient_clones",
    "batch_v16/prng_deep_stream",
    "batch_v16/noisy_rescaled_copy",
}


def load_env_var(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    env_file = REPO_ROOT / ".env.local"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{name}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def load_database_url() -> str:
    val = load_env_var("DATABASE_URL")
    if val:
        return val
    raise RuntimeError("DATABASE_URL not found in environment or .env.local")


def db_connect() -> psycopg.Connection:
    return psycopg.connect(load_database_url(), row_factory=dict_row)


def normalize_journal(j: str | None) -> str:
    if not j:
        return "Unknown"
    s = re.sub(r"\s+", " ", j.strip())
    k = re.sub(r"[.:]+$", "", s).lower()
    return JOURNAL_ALIASES.get(k, s)


def scanner_modality(scanner_name: str | None) -> str:
    s = (scanner_name or "").strip()
    if not s:
        return "other"
    if s in REAGENT_RULES:
        return "reagent"
    if s in STAT_RULES:
        return "stats"
    if s in IMAGE_EXACT or any(s.startswith(p) for p in IMAGE_PREFIXES):
        return "image"
    if s in SD_EXACT or any(s.startswith(p) for p in SD_PREFIXES):
        return "sd_prng"
    return "other"


def topic_tag(title: str | None) -> str:
    t = title or ""
    if re.search(r"\b(lncrna|mirna|microrna|circrna|mir-\d+)\b", t, re.I):
        return "ncRNA"
    if re.search(r"\b(ferroptosis|cuproptosis|pyroptosis|pan-cancer|nomogram)\b", t, re.I):
        return "Oncology_hype_nomogram"
    if re.search(r"\bmendelian randomization\b", t, re.I):
        return "Mendelian_randomization"
    if re.search(r"\b(deep learning|machine learning|neural network|convolutional|radiomics|artificial intelligence)\b", t, re.I):
        return "AI_ML_radiomics"
    if re.search(r"\b(meta-analysis|systematic review)\b", t, re.I):
        return "Meta_analysis"
    if re.search(r"\b(randomized|randomised|clinical trial|placebo-controlled)\b", t, re.I):
        return "Clinical_trial_RCT"
    if re.search(r"\b(single-cell|scrna-seq|spatial transcriptomics)\b", t, re.I):
        return "Single_cell_omics"
    if re.search(r"\b(retrospective|cohort study|case-control)\b", t, re.I):
        return "Observational_retro"
    return "Other"


def derive_inst_profile(oa: dict[str, Any]) -> str:
    if not oa:
        return "unknown"
    if oa.get("any_comp"):
        return "industry_involved"
    if oa.get("pure_hosp"):
        return "pure_hospital"
    if oa.get("any_hosp") and oa.get("any_univ"):
        return "hospital_plus_univ"
    if oa.get("any_hosp"):
        return "other_hospital"
    if oa.get("any_univ"):
        return "pure_university"
    return "gov_nonprofit_other"


def derive_fund_profile(oa: dict[str, Any]) -> str:
    if not oa:
        return "unknown"
    if int(oa.get("n_funders") or 0) == 0:
        return "no_funder_listed"
    if oa.get("fund_corp"):
        return "corporate_pharma"
    if oa.get("fund_nih"):
        return "us_nih_federal"
    if oa.get("fund_nsfc"):
        return "cn_nsfc_national"
    if oa.get("fund_eu"):
        return "eu_uk_public"
    return "other_funder"


def year_band(year: int | float | None) -> str:
    if year is None or (isinstance(year, float) and math.isnan(year)):
        return "unknown"
    y = int(year)
    if y <= 2015:
        return "<=2015"
    if y <= 2019:
        return "2016-2019"
    if y <= 2022:
        return "2020-2022"
    return "2023-2026"


def turnaround_band(days: float | None) -> str:
    if days is None or (isinstance(days, float) and math.isnan(days)):
        return "missing"
    d = float(days)
    if d < 0:
        return "missing"
    if d <= 21:
        return "<21d_fast"
    if d <= 45:
        return "21-45d"
    if d <= 90:
        return "46-90d"
    if d <= 180:
        return "91-180d"
    return ">180d"


def extract_openalex_work(w: dict[str, Any]) -> dict[str, Any]:
    doi = (w.get("doi") or "").replace("https://doi.org/", "").strip().lower()
    auths = w.get("authorships") or []
    n_authors = len(auths)
    first_c = last_c = corr_c = None
    all_countries: set[str] = set()
    all_inst_names: list[str] = []
    author_ids: list[str] = []
    first_aid = last_aid = corr_aid = None
    any_hosp = any_univ = any_comp = False
    n_inst_total = n_inst_hosp = 0

    for idx, a in enumerate(auths):
        aid = (a.get("author") or {}).get("id")
        if aid:
            aid_short = aid.rsplit("/", 1)[-1]
            author_ids.append(aid_short)
            if idx == 0:
                first_aid = aid_short
            if idx == n_authors - 1:
                last_aid = aid_short
            if a.get("is_corresponding") and not corr_aid:
                corr_aid = aid_short
        cs = [c for c in (a.get("countries") or []) if c]
        all_countries.update(cs)
        if idx == 0 and cs:
            first_c = cs[0]
        if idx == n_authors - 1 and cs:
            last_c = cs[0]
        if a.get("is_corresponding") and cs and not corr_c:
            corr_c = cs[0]
        for inst in a.get("institutions") or []:
            n_inst_total += 1
            itype = inst.get("type") or ""
            iname = inst.get("display_name") or ""
            if iname:
                all_inst_names.append(iname)
            if itype == "healthcare" or HOSP_RE.search(iname):
                n_inst_hosp += 1
                any_hosp = True
            if itype == "education":
                any_univ = True
            if itype == "company":
                any_comp = True

    if not corr_c:
        corr_c = last_c or first_c
    if not corr_aid:
        corr_aid = last_aid or first_aid
    pure_hosp = n_inst_total > 0 and n_inst_hosp == n_inst_total
    pt = w.get("primary_topic") or {}
    funders = [f.get("display_name") or "" for f in (w.get("funders") or [])]
    f_blob = " | ".join(funders)
    return {
        "doi": doi,
        "oa_id": (w.get("id") or "").rsplit("/", 1)[-1],
        "oa_year": w.get("publication_year"),
        "oa_cites": w.get("cited_by_count"),
        "oa_refs": w.get("referenced_works_count"),
        "oa_field": (pt.get("field") or {}).get("display_name") or "Unknown",
        "n_authors": n_authors,
        "n_countries": w.get("countries_distinct_count") or len(all_countries),
        "n_institutions": w.get("institutions_distinct_count") or len(set(all_inst_names)),
        "corr_country": corr_c or "Unknown",
        "any_hosp": any_hosp,
        "pure_hosp": pure_hosp,
        "any_univ": any_univ,
        "any_comp": any_comp,
        "corr_aid": corr_aid,
        "author_ids": author_ids[:40],
        "n_funders": len(funders),
        "fund_nih": bool(NIH_RE.search(f_blob)),
        "fund_nsfc": bool(NSFC_RE.search(f_blob)),
        "fund_eu": bool(EU_RE.search(f_blob)),
        "fund_corp": bool(CORP_RE.search(f_blob)) or any_comp,
    }


CAT_COLS_FULL = [
    "corr_country",
    "inst_profile",
    "fund_profile",
    "topic_tag",
    "oa_field",
    "year_band",
    "journal_norm",
    "scanner_modality",
    "scanner_name",
]
NUM_COLS_FULL = [
    "intl_collab",
    "log_authors",
    "log_cites_vel",
    "log_refs",
    "has_source_data",
    "repeat_corr_author",
    "repeat_any_author",
    "is_high_impact",
]

CAT_COLS_PRESCAN = [
    "corr_country",
    "inst_profile",
    "fund_profile",
    "topic_tag",
    "oa_field",
    "year_band",
    "journal_norm",
]
NUM_COLS_PRESCAN = [
    "intl_collab",
    "log_authors",
    "log_cites_vel",
    "log_refs",
    "has_source_data",
    "repeat_corr_author",
    "repeat_any_author",
    "is_high_impact",
]


def _encode_matrix(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    enc: OrdinalEncoder | None = None,
) -> tuple[np.ndarray, OrdinalEncoder]:
    cat_df = df[cat_cols].fillna("Unknown").astype(str)
    if enc is None:
        enc = OrdinalEncoder(
            max_categories=120,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        X_cat = enc.fit_transform(cat_df)
    else:
        X_cat = enc.transform(cat_df)
    X_num = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return np.hstack([X_cat.astype(np.float32), X_num]), enc


def _fit_hgb(X: np.ndarray, y: np.ndarray, n_cat: int) -> tuple[HistGradientBoostingClassifier, float, float, float]:
    cat_mask = [i < n_cat for i in range(X.shape[1])]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        clf = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=30,
            l2_regularization=1.0,
            categorical_features=cat_mask,
            random_state=42,
        )
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    auc = float(roc_auc_score(y, oof))
    order = np.argsort(-oof)
    t10 = float(y[order[: max(1, len(y) // 10)]].mean())
    b50 = float(y[order[len(y) // 2 :]].mean())
    final_clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=cat_mask,
        random_state=42,
    )
    final_clf.fit(X, y)
    return final_clf, auc, t10, b50


def scoreable_rules() -> list[str]:
    return sorted(set(ALL_ACTIVE_RULES) - set(ZERO_TP_RULES))


def is_cross_paper_rule(scanner_name: str | None) -> bool:
    s = (scanner_name or "").strip()
    return s in CROSS_PAPER_RULES or any(s.startswith(p) for p in CROSS_PAPER_PREFIXES)


def rule_baseline_p_eff(
    scanner_name: str,
    scanner_priors: dict[str, dict[str, Any]] | None = None,
) -> float:
    prior = (scanner_priors or {}).get(scanner_name)
    if isinstance(prior, dict) and int(prior.get("n") or 0) >= 5:
        p_out = float(prior.get("p_out") or 0.0)
        p_conf = float(prior.get("p_conf") or 0.0)
        return max(0.01, 0.85 * p_out + 0.15 * p_conf)
    if is_cross_paper_rule(scanner_name):
        return 0.76
    if scanner_name in HIGH_PRECISION_OPEN_DATA_RULES:
        return 0.25
    if scanner_name in LOW_IMPACT_REPORTING_RULES:
        return 0.03
    return 0.15


def live_recent_yield_cap(
    scanner_name: str,
    live_reviews: dict[str, dict[str, Any]] | None,
) -> tuple[float | None, float]:
    row = (live_reviews or {}).get(scanner_name)
    if not row:
        return None, 1.0
    rates: list[float] = []
    rev_14d = int(row.get("reviewed_14d") or 0)
    prom_14d = int(row.get("promoted_14d") or 0)
    if rev_14d >= 80:
        rates.append((prom_14d + 0.5) / (rev_14d + 2.0))
    rev_48h = int(row.get("reviewed_48h") or 0)
    prom_48h = int(row.get("promoted_48h") or 0)
    if rev_48h >= 80:
        rates.append((prom_48h + 0.5) / (rev_48h + 2.0))
    if not rates:
        return None, 1.0
    live_rate = min(rates)
    penalty = 0.35 if row.get("reason") else 1.0
    return live_rate, penalty


def compute_effective_probability(
    p_out: float,
    p_conf: float,
    scanner_name: str,
    *,
    eff_cites: int,
    journal_norm: str,
    is_big_pharma: bool = False,
    has_blast_radius: bool = False,
    scanner_priors: dict[str, dict[str, Any]] | None = None,
    live_reviews: dict[str, dict[str, Any]] | None = None,
) -> float:
    raw = 0.85 * float(p_out) + 0.15 * float(p_conf)
    is_protected = (
        int(eff_cites or 0) >= 100
        or journal_norm in FLAGSHIP_VENUES_NORM
        or is_big_pharma
        or has_blast_radius
    )
    p_eff = max(raw, rule_baseline_p_eff(scanner_name, scanner_priors)) if is_protected else raw
    live_cap, penalty = live_recent_yield_cap(scanner_name, live_reviews)
    if live_cap is not None:
        p_eff = min(p_eff, live_cap) * penalty
    return p_eff


def compute_impact_weight(
    eff_cites: int,
    year: int | None,
    journal_norm: str,
    has_clinical_link: bool,
    *,
    has_blast_radius: bool = False,
    is_big_pharma: bool = False,
) -> tuple[float, float]:
    y = int(year) if year and 1980 <= int(year) <= 2027 else 2022
    age = max(1, 2026 - y)
    cites = max(0, int(eff_cites or 0))
    cite_vel = float(cites) / age

    cites_term = 1.0 + (cites**0.65) / 8.0
    vel_term = 1.0 + 0.25 * (cite_vel**0.5)

    if journal_norm in FLAGSHIP_VENUES_NORM:
        venue_mult = 2.0
    elif journal_norm in PRESTIGIOUS_NORM:
        venue_mult = 1.45
    else:
        venue_mult = 1.0

    clin_mult = 1.45 if has_clinical_link else 1.0
    if has_blast_radius:
        clin_mult *= 1.35
    if is_big_pharma:
        clin_mult *= 1.25

    impact = cites_term * (0.55 + 0.45 * vel_term) * venue_mult * clin_mult

    # Suppress ignored bottom-of-the-barrel older papers
    is_prest = journal_norm in PRESTIGIOUS_NORM
    if (
        not is_prest
        and not has_clinical_link
        and not has_blast_radius
        and not is_big_pharma
        and y <= 2024
        and cite_vel < 0.5
        and cites < 10
    ):
        impact *= 0.25
    return max(0.1, impact), cite_vel


def modality_multiplier(
    modality: str,
    scanner_name: str,
    corr_country: str,
    cite_vel: float,
    repeat_corr: bool,
    repeat_any: bool,
    hit_score: float | None,
    email_class: str | None = None,
    t_band: str | None = None,
    n_graphics: int | None = None,
    n_supps: int | None = None,
    llm_high: bool | None = None,
) -> float:
    mult = 1.0
    if is_cross_paper_rule(scanner_name):
        mult *= CROSS_PAPER_MULTIPLIER
    if repeat_corr:
        mult *= 1.35
    elif repeat_any:
        mult *= 1.12
    if modality == "image" and corr_country == "JP":
        mult *= 0.65
    if modality == "sd_prng" and cite_vel >= 40.0:
        mult *= 1.30
    if scanner_name.startswith("batch_v21/"):
        mult *= 1.25
    # Neutral (1.0) when XML is absent; applies exposure-controlled study multipliers when present.
    if email_class == "cn_free_webmail":
        mult *= 1.23
    if modality == "image" and t_band == "21-45d":
        mult *= 1.45
    elif modality == "sd_prng" and t_band == ">180d":
        mult *= 1.15
    if modality == "sd_prng" and llm_high:
        mult *= 1.25
    if modality == "image" and n_graphics is not None and n_graphics > 8:
        mult *= max(0.65, 1.0 - 0.10 * (math.log1p(n_graphics) - math.log1p(8)))
    if n_supps is not None and n_supps > 6:
        mult *= max(0.75, 1.0 - 0.08 * (math.log1p(n_supps) - math.log1p(6)))
    if hit_score is not None and math.isfinite(hit_score) and hit_score > 0:
        s_norm = min(1.0, max(0.0, hit_score / 100.0 if hit_score > 1.5 else hit_score))
        mult *= 0.92 + 0.16 * s_norm
    return mult


def cmd_init_schema(_args: argparse.Namespace) -> int:
    with db_connect() as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_risk_profiles (
                    pmcid TEXT PRIMARY KEY,
                    doi TEXT,
                    oa_cites INTEGER,
                    oa_year INTEGER,
                    oa_refs INTEGER,
                    cite_vel DOUBLE PRECISION,
                    corr_country TEXT,
                    inst_profile TEXT,
                    fund_profile TEXT,
                    intl_collab BOOLEAN,
                    n_authors INTEGER,
                    oa_field TEXT,
                    topic_tag TEXT,
                    journal_norm TEXT,
                    corr_aid TEXT,
                    author_ids TEXT[],
                    repeat_corr_author BOOLEAN DEFAULT FALSE,
                    repeat_any_author BOOLEAN DEFAULT FALSE,
                    email_class TEXT,
                    turnaround_band TEXT,
                    n_graphics INTEGER,
                    n_supps INTEGER,
                    llm_high BOOLEAN,
                    p_prescan_outcome DOUBLE PRECISION,
                    p_prescan_confirmed DOUBLE PRECISION,
                    impact_weight DOUBLE PRECISION,
                    expected_impact_prescan DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_prp_doi ON paper_risk_profiles (lower(doi)) WHERE doi IS NOT NULL AND doi <> ''"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_prp_exp_impact ON paper_risk_profiles (expected_impact_prescan DESC NULLS LAST)"
            )
            cur.execute("ALTER TABLE scanner_hits ADD COLUMN IF NOT EXISTS expected_impact DOUBLE PRECISION")
            cur.execute(
                """
                CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_scanner_hits_new_expected_impact
                ON scanner_hits (expected_impact DESC NULLS LAST, id DESC)
                WHERE status = 'new' AND NOT is_private
                """
            )
    print(json.dumps({"ok": True, "schema": "ready"}))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    study_dir = Path(args.study_dir)
    oa_by_doi: dict[str, dict[str, Any]] = {}
    with (study_dir / "openalex.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("doi"):
                oa_by_doi[r["doi"].lower()] = r

    xml_by_pid: dict[str, dict[str, Any]] = {}
    xml_path = study_dir / "pmc_xml.jsonl"
    if xml_path.exists():
        with xml_path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("paper_id"):
                    xml_by_pid[r["paper_id"]] = r

    # Build live confirmed-paper DOI set from DB as well so repeat-author sets are up to date.
    live_conf_dois: set[str] = set()
    with db_connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT lower(COALESCE(p.doi, g.doi)) AS doi
            FROM findings f
            LEFT JOIN papers p ON p.pmcid = f.paper_id
            LEFT JOIN grade_s_candidates g ON g.pmcid = f.paper_id
            WHERE f.effective_verdict = 'confirmed'
              AND COALESCE(p.doi, g.doi, '') <> ''
            """
        )
        for r in cur.fetchall():
            live_conf_dois.add(r["doi"])

    cohort: list[dict[str, Any]] = []
    with (study_dir / "cohort.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            cohort.append(json.loads(line))

    # Count confirmed author occurrences across all confirmed papers (cohort + live DB)
    confirmed_corr_counts: Counter[str] = Counter()
    confirmed_any_counts: Counter[str] = Counter()
    seen_conf_dois: set[str] = set()
    for c in cohort:
        if c.get("is_confirmed"):
            d = (c.get("doi") or "").lower()
            if d and d not in seen_conf_dois:
                seen_conf_dois.add(d)
                oa = oa_by_doi.get(d)
                if oa:
                    if oa.get("corr_aid"):
                        confirmed_corr_counts[oa["corr_aid"]] += 1
                    for aid in set(oa.get("author_ids") or []):
                        confirmed_any_counts[aid] += 1
    for d in live_conf_dois - seen_conf_dois:
        oa = oa_by_doi.get(d)
        if oa:
            if oa.get("corr_aid"):
                confirmed_corr_counts[oa["corr_aid"]] += 1
            for aid in set(oa.get("author_ids") or []):
                confirmed_any_counts[aid] += 1

    rows: list[dict[str, Any]] = []
    for c in cohort:
        if not (c.get("is_confirmed") or c.get("is_dismissed_ctrl")):
            continue
        d = (c.get("doi") or "").lower()
        oa = oa_by_doi.get(d)
        if not oa:
            continue
        xm = xml_by_pid.get(c["paper_id"], {})
        is_conf = int(bool(c.get("is_confirmed")))
        prom_s = sorted(set(c.get("promoted_scanners") or []))
        dism_s = sorted(set(c.get("dismissed_scanners") or []))
        top_s = (prom_s[0] if prom_s else (dism_s[0] if dism_s else "none"))
        year = c.get("year") or oa.get("oa_year")
        cites = max(int(c.get("citations") or 0), int(oa.get("oa_cites") or 0))
        age = max(1, 2026 - int(year)) if year and 1980 <= int(year) <= 2027 else 4
        cvel = cites / age
        corr_aid = oa.get("corr_aid")
        aids = set(oa.get("author_ids") or [])
        # Leak-free out-of-paper author contagion feature
        rep_corr = int(bool(corr_aid and (confirmed_corr_counts[corr_aid] - is_conf) >= 1))
        rep_any = int(any((confirmed_any_counts[a] - is_conf) >= 1 for a in aids))
        llm_v = xm.get("llm_per_10k")
        llm_hi = float(llm_v >= 5.0 and (year or 0) >= 2023) if llm_v is not None else np.nan

        rows.append(
            {
                "y_conf": is_conf,
                "y_out": int(bool(c.get("changes_outcome"))),
                "corr_country": oa.get("corr_country") or "Unknown",
                "inst_profile": derive_inst_profile(oa),
                "fund_profile": derive_fund_profile(oa),
                "topic_tag": topic_tag(c.get("title")),
                "oa_field": oa.get("oa_field") or "Unknown",
                "year_band": year_band(year),
                "journal_norm": normalize_journal(c.get("journal")),
                "scanner_modality": scanner_modality(top_s),
                "scanner_name": top_s,
                "email_class": xm.get("email_class") or "Unknown",
                "turnaround_band": turnaround_band(xm.get("days_rec_to_acc")),
                "intl_collab": float((oa.get("n_countries") or 0) >= 2),
                "log_authors": math.log1p(max(0, int(oa.get("n_authors") or 0))),
                "log_cites_vel": math.log1p(max(0.0, cvel)),
                "log_refs": math.log1p(max(0, int(oa.get("oa_refs") or 0))),
                "has_source_data": float(bool(c.get("has_source_data"))),
                "repeat_corr_author": float(rep_corr),
                "repeat_any_author": float(rep_any),
                "is_high_impact": float(cites >= 50 or cvel >= 10.0),
                "log_graphics": math.log1p(max(0, int(xm["n_graphics"]))) if xm.get("n_graphics") is not None else np.nan,
                "log_supps": math.log1p(max(0, int(xm["n_supps"]))) if xm.get("n_supps") is not None else np.nan,
                "llm_high": llm_hi,
            }
        )

    df = pd.DataFrame(rows)
    X_full, enc_full = _encode_matrix(df, CAT_COLS_FULL, NUM_COLS_FULL)
    clf_conf, auc_conf, t10_conf, b50_conf = _fit_hgb(X_full, df["y_conf"].to_numpy(dtype=np.int32), len(CAT_COLS_FULL))

    out_mask = (df["y_out"] == 1) | (df["y_conf"] == 0)
    clf_out, auc_out, t10_out, b50_out = _fit_hgb(
        X_full[out_mask], df.loc[out_mask, "y_out"].to_numpy(dtype=np.int32), len(CAT_COLS_FULL)
    )

    X_pre, enc_pre = _encode_matrix(df, CAT_COLS_PRESCAN, NUM_COLS_PRESCAN)
    clf_pre_conf, auc_pconf, t10_pconf, b50_pconf = _fit_hgb(
        X_pre, df["y_conf"].to_numpy(dtype=np.int32), len(CAT_COLS_PRESCAN)
    )
    clf_pre_out, auc_pout, t10_pout, b50_pout = _fit_hgb(
        X_pre[out_mask], df.loc[out_mask, "y_out"].to_numpy(dtype=np.int32), len(CAT_COLS_PRESCAN)
    )

    # Also compute scanner-level baseline rates for unscored/fallback rows
    scanner_priors = (
        df.groupby("scanner_name")
        .agg(n=("y_conf", "size"), p_conf=("y_conf", "mean"), p_out=("y_out", "mean"))
        .to_dict(orient="index")
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_train": len(df),
        "enc_full": enc_full,
        "clf_conf": clf_conf,
        "clf_out": clf_out,
        "enc_pre": enc_pre,
        "clf_pre_conf": clf_pre_conf,
        "clf_pre_out": clf_pre_out,
        "confirmed_corr_aids": set(confirmed_corr_counts.keys()),
        "confirmed_any_aids": set(confirmed_any_counts.keys()),
        "scanner_priors": scanner_priors,
        "metrics": {
            "full_confirmed": {"auc": round(auc_conf, 4), "top10": round(t10_conf, 4), "bot50": round(b50_conf, 4), "lift": round(t10_conf / max(b50_conf, 1e-6), 2)},
            "full_outcome": {"auc": round(auc_out, 4), "top10": round(t10_out, 4), "bot50": round(b50_out, 4), "lift": round(t10_out / max(b50_out, 1e-6), 2)},
            "prescan_confirmed": {"auc": round(auc_pconf, 4), "top10": round(t10_pconf, 4), "bot50": round(b50_pconf, 4), "lift": round(t10_pconf / max(b50_pconf, 1e-6), 2)},
            "prescan_outcome": {"auc": round(auc_pout, 4), "top10": round(t10_pout, 4), "bot50": round(b50_pout, 4), "lift": round(t10_pout / max(b50_pout, 1e-6), 2)},
        },
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(json.dumps({"ok": True, "model_path": str(MODEL_PATH), "n_train": len(df), "confirmed_corr_aids": len(bundle["confirmed_corr_aids"]), "confirmed_any_aids": len(bundle["confirmed_any_aids"]), "metrics": bundle["metrics"]}, indent=2))
    return 0


def _upsert_profiles(conn: psycopg.Connection, rows: list[tuple[Any, ...]]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO paper_risk_profiles (
            pmcid, doi, oa_cites, oa_year, oa_refs, cite_vel, corr_country,
            inst_profile, fund_profile, intl_collab, n_authors, oa_field,
            topic_tag, journal_norm, corr_aid, author_ids,
            repeat_corr_author, repeat_any_author,
            email_class, turnaround_band, n_graphics, n_supps, llm_high,
            updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s,
            %s, %s, %s, %s, %s,
            NOW()
        )
        ON CONFLICT (pmcid) DO UPDATE SET
            doi = COALESCE(EXCLUDED.doi, paper_risk_profiles.doi),
            oa_cites = COALESCE(EXCLUDED.oa_cites, paper_risk_profiles.oa_cites),
            oa_year = COALESCE(EXCLUDED.oa_year, paper_risk_profiles.oa_year),
            oa_refs = COALESCE(EXCLUDED.oa_refs, paper_risk_profiles.oa_refs),
            cite_vel = COALESCE(EXCLUDED.cite_vel, paper_risk_profiles.cite_vel),
            corr_country = COALESCE(EXCLUDED.corr_country, paper_risk_profiles.corr_country),
            inst_profile = COALESCE(EXCLUDED.inst_profile, paper_risk_profiles.inst_profile),
            fund_profile = COALESCE(EXCLUDED.fund_profile, paper_risk_profiles.fund_profile),
            intl_collab = COALESCE(EXCLUDED.intl_collab, paper_risk_profiles.intl_collab),
            n_authors = COALESCE(EXCLUDED.n_authors, paper_risk_profiles.n_authors),
            oa_field = COALESCE(EXCLUDED.oa_field, paper_risk_profiles.oa_field),
            topic_tag = COALESCE(EXCLUDED.topic_tag, paper_risk_profiles.topic_tag),
            journal_norm = COALESCE(EXCLUDED.journal_norm, paper_risk_profiles.journal_norm),
            corr_aid = COALESCE(EXCLUDED.corr_aid, paper_risk_profiles.corr_aid),
            author_ids = COALESCE(EXCLUDED.author_ids, paper_risk_profiles.author_ids),
            repeat_corr_author = EXCLUDED.repeat_corr_author,
            repeat_any_author = EXCLUDED.repeat_any_author,
            email_class = COALESCE(EXCLUDED.email_class, paper_risk_profiles.email_class),
            turnaround_band = COALESCE(EXCLUDED.turnaround_band, paper_risk_profiles.turnaround_band),
            n_graphics = COALESCE(EXCLUDED.n_graphics, paper_risk_profiles.n_graphics),
            n_supps = COALESCE(EXCLUDED.n_supps, paper_risk_profiles.n_supps),
            llm_high = COALESCE(EXCLUDED.llm_high, paper_risk_profiles.llm_high),
            updated_at = NOW()
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    return len(rows)


def _profile_tuple(
    pmcid: str,
    doi: str | None,
    title: str | None,
    journal: str | None,
    db_year: int | None,
    db_cites: int | None,
    oa: dict[str, Any],
    xm: dict[str, Any] | None,
    conf_corr: set[str],
    conf_any: set[str],
) -> tuple[Any, ...]:
    oa_year = oa.get("oa_year")
    oa_cites = oa.get("oa_cites")
    y = oa_year or db_year or 2022
    eff_cites = max(int(db_cites or 0), int(oa_cites or 0))
    cvel = eff_cites / max(1, 2026 - int(y))
    corr_aid = oa.get("corr_aid")
    aids = list(oa.get("author_ids") or [])[:40]
    rep_corr = bool(corr_aid and corr_aid in conf_corr)
    rep_any = any(a in conf_any for a in aids)
    xm = xm or {}
    llm_v = xm.get("llm_per_10k")
    llm_hi = bool(llm_v >= 5.0 and int(y) >= 2023) if llm_v is not None else None
    return (
        pmcid,
        (doi or oa.get("doi") or "").lower() or None,
        int(oa_cites) if oa_cites is not None else None,
        int(oa_year) if oa_year is not None else None,
        int(oa["oa_refs"]) if oa.get("oa_refs") is not None else None,
        round(cvel, 4),
        oa.get("corr_country") or "Unknown",
        derive_inst_profile(oa),
        derive_fund_profile(oa),
        bool((oa.get("n_countries") or 0) >= 2),
        int(oa.get("n_authors") or 0),
        oa.get("oa_field") or "Unknown",
        topic_tag(title),
        normalize_journal(journal),
        corr_aid,
        aids,
        rep_corr,
        rep_any,
        xm.get("email_class"),
        turnaround_band(xm.get("days_rec_to_acc")) if xm.get("days_rec_to_acc") is not None else None,
        int(xm["n_graphics"]) if xm.get("n_graphics") is not None else None,
        int(xm["n_supps"]) if xm.get("n_supps") is not None else None,
        llm_hi,
    )


def cmd_seed_cache(args: argparse.Namespace) -> int:
    bundle = joblib.load(MODEL_PATH)
    conf_corr: set[str] = bundle["confirmed_corr_aids"]
    conf_any: set[str] = bundle["confirmed_any_aids"]
    study_dir = Path(args.study_dir)

    oa_by_doi: dict[str, dict[str, Any]] = {}
    with (study_dir / "openalex.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("doi"):
                oa_by_doi[r["doi"].lower()] = r
    xml_by_pid: dict[str, dict[str, Any]] = {}
    if (study_dir / "pmc_xml.jsonl").exists():
        with (study_dir / "pmc_xml.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("paper_id"):
                    xml_by_pid[r["paper_id"]] = r

    rows: list[tuple[Any, ...]] = []
    with (study_dir / "cohort.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            c = json.loads(line)
            d = (c.get("doi") or "").lower()
            oa = oa_by_doi.get(d)
            if not oa:
                continue
            rows.append(
                _profile_tuple(
                    c["paper_id"],
                    d,
                    c.get("title"),
                    c.get("journal"),
                    c.get("year"),
                    c.get("citations"),
                    oa,
                    xml_by_pid.get(c["paper_id"]),
                    conf_corr,
                    conf_any,
                )
            )
    inserted = 0
    with db_connect() as conn:
        for i in range(0, len(rows), 2000):
            inserted += _upsert_profiles(conn, rows[i : i + 2000])
    print(json.dumps({"ok": True, "seeded_profiles": inserted}))
    return 0


async def _fetch_openalex_dois(dois: list[str], concurrency: int = 10) -> dict[str, dict[str, Any]]:
    batches = [dois[i : i + 50] for i in range(0, len(dois), 50)]
    sem = asyncio.Semaphore(concurrency)
    results: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    done = 0
    errors = 0
    budget_exhausted = False
    api_key = load_env_var("OPENALEX_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(
        timeout=30.0,
        headers=headers,
        limits=httpx.Limits(max_connections=concurrency * 2),
    ) as client:
        async def fetch_batch(batch: list[str]) -> None:
            nonlocal done, errors, budget_exhausted
            if budget_exhausted:
                return
            url = "https://api.openalex.org/works"
            params = {
                "filter": "doi:" + "|".join(batch),
                "per-page": 50,
                "select": OA_SELECT,
                "mailto": "research@audit.science",
            }
            async with sem:
                for attempt in range(4):
                    if budget_exhausted:
                        return
                    try:
                        r = await client.get(url, params=params)
                        if r.status_code == 200:
                            for w in r.json().get("results", []):
                                ex = extract_openalex_work(w)
                                if ex["doi"]:
                                    results[ex["doi"]] = ex
                            break
                        if r.status_code == 429 and "daily_budget" in (r.text or ""):
                            budget_exhausted = True
                            errors += 1
                            print("  OpenAlex daily_budget exhausted; stopping cleanly.", flush=True)
                            break
                        if r.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(0.5 * (2**attempt))
                        else:
                            errors += 1
                            break
                    except Exception:
                        await asyncio.sleep(0.5 * (2**attempt))
                else:
                    errors += 1
                done += 1
                if done % 100 == 0 or done == len(batches):
                    print(
                        f"  OpenAlex {done}/{len(batches)} batches ({len(results):,} matched, {errors} err) in {time.time() - t0:.1f}s",
                        flush=True,
                    )

        await asyncio.gather(*(fetch_batch(b) for b in batches))
    return results


def cmd_enrich_queue(args: argparse.Namespace) -> int:
    bundle = joblib.load(MODEL_PATH)
    conf_corr: set[str] = bundle["confirmed_corr_aids"]
    conf_any: set[str] = bundle["confirmed_any_aids"]

    rules = scoreable_rules()
    zero_tp = list(ZERO_TP_RULES)

    with db_connect() as conn, conn.cursor() as cur:
        if args.scope == "discovery":
            cur.execute(
                """
                SELECT g.pmcid, lower(g.doi) AS doi, g.title, g.journal, g.year, COALESCE(g.citations, 0) AS citations
                FROM grade_s_candidates g
                LEFT JOIN paper_risk_profiles prp ON prp.pmcid = g.pmcid
                WHERE g.scan_status = 'scanned_clean'
                  AND NOT COALESCE(g.is_private, FALSE)
                  AND NOT COALESCE((g.impact_signals->>'discovery_done')::boolean, FALSE)
                  AND COALESCE(g.doi, '') <> ''
                  AND prp.pmcid IS NULL
                  AND (COALESCE(g.citations, 0) >= 80 OR g.has_source_data)
                ORDER BY COALESCE(g.citations, 0) DESC, g.pmcid
                LIMIT %s
                """,
                (args.limit,),
            )
        else:
            cur.execute(
                """
                WITH active_papers AS (
                    SELECT DISTINCT ON (sh.paper_id)
                           sh.paper_id AS pmcid,
                           lower(COALESCE(NULLIF(g.doi, ''), p.doi, '')) AS doi,
                           COALESCE(NULLIF(g.title, ''), p.title, '') AS title,
                           COALESCE(NULLIF(g.journal, ''), p.journal_canonical, '') AS journal,
                           COALESCE(g.year, p.year) AS year,
                           COALESCE(g.citations, p.citations, 0) AS citations,
                           (sh.scanner_name LIKE 'batch_v21/%%') AS is_v21,
                           (
                               jsonb_array_length(COALESCE(g.citing_ncts, '[]'::jsonb)) > 0
                               OR jsonb_array_length(COALESCE(g.guideline_pmids, '[]'::jsonb)) > 0
                           ) AS has_clin
                    FROM scanner_hits sh
                    LEFT JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
                    LEFT JOIN papers p ON p.pmcid = sh.paper_id
                    LEFT JOIN paper_risk_profiles prp ON prp.pmcid = sh.paper_id
                    WHERE sh.status = 'new'
                      AND NOT sh.is_private
                      AND NOT (sh.scanner_name = ANY(%s))
                      AND (
                          sh.scanner_name = ANY(%s)
                          OR COALESCE((sh.source_metadata->>'breaking_flagship')::boolean, FALSE)
                          OR COALESCE((sh.evidence_json->>'breaking_flagship')::boolean, FALSE)
                      )
                      AND prp.pmcid IS NULL
                      AND COALESCE(NULLIF(g.doi, ''), p.doi, '') <> ''
                    ORDER BY sh.paper_id, (sh.scanner_name LIKE 'batch_v21/%%') DESC, sh.score DESC
                )
                SELECT pmcid, doi, title, journal, year, citations
                FROM active_papers
                ORDER BY has_clin DESC, is_v21 DESC, (citations >= 50) DESC,
                         (citations::float / GREATEST(1, 2026 - COALESCE(year, 2022))) DESC,
                         citations DESC
                LIMIT %s
                """,
                (zero_tp, rules, args.limit),
            )
        todo = [dict(r) for r in cur.fetchall()]

    if not todo:
        print(json.dumps({"ok": True, "enriched": 0, "note": "nothing missing"}))
        return 0

    dois = sorted({r["doi"] for r in todo if r["doi"]})
    print(f"Enriching {len(todo):,} papers ({len(dois):,} unique DOIs) via OpenAlex...", flush=True)
    oa_map = asyncio.run(_fetch_openalex_dois(dois, concurrency=args.concurrency))

    upserts: list[tuple[Any, ...]] = []
    for r in todo:
        oa = oa_map.get(r["doi"])
        if not oa:
            continue
        upserts.append(
            _profile_tuple(
                r["pmcid"],
                r["doi"],
                r["title"],
                r["journal"],
                r["year"],
                r["citations"],
                oa,
                None,
                conf_corr,
                conf_any,
            )
        )

    written = 0
    with db_connect() as conn:
        for i in range(0, len(upserts), 2000):
            written += _upsert_profiles(conn, upserts[i : i + 2000])
    print(json.dumps({"ok": True, "requested": len(todo), "matched_and_written": written}))
    return 0


def cmd_score_queue(args: argparse.Namespace) -> int:
    bundle = joblib.load(MODEL_PATH)
    enc_full: OrdinalEncoder = bundle["enc_full"]
    clf_conf: HistGradientBoostingClassifier = bundle["clf_conf"]
    clf_out: HistGradientBoostingClassifier = bundle["clf_out"]
    scanner_priors: dict[str, dict[str, Any]] = bundle.get("scanner_priors") or {}

    rules = scoreable_rules()
    zero_tp = list(ZERO_TP_RULES)

    t0 = time.time()
    with db_connect() as conn, conn.cursor() as cur:
        live_reviews = _rule_reviews(conn)
        cur.execute(
            """
            SELECT sh.id,
                   sh.paper_id,
                   sh.scanner_name,
                   sh.score,
                   (
                       COALESCE((sh.source_metadata->>'breaking_flagship')::boolean, FALSE)
                       OR COALESCE((sh.evidence_json->>'breaking_flagship')::boolean, FALSE)
                   ) AS is_breaking_flagship,
                   COALESCE((sh.source_metadata->>'breaking_tier')::int, 2) AS breaking_tier,
                   COALESCE(NULLIF(g.title, ''), p.title, '') AS title,
                   COALESCE(NULLIF(g.journal, ''), p.journal_canonical, '') AS journal,
                   COALESCE(g.year, p.year) AS db_year,
                   COALESCE(g.citations, p.citations, 0) AS db_cites,
                   COALESCE(g.has_source_data, FALSE) AS has_source_data,
                   COALESCE(g.impact_signals ? 'big_pharma', FALSE) AS is_big_pharma,
                   COALESCE(g.impact_signals ? 'blast_radius', FALSE) AS has_blast_radius,
                   (
                       jsonb_array_length(COALESCE(g.citing_ncts, '[]'::jsonb)) > 0
                       OR jsonb_array_length(COALESCE(g.guideline_pmids, '[]'::jsonb)) > 0
                       OR jsonb_array_length(COALESCE(g.fda_clearances, '[]'::jsonb)) > 0
                   ) AS has_clin,
                   prp.oa_cites,
                   prp.oa_year,
                   prp.oa_refs,
                   prp.corr_country,
                   prp.inst_profile,
                   prp.fund_profile,
                   prp.intl_collab,
                   prp.n_authors,
                   prp.oa_field,
                   prp.topic_tag AS prp_topic,
                   prp.journal_norm AS prp_jnorm,
                   prp.repeat_corr_author,
                   prp.repeat_any_author,
                   prp.email_class,
                   prp.turnaround_band,
                   prp.n_graphics,
                   prp.n_supps,
                   prp.llm_high
            FROM scanner_hits sh
            LEFT JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
            LEFT JOIN papers p ON p.pmcid = sh.paper_id
            LEFT JOIN paper_risk_profiles prp ON prp.pmcid = sh.paper_id
            WHERE sh.status = 'new'
              AND NOT sh.is_private
              AND NOT (sh.scanner_name = ANY(%s))
              AND (
                  sh.scanner_name = ANY(%s)
                  OR COALESCE((sh.source_metadata->>'breaking_flagship')::boolean, FALSE)
                  OR COALESCE((sh.evidence_json->>'breaking_flagship')::boolean, FALSE)
              )
            """,
            (zero_tp, rules),
        )
        rows = cur.fetchall()

    if not rows:
        print(json.dumps({"ok": True, "scored": 0}))
        return 0

    feat_rows: list[dict[str, Any]] = []
    meta_rows: list[tuple[Any, ...]] = []
    enriched_n = 0

    for r in rows:
        has_oa = r["corr_country"] is not None
        if has_oa:
            enriched_n += 1
        jnorm = r["prp_jnorm"] or normalize_journal(r["journal"])
        year = r["oa_year"] or r["db_year"]
        eff_cites = max(int(r["db_cites"] or 0), int(r["oa_cites"] or 0))
        is_big_pharma = bool(r["is_big_pharma"])
        has_blast_radius = bool(r["has_blast_radius"])
        impact, cvel = compute_impact_weight(
            eff_cites,
            year,
            jnorm,
            bool(r["has_clin"]),
            has_blast_radius=has_blast_radius,
            is_big_pharma=is_big_pharma,
        )
        mod = scanner_modality(r["scanner_name"])
        cc = r["corr_country"] or "Unknown"
        rep_corr = bool(r["repeat_corr_author"])
        rep_any = bool(r["repeat_any_author"])

        feat_rows.append(
            {
                "corr_country": cc,
                "inst_profile": r["inst_profile"] or "unknown",
                "fund_profile": r["fund_profile"] or "unknown",
                "topic_tag": r["prp_topic"] or topic_tag(r["title"]),
                "oa_field": r["oa_field"] or "Unknown",
                "year_band": year_band(year),
                "journal_norm": jnorm,
                "scanner_modality": mod,
                "scanner_name": r["scanner_name"],
                "email_class": r["email_class"] or "Unknown",
                "turnaround_band": r["turnaround_band"] or "missing",
                "intl_collab": float(r["intl_collab"]) if r["intl_collab"] is not None else np.nan,
                "log_authors": math.log1p(max(0, int(r["n_authors"]))) if r["n_authors"] is not None else np.nan,
                "log_cites_vel": math.log1p(max(0.0, cvel)),
                "log_refs": math.log1p(max(0, int(r["oa_refs"]))) if r["oa_refs"] is not None else np.nan,
                "has_source_data": float(bool(r["has_source_data"])),
                "repeat_corr_author": float(rep_corr),
                "repeat_any_author": float(rep_any),
                "is_high_impact": float(eff_cites >= 50 or cvel >= 10.0),
                "log_graphics": math.log1p(max(0, int(r["n_graphics"]))) if r["n_graphics"] is not None else np.nan,
                "log_supps": math.log1p(max(0, int(r["n_supps"]))) if r["n_supps"] is not None else np.nan,
                "llm_high": float(r["llm_high"]) if r["llm_high"] is not None else np.nan,
            }
        )
        meta_rows.append(
            (
                int(r["id"]),
                impact,
                cvel,
                mod,
                r["scanner_name"],
                cc,
                rep_corr,
                rep_any,
                r["score"],
                r["email_class"],
                r["turnaround_band"],
                r["n_graphics"],
                r["n_supps"],
                r["llm_high"],
                bool(r["is_breaking_flagship"]),
                int(r["breaking_tier"] or 2),
                eff_cites,
                jnorm,
                is_big_pharma,
                has_blast_radius,
            )
        )

    df_f = pd.DataFrame(feat_rows)
    X, _ = _encode_matrix(df_f, CAT_COLS_FULL, NUM_COLS_FULL, enc=enc_full)
    p_conf = clf_conf.predict_proba(X)[:, 1]
    p_out = clf_out.predict_proba(X)[:, 1]

    updates: list[tuple[float, int]] = []
    scores_arr: list[float] = []
    for i, (
        hid,
        impact,
        cvel,
        mod,
        sname,
        cc,
        rep_corr,
        rep_any,
        hscore,
        ecls,
        tband,
        ngr,
        nsup,
        lhi,
        is_brk,
        brk_tier,
        eff_cites,
        jnorm,
        is_big_pharma,
        has_blast_radius,
    ) in enumerate(meta_rows):
        p_eff = compute_effective_probability(
            float(p_out[i]),
            float(p_conf[i]),
            sname,
            eff_cites=eff_cites,
            journal_norm=jnorm,
            is_big_pharma=is_big_pharma,
            has_blast_radius=has_blast_radius,
            scanner_priors=scanner_priors,
            live_reviews=live_reviews,
        )
        mult = modality_multiplier(mod, sname, cc, cvel, rep_corr, rep_any, hscore, ecls, tband, ngr, nsup, lhi)
        ei = round(impact * p_eff * mult, 6)
        if is_brk:
            floor = 100.0 if brk_tier == 1 else 75.0
            ei = round(max(ei, floor + min(9.9, ei)), 6)
        updates.append((ei, hid))
        scores_arr.append(ei)

    # Batch-update scanner_hits via unnest for speed
    with db_connect() as conn, conn.cursor() as cur:
        for i in range(0, len(updates), 5000):
            chunk = updates[i : i + 5000]
            vals = [x[0] for x in chunk]
            ids = [x[1] for x in chunk]
            cur.execute(
                """
                UPDATE scanner_hits sh
                SET expected_impact = v.ei
                FROM (SELECT unnest(%s::bigint[]) AS id, unnest(%s::double precision[]) AS ei) v
                WHERE sh.id = v.id
                """,
                (ids, vals),
            )
        conn.commit()

    arr = np.array(scores_arr)
    print(
        json.dumps(
            {
                "ok": True,
                "scored_hits": len(updates),
                "oa_enriched_hits": enriched_n,
                "pct_enriched": round(100.0 * enriched_n / max(1, len(updates)), 1),
                "p50": round(float(np.median(arr)), 4),
                "p90": round(float(np.percentile(arr, 90)), 4),
                "p99": round(float(np.percentile(arr, 99)), 4),
                "max": round(float(np.max(arr)), 4),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        )
    )
    return 0


def cmd_score_discovery(_args: argparse.Namespace) -> int:
    bundle = joblib.load(MODEL_PATH)
    enc_pre: OrdinalEncoder = bundle["enc_pre"]
    clf_pre_conf: HistGradientBoostingClassifier = bundle["clf_pre_conf"]
    clf_pre_out: HistGradientBoostingClassifier = bundle["clf_pre_out"]

    with db_connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT prp.pmcid,
                   prp.oa_cites,
                   prp.oa_year,
                   prp.oa_refs,
                   prp.corr_country,
                   prp.inst_profile,
                   prp.fund_profile,
                   prp.intl_collab,
                   prp.n_authors,
                   prp.oa_field,
                   prp.topic_tag,
                   prp.journal_norm,
                   prp.repeat_corr_author,
                   prp.repeat_any_author,
                   prp.email_class,
                   prp.turnaround_band,
                   prp.n_graphics,
                   prp.n_supps,
                   prp.llm_high,
                   COALESCE(g.citations, 0) AS db_cites,
                   g.year AS db_year,
                   COALESCE(g.has_source_data, FALSE) AS has_source_data,
                   COALESCE(g.impact_signals ? 'big_pharma', FALSE) AS is_big_pharma,
                   COALESCE(g.impact_signals ? 'blast_radius', FALSE) AS has_blast_radius,
                   (
                       jsonb_array_length(COALESCE(g.citing_ncts, '[]'::jsonb)) > 0
                       OR jsonb_array_length(COALESCE(g.guideline_pmids, '[]'::jsonb)) > 0
                       OR jsonb_array_length(COALESCE(g.fda_clearances, '[]'::jsonb)) > 0
                   ) AS has_clin
            FROM paper_risk_profiles prp
            LEFT JOIN grade_s_candidates g ON g.pmcid = prp.pmcid
            """
        )
        rows = cur.fetchall()

    if not rows:
        print(json.dumps({"ok": True, "scored_profiles": 0}))
        return 0

    feat_rows = []
    meta = []
    for r in rows:
        jnorm = r["journal_norm"] or "Unknown"
        y = r["oa_year"] or r["db_year"]
        eff_cites = max(int(r["db_cites"] or 0), int(r["oa_cites"] or 0))
        impact, cvel = compute_impact_weight(
            eff_cites,
            y,
            jnorm,
            bool(r["has_clin"]),
            has_blast_radius=bool(r["has_blast_radius"]),
            is_big_pharma=bool(r["is_big_pharma"]),
        )
        rep_corr = bool(r["repeat_corr_author"])
        rep_any = bool(r["repeat_any_author"])
        feat_rows.append(
            {
                "corr_country": r["corr_country"] or "Unknown",
                "inst_profile": r["inst_profile"] or "unknown",
                "fund_profile": r["fund_profile"] or "unknown",
                "topic_tag": r["topic_tag"] or "Other",
                "oa_field": r["oa_field"] or "Unknown",
                "year_band": year_band(y),
                "journal_norm": jnorm,
                "email_class": r["email_class"] or "Unknown",
                "turnaround_band": r["turnaround_band"] or "missing",
                "intl_collab": float(r["intl_collab"]) if r["intl_collab"] is not None else np.nan,
                "log_authors": math.log1p(max(0, int(r["n_authors"]))) if r["n_authors"] is not None else np.nan,
                "log_cites_vel": math.log1p(max(0.0, cvel)),
                "log_refs": math.log1p(max(0, int(r["oa_refs"]))) if r["oa_refs"] is not None else np.nan,
                "has_source_data": float(bool(r["has_source_data"])),
                "repeat_corr_author": float(rep_corr),
                "repeat_any_author": float(rep_any),
                "is_high_impact": float(eff_cites >= 50 or cvel >= 10.0),
                "log_graphics": math.log1p(max(0, int(r["n_graphics"]))) if r["n_graphics"] is not None else np.nan,
                "log_supps": math.log1p(max(0, int(r["n_supps"]))) if r["n_supps"] is not None else np.nan,
                "llm_high": float(r["llm_high"]) if r["llm_high"] is not None else np.nan,
            }
        )
        meta.append((r["pmcid"], impact, rep_corr, rep_any))

    df_f = pd.DataFrame(feat_rows)
    X, _ = _encode_matrix(df_f, CAT_COLS_PRESCAN, NUM_COLS_PRESCAN, enc=enc_pre)
    p_conf = clf_pre_conf.predict_proba(X)[:, 1]
    p_out = clf_pre_out.predict_proba(X)[:, 1]

    pmcids, po_l, pc_l, iw_l, ei_l = [], [], [], [], []
    for i, (pmcid, impact, rep_corr, rep_any) in enumerate(meta):
        po = float(p_out[i])
        pc = float(p_conf[i])
        mult = 1.35 if rep_corr else (1.12 if rep_any else 1.0)
        ei = round(impact * (0.85 * po + 0.15 * pc) * mult, 6)
        pmcids.append(pmcid)
        po_l.append(round(po, 5))
        pc_l.append(round(pc, 5))
        iw_l.append(round(impact, 4))
        ei_l.append(ei)

    with db_connect() as conn, conn.cursor() as cur:
        for i in range(0, len(pmcids), 5000):
            cur.execute(
                """
                UPDATE paper_risk_profiles prp
                SET p_prescan_outcome = v.po,
                    p_prescan_confirmed = v.pc,
                    impact_weight = v.iw,
                    expected_impact_prescan = v.ei,
                    updated_at = NOW()
                FROM (
                    SELECT unnest(%s::text[]) AS pmcid,
                           unnest(%s::double precision[]) AS po,
                           unnest(%s::double precision[]) AS pc,
                           unnest(%s::double precision[]) AS iw,
                           unnest(%s::double precision[]) AS ei
                ) v
                WHERE prp.pmcid = v.pmcid
                """,
                (pmcids[i : i + 5000], po_l[i : i + 5000], pc_l[i : i + 5000], iw_l[i : i + 5000], ei_l[i : i + 5000]),
            )
        conn.commit()
    print(json.dumps({"ok": True, "scored_profiles": len(pmcids)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Expected-Impact risk-marker prioritizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-schema")

    p_train = sub.add_parser("train")
    p_train.add_argument("--study-dir", default=str(DEFAULT_STUDY_DIR))

    p_seed = sub.add_parser("seed-cache")
    p_seed.add_argument("--study-dir", default=str(DEFAULT_STUDY_DIR))

    p_enr = sub.add_parser("enrich-queue")
    p_enr.add_argument("--scope", choices=("queue", "discovery"), default="queue")
    p_enr.add_argument("--limit", type=int, default=40000)
    p_enr.add_argument("--concurrency", type=int, default=12)

    sub.add_parser("score-queue")
    sub.add_parser("score-discovery")

    args = ap.parse_args()
    return {
        "init-schema": cmd_init_schema,
        "train": cmd_train,
        "seed-cache": cmd_seed_cache,
        "enrich-queue": cmd_enrich_queue,
        "score-queue": cmd_score_queue,
        "score-discovery": cmd_score_discovery,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
