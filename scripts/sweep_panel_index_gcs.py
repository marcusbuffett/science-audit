#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import cv2 as cv
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lib.fetch import FetchError, Package
from scripts.lib.sweep_helpers import (
    BLOT_DCT_DIM,
    EMBED_DIM,
    extract_supp_pdf_images,
    normalize_channel_clahe,
    normalize_title,
    verify_panel_pair,
)

PAPER = ["doi", "journal", "year", "title_norm", "authors_json"]
LOCATION = ["paper_id", "figure", "x", "y", "w", "h", "modality", "channel"]
HASHES = ["sha256", "phash64", "dhash64"]
LOCATION_DTYPE = [(key, "i4") for key in LOCATION]
MODES = {"hashes", "blots", "sscd"}
BATCH = 4096
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DINO_INPUT_SIZE = 224
DEFAULT_MODELS_DIR = ROOT / "data_tmp" / "models"


def default_rerank_onnx_uri(bucket: str | None = None) -> str:
    b = bucket or os.getenv("GCS_CORPUS_BUCKET", "mbuffett-science-audit-corpus")
    return f"gs://{b}/models/forensic_embed_v1/forensic_dinov2_small_fp32.onnx"


def shard_key(path: Path, shards_dir: Path) -> str:
    try:
        return path.relative_to(shards_dir).as_posix()
    except ValueError:
        return path.name


def load_shard_watermark(state_file: Path | None) -> set[str]:
    if not state_file or not state_file.is_file():
        return set()
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    raw = data.get("processed_shards") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return set()
    return {str(item) for item in raw if isinstance(item, str) and item}


def save_shard_watermark(state_file: Path, processed_shards: set[str]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(processed_shards)
    payload = {
        "processed_shards": ordered,
        "total_shards": len(ordered),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp = state_file.with_suffix(state_file.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_file)


@dataclass(slots=True)
class Paper:
    index: int
    paper_id: str
    doi: str
    journal: str
    year: int | None
    title_norm: str
    author_surnames: frozenset[str]


def _author_tokens(raw: str | None) -> frozenset[str]:
    try:
        authors = json.loads(raw or "[]")
    except ValueError:
        return frozenset()
    names = set()
    for entry in authors if isinstance(authors, list) else []:
        if isinstance(entry, dict):
            entry = entry.get("surname") or entry.get("family") or entry.get("name")
        if entry:
            name = str(entry).split(",")[0]
            tokens = re.findall(r"[^\W\d_]{2,}", name.casefold())
            if tokens:
                names.add(tokens[-1])
    return frozenset(names)


def _log(message):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[panel-sweep] {message} peak_rss_mb={peak:.1f}", flush=True)


PDF_PAGE1_RE = re.compile(r"(?:^|-)p1-(?:\d+|render)(?:-[0-9a-f]{8,})?\.(?:jpe?g|png)$", re.IGNORECASE)
PDF_COVER_PAGES_RE = re.compile(
    r"(?:\.pdf-p[12]-\d+\.jpe?g|-p[12]-(?:render|\d+)-[0-9a-f]{8,}\.png)$",
    re.IGNORECASE,
)
PDF_EXTRACTED_RE = re.compile(
    r"(?:\.pdf-p\d+-\d+\.jpe?g|-p\d+-(?:render|\d+)-[0-9a-f]{8,}\.png)$",
    re.IGNORECASE,
)
PDF_HASH_SUFFIX_RE = re.compile(r"-([0-9a-f]{12})\.png$", re.IGNORECASE)
REPORTING_SUMMARY_PDF_RE = re.compile(
    r"moesm\d+_esm(?:\.pdf)?-p[12]-(?:render|\d+)",
    re.IGNORECASE,
)
INLINE_ICON_OR_SCHEME_RE = re.compile(
    r"(?:if000\d+\.(?:jpe?g|png)$|(?:^|-)sc\d+(?:_lrg)?\.(?:jpe?g|png)$)",
    re.IGNORECASE,
)

NON_PRIMARY_ARTICLE_TYPES = frozenset(
    {
        "review-article",
        "review",
        "systematic-review",
        "mini-review",
        "editorial",
        "commentary",
        "letter",
        "correction",
        "erratum",
        "corrigendum",
        "retraction",
        "retraction-notice",
        "expression-of-concern",
        "guideline",
        "guidelines",
        "practice-guideline",
        "consensus",
        "consensus-statement",
        "book-review",
        "news",
        "announcement",
        "meeting-report",
        "abstract",
        "reply",
        "discussion",
        "perspective",
        "viewpoint",
        "opinion",
    }
)

REVIEW_SUBJECT_RE = re.compile(
    r"\b(?:review(?:\s+article)?|mini[\s-]?review|systematic\s+review|editorial|commentary|"
    r"perspective|viewpoint|guideline|consensus|corrigendum|erratum|retraction)\b",
    re.IGNORECASE,
)

REVIEW_TITLE_RE = re.compile(
    r"(?:"
    r"\b(?:systematic|scoping|narrative|literature|comprehensive|comparative|critical|mini|umbrella|updated|topical|invited|state[\s-]of[\s-]the[\s-]art)\s+reviews?\b"
    r"|(?:[:.\-—])\s*(?:a\s+)?review(?:\s+of\b|\s*$)"
    r"|^\s*(?:a\s+)?reviews?\s+(?:of|on)\b"
    r"|\b(?:a\s+)?review\s*$"
    r"|\bmeta[\s-]analys(?:is|es)\b"
    r"|^\s*recent\s+(?:progress|advances?|developments?)\s+(?:in|on|of|toward|towards)\b"
    r"|^\s*(?:progress|advances)\s+(?:in|on)\b"
    r"|^\s*fundamentals\s+and\s+applications\s+of\b"
    r"|\bcurrent\s+and\s+emerging\s+(?:methods|strategies|approaches|therapies|technologies)\b"
    r"|\b(?:20\d\d\s+.{0,40}\broadmap|\broadmap\s+(?:for|on|to)\b)"
    r"|\bcutting[\s-]edge\s+of\b"
    r"|^\s*(?:an?\s+)?overview\s+of\b"
    r"|\bsynthetic\s+strategies\s+and\s+.{0,40}\bapplications\b"
    r"|\b(?:fifty|sixty|seventy|eighty|ninety|hundred)\s+years\s+of\b"
    r")",
    re.IGNORECASE,
)

GUIDELINE_TITLE_RE = re.compile(
    r"(?:"
    r"\b(?:clinical\s+practice|practice|consensus|international|european|american|joint|multidisciplinary)\s+guidelines?\b"
    r"|\b(?:acc\s*/?\s*aha|aha\s*/?\s*acc|accf\s*/?\s*aha|kdigo|efp\s+s3|nccn|asco|esmo|who)\b.{0,80}\bguidelines?\b"
    r"|\bguidelines?\s+(?:for|on)\s+the\s+(?:management|diagnosis|treatment|prevention|evaluation|classification|screening)\b"
    r"|\bstandards\s+of\s+(?:medical\s+)?care\b"
    r"|\bconsensus\s+(?:statement|document|report|recommendations?|guidelines?|on\s+the)\b"
    r"|\bexpert\s+consensus\b"
    r"|\bposition\s+(?:statement|paper)\b"
    r"|\btask\s+force\s+on\s+clinical\s+practice\b"
    r"|\bfocused\s+updates?\b"
    r"|\b(?:cardiovascular\s+disease|cancer|heart\s+disease\s+and\s+stroke)\s+statistics\b"
    r"|\b20\d\d\s+update\s*$"
    r")",
    re.IGNORECASE,
)

EDITORIAL_TITLE_RE = re.compile(
    r"^\s*(?:editorial|commentary|corrigendum|erratum|retraction|retracted|"
    r"expression\s+of\s+concern|letter\s+to\s+the\s+editor|reply\s+to|"
    r"author\s+correction|publisher\s+correction)\b",
    re.IGNORECASE,
)

REVIEW_JOURNAL_EXCLUDE_RE = re.compile(
    r"\b(?:physical\s+review|phys\.?\s*rev\.?|rev\.?\s*neurol)\b",
    re.IGNORECASE,
)

REVIEW_JOURNAL_RE = re.compile(
    r"(?:"
    r"^(?:nat(?:ure)?|chem(?:ical)?|annu(?:al)?|biol(?:ogical)?|clin(?:ical)?|pharmacol(?:ogical)?|"
    r"physiol(?:ogical)?|immunol(?:ogical)?|microbiol(?:ogical)?|genet(?:ics)?|neurosci|cardiol|"
    r"oncol|gastroenterol|endocrinol|psychol|med(?:ical)?|curr(?:ent)?|crit(?:ical)?|expert|"
    r"applied\s+physics|nanotechnology|materials|energy|polymer|surface\s+science|mass\s+spectrometry|"
    r"coordination\s+chemistry|chemical\s+society|optics|photonics|reviews?\s+of\s+modern)\s+reviews?\b"
    r"|^(?:nat|chem|annu|biol|clin|pharmacol|physiol|immunol|microbiol|curr|crit|coord\s+chem|"
    r"chem\s+soc|appl\s+phys|nanotechnol|rev\s+mod)\s+rev\b"
    r"|^progress\s+in\b|^prog\.?\s+(?:mater|polym|energy|surf|opt|lipid|neurobiol|retinal|cardiovasc|biophys)\b"
    r"|^trends\s+(?:in|mol|biochem|cell|genet|immunol|microbiol|neurosci|pharmacol|plant|ecol|biotechnol|chem|cancer)\b"
    r"|^mater(?:ials)?\s+sci(?:ence)?\s+(?:and\s+)?eng(?:ineering)?\s*:?\s*r\b"
    r"|^adv(?:ances)?\s+(?:in\s+)?colloid\s+(?:and\s+)?interface\s+sci"
    r"|^phys(?:ics)?\s+rep(?:orts)?\b"
    r"|^acc(?:ounts)?\s+(?:of\s+)?chem(?:ical)?\s+res(?:earch)?\b"
    r"|^cochrane\s+database\s+of\s+systematic\s+reviews\b"
    r"|^seminars\s+in\b"
    r")",
    re.IGNORECASE,
)

BENCHMARK_JOURNAL_RE = re.compile(
    r"^(?:"
    r"med(?:ical)?\s+image\s+anal(?:ysis)?"
    r"|ieee\s+trans(?:actions)?\s+(?:on\s+)?(?:med(?:ical)?\s+imag(?:ing)?|pattern\s+anal|image\s+process)"
    r"|pattern\s+recognit(?:ion)?"
    r"|int(?:ernational)?\s+j(?:ournal)?\s+(?:of\s+)?comput(?:er)?\s+vis(?:ion)?"
    r"|comput(?:erized)?\s+med(?:ical)?\s+imag(?:ing)?\s+(?:and\s+)?graph(?:ics)?"
    r")\b",
    re.IGNORECASE,
)

BENCHMARK_DATASET_CASE_RE = re.compile(
    r"\b(?:DRIVE|STARE|CHASE_DB1|BraTS|ISIC\s*20\d\d|ChestX-?ray\d*|MIMIC-?CXR|"
    r"CheXpert|LIDC-?IDRI|ImageNet|CIFAR-?\d+|MNIST|MS-?COCO|BSDS\d+|DIV2K|"
    r"Urban100|Manga109|Shepp-?Logan)\b"
)

BENCHMARK_ATLAS_ICASE_RE = re.compile(
    r"\b(?:"
    r"brain\s+atlas|power\s+264|desikan[\s-]killiany|schaefer\s+\d+|aal\s+atlas|"
    r"mni152|fsaverage|brodmann\s+area|retinal\s+(?:vessel|fundus)\s+(?:delineation|segmentation)|"
    r"vessel\s+delineation\b.{0,60}\bretinal"
    r")\b",
    re.IGNORECASE,
)

ATTRIBUTED_CAPTION_RE = re.compile(
    r"(?:"
    r"\b(?:reproduced|reprinted|adapted|modified|copied|taken|republished|borrowed)\s+"
    r"(?:with\s+(?:kind\s+)?permission\s+)?(?:from|under|by)\b"
    r"|\bused\s+with\s+permission\b"
    r"|\bpermission\s+(?:from|of)\b"
    r"|\bcopyright\s*(?:©|\(c\))?\s*(?:19|20)\d{2}\b"
    r"|\bcc[\s-]by(?:\s*\d\.\d)?\b"
    r"|\bcourtesy\s+of\b"
    r"|\b(?:springer\s+nature|elsevier|wiley|american\s+chemical\s+society|"
    r"royal\s+society\s+of\s+chemistry|aaas|nature\s+publishing\s+group)\s*,?\s*(?:19|20)\d{2}\b"
    r")",
    re.IGNORECASE,
)

SCHEMATIC_CAPTION_RE = re.compile(
    r"(?:"
    r"\b(?:schematic|conceptual)\s+(?:illustration|diagram|representation|depiction|"
    r"overview|workflow|drawing|view|model|architecture|framework|scheme)\b"
    r"|\bscheme\s+(?:of|showing|illustrating|revealing|depicting)\b"
    r"|\b(?:classification|staging)\s+(?:system|diagram|scheme)\b"
    r")",
    re.IGNORECASE,
)

_TITLE_STOPWORDS = frozenset(
    {
        "the", "of", "for", "and", "in", "on", "to", "with", "from", "by", "at", "an", "a",
        "as", "into", "update", "updated", "full", "text", "report", "abridged", "endorsed",
        "version", "edition", "guidelines", "guideline",
    }
)


def _normalize_doi_value(doi: str, paper_id: str = "") -> str:
    raw = (doi or "").strip()
    if not raw and paper_id.startswith("DOI_"):
        body = paper_id[4:]
        if "_" in body:
            prefix, rest = body.split("_", 1)
            raw = f"{prefix}/{rest}"
    raw = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw, flags=re.IGNORECASE).strip()
    return raw.casefold()


def _doi_publisher_and_journal_stem(doi: str, paper_id: str = "") -> tuple[str, str]:
    norm = _normalize_doi_value(doi, paper_id)
    if "/" not in norm:
        return "", ""
    prefix, suffix = norm.split("/", 1)
    # Journal stem: e.g. 10.1111/jcpe, 10.1016/j.kint, 10.1002/ijgo, 10.1038/s41467
    stem_m = re.match(r"^(?:j\.[a-z0-9]+|[a-z]+\d*)", suffix)
    stem = f"{prefix}/{stem_m.group(0)}" if stem_m else prefix
    return prefix, stem


def _journals_equivalent(journal_a: str, journal_b: str) -> bool:
    ja = re.sub(r"[^a-z0-9\s]+", " ", (journal_a or "").casefold()).strip()
    jb = re.sub(r"[^a-z0-9\s]+", " ", (journal_b or "").casefold()).strip()
    if not ja or not jb:
        return False
    if ja == jb:
        return True
    stop = {"of", "the", "and", "in", "for", "on", "to"}
    ta = [t for t in ja.split() if t not in stop]
    tb = [t for t in jb.split() if t not in stop]
    if not ta or len(ta) != len(tb):
        return False
    # Handle PubMed abbreviation vs full journal name (e.g. J Clin Periodontol vs Journal of Clinical Periodontology)
    return all(a == b or a.startswith(b) or b.startswith(a) for a, b in zip(ta, tb))


def is_review_or_guideline_title(title: str) -> str | None:
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", (title or "").strip())
    if not text:
        return None
    if EDITORIAL_TITLE_RE.search(text):
        return "editorial_or_notice_title"
    if GUIDELINE_TITLE_RE.search(text):
        return "guideline_or_consensus_title"
    if REVIEW_TITLE_RE.search(text):
        return "review_title"
    return None


def is_review_journal(journal: str) -> bool:
    text = (journal or "").strip()
    if not text or REVIEW_JOURNAL_EXCLUDE_RE.search(text):
        return False
    return bool(REVIEW_JOURNAL_RE.search(text))


def is_non_primary_article_type(article_type: str, subjects: str = "") -> bool:
    at = (article_type or "").strip().casefold()
    if at and at in NON_PRIMARY_ARTICLE_TYPES:
        return True
    if subjects and REVIEW_SUBJECT_RE.search(subjects):
        return True
    return False


def is_same_or_updated_edition_title(title_a: str, title_b: str) -> bool:
    ta = normalize_title(title_a or "")
    tb = normalize_title(title_b or "")
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if len(short) >= 18 and long_.startswith(short):
        return True
    if len(short) >= 24 and SequenceMatcher(None, ta, tb).ratio() >= 0.80:
        return True
    toks_a = {t for t in ta.split() if len(t) >= 3 and not t.isdigit() and t not in _TITLE_STOPWORDS}
    toks_b = {t for t in tb.split() if len(t) >= 3 and not t.isdigit() and t not in _TITLE_STOPWORDS}
    min_toks = min(len(toks_a), len(toks_b))
    if min_toks >= 5 and (len(toks_a & toks_b) / float(min_toks)) >= 0.80:
        return True
    return False


def is_attributed_or_schematic_caption(caption: str) -> str | None:
    text = (caption or "").strip()
    if not text:
        return None
    if ATTRIBUTED_CAPTION_RE.search(text):
        return "attributed_caption_reproduction"
    if SCHEMATIC_CAPTION_RE.search(text):
        return "schematic_caption"
    return None


def is_shared_benchmark_or_atlas(
    *,
    journal_a: str = "",
    journal_b: str = "",
    title_a: str = "",
    title_b: str = "",
    caption_a: str = "",
    caption_b: str = "",
) -> str | None:
    if BENCHMARK_JOURNAL_RE.search((journal_a or "").strip()) or BENCHMARK_JOURNAL_RE.search(
        (journal_b or "").strip()
    ):
        return "shared_cv_benchmark_journal"
    for text in (title_a, title_b, caption_a, caption_b):
        if not text:
            continue
        if BENCHMARK_DATASET_CASE_RE.search(text):
            return "shared_benchmark_dataset"
        if BENCHMARK_ATLAS_ICASE_RE.search(text):
            return "shared_reference_atlas"
    return None


def assess_crop_experimental(
    image: np.ndarray | bytes | bytearray | memoryview | str | Path | None,
    *,
    modality: str = "",
) -> tuple[bool, str | None, dict[str, float]]:
    """Fast deterministic pixel-level filter rejecting non-experimental schematics, diagrams, tables, and logos."""
    arr = decode_panel_image(image)
    if arr is None or arr.size == 0:
        return True, None, {}
    if arr.ndim == 2:
        bgr = cv.cvtColor(arr, cv.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv.cvtColor(arr, cv.COLOR_BGRA2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr = arr
    else:
        return True, None, {}

    orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
    is_blot = (modality or "").strip().casefold() == "blot"
    aspect = max(orig_w / max(orig_h, 1), orig_h / max(orig_w, 1))
    metrics: dict[str, float] = {
        "w": float(orig_w),
        "h": float(orig_h),
        "aspect": round(float(aspect), 3),
    }

    if not is_blot:
        if max(orig_w, orig_h) < 110 or min(orig_w, orig_h) < 56 or (orig_w * orig_h) < 10_000:
            return False, "tiny_icon_crop", metrics
        if min(orig_w, orig_h) <= 110 and aspect >= 3.6:
            return False, "banner_logo_crop", metrics

    max_side = max(orig_w, orig_h)
    if max_side > 512:
        scale = 512.0 / float(max_side)
        work = cv.resize(
            bgr,
            (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
            interpolation=cv.INTER_AREA,
        )
    else:
        work = bgr

    gray = cv.cvtColor(work, cv.COLOR_BGR2GRAY)
    min_ch = np.min(work, axis=2)
    max_ch = np.max(work, axis=2)
    chroma = max_ch.astype(np.int16) - min_ch.astype(np.int16)

    white_frac = float(np.mean(min_ch >= 242))
    dark_frac = float(np.mean(max_ch <= 16))
    midtone_frac = float(np.mean((gray >= 75) & (gray <= 230)))
    colored_frac = float(np.mean(chroma >= 24))

    kernel = np.ones((3, 3), dtype=np.uint8)
    grad3 = cv.dilate(gray, kernel) - cv.erode(gray, kernel)
    flat_frac = float(np.mean(grad3 <= 3))

    nonwhite = min_ch < 240
    nw_count = int(np.count_nonzero(nonwhite))
    nonwhite_flat_frac = float(np.mean(grad3[nonwhite] <= 3)) if nw_count >= 64 else 1.0

    # Grayscale Shannon entropy
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = hist[hist > 0] / float(gray.size)
    gray_entropy = float(-np.sum(probs * np.log2(probs))) if probs.size else 0.0

    # 4-bit quantized RGB color concentration
    q = (
        ((work[:, :, 2].astype(np.int32) >> 4) << 8)
        | ((work[:, :, 1].astype(np.int32) >> 4) << 4)
        | (work[:, :, 0].astype(np.int32) >> 4)
    )
    q_counts = np.bincount(q.ravel(), minlength=4096)
    top8_color_frac = float(np.sort(q_counts)[-8:].sum()) / float(q.size)
    if nw_count >= 64:
        nw_q = np.bincount(q[nonwhite], minlength=4096)
        nonwhite_top6_color_frac = float(np.sort(nw_q)[-6:].sum()) / float(nw_count)
    else:
        nonwhite_top6_color_frac = 1.0

    # Median local 5x5 standard deviation on non-black pixels
    gf = gray.astype(np.float32)
    m1 = cv.blur(gf, (5, 5))
    m2 = cv.blur(gf * gf, (5, 5))
    local_std = np.sqrt(np.maximum(0.0, m2 - m1 * m1))
    nonblack = max_ch > 18
    local_std_med = (
        float(np.median(local_std[nonblack])) if int(np.count_nonzero(nonblack)) >= 64 else 0.0
    )

    metrics.update(
        {
            "white_frac": round(white_frac, 4),
            "dark_frac": round(dark_frac, 4),
            "midtone_frac": round(midtone_frac, 4),
            "colored_frac": round(colored_frac, 4),
            "flat_frac": round(flat_frac, 4),
            "nonwhite_flat_frac": round(nonwhite_flat_frac, 4),
            "gray_entropy": round(gray_entropy, 3),
            "top8_color_frac": round(top8_color_frac, 4),
            "nonwhite_top6_color_frac": round(nonwhite_top6_color_frac, 4),
            "local_std_med": round(local_std_med, 3),
        }
    )

    if white_frac >= 0.42 and flat_frac >= 0.72 and (
        (colored_frac >= 0.04 and nonwhite_top6_color_frac >= 0.55 and nonwhite_flat_frac >= 0.35)
        or (nonwhite_flat_frac >= 0.45 and local_std_med <= 2.5)
    ):
        return False, "flat_vector_schematic", metrics

    if (
        white_frac >= 0.58
        and midtone_frac <= 0.16
        and gray_entropy <= 3.6
        and colored_frac <= 0.03
        and flat_frac >= 0.75
    ):
        return False, "bimodal_table_or_lineart", metrics

    if (
        dark_frac < 0.35
        and colored_frac >= 0.12
        and flat_frac >= 0.78
        and top8_color_frac >= 0.72
        and local_std_med <= 2.0
    ):
        return False, "flat_vector_graphic", metrics

    if dark_frac < 0.40 and gray_entropy < 2.8 and flat_frac >= 0.82:
        return False, "low_entropy_non_experimental", metrics

    return True, None, metrics


def is_pdf_page1_boilerplate(
    fig_a: str,
    box_a: list[int] | tuple[int, int, int, int],
    fig_b: str,
    box_b: list[int] | tuple[int, int, int, int],
    score: float,
    *,
    journal_a: str = "",
    journal_b: str = "",
    paper_a: str = "",
    paper_b: str = "",
    doi_a: str = "",
    doi_b: str = "",
    modality: str = "",
    sift_zncc: float | None = None,
) -> bool:
    """Reject publisher logos/header badges, cover art, checklist icons, and Reporting Summary forms."""
    fa = fig_a or ""
    fb = fig_b or ""
    if REPORTING_SUMMARY_PDF_RE.search(fa) and REPORTING_SUMMARY_PDF_RE.search(fb):
        return True
    if INLINE_ICON_OR_SCHEME_RE.search(fa) or INLINE_ICON_OR_SCHEME_RE.search(fb):
        return True

    wa = int(box_a[2]) if len(box_a) >= 4 else 0
    ha = int(box_a[3]) if len(box_a) >= 4 else 0
    wb = int(box_b[2]) if len(box_b) >= 4 else 0
    hb = int(box_b[3]) if len(box_b) >= 4 else 0
    xa = int(box_a[0]) if len(box_a) >= 4 else 0
    ya = int(box_a[1]) if len(box_a) >= 4 else 0
    xb = int(box_b[0]) if len(box_b) >= 4 else 0
    yb = int(box_b[1]) if len(box_b) >= 4 else 0
    eff_score = max(float(score or 0.0), float(sift_zncc or 0.0))

    # Identical embedded-object content hash suffix from supp PDF extraction (e.g. CONSORT/TRIPOD/PRISMA logos)
    ma_hash = PDF_HASH_SUFFIX_RE.search(fa)
    mb_hash = PDF_HASH_SUFFIX_RE.search(fb)
    if ma_hash and mb_hash and ma_hash.group(1) == mb_hash.group(1):
        if max(wa, ha, wb, hb) <= 920 and min(wa, ha, wb, hb) <= 260:
            return True

    same_journal = _journals_equivalent(journal_a, journal_b)
    pub_a, stem_a = _doi_publisher_and_journal_stem(doi_a, paper_a)
    pub_b, stem_b = _doi_publisher_and_journal_stem(doi_b, paper_b)
    same_doi_stem = bool(stem_a and stem_b and stem_a == stem_b)
    same_publisher = bool(pub_a and pub_b and pub_a == pub_b)
    same_dims = bool(wa > 0 and wb > 0 and abs(wa - wb) <= 2 and abs(ha - hb) <= 2)

    both_pdf = bool(PDF_EXTRACTED_RE.search(fa) and PDF_EXTRACTED_RE.search(fb))
    if both_pdf:
        if PDF_COVER_PAGES_RE.search(fa) and PDF_COVER_PAGES_RE.search(fb):
            return True
        if (same_journal or same_doi_stem) and eff_score >= 0.97:
            return True
        if same_publisher and same_dims and eff_score >= 0.985 and max(wa, ha) <= 500:
            return True
        if eff_score >= 0.995 and same_dims:
            return True

    # Cross-journal identical-geometry standalone small badge / publisher header logo / checklist icon
    is_blot = (modality or "").strip().casefold() == "blot"
    if not is_blot and same_dims and eff_score >= 0.97:
        full_standalone = xa <= 2 and ya <= 2 and xb <= 2 and yb <= 2
        aspect_a = max(wa / max(ha, 1), ha / max(wa, 1))
        if full_standalone and (max(wa, ha) <= 380 or min(wa, ha) <= 130 or aspect_a >= 3.0):
            return True
        if both_pdf and eff_score >= 0.998 and (max(wa, ha) <= 420 or min(wa, ha) <= 130):
            return True

    if not (PDF_PAGE1_RE.search(fa) and PDF_PAGE1_RE.search(fb)):
        return False
    max_a = max(wa, ha)
    max_b = max(wb, hb)
    if max_a <= 360 and max_b <= 360:
        return True
    if list(box_a[:4]) == list(box_b[:4]) and eff_score >= 0.995:
        return True
    return False


def evaluate_hit_precision(
    hit: dict[str, Any],
    *,
    title_a: str = "",
    title_b: str = "",
    article_type_a: str = "",
    article_type_b: str = "",
    subjects_a: str = "",
    subjects_b: str = "",
    caption_a: str = "",
    caption_b: str = "",
    crop_a: Any = None,
    crop_b: Any = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Run all deterministic precision filters on a candidate or queued cross-paper image hit."""
    ta = title_a or str(hit.get("title_a") or hit.get("title_norm_a") or "")
    tb = title_b or str(hit.get("title_b") or hit.get("title_norm_b") or "")
    ja = str(hit.get("journal_a") or "")
    jb = str(hit.get("journal_b") or "")
    fa = str(hit.get("figure_a") or "")
    fb = str(hit.get("figure_b") or "")
    box_a = hit.get("box_a") or [0, 0, 0, 0]
    box_b = hit.get("box_b") or [0, 0, 0, 0]
    modality = str(hit.get("modality") or "")
    score = float(hit.get("score") or hit.get("sscd_cos") or 0.0)
    sift_zncc = hit.get("sift_zncc")

    if is_pdf_page1_boilerplate(
        fa,
        box_a,
        fb,
        box_b,
        score,
        journal_a=ja,
        journal_b=jb,
        paper_a=str(hit.get("paper_a") or ""),
        paper_b=str(hit.get("paper_b") or ""),
        doi_a=str(hit.get("doi_a") or ""),
        doi_b=str(hit.get("doi_b") or ""),
        modality=modality,
        sift_zncc=float(sift_zncc) if sift_zncc is not None else None,
    ):
        return False, "pdf_or_logo_boilerplate", {}

    if is_non_primary_article_type(article_type_a, subjects_a) or is_non_primary_article_type(
        article_type_b, subjects_b
    ):
        return False, "non_primary_article_type", {}

    if is_review_journal(ja) or is_review_journal(jb):
        return False, "review_journal", {}

    for t in (ta, tb):
        t_reason = is_review_or_guideline_title(t)
        if t_reason:
            return False, t_reason, {}

    if is_same_or_updated_edition_title(ta, tb):
        return False, "same_or_updated_edition_title", {}

    bm_reason = is_shared_benchmark_or_atlas(
        journal_a=ja,
        journal_b=jb,
        title_a=ta,
        title_b=tb,
        caption_a=caption_a,
        caption_b=caption_b,
    )
    if bm_reason:
        return False, bm_reason, {}

    for cap in (caption_a, caption_b):
        cap_reason = is_attributed_or_schematic_caption(cap)
        if cap_reason:
            return False, cap_reason, {}

    diag: dict[str, Any] = {}
    for side, crop in (("a", crop_a), ("b", crop_b)):
        if crop is None:
            continue
        ok, px_reason, px_metrics = assess_crop_experimental(crop, modality=modality)
        if px_metrics:
            diag[f"crop_{side}"] = px_metrics
        if not ok:
            return False, f"non_experimental_crop:{px_reason}", diag

    return True, None, diag


class Sweep:
    def __init__(self, paths, version, max_pairs, new_shards: set[Path] | None = None):
        self.paper_meta: dict[str, Paper] = {}
        self.papers: list[Paper] = []
        self.best_by_mode: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
            "sscd": {},
            "hashes": {},
            "blots": {},
        }
        self.max_pairs = max_pairs
        self.shards = {}
        self.new_shards = set(new_shards) if new_shards is not None else None
        self.path_count = len(paths)
        self.capacity = 0
        self.errors = set()
        self.loaded = set()
        self.total = 0
        for path in paths:
            try:
                with pq.ParquetFile(path) as pf:
                    meta = pf.schema_arrow.metadata or {}
                    actual = meta.get(b"embedder_version", b"").decode()
                    if (
                        version
                        and actual != version
                        and not (version.endswith("_") and actual.startswith(version))
                    ):
                        continue
                    self.shards[path] = actual
                    self.capacity += pf.metadata.num_rows
            except (OSError, pa.ArrowException, ValueError) as exc:
                self.warn(path, exc)
        _log(f"shards={len(self.shards)} versions={dict(Counter(self.shards.values()))}")

    def warn(self, path, exc):
        self.errors.add(path)
        if len(self.errors) <= 10:
            _log(f"WARN skipped {path.name} {exc}")

    def paper_indices(self, table):
        ids = table["paper_id"].combine_chunks().dictionary_encode()
        codes = ids.indices.to_numpy()
        first = np.unique(codes, return_index=True)[1]
        indices = []
        for pid, row in zip(ids.dictionary.to_pylist(), first, strict=True):
            if pid not in self.paper_meta:
                doi, journal, year, title, authors = (table[k][int(row)].as_py() for k in PAPER)
                paper = Paper(len(self.papers), pid, doi, journal, year, title, _author_tokens(authors))
                self.paper_meta[pid] = paper
                self.papers.append(paper)
            indices.append(self.paper_meta[pid].index)
        return np.asarray(indices, dtype=np.int32)[codes]

    def batches(self, mode, vector=None, dim=None):
        self.labels = {key: [] for key in ("figure", "modality", "channel")}
        cols = [*LOCATION, "entropy", *([vector] if vector else HASHES)]
        for number, (path, version) in enumerate(self.shards.items(), 1):
            if path in self.errors or (mode == "sscd" and not version.startswith("sscd_")):
                continue
            try:
                with pq.ParquetFile(path) as pf:
                    table = pf.read(columns=cols if path in self.loaded else cols + PAPER, use_threads=False)
                if not vector and any(table[k].null_count for k in HASHES):
                    raise ValueError("missing hashes")
                if not vector and any(not pa.types.is_integer(table[k].type) for k in HASHES[1:]):
                    raise ValueError("expected integer hashes")
                if any(table[k].null_count for k in LOCATION[:6]):
                    raise ValueError("missing panel location")
                papers = self.paper_indices(table)
                if path not in self.loaded:
                    self.total += len(table)
                    self.loaded.add(path)
                entropy = table["entropy"].to_numpy()
                keep = entropy >= (3.8 if vector else 3.5)
                if vector:
                    width, height = (72, 24) if mode == "blots" else (64, 64)
                    keep &= (table["w"].to_numpy() >= width) & (table["h"].to_numpy() >= height)
                    keep &= pc.is_valid(table[vector]).to_numpy()
                if not keep.any():
                    continue
                table = table.filter(keep)
                loc = np.empty(len(table), dtype=LOCATION_DTYPE)
                loc["paper_id"] = papers[keep]
                for key in ("x", "y", "w", "h"):
                    loc[key] = table[key].to_numpy()
                for key, labels in self.labels.items():
                    encoded = pc.fill_null(table[key].combine_chunks(), "").dictionary_encode()
                    loc[key] = encoded.indices.to_numpy() + len(labels)
                    labels.extend(encoded.dictionary.to_pylist())
                if vector:
                    arr = table[vector].combine_chunks()
                    if arr.type != pa.list_(pa.int8(), dim) or arr.values.null_count:
                        raise ValueError(f"unexpected {vector} layout")
                    data = arr.values.to_numpy(zero_copy_only=True).reshape(len(table), dim)
                else:
                    data = (
                        table["sha256"].to_numpy().astype("S64"),
                        table["phash64"].to_numpy(),
                        table["dhash64"].to_numpy(),
                        entropy[keep] >= 4.2,
                    )
            except (OSError, pa.ArrowException, KeyError, ValueError, TypeError) as exc:
                self.warn(path, exc)
                continue
            if number % 100 == 0:
                _log(f"{mode} shard={number}/{len(self.shards)} distinct_papers={len(self.papers)}")
            shard_is_new = True if self.new_shards is None else (path in self.new_shards)
            yield loc, data, shard_is_new

    def record(self, left, right, score, via):
        a, b = (self.papers[row["paper_id"]] for row in (left, right))
        if (
            a is b
            or (a.doi and a.doi == b.doi)
            or (a.title_norm and a.title_norm == b.title_norm)
            or is_same_or_updated_edition_title(a.title_norm, b.title_norm)
            or not a.author_surnames.isdisjoint(b.author_surnames)
        ):
            return
        if is_review_journal(a.journal) or is_review_journal(b.journal):
            return
        if is_review_or_guideline_title(a.title_norm) or is_review_or_guideline_title(b.title_norm):
            return
        if is_shared_benchmark_or_atlas(
            journal_a=a.journal,
            journal_b=b.journal,
            title_a=a.title_norm,
            title_b=b.title_norm,
        ):
            return
        fig_l = self.labels["figure"][left["figure"]]
        fig_r = self.labels["figure"][right["figure"]]
        box_l = [int(left[k]) for k in ("x", "y", "w", "h")]
        box_r = [int(right[k]) for k in ("x", "y", "w", "h")]
        modality = self.labels["modality"][left["modality"]]
        score = round(float(score), 5)
        if is_pdf_page1_boilerplate(
            fig_l,
            box_l,
            fig_r,
            box_r,
            score,
            journal_a=a.journal,
            journal_b=b.journal,
            paper_a=a.paper_id,
            paper_b=b.paper_id,
            doi_a=a.doi,
            doi_b=b.doi,
            modality=modality,
        ):
            return
        if a.paper_id > b.paper_id:
            a, b, left, right = b, a, right, left
            fig_l, fig_r = fig_r, fig_l
            box_l, box_r = box_r, box_l
        key = a.paper_id, b.paper_id
        bucket_name = (
            "sscd" if via == "sscd_cos" else ("blots" if via == "blot_dct_cos" else "hashes")
        )
        bucket = self.best_by_mode[bucket_name]
        if key in bucket and bucket[key]["score"] >= score:
            return
        hit = {"via": via, "score": score, "modality": modality}
        for side, paper, row, fig, box in (
            ("a", a, left, fig_l, box_l),
            ("b", b, right, fig_r, box_r),
        ):
            hit[f"paper_{side}"] = paper.paper_id
            for field in ("doi", "year", "journal"):
                hit[f"{field}_{side}"] = getattr(paper, field)
            if paper.title_norm:
                hit[f"title_{side}"] = paper.title_norm
            hit[f"figure_{side}"] = fig
            hit[f"channel_{side}"] = self.labels["channel"][row["channel"]]
            hit[f"box_{side}"] = box
        bucket[key] = hit
        if len(bucket) >= 2 * self.max_pairs:
            top = sorted(bucket.values(), key=lambda r: -r["score"])[: self.max_pairs]
            self.best_by_mode[bucket_name] = {(r["paper_a"], r["paper_b"]): r for r in top}

    def ranked(self):
        # Prioritize neural SSCD matches first, then exact/perceptual hashes, then blot DCT,
        # so high-score blot DCT boilerplate can never evict neural SSCD detections.
        merged: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for mode_name in ("sscd", "hashes", "blots"):
            bucket = self.best_by_mode[mode_name]
            for hit in sorted(bucket.values(), key=lambda r: -r["score"])[: self.max_pairs]:
                key = (hit["paper_a"], hit["paper_b"])
                if key in seen:
                    continue
                seen.add(key)
                merged.append(hit)
        return merged[: self.max_pairs]

    def hashes(self, max_dist):
        locations = np.empty(self.capacity, dtype=LOCATION_DTYPE)
        sha = np.empty(self.capacity, dtype="S64")
        phash = np.empty(self.capacity, dtype=np.uint64)
        dhash = np.empty(self.capacity, dtype=np.uint64)
        eligible = np.empty(self.capacity, dtype=bool)
        is_new = np.empty(self.capacity, dtype=bool)
        n = 0
        for loc, data, shard_is_new in self.batches("hashes"):
            rows = slice(n, n + len(loc))
            locations[rows] = loc
            sha[rows], phash[rows], dhash[rows], eligible[rows] = data
            is_new[rows] = shard_is_new
            n += len(loc)
        if not n:
            return
        locations, sha, phash, dhash, eligible, is_new = (
            a[:n] for a in (locations, sha, phash, dhash, eligible, is_new)
        )
        incremental = self.new_shards is not None
        if incremental and not is_new.any():
            _log(f"hashes indexed={len(locations)} new_rows=0")
            return
        papers = locations["paper_id"]
        valid = np.ones(n, dtype=bool)
        for values in (phash, sha):
            order = np.argsort(values)
            sorted_values = values[order]
            starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1], True])
            for pos in np.flatnonzero(np.diff(starts) > 1):
                group = order[starts[pos] : starts[pos + 1]]
                unique, first = np.unique(papers[group], return_index=True)
                if len(unique) >= 4:
                    valid[group] = False
                elif values is sha and len(unique) > 1:
                    for i, j in combinations(group[first], 2):
                        if valid[i] and valid[j] and (not incremental or is_new[i] or is_new[j]):
                            self.record(locations[i], locations[j], 1.0, "exact_sha256")
            del order, sorted_values, starts
        del values, sha
        eligible &= valid & (locations["w"] >= 64) & (locations["h"] >= 64)
        indices = np.flatnonzero(eligible)
        for shift in range(0, 64, 16):
            band = (phash[indices] >> shift).astype(np.uint16)
            sizes = np.bincount(band, minlength=65536)
            starts = sizes.cumsum() - sizes
            order = indices[np.argsort(band, kind="stable")]
            for size in range(2, 65):
                offsets = starts[sizes == size]
                if not len(offsets):
                    continue
                x, y = np.triu_indices(size, k=1)
                step = max(1, 262144 // len(x))
                for start in range(0, len(offsets), step):
                    base = offsets[start : start + step, None]
                    i, j = order[base + x], order[base + y]
                    dist = np.bitwise_count(phash[i] ^ phash[j])
                    good = (dist <= max_dist) & (papers[i] != papers[j])
                    if incremental:
                        good &= is_new[i] | is_new[j]
                    good &= np.bitwise_count(dhash[i] ^ dhash[j]) <= max_dist + 4
                    for a, b, d in zip(i[good], j[good], dist[good], strict=True):
                        self.record(locations[a], locations[b], 0.99 - 0.01 * int(d), f"phash_d{d}")
        _log(f"hashes indexed={len(locations)}")

    def ann(self, mode, threshold, top_k):
        from usearch.index import Index

        vector, dim, via = (
            ("vec_i8", EMBED_DIM, "sscd_cos")
            if mode == "sscd"
            else ("blot_dct_i8", BLOT_DCT_DIM, "blot_dct_cos")
        )
        index = Index(ndim=dim, metric="cos", dtype="i8")
        chunks = []
        new_chunks = []
        for loc, data, shard_is_new in self.batches(mode, vector, dim):
            index.add(np.arange(len(index), len(index) + len(data), dtype=np.uint64), data, threads=0)
            chunks.append(loc)
            new_chunks.append(np.full(len(loc), shard_is_new, dtype=bool))
        n = len(index)
        _log(f"{mode} indexed={n}")
        if n < 2:
            return
        locations = np.concatenate(chunks)
        is_new = np.concatenate(new_chunks)
        del chunks, new_chunks
        incremental = self.new_shards is not None
        query_ids = np.flatnonzero(is_new).astype(np.uint64) if incremental else np.arange(n, dtype=np.uint64)
        if len(query_ids) == 0:
            _log(f"{mode} incremental new_rows=0; skipped query")
            return
        papers = locations["paper_id"]
        veto = np.zeros(n, dtype=bool)
        edge = np.dtype([("i", "i4"), ("j", "i4"), ("score", "f4")])
        count = min(n, max(16, top_k + 1))

        def _query_batch(batch_keys: np.ndarray):
            raw = index.get(batch_keys)
            query = np.stack(raw) if isinstance(raw, list) else np.asarray(raw)
            if query.ndim == 1:
                query = query.reshape(1, dim)
            matches = index.search(query, count, threads=0)
            neighbors = np.asarray(matches.keys).reshape(len(batch_keys), count)
            scores = 1 - np.asarray(matches.distances).reshape(len(batch_keys), count)
            other = papers[neighbors]
            good = (scores >= threshold) & (other != papers[batch_keys, None])
            if mode == "sscd":
                distinct = np.sort(np.where(good, other, -1), axis=1)
                degree = (distinct[:, 0] >= 0) + np.count_nonzero(np.diff(distinct), axis=1)
                hub_limit = 4
            else:
                degree = np.count_nonzero(good, axis=1)
                hub_limit = 5
            return neighbors, scores, good, degree >= hub_limit

        matched_neighbors: list[np.ndarray] = []
        with tempfile.TemporaryFile() as edges:
            for pos in range(0, len(query_ids), BATCH):
                keys = query_ids[pos : pos + BATCH]
                neighbors, scores, good, is_hub = _query_batch(keys)
                veto[keys] = is_hub
                rows, cols = np.nonzero(good & ~veto[keys, None] & (good.cumsum(axis=1) <= top_k))
                if len(rows):
                    batch = np.empty(len(rows), dtype=edge)
                    batch["i"], batch["j"], batch["score"] = keys[rows], neighbors[rows, cols], scores[rows, cols]
                    batch.tofile(edges)
                    if incremental:
                        matched_neighbors.append(neighbors[rows, cols].astype(np.uint64))
                if pos % (100 * BATCH) == 0:
                    _log(f"{mode} queried={pos + len(keys)}/{len(query_ids)}")
            if incremental and matched_neighbors:
                hist_ids = np.unique(np.concatenate(matched_neighbors))
                hist_ids = hist_ids[~is_new[hist_ids]]
                for pos in range(0, len(hist_ids), BATCH):
                    hkeys = hist_ids[pos : pos + BATCH]
                    _, _, _, hhub = _query_batch(hkeys)
                    veto[hkeys] = hhub
            del index
            edges.seek(0)
            while len(batch := np.fromfile(edges, dtype=edge, count=65536)):
                for i, j, score in batch[~veto[batch["j"]]]:
                    self.record(locations[i], locations[j], score, via)
        _log(f"{mode} high_degree={veto.sum()}")


def find_candidates(
    shards_dir: Path,
    *,
    modes="auto",
    embedder_version=None,
    max_shards=None,
    min_cosine=0.80,
    min_blot_cosine=0.96,
    max_phash_dist=3,
    top_k=8,
    max_pairs=300,
    state_file: Path | None = None,
    only_new_shards: bool = False,
    update_state: bool = True,
    processed_out: set[str] | None = None,
):
    started = time.monotonic()
    selected = MODES if modes == "auto" else set(modes.split(","))
    if not selected <= MODES:
        raise ValueError("expected auto or a subset of hashes,blots,sscd")
    all_paths = sorted(shards_dir.rglob("*.parquet"))[:max_shards]
    prior_processed = load_shard_watermark(state_file) if state_file else set()
    new_shards: set[Path] | None = None
    if only_new_shards:
        new_shards = {p for p in all_paths if shard_key(p, shards_dir) not in prior_processed}
        if not new_shards:
            _log(f"only_new_shards=True shards_total={len(all_paths)} new_shards=0; skipped")
            if processed_out is not None:
                processed_out.update(prior_processed)
            return []
    sweep = Sweep(all_paths, embedder_version, max_pairs, new_shards=new_shards)
    if only_new_shards and new_shards is not None:
        active_new = {p for p in sweep.shards if p in new_shards}
        if not active_new:
            _log(f"only_new_shards=True matching_new_shards=0; skipped")
            if processed_out is not None:
                processed_out.update(prior_processed)
            return []
        sweep.new_shards = active_new
    if "hashes" in selected:
        sweep.hashes(max_phash_dist)
    if "blots" in selected:
        sweep.ann("blots", min_blot_cosine, top_k)
    if "sscd" in selected:
        if any(v.startswith("sscd_") for v in sweep.shards.values()):
            sweep.ann("sscd", min_cosine, top_k)
        else:
            _log("sscd skipped (no sscd_* shards, dct_fallback_v1 excluded)")
    hits = sweep.ranked()
    read = len(sweep.loaded - sweep.errors)
    completed = prior_processed | {
        shard_key(p, shards_dir) for p in sweep.shards if p not in sweep.errors
    }
    if processed_out is not None:
        processed_out.update(completed)
    if state_file is not None and update_state:
        save_shard_watermark(state_file, completed)
    _log(
        f"shards_read={read} shards_skipped={sweep.path_count - read} unreadable={len(sweep.errors)} "
        f"total_panels={sweep.total} distinct_papers={len(sweep.papers)} "
        f"candidates_by_via={dict(Counter(h['via'] for h in hits))} elapsed_sec={time.monotonic() - started:.2f}"
    )
    return hits


PDF_IMAGE = re.compile(r"(.+)-p\d+-(?:render|\d+)-[0-9a-f]{12}\.png$")
BLOOD_PDF_IMAGE = re.compile(r"(.+\.pdf)-p(\d+)-(\d+)\.jpe?g$", re.IGNORECASE)


def _asset_name(name):
    return re.sub(r"^\d+-", "", name)


def _extract_blood_pdf_jpegs(pdf_path: Path, out_dir: Path, asset_name: str, wanted: set[str]) -> dict[str, Path]:
    import hashlib
    import fitz

    found: dict[str, Path] = {}
    seen_hashes: set[bytes] = set()
    jpeg_count = 0
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return found
    try:
        for page_num in range(1, len(doc) + 1):
            page = doc[page_num - 1]
            for info in page.get_images(full=True):
                xref = info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                raw = extracted.get("image") or b""
                if len(raw) < 2 or raw[:2] != b"\xff\xd8":
                    continue
                digest = hashlib.blake2b(raw, digest_size=16).digest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                jpeg_count += 1
                name = f"{asset_name}-p{page_num}-{jpeg_count}.jpg"
                if name in wanted:
                    dest = out_dir / name
                    dest.write_bytes(raw)
                    found[name] = dest
    finally:
        doc.close()
    return found


def _lookup_openalex_pdf_gcs_uri(pid: str) -> str | None:
    try:
        from scripts.audit_db import connect

        with connect() as conn:
            row = conn.execute(
                "SELECT impact_signals->>'openalex_pdf_gcs_uri' AS uri FROM grade_s_candidates WHERE pmcid = %s",
                (pid,),
            ).fetchone()
            uri = row["uri"] if isinstance(row, dict) else (row[0] if row else None)
            return uri if isinstance(uri, str) and uri.startswith("gs://") else None
    except Exception:
        return None


def _lookup_caption_for_figure(captions: dict[str, str], figure_name: str) -> str:
    if not captions or not figure_name:
        return ""
    asset = _asset_name(figure_name)
    stem = Path(asset).stem.casefold()
    candidates = [asset.casefold(), stem]
    for suffix in ("_lrg", "_html"):
        if stem.endswith(suffix):
            candidates.append(stem[: -len(suffix)])
    for key in candidates:
        if key in captions:
            return captions[key]
    for key, text in captions.items():
        if key and (key in stem or stem in key):
            return text
    return ""


def _parse_xml_article_metadata(doc) -> tuple[str, set[str], dict[str, Any]]:
    title = ""
    surnames: set[str] = set()
    root = doc.getroot()
    article_type = str(root.attrib.get("article-type") or "").strip().casefold() if root is not None else ""
    subjects_parts: list[str] = []
    for subj in doc.findall(".//{*}article-meta/{*}article-categories//{*}subject"):
        txt = "".join(subj.itertext()).strip()
        if txt:
            subjects_parts.append(txt)
    article_title = doc.find(".//{*}article-meta/{*}title-group/{*}article-title")
    if article_title is not None:
        title = normalize_title("".join(article_title.itertext()))
    for node in doc.findall(
        ".//{*}article-meta/{*}contrib-group/{*}contrib[@contrib-type='author']//{*}surname"
    ):
        if node.text:
            surnames.add(node.text.strip().casefold())
    captions: dict[str, str] = {}
    for fig in doc.findall(".//{*}fig"):
        cap_parts: list[str] = []
        for tag in ("label", "caption"):
            for el in fig.findall(f"./{{*}}{tag}"):
                t = " ".join("".join(el.itertext()).split())
                if t:
                    cap_parts.append(t)
        cap_text = " ".join(cap_parts).strip()
        if not cap_text:
            continue
        for graphic in fig.findall(".//{*}graphic"):
            href = ""
            for ak, av in graphic.attrib.items():
                if ak.endswith("href") and av:
                    href = av.strip()
                    break
            if not href:
                continue
            base = Path(href).name.casefold()
            stem = Path(href).stem.casefold()
            captions[base] = cap_text
            captions[stem] = cap_text
    meta = {
        "article_type": article_type,
        "subjects": " | ".join(subjects_parts),
        "captions": captions,
    }
    return title, surnames, meta


def _fetch_figures(root, pid, doi, figures):
    from scripts.lib import safe_etree
    from scripts.lib.fetch import FIGURES, XML

    directory = Path(tempfile.mkdtemp(dir=root))
    package = Package(directory)
    legacy_pdfs = {_asset_name(m[1]) for f in figures if (m := PDF_IMAGE.fullmatch(f))}
    blood_pdfs = {_asset_name(m[1]) for f in figures if (m := BLOOD_PDF_IMAGE.fullmatch(f))}
    want_pdf = bool(legacy_pdfs or blood_pdfs)
    wanted = {_asset_name(name) for name in figures}

    if "article.pdf" in blood_pdfs and not pid.startswith("PMC"):
        gcs_uri = _lookup_openalex_pdf_gcs_uri(pid)
        if gcs_uri:
            subprocess.run(
                ["gcloud", "storage", "cp", gcs_uri, str(directory / "article.pdf")],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    if pid.startswith("PMC") or not (directory / "article.pdf").is_file():
        package.assets = FIGURES | XML | ({".pdf"} if want_pdf else set())
        package.fetch({"pmcid": pid, "doi": doi or "", "corpus_source": "pmc_oa"}, fetch_publisher_books=False)
    files = {}
    surnames = set()
    title = ""
    xml_meta: dict[str, Any] = {"article_type": "", "subjects": "", "captions": {}}
    for path in list(directory.iterdir()):
        if path.suffix.lower() == ".pdf":
            aname = _asset_name(path.name)
            if aname in blood_pdfs:
                files.update(_extract_blood_pdf_jpegs(path, directory, aname, wanted))
            if _asset_name(path.stem) in legacy_pdfs:
                for record in extract_supp_pdf_images(path, directory, render=True, max_pages=40):
                    image = Path(record["path"])
                    files[_asset_name(image.name)] = image
        elif path.suffix.lower() in FIGURES:
            files[_asset_name(path.name)] = path
        elif path.suffix.lower() in XML:
            try:
                doc = safe_etree.parse(path)
            except (safe_etree.ParseError, ValueError):
                continue
            parsed_title, parsed_surnames, parsed_meta = _parse_xml_article_metadata(doc)
            if parsed_title and not title:
                title = parsed_title
            surnames.update(parsed_surnames)
            if parsed_meta["article_type"] and not xml_meta["article_type"]:
                xml_meta["article_type"] = parsed_meta["article_type"]
            if parsed_meta["subjects"]:
                xml_meta["subjects"] = " | ".join(
                    p for p in (xml_meta["subjects"], parsed_meta["subjects"]) if p
                )
            xml_meta["captions"].update(parsed_meta["captions"])
    files = {name: path for name, path in files.items() if name in wanted}
    keep = set(files.values())
    for path in directory.iterdir():
        if path.is_file() and path not in keep:
            path.unlink()
    return files, surnames, title, xml_meta


def _load_crop(files, cand, side):
    path = files.get(_asset_name(cand[f"figure_{side}"]))
    if not path:
        return None
    img = cv.imread(str(path))
    x, y, w, h = cand[f"box_{side}"]
    if img is None or min(x, y) < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        return None
    crop = img[y : y + h, x : x + w]
    channel = cand[f"channel_{side}"]
    if channel in ("R", "G", "B"):
        return normalize_channel_clahe(crop[:, :, "BGR".index(channel)])
    return crop


def resolve_rerank_onnx_path(
    model_path_or_uri: str | Path,
    *,
    cache_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    raw = str(model_path_or_uri).strip()
    if raw.startswith("gs://"):
        name = Path(raw.rstrip("/")).name
        if not name:
            raise ValueError(f"invalid GCS model URI: {raw}")
        local_path = cache_dir / name
        if local_path.is_file() and local_path.stat().st_size > 0:
            return local_path
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_dir / f".{name}.{os.getpid()}.tmp"
        try:
            subprocess.run(["gcloud", "storage", "cp", raw, str(tmp_path)], check=True)
            tmp_path.replace(local_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return local_path
    path = Path(raw)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX reranker model not found: {path}")
    return path


def decode_panel_image(image: np.ndarray | bytes | bytearray | memoryview | str | Path | None) -> np.ndarray | None:
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        return image if image.size > 0 else None
    if isinstance(image, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(image, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv.imdecode(buf, cv.IMREAD_COLOR)
    if isinstance(image, (str, Path)):
        return cv.imread(str(image), cv.IMREAD_COLOR)
    raise TypeError(f"unsupported panel image type: {type(image).__name__}")


def preprocess_panel_for_dino(
    image: np.ndarray | bytes | bytearray | memoryview | str | Path,
    *,
    input_size: int = DINO_INPUT_SIZE,
) -> np.ndarray:
    arr = decode_panel_image(image)
    if arr is None or arr.size == 0:
        raise ValueError("empty or unreadable panel image")
    if arr.ndim == 2:
        rgb = cv.cvtColor(arr, cv.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = cv.cvtColor(arr, cv.COLOR_BGRA2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = cv.cvtColor(arr, cv.COLOR_BGR2RGB)
    else:
        raise ValueError(f"unsupported panel image shape: {arr.shape}")
    resized = cv.resize(rgb, (input_size, input_size), interpolation=cv.INTER_CUBIC)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _inline_crop_for_side(cand: dict[str, Any], side: str):
    for prefix in ("crop", "image", "image_bytes", "crop_path", "image_path"):
        val = cand.get(f"{prefix}_{side}")
        if val is not None:
            return val
    return None


class ForensicDinoReranker:
    """Stage-2 Forensic-DINOv2-small ONNX reranker for cross-paper candidate pairs."""

    def __init__(
        self,
        model_path_or_uri: str | Path | None = None,
        *,
        session: Any = None,
        cache_dir: Path = DEFAULT_MODELS_DIR,
        input_size: int = DINO_INPUT_SIZE,
        intra_op_threads: int = 2,
    ) -> None:
        self.input_size = int(input_size)
        self.model_path: Path | None = None
        if session is not None:
            self.session = session
        else:
            if not model_path_or_uri:
                model_path_or_uri = default_rerank_onnx_uri()
            self.model_path = resolve_rerank_onnx_path(model_path_or_uri, cache_dir=cache_dir)
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(intra_op_threads))
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.input_name = inputs[0].name if inputs else "input"
        self.output_name = outputs[0].name if outputs else "output"

    def preprocess(self, image: np.ndarray | bytes | bytearray | memoryview | str | Path) -> np.ndarray:
        return preprocess_panel_for_dino(image, input_size=self.input_size)

    def embed(self, image: np.ndarray | bytes | bytearray | memoryview | str | Path) -> np.ndarray:
        tensor = self.preprocess(image)
        out = self.session.run([self.output_name], {self.input_name: tensor})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec

    def score_pair(
        self,
        image_a: np.ndarray | bytes | bytearray | memoryview | str | Path,
        image_b: np.ndarray | bytes | bytearray | memoryview | str | Path,
    ) -> float:
        emb_a = self.embed(image_a)
        emb_b = self.embed(image_b)
        return float(np.clip(float(np.dot(emb_a, emb_b)), -1.0, 1.0))

    def rerank_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        crop_resolver: Callable[[dict[str, Any], str], Any] | None = None,
        min_cos: float = 0.65,
        top_k: int = 500,
        filter_non_experimental: bool = False,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        pool = sorted(candidates, key=lambda c: -float(c.get("score", 0.0)))[: max(1, int(top_k))]
        emb_cache: dict[tuple[Any, ...], np.ndarray | None] = {}
        exp_cache: dict[tuple[Any, ...], tuple[bool, str | None]] = {}
        counts = Counter()

        def _panel_key(cand: dict[str, Any], side: str) -> tuple[Any, ...] | None:
            pid = cand.get(f"paper_{side}")
            fig = cand.get(f"figure_{side}")
            box = cand.get(f"box_{side}")
            ch = cand.get(f"channel_{side}")
            if pid is None or fig is None or box is None:
                return None
            return (pid, fig, tuple(box), ch)

        def _run(resolver: Callable[[dict[str, Any], str], Any]) -> list[dict[str, Any]]:
            kept: list[dict[str, Any]] = []
            for cand in pool:
                if filter_non_experimental:
                    meta_ok, meta_reason, _ = evaluate_hit_precision(cand)
                    if not meta_ok:
                        counts[f"meta:{meta_reason}"] += 1
                        continue
                sscd_cos = float(cand.get("sscd_cos", cand.get("score", 0.0)))
                modality = str(cand.get("modality") or "")
                embs: list[np.ndarray | None] = []
                rejected_crop = False
                for side in ("a", "b"):
                    pkey = _panel_key(cand, side)
                    if filter_non_experimental and pkey is not None and pkey in exp_cache:
                        ok_exp, reason_exp = exp_cache[pkey]
                        if not ok_exp:
                            counts[f"crop:{reason_exp}"] += 1
                            rejected_crop = True
                            break
                    if pkey is not None and pkey in emb_cache:
                        embs.append(emb_cache[pkey])
                        continue
                    raw = resolver(cand, side)
                    if raw is None:
                        emb = None
                    else:
                        if filter_non_experimental:
                            ok_exp, reason_exp, _ = assess_crop_experimental(raw, modality=modality)
                            if pkey is not None:
                                exp_cache[pkey] = (ok_exp, reason_exp)
                            if not ok_exp:
                                counts[f"crop:{reason_exp}"] += 1
                                rejected_crop = True
                                break
                        try:
                            emb = self.embed(raw)
                        except (OSError, ValueError, TypeError, cv.error) as exc:
                            counts["embed_errors"] += 1
                            _log(f"WARN dino embed failed {cand.get(f'paper_{side}')}: {exc}")
                            emb = None
                    if pkey is not None:
                        emb_cache[pkey] = emb
                    embs.append(emb)
                if rejected_crop:
                    continue
                emb_a, emb_b = embs
                if emb_a is None or emb_b is None:
                    counts["missing_crop"] += 1
                    item = dict(cand)
                    item["sscd_cos"] = round(sscd_cos, 5)
                    item["dino_cos"] = None
                    item["fused_cos"] = None
                    kept.append(item)
                    continue
                dino_cos = float(np.clip(float(np.dot(emb_a, emb_b)), -1.0, 1.0))
                if dino_cos < min_cos:
                    counts["filtered"] += 1
                    continue
                counts["reranked"] += 1
                fused_cos = 0.5 * sscd_cos + 0.5 * dino_cos
                item = dict(cand)
                item["sscd_cos"] = round(sscd_cos, 5)
                item["dino_cos"] = round(dino_cos, 5)
                item["fused_cos"] = round(fused_cos, 5)
                if isinstance(item.get("evidence_json"), dict):
                    item["evidence_json"] = {
                        **item["evidence_json"],
                        "sscd_cos": item["sscd_cos"],
                        "dino_cos": item["dino_cos"],
                        "fused_cos": item["fused_cos"],
                    }
                kept.append(item)
            kept.sort(
                key=lambda c: (
                    c.get("fused_cos") is not None,
                    float(c["fused_cos"]) if c.get("fused_cos") is not None else float(c.get("score", 0.0)),
                    float(c["dino_cos"]) if c.get("dino_cos") is not None else -2.0,
                ),
                reverse=True,
            )
            _log(f"dino_rerank input={len(pool)} kept={len(kept)} stats={dict(counts)}")
            return kept

        if crop_resolver is not None:
            return _run(crop_resolver)

        wanted: dict[str, set[str]] = {}
        for cand in pool:
            for side in ("a", "b"):
                if _inline_crop_for_side(cand, side) is None:
                    pid = cand.get(f"paper_{side}")
                    fig = cand.get(f"figure_{side}")
                    if pid and fig:
                        wanted.setdefault(pid, set()).add(fig)

        if not wanted:
            return _run(_inline_crop_for_side)

        fetch_cache: dict[str, dict[str, Path]] = {}
        with tempfile.TemporaryDirectory() as root:

            def _default_resolver(cand: dict[str, Any], side: str):
                inline = _inline_crop_for_side(cand, side)
                if inline is not None:
                    return inline
                pid = cand.get(f"paper_{side}")
                if not pid:
                    return None
                if pid not in fetch_cache:
                    try:
                        files, _, _, _ = _fetch_figures(root, pid, cand.get(f"doi_{side}"), wanted.get(pid, set()))
                        fetch_cache[pid] = files
                    except (FetchError, OSError, ValueError, RuntimeError, cv.error) as exc:
                        _log(f"WARN {pid} dino crop fetch failed {type(exc).__name__}")
                        fetch_cache[pid] = {}
                return _load_crop(fetch_cache[pid], cand, side)

            return _run(_default_resolver)


def _verify_pair(cand, a, b, min_inliers, min_zncc):
    return verify_panel_pair(cand, a, b, min_inliers=min_inliers, min_zncc=min_zncc)


def verify_candidates_sift(
    candidates: list[dict],
    *,
    min_inliers=20,
    min_zncc=0.80,
    filter_non_experimental: bool = True,
):
    wanted = {}
    for cand in candidates:
        for side in ("a", "b"):
            wanted.setdefault(cand[f"paper_{side}"], set()).add(cand[f"figure_{side}"])
    cache = {}
    verified = []
    counts = Counter()
    with tempfile.TemporaryDirectory() as root:
        for cand in candidates:
            for side in ("a", "b"):
                pid = cand[f"paper_{side}"]
                if pid not in cache:
                    try:
                        cache[pid] = _fetch_figures(root, pid, cand[f"doi_{side}"], wanted[pid])
                    except (FetchError, OSError, ValueError, RuntimeError, cv.error) as exc:
                        _log(f"WARN {pid} fetch failed {type(exc).__name__}")
                        cache[pid] = ({}, set(), "", {"article_type": "", "subjects": "", "captions": {}})
            fa, authors_a, title_a, meta_a = cache[cand["paper_a"]]
            fb, authors_b, title_b, meta_b = cache[cand["paper_b"]]
            if not authors_a.isdisjoint(authors_b):
                counts["shared_author"] += 1
                continue
            if title_a and title_b and is_same_or_updated_edition_title(title_a, title_b):
                counts["same_title"] += 1
                continue
            cap_a = _lookup_caption_for_figure(meta_a.get("captions") or {}, cand["figure_a"])
            cap_b = _lookup_caption_for_figure(meta_b.get("captions") or {}, cand["figure_b"])
            try:
                a, b = _load_crop(fa, cand, "a"), _load_crop(fb, cand, "b")
                if a is None or b is None:
                    counts["missing_crop"] += 1
                    _log(f"WARN unavailable crop {cand['figure_a'] if a is None else cand['figure_b']}")
                    continue
                ok_prec, prec_reason, _ = evaluate_hit_precision(
                    cand,
                    title_a=title_a,
                    title_b=title_b,
                    article_type_a=str(meta_a.get("article_type") or ""),
                    article_type_b=str(meta_b.get("article_type") or ""),
                    subjects_a=str(meta_a.get("subjects") or ""),
                    subjects_b=str(meta_b.get("subjects") or ""),
                    caption_a=cap_a,
                    caption_b=cap_b,
                    crop_a=a if filter_non_experimental else None,
                    crop_b=b if filter_non_experimental else None,
                )
                if not ok_prec:
                    counts[f"filtered:{prec_reason}"] += 1
                    continue
                counts["compared"] += 1
                hit = _verify_pair(cand, a, b, min_inliers, min_zncc)
                if hit:
                    counts[hit["verify_method"]] += 1
                    verified.append(hit)
            except (OSError, ValueError, cv.error, np.linalg.LinAlgError) as exc:
                counts["errors"] += 1
                _log(f"WARN {cand['paper_a']} {cand['paper_b']} verification failed {type(exc).__name__}")
    _log(f"verification={dict(counts)} sift_verified={len(verified)}")
    return verified


def filter_existing_new_hits(
    *,
    apply: bool = False,
    fetch_crops: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score pending `status = 'new'` `batch_v17/cross_paper_image_reuse` rows with precision filters."""
    from scripts.audit_db import connect

    with connect() as conn:
        lim_sql = f"LIMIT {int(limit)}" if limit is not None and limit > 0 else ""
        rows = conn.execute(
            f"""
            SELECT h.id, h.paper_id, h.score, h.evidence_json,
                   COALESCE(NULLIF(ga.title, ''), NULLIF(pa.title, ''), '') AS title_a,
                   COALESCE(NULLIF(gb.title, ''), NULLIF(pb.title, ''), '') AS title_b,
                   COALESCE(NULLIF(ga.journal, ''), NULLIF(pa.journal_canonical, ''), '') AS db_journal_a,
                   COALESCE(NULLIF(gb.journal, ''), NULLIF(pb.journal_canonical, ''), '') AS db_journal_b
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates ga ON ga.pmcid = h.evidence_json->>'paper_a'
            LEFT JOIN grade_s_candidates gb ON gb.pmcid = h.evidence_json->>'paper_b'
            LEFT JOIN papers pa ON pa.pmcid = h.evidence_json->>'paper_a'
            LEFT JOIN papers pb ON pb.pmcid = h.evidence_json->>'paper_b'
            WHERE h.scanner_name = 'batch_v17/cross_paper_image_reuse'
              AND h.status = 'new'
            ORDER BY h.id
            {lim_sql}
            """
        ).fetchall()

    to_dismiss: list[tuple[int, str, str]] = []
    reasons: Counter[str] = Counter()
    kept_ids: list[int] = []

    fetch_cache: dict[str, tuple[dict[str, Path], set[str], str, dict[str, Any]]] = {}
    tmp_ctx = tempfile.TemporaryDirectory() if fetch_crops else None
    try:
        root_dir = tmp_ctx.name if tmp_ctx is not None else ""
        for row in rows:
            ev = dict(row["evidence_json"] or {})
            if not ev.get("journal_a") and row["db_journal_a"]:
                ev["journal_a"] = row["db_journal_a"]
            if not ev.get("journal_b") and row["db_journal_b"]:
                ev["journal_b"] = row["db_journal_b"]
            title_a = str(row["title_a"] or ev.get("title_a") or "")
            title_b = str(row["title_b"] or ev.get("title_b") or "")

            ok, reason, _ = evaluate_hit_precision(ev, title_a=title_a, title_b=title_b)
            if ok and fetch_crops:
                pa_id, pb_id = str(ev.get("paper_a") or ""), str(ev.get("paper_b") or "")
                for pid, doi_k, fig_k in (
                    (pa_id, "doi_a", "figure_a"),
                    (pb_id, "doi_b", "figure_b"),
                ):
                    if pid and pid not in fetch_cache:
                        try:
                            fetch_cache[pid] = _fetch_figures(
                                root_dir, pid, ev.get(doi_k), {str(ev.get(fig_k) or "")}
                            )
                        except Exception:
                            fetch_cache[pid] = ({}, set(), "", {"article_type": "", "subjects": "", "captions": {}})
                fa, auth_a, xml_ta, meta_a = fetch_cache.get(
                    pa_id, ({}, set(), "", {"article_type": "", "subjects": "", "captions": {}})
                )
                fb, auth_b, xml_tb, meta_b = fetch_cache.get(
                    pb_id, ({}, set(), "", {"article_type": "", "subjects": "", "captions": {}})
                )
                if auth_a and auth_b and not auth_a.isdisjoint(auth_b):
                    ok, reason = False, "shared_author_xml"
                else:
                    crop_a = _load_crop(fa, ev, "a") if fa else None
                    crop_b = _load_crop(fb, ev, "b") if fb else None
                    ok, reason, _ = evaluate_hit_precision(
                        ev,
                        title_a=xml_ta or title_a,
                        title_b=xml_tb or title_b,
                        article_type_a=str(meta_a.get("article_type") or ""),
                        article_type_b=str(meta_b.get("article_type") or ""),
                        subjects_a=str(meta_a.get("subjects") or ""),
                        subjects_b=str(meta_b.get("subjects") or ""),
                        caption_a=_lookup_caption_for_figure(meta_a.get("captions") or {}, str(ev.get("figure_a") or "")),
                        caption_b=_lookup_caption_for_figure(meta_b.get("captions") or {}, str(ev.get("figure_b") or "")),
                        crop_a=crop_a,
                        crop_b=crop_b,
                    )
            if not ok and reason:
                reasons[reason] += 1
                note = (
                    f"Auto-filtered by cross-paper precision guard ({reason}): "
                    f"{ev.get('paper_a')}:{ev.get('figure_a')} <-> {ev.get('paper_b')}:{ev.get('figure_b')}"
                )
                to_dismiss.append((int(row["id"]), reason, note))
            else:
                kept_ids.append(int(row["id"]))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    dismissed = 0
    if apply and to_dismiss:
        now_iso = datetime.now(UTC).isoformat()
        with connect() as conn:
            with conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(99001)")
                for hit_id, reason, note in to_dismiss:
                    cur = conn.execute(
                        """
                        UPDATE scanner_hits
                        SET status = 'dismissed',
                            source_metadata = COALESCE(source_metadata, '{}'::jsonb) || jsonb_build_object(
                                'dismiss_reason', %s::text,
                                'dismiss_note', %s::text,
                                'dismissed_by', 'sweep_panel_index_precision_filter',
                                'dismissed_at', %s::text
                            )
                        WHERE id = %s AND status = 'new'
                        """,
                        (f"prescreen_{reason}", note, now_iso, hit_id),
                    )
                    dismissed += int(cur.rowcount or 0)

    return {
        "apply": bool(apply),
        "fetch_crops": bool(fetch_crops),
        "total_checked": len(rows),
        "would_dismiss": len(to_dismiss),
        "dismissed": dismissed,
        "kept": len(kept_ids),
        "reasons": dict(reasons),
        "sample_dismissals": [
            {"id": hid, "reason": rsn, "note": nt} for hid, rsn, nt in to_dismiss[:15]
        ],
    }


def enqueue_hits(verified: list[dict], sweep_tag: str) -> int:
    if not verified:
        return 0
    import psycopg

    from scripts.audit_db import require_env

    inserted = 0
    with psycopg.connect(require_env("DATABASE_URL")) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(99001)")
        pids = list({h["paper_a"] for h in verified})
        cur.execute("SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)", (pids,))
        in_f = {r[0] for r in cur.fetchall()}
        cur.execute(
            "SELECT DISTINCT paper_id FROM scanner_hits WHERE paper_id = ANY(%s) AND scanner_name = 'batch_v17/cross_paper_image_reuse'",
            (pids,),
        )
        in_h = {r[0] for r in cur.fetchall()}
        for h in verified:
            pid = h["paper_a"]
            if pid in in_f or pid in in_h:
                continue
            dino_tag = (
                f", dino={h['dino_cos']}, fused={h['fused_cos']}"
                if h.get("dino_cos") is not None
                else ""
            )
            summary = (
                f"Cross-paper image reuse ({h['via']}, {h['verify_method']} {h['sift_inliers']} inliers, "
                f"ZNCC={h['sift_zncc']}{dino_tag}): "
                f"{h['paper_a']}:{h['figure_a']} <-> {h['paper_b']}:{h['figure_b']}"
            )
            ev = {**h, "rule": "cross_paper_image_reuse", "sweep": sweep_tag}
            score = min(0.995, 0.90 + min(float(h["sift_zncc"]), 1.0) * 0.09)
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, 'batch_v17/cross_paper_image_reuse', %s, 'new', %s, %s::jsonb, FALSE)
                """,
                (pid, score, summary, json.dumps(ev)),
            )
            in_h.add(pid)
            inserted += 1
        conn.commit()
    return inserted


def main():
    started = time.monotonic()
    bucket = os.getenv("GCS_CORPUS_BUCKET", "mbuffett-science-audit-corpus")
    ap = argparse.ArgumentParser(description="Sync GCS panel shards and detect cross-paper image reuse")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data_tmp" / "panel_index_sweep")
    ap.add_argument("--shards-dir", type=Path)
    ap.add_argument("--gcs-uri", default=f"gs://{bucket}/panel_index/shards_sscd_v2")
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--embedder-version", help="Exact version or prefix ending in an underscore, e.g. sscd_")
    ap.add_argument("--modes", default="auto", help="auto or comma-separated hashes,blots,sscd")
    ap.add_argument("--max-shards", type=int)
    ap.add_argument("--min-cosine", type=float, default=0.80)
    ap.add_argument("--min-blot-cosine", type=float, default=0.96)
    ap.add_argument("--max-phash-dist", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=300)
    ap.add_argument(
        "--rerank-onnx",
        nargs="?",
        const=default_rerank_onnx_uri(bucket),
        default=None,
        help="Path or gs:// URI to Forensic-DINOv2 ONNX model for Stage-2 reranking "
        "(pass bare --rerank-onnx to use default GCS model cached in data_tmp/models/)",
    )
    ap.add_argument("--rerank-min-cos", type=float, default=0.65)
    ap.add_argument("--rerank-top-k", type=int, default=500)
    ap.add_argument("--state-file", type=Path, help="JSON watermark file tracking processed shards")
    ap.add_argument(
        "--only-new-shards",
        action="store_true",
        help="Query only shards not yet recorded in --state-file against the full historical index",
    )
    ap.add_argument("--verify-sift", action="store_true")
    ap.add_argument("--no-pixel-filter", action="store_true", help="Disable pixel-level non-experimental schematic/logo crop filter")
    ap.add_argument(
        "--filter-existing-new",
        action="store_true",
        help="Evaluate pending status='new' cross_paper_image_reuse rows in DB (dry-run unless --apply is set)",
    )
    ap.add_argument("--apply", action="store_true", help="Apply DB dismissals with --filter-existing-new")
    ap.add_argument("--fetch-crops", action="store_true", help="Also fetch XML & crops during --filter-existing-new")
    ap.add_argument("--filter-limit", type=int, default=None, help="Optional row limit for --filter-existing-new")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.filter_existing_new:
        summary = filter_existing_new_hits(
            apply=bool(args.apply and not args.dry_run),
            fetch_crops=bool(args.fetch_crops),
            limit=args.filter_limit,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.modes != "auto" and not set(args.modes.split(",")) <= MODES:
        ap.error("expected auto or a subset of hashes,blots,sscd")
    if min(args.max_pairs, args.top_k, args.rerank_top_k) < 1 or (
        args.max_shards is not None and args.max_shards < 1
    ):
        ap.error("limits must be positive")
    if not (-1.0 <= args.rerank_min_cos <= 1.0):
        ap.error("--rerank-min-cos must be between -1 and 1")
    if args.enqueue and not args.dry_run and not args.verify_sift:
        ap.error("--enqueue requires --verify-sift")

    uri = args.gcs_uri.rstrip("/")
    shards_dir = args.shards_dir or (args.work_dir / Path(uri).name)
    if not args.no_sync:
        shards_dir.mkdir(parents=True, exist_ok=True)
        probe = subprocess.run(
            ["gcloud", "storage", "ls", f"{uri}/*.parquet"],
            check=False,
            text=True,
            capture_output=True,
        )
        files = [line for line in probe.stdout.splitlines() if line.strip()]
        if not files:
            _log(f"no shards found at {uri}; nothing to sync")
        elif args.max_shards:
            subprocess.run(
                ["gcloud", "storage", "cp", "-I", str(shards_dir) + "/"],
                input="\n".join(files[: args.max_shards]) + "\n",
                text=True,
                check=True,
            )
        else:
            subprocess.run(["gcloud", "storage", "rsync", "-r", uri, str(shards_dir)], check=True)
    if not shards_dir.is_dir():
        ap.error(f"no such directory {shards_dir}")
    state_file = args.state_file
    if args.only_new_shards and state_file is None:
        state_file = args.work_dir / "panel_sweep_state.json"

    processed_keys: set[str] = set()
    cands = find_candidates(
        shards_dir,
        modes=args.modes,
        embedder_version=args.embedder_version,
        max_shards=args.max_shards,
        min_cosine=args.min_cosine,
        min_blot_cosine=args.min_blot_cosine,
        max_phash_dist=args.max_phash_dist,
        top_k=args.top_k,
        max_pairs=args.max_pairs,
        state_file=state_file,
        only_new_shards=args.only_new_shards,
        update_state=False,
        processed_out=processed_keys,
    )
    if args.rerank_onnx and cands:
        reranker = ForensicDinoReranker(args.rerank_onnx)
        cands = reranker.rerank_candidates(
            cands,
            min_cos=args.rerank_min_cos,
            top_k=args.rerank_top_k,
            filter_non_experimental=not args.no_pixel_filter,
        )
    results = (
        verify_candidates_sift(cands, filter_non_experimental=not args.no_pixel_filter)
        if args.verify_sift
        else cands
    )
    out_path = args.out or (args.work_dir / "cross_paper_image_hits.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    if args.enqueue and not args.dry_run:
        added = enqueue_hits(results, "v17_panel_index_gcs")
        _log(f"enqueued={added}")
    if state_file is not None and not args.dry_run and processed_keys:
        save_shard_watermark(state_file, processed_keys)
    _log(f"output={out_path} rows={len(results)} elapsed_sec={time.monotonic() - started:.2f}")


if __name__ == "__main__":
    main()
