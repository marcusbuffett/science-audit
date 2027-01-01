"""Stage-2/3 Cross-Paper Numerical & Curve Indexer, DuckDB Shingle Engine & Exact Verifier.

CLI subcommands:
  - ``extract-staged``: Extract Stage-1 Parquet shards (``meta``, ``cols``,
    ``shingles``, ``raw_vals``) from a local staged publisher directory (e.g.
    ``~/.cache/staged_publisher/``) with multi-process parallelism.
  - ``compact-and-index``: Use DuckDB to compact shards, 256-way hash-partition
    ``shingles``, apply the hub-DF stoplist (``df > 15``), generate Track 1/3
    shingle candidates, build the Track 2 64-D ``int8`` USearch HNSW curve
    index (chunked numpy cosine fallback up to 50,000 curves), extract Track 4
    OOXML workbook genealogy candidates, and copy the raw values of every
    candidate column into ``index/raw_vals.parquet``.
  - ``query-and-verify``: Run pre-verification FP gates (same-DOI / preprint
    title similarity ``>= 0.88``, public benchmark filter, hub quarantine,
    author-overlap stratification with optional DB/Crossref metadata enrichment),
    load raw numeric columns from ``index/raw_vals.parquet`` (falling back to
    the original workbooks for shards without ``raw_vals``), run all 4 exact Stage-3 mathematical
    verification gates:
      1. ``batch_v16/cross_paper_column_affine``
      2. ``batch_v16/cross_paper_curve_reuse``
      3. ``batch_v16/cross_paper_tail_dx_reuse``
      4. ``batch_v16/cross_paper_workbook_genealogy``
    emit ``worker.py``-compatible ``scanner_hits`` JSONL, and optionally write
    to Postgres ``scanner_hits`` via ``--write-db`` (supports ``--dry-run``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import time
import unicodedata
import warnings
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.special import gammaln
from scipy.stats import binom as scipy_binom
from scipy.stats import t as scipy_t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lib import sweep_helpers as v10
from scripts.lib.sweep_helpers import (
    BOOK_EXTENSIONS,
    CURVE_VEC_DIM,
    EXTRACTOR_VERSION,
    MAX_BOOK_BYTES,
    SCHEMA_VERSION,
    SHINGLE_AFFINE_ANGLE_G0,
    SHINGLE_AFFINE_ANGLE_G1,
    SHINGLE_D2_ANGLE_G0,
    SHINGLE_D2_ANGLE_G1,
    SHINGLE_DX_4GRAM,
    SHINGLE_EXACT_4SIG,
    SHINGLE_MINHASH_BAND,
    SHINGLE_TAIL_MINHASH,
    SHINGLE_TAIL_TUPLE,
    NumericIndexEmitter,
    _canonical_4sig,
    is_standard_axis_column,
    is_tail_eligible,
    normalize_doi,
    normalize_title,
    serialize_authors_json,
)

# ---------------------------------------------------------------------------
# Constants & Thresholds
# ---------------------------------------------------------------------------

DEFAULT_MAX_DF = 15
DEFAULT_TOP_K = 12
DEFAULT_MIN_CURVE_COS = 0.990
DEFAULT_TITLE_SIM_DEDUP = 0.88
DEFAULT_DUCKDB_MEMORY = "16GB"

MAX_BRUTE_FORCE_CURVES = 50_000
CURVE_BLOCK = 65_536
VERIFY_BATCH = 4096
SHORT_OVERLAP_ROWS = 32

# Stage-3 mathematical verification thresholds
VERIFY_MIN_ALIGNED_N = 18
VERIFY_MIN_CORR_D2 = 0.999
VERIFY_MIN_HP_NCC = 0.995
VERIFY_MIN_HALF_HP_NCC = 0.98
VERIFY_MAX_P_VALUE = 1e-12
VERIFY_MIN_AFFINE_R2 = 0.9995
VERIFY_MIN_CURVE_R2 = 0.990
VERIFY_MIN_NULL_MARGIN = 0.25
VERIFY_MAX_NULL_HP = 0.75
VERIFY_MIN_ABS_SLOPE = 1e-4
VERIFY_MAX_ABS_SLOPE = 1e4
VERIFY_MAX_MONO_FRAC = 0.88
VERIFY_MIN_HP_ENERGY_RATIO = 0.03
VERIFY_MAX_POLY3_R2 = 0.995

RULE_COLUMN_AFFINE = "batch_v16/cross_paper_column_affine"
RULE_CURVE_REUSE = "batch_v16/cross_paper_curve_reuse"
RULE_TAIL_DX_REUSE = "batch_v16/cross_paper_tail_dx_reuse"
RULE_WORKBOOK_GENEALOGY = "batch_v16/cross_paper_workbook_genealogy"
RETIRED_NUMERIC_RULES = frozenset(
    {
        RULE_CURVE_REUSE,
        RULE_TAIL_DX_REUSE,
        RULE_WORKBOOK_GENEALOGY,
    }
)

EXCLUDED_ARTICLE_TYPES = frozenset(
    {
        "correction",
        "erratum",
        "retraction",
        "retraction-notice",
        "corrigendum",
        "expression-of-concern",
        "editorial-note",
        "review-article",
        "review",
        "editorial",
        "commentary",
    }
)

_TEMP_PAPER_ID_RX = re.compile(r"^tmp[a-z0-9_]{5,}$", re.IGNORECASE)
_ASSET_PREFIX_RX = re.compile(r"^(?:repo|pub)?\d*-", re.IGNORECASE)
_SHARED_REPO_FILE_RX = re.compile(
    r"(?:inter_observer|intra_observer|rdoc|fscores?|parcellation|atlas|cmip\d*|ipcc|"
    r"ssp\d{3}|historical_erf|erf_|fao|nutrient|gfd_qc|world_bank|owid|covid)",
    re.IGNORECASE,
)
_REF_FOIL_HEADER_RX = re.compile(
    r"\b(?:fe2o3|feo|cuo|zno|ruo2|tio2|mno2|ceo2|co3o4|ni2o3|"
    r"(?:cu|fe|ru|pt|au|ag|ni|co|zn|mn|mo|ti|pd|ir)[\s\-_]?foil)\b",
    re.IGNORECASE,
)
_REF_SIGNATURE_HEADER_RX = re.compile(
    r"\b(?:sbs\d+|dbs\d+|signature\s*\d+)\b",
    re.IGNORECASE,
)
_REF_COORD_OR_ID_HEADER_RX = re.compile(
    r"\b(?:latitude|longitude|pmid|chromosome)\b",
    re.IGNORECASE,
)

GENERIC_CREATORS = frozenset(
    {
        "",
        "user",
        "owner",
        "admin",
        "administrator",
        "microsoft",
        "microsoft office user",
        "microsoft account",
        "author",
        "default",
        "lenovo",
        "hp",
        "dell",
        "acer",
        "asus",
        "windows",
        "windows user",
        "mac",
        "macbook",
        "apple",
        "pc",
        "unknown",
        "openpyxl",
        "pandas",
        "r",
        "python",
        "libreoffice",
        "calc",
        "excel",
        "guest",
        "work",
        "lab",
        "student",
        "staff",
        "test",
        "none",
        "n/a",
    }
)

GENERIC_SHEET_SIGS = frozenset(
    {
        "",
        "sheet1",
        "sheet1|sheet2|sheet3",
        "sheet1|sheet2",
        "sheet 1",
        "data",
        "table1",
        "table 1",
        "source data",
        "fig1",
        "fig 1",
        "figure 1",
    }
)

_ORCID_RX = re.compile(r"\b(\d{4}-\d{4}-\d{4}-\d{3}[\dXx])\b")
_SURNAME_CLEAN_RX = re.compile(r"[^a-z]+")
_SPRINGER_DOI_RX = re.compile(r"art(?:%3A|:)(10\.\d+(?:%2F|/)[^/?#]+)", re.IGNORECASE)
_GENERIC_DOI_RX = re.compile(r"(10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+)")


# ---------------------------------------------------------------------------
# ANN Backend (USearch HNSW i8 with chunked exact numpy cosine fallback)
# ---------------------------------------------------------------------------


def _try_import_usearch():
    try:
        from usearch.index import Index, MetricKind, ScalarKind

        return Index, MetricKind, ScalarKind
    except ImportError:
        return None


class CurveAnnIndex:
    """Cosine ANN index over 64-D ``int8`` curve vectors (USearch HNSW or chunked numpy)."""

    def __init__(
        self,
        ndim: int = CURVE_VEC_DIM,
        *,
        connectivity: int = 16,
        expansion_add: int = 128,
        expansion_search: int = 64,
        force_numpy: bool = False,
    ):
        self.ndim = int(ndim)
        self.connectivity = int(connectivity)
        self.expansion_add = int(expansion_add)
        self.expansion_search = int(expansion_search)

        usearch_mods = None if force_numpy else _try_import_usearch()
        if usearch_mods is not None:
            Index, MetricKind, ScalarKind = usearch_mods
            self._backend = "usearch"
            self._index = Index(
                ndim=self.ndim,
                metric=MetricKind.Cos,
                dtype=ScalarKind.I8,
                connectivity=self.connectivity,
                expansion_add=self.expansion_add,
                expansion_search=self.expansion_search,
            )
            self._np_keys: np.ndarray | None = None
            self._np_i8: np.ndarray | None = None
            self._np_unit: np.ndarray | None = None
        else:
            self._backend = "numpy"
            self._index = None
            self._np_keys = np.empty((0,), dtype=np.uint64)
            self._np_i8 = np.empty((0, self.ndim), dtype=np.int8)
            self._np_unit = np.empty((0, self.ndim), dtype=np.float32)

    @property
    def backend(self) -> str:
        return self._backend

    def __len__(self) -> int:
        if self._backend == "usearch":
            return len(self._index)
        assert self._np_keys is not None
        return int(self._np_keys.shape[0])

    @staticmethod
    def _unit_rows(vecs: np.ndarray) -> np.ndarray:
        f = np.asarray(vecs, dtype=np.float32)
        if f.ndim == 1:
            f = f[None, :]
        norms = np.linalg.norm(f, axis=1, keepdims=True)
        return f / np.where(norms > 1e-12, norms, 1.0)

    def add(self, keys: np.ndarray | Sequence[int], vecs: np.ndarray) -> None:
        k_arr = np.asarray(keys, dtype=np.uint64).ravel()
        v_arr = np.ascontiguousarray(vecs, dtype=np.int8)
        if v_arr.ndim == 1:
            v_arr = v_arr[None, :]
        if v_arr.shape[0] == 0:
            return
        if v_arr.shape[1] != self.ndim:
            raise ValueError(f"Expected dim {self.ndim}, got {v_arr.shape}")
        if self._backend == "usearch":
            self._index.add(k_arr, v_arr)
        else:
            assert (
                self._np_keys is not None
                and self._np_i8 is not None
                and self._np_unit is not None
            )
            self._np_keys = np.concatenate([self._np_keys, k_arr])
            self._np_i8 = np.concatenate([self._np_i8, v_arr], axis=0)
            self._np_unit = np.concatenate(
                [self._np_unit, self._unit_rows(v_arr)], axis=0
            )

    def search(
        self,
        vecs: np.ndarray,
        k: int = DEFAULT_TOP_K,
        *,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch top-k cosine search returning ``(keys, similarities, counts)``."""
        q_arr = np.ascontiguousarray(vecs, dtype=np.int8)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        n_q = int(q_arr.shape[0])
        n_idx = len(self)
        actual_k = max(0, min(int(k), n_idx))
        if n_q == 0 or actual_k == 0:
            return (
                np.empty((n_q, 0), dtype=np.uint64),
                np.empty((n_q, 0), dtype=np.float32),
                np.zeros((n_q,), dtype=np.int64),
            )

        if self._backend == "usearch":
            res = self._index.search(q_arr, actual_k)
            if n_q == 1 and not hasattr(res, "counts"):
                r_keys = np.asarray(res.keys, dtype=np.uint64)
                r_dists = np.asarray(res.distances, dtype=np.float32)
                valid = np.isfinite(r_dists)
                c = int(valid.sum())
                keys_2d = np.zeros((1, actual_k), dtype=np.uint64)
                sims_2d = np.full((1, actual_k), -1.0, dtype=np.float32)
                if c > 0:
                    keys_2d[0, :c] = r_keys[:c]
                    sims_2d[0, :c] = np.clip(1.0 - r_dists[:c], -1.0, 1.0)
                return keys_2d, sims_2d, np.array([c], dtype=np.int64)
            r_keys = np.asarray(res.keys, dtype=np.uint64).reshape(n_q, -1)
            r_dists = np.asarray(res.distances, dtype=np.float32).reshape(n_q, -1)
            r_counts = np.asarray(res.counts, dtype=np.int64).ravel()
            sims = np.where(
                np.isfinite(r_dists),
                np.clip(1.0 - r_dists, -1.0, 1.0),
                -1.0,
            ).astype(np.float32)
            return r_keys, sims, r_counts

        if n_idx > MAX_BRUTE_FORCE_CURVES:
            raise RuntimeError(
                f"Refusing brute-force search over {n_idx:,} curves (limit {MAX_BRUTE_FORCE_CURVES:,}). "
                "Install usearch (pip install 'usearch>=2.15,<3') and do not force the numpy backend."
            )
        assert self._np_keys is not None and self._np_unit is not None
        out_keys = np.empty((n_q, actual_k), dtype=np.uint64)
        out_sims = np.empty((n_q, actual_k), dtype=np.float32)
        for start in range(0, n_q, batch_size):
            end = min(n_q, start + batch_size)
            q_unit = self._unit_rows(q_arr[start:end])
            scores = q_unit @ self._np_unit.T
            m = end - start
            row_idx = np.arange(m)[:, None]
            if actual_k < n_idx:
                part = np.argpartition(scores, n_idx - actual_k, axis=1)[:, -actual_k:]
                part_scores = scores[row_idx, part]
                order = np.argsort(-part_scores, axis=1)
                top_idx = part[row_idx, order]
                top_sims = part_scores[row_idx, order]
            else:
                top_idx = np.argsort(-scores, axis=1)
                top_sims = scores[row_idx, top_idx]
            out_keys[start:end] = self._np_keys[top_idx].astype(np.uint64)
            out_sims[start:end] = np.clip(top_sims, -1.0, 1.0).astype(np.float32)
        counts = np.full((n_q,), actual_k, dtype=np.int64)
        return out_keys, out_sims, counts

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._backend == "usearch":
            self._index.save(str(p))
            return p
        assert self._np_keys is not None and self._np_i8 is not None
        with p.open("wb") as fh:
            np.savez(
                fh,
                ndim=np.array([self.ndim], dtype=np.int64),
                keys=self._np_keys,
                vecs=self._np_i8,
            )
        return p

    def load(self, path: str | Path, *, mmap: bool = True) -> None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Curve index file not found: {p}")
        if self._backend == "usearch":
            if mmap:
                self._index.view(str(p))
            else:
                self._index.load(str(p))
            return
        with np.load(p) as data:
            self.ndim = int(data["ndim"][0])
            self._np_keys = np.asarray(data["keys"], dtype=np.uint64)
            self._np_i8 = np.asarray(data["vecs"], dtype=np.int8)
            self._np_unit = (
                self._unit_rows(self._np_i8)
                if len(self._np_i8) > 0
                else np.empty((0, self.ndim), dtype=np.float32)
            )


# ---------------------------------------------------------------------------
# Author Overlap Stratification & Title Similarity (matching cross_paper_index)
# ---------------------------------------------------------------------------


def _ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _extract_author_identities(authors_json: Any) -> tuple[set[str], set[str]]:
    if not authors_json:
        return set(), set()
    parsed = authors_json
    if isinstance(authors_json, str):
        try:
            parsed = json.loads(authors_json)
        except json.JSONDecodeError:
            parsed = [p.strip() for p in re.split(r"[;|]", authors_json) if p.strip()]
    if not isinstance(parsed, (list, tuple)):
        return set(), set()

    surnames: set[str] = set()
    orcids: set[str] = set()

    def _add_surname(raw: str) -> None:
        folded = _SURNAME_CLEAN_RX.sub("", _ascii_fold(raw).lower())
        if len(folded) >= 2:
            surnames.add(folded)

    for entry in parsed:
        if isinstance(entry, dict):
            orcid = str(entry.get("orcid") or entry.get("ORCID") or "").strip()
            if orcid:
                m = _ORCID_RX.search(orcid)
                if m:
                    orcids.add(m.group(1).upper())
            sn = str(
                entry.get("surname")
                or entry.get("last")
                or entry.get("family")
                or ""
            ).strip()
            if sn:
                _add_surname(sn)
                continue
            name = str(entry.get("name") or entry.get("full_name") or "").strip()
            if name:
                entry = name
            else:
                continue

        if isinstance(entry, str):
            text = entry.strip()
            if not text:
                continue
            for m in _ORCID_RX.finditer(text):
                orcids.add(m.group(1).upper())
            if "," in text:
                _add_surname(text.split(",", 1)[0])
            else:
                tokens = [t for t in text.split() if t]
                if len(tokens) >= 2:
                    last_tok = tokens[-1].rstrip(".")
                    if len(last_tok) <= 2 and last_tok.isupper():
                        _add_surname(tokens[0])
                    else:
                        _add_surname(tokens[-1])
                elif tokens:
                    _add_surname(tokens[0])
    return surnames, orcids


def classify_author_overlap(authors_a: Any, authors_b: Any) -> dict[str, Any]:
    surnames_a, orcids_a = _extract_author_identities(authors_a)
    surnames_b, orcids_b = _extract_author_identities(authors_b)
    if (not surnames_a and not orcids_a) or (not surnames_b and not orcids_b):
        return {
            "author_relation": "unknown_authors",
            "priority": 3,
            "shared_surnames": [],
            "shared_orcids": [],
        }
    shared_orcids = sorted(orcids_a & orcids_b)
    shared_surnames = sorted(surnames_a & surnames_b)
    if shared_orcids or shared_surnames:
        return {
            "author_relation": "shared_author",
            "priority": 2,
            "shared_surnames": shared_surnames,
            "shared_orcids": shared_orcids,
        }
    return {
        "author_relation": "unrelated_authors",
        "priority": 1,
        "shared_surnames": [],
        "shared_orcids": [],
    }


def title_similarity(title_a: str, title_b: str) -> float:
    na = normalize_title(title_a)
    nb = normalize_title(title_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if min(len(na), len(nb)) < 12:
        return 0.0
    seq = SequenceMatcher(None, na, nb).ratio()
    ta = set(na.split())
    tb = set(nb.split())
    jac = float(len(ta & tb)) / float(max(len(ta | tb), 1)) if (ta and tb) else 0.0
    return max(seq, jac)


# ---------------------------------------------------------------------------
# Subcommand 1: extract-staged
# ---------------------------------------------------------------------------


def _infer_doi_from_staged(paper_id: str, manifest: dict[str, Any]) -> str:
    if manifest.get("doi"):
        return normalize_doi(manifest["doi"])
    if paper_id.startswith("DOI_"):
        raw = paper_id[4:]
        m = re.match(r"^(10\.\d+)_(.+)$", raw)
        if m:
            return normalize_doi(f"{m.group(1)}/{m.group(2)}")
    for url in manifest.get("staged_urls") or ():
        s = str(url)
        m = _SPRINGER_DOI_RX.search(s)
        if m:
            return normalize_doi(unquote(m.group(1)))
        m2 = _GENERIC_DOI_RX.search(unquote(s))
        if m2:
            return normalize_doi(m2.group(1))
    return ""


def _read_staged_paper_spec(paper_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    paper_id = paper_dir.name
    manifest: dict[str, Any] = {}
    manifest_path = paper_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    if isinstance(manifest, dict) and manifest.get("pmcid"):
        paper_id = str(manifest["pmcid"])

    doi = _infer_doi_from_staged(paper_id, manifest)
    paper_meta = {
        "paper_id": paper_id,
        "doi": doi,
        "year": int(manifest.get("year") or 0),
        "journal": str(manifest.get("journal") or ""),
        "title": str(manifest.get("title") or ""),
        "authors": manifest.get("authors") or [],
        "article_type": str(manifest.get("article_type") or "research-article"),
    }
    books = sorted(
        p
        for p in paper_dir.iterdir()
        if p.is_file() and p.suffix.lower() in BOOK_EXTENSIONS
    )
    return paper_meta, books


def _extract_worker_chunk(
    worker_idx: int,
    paper_dirs: list[str],
    output_dir: str,
    flush_every_papers: int,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    t0 = time.monotonic()
    wid = f"w{worker_idx:02d}"
    errors = 0
    with NumericIndexEmitter(
        output_dir, flush_every_papers=flush_every_papers, worker_id=wid
    ) as emitter:
        for d_str in paper_dirs:
            pdir = Path(d_str)
            try:
                paper_meta, books = _read_staged_paper_spec(pdir)
                if not books:
                    continue
                emitter.add_paper(paper_meta, books)
            except Exception:
                errors += 1
    return {
        "worker_id": wid,
        "papers": emitter.total_papers,
        "books": emitter.total_books,
        "cols": emitter.total_cols,
        "shingles": emitter.total_shingles,
        "errors": errors,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "shards": emitter.written_shards,
    }


def extract_staged_corpus(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    workers: int = 1,
    limit: int | None = None,
    flush_every_papers: int = 500,
) -> dict[str, Any]:
    """Extract Stage-1 Parquet shards from a staged publisher directory."""
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not in_root.is_dir():
        raise FileNotFoundError(f"Staged input directory not found: {in_root}")

    paper_dirs = sorted(
        p for p in in_root.iterdir()
        if p.is_dir() and not p.name.startswith(("tmp", "."))
    )
    if limit is not None and limit > 0:
        paper_dirs = paper_dirs[: int(limit)]

    t0 = time.monotonic()
    n_workers = max(1, min(int(workers), max(1, len(paper_dirs))))
    dir_strs = [str(p) for p in paper_dirs]

    worker_stats: list[dict[str, Any]] = []
    if n_workers == 1:
        worker_stats.append(
            _extract_worker_chunk(0, dir_strs, str(out_root), flush_every_papers)
        )
    else:
        # Stride-interleave directories so large papers spread evenly across workers.
        chunks = [dir_strs[i::n_workers] for i in range(n_workers)]
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            futs = [
                pool.submit(
                    _extract_worker_chunk, idx, chunk, str(out_root), flush_every_papers
                )
                for idx, chunk in enumerate(chunks)
                if chunk
            ]
            for fut in as_completed(futs):
                worker_stats.append(fut.result())

    elapsed = max(1e-6, time.monotonic() - t0)
    total_papers = sum(w["papers"] for w in worker_stats)
    total_books = sum(w["books"] for w in worker_stats)
    total_cols = sum(w["cols"] for w in worker_stats)
    total_shingles = sum(w["shingles"] for w in worker_stats)
    total_errors = sum(w["errors"] for w in worker_stats)

    shard_bytes: dict[str, int] = {}
    shard_counts: dict[str, int] = {}
    for tbl in ("meta", "cols", "shingles", "raw_vals"):
        tdir = out_root / tbl
        files = sorted(tdir.glob("*.parquet")) if tdir.is_dir() else []
        shard_counts[tbl] = len(files)
        shard_bytes[tbl] = sum(f.stat().st_size for f in files)

    return {
        "schema_version": SCHEMA_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "input_dir": str(in_root),
        "output_dir": str(out_root),
        "workers": n_workers,
        "paper_dirs_scanned": len(paper_dirs),
        "papers_processed": total_papers,
        "books_indexed": total_books,
        "cols_indexed": total_cols,
        "shingles_emitted": total_shingles,
        "errors": total_errors,
        "elapsed_sec": round(elapsed, 3),
        "papers_per_sec": round(total_papers / elapsed, 2),
        "shard_counts": shard_counts,
        "shard_bytes": shard_bytes,
        "total_shard_bytes": sum(shard_bytes.values()),
    }


# ---------------------------------------------------------------------------
# Subcommand 2: compact-and-index (DuckDB 256-way partition + Hub DF + Curve ANN)
# ---------------------------------------------------------------------------


def _resolve_shards_dir(work_dir: Path, shards_dir: Path | None) -> Path:
    if shards_dir is not None:
        return shards_dir
    cand = work_dir / "shards"
    if (cand / "meta").is_dir() or (cand / "cols").is_dir():
        return cand
    return work_dir


def _sql_quote(path: Path | str) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _connect_duckdb(memory_limit: str = DEFAULT_DUCKDB_MEMORY, spill_dir: Path | None = None):
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4")
    con.execute(f"SET memory_limit={_sql_quote(memory_limit)}")
    con.execute("SET preserve_insertion_order=false")
    if spill_dir is not None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory={_sql_quote(spill_dir)}")
        con.execute("SET max_temp_directory_size='80GB'")
    return con


def _fetch_dicts(con, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def _count_rows(con, path: Path) -> int:
    return int(con.execute(f"SELECT COUNT(*) FROM read_parquet({_sql_quote(path)})").fetchall()[0][0])


def _compact_unique(con, src_glob: Path, out: Path, *, key: str, prefer: str) -> int:
    src = f"read_parquet({_sql_quote(src_glob)}, filename=true, file_row_number=true)"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE duplicate_rows AS
        SELECT filename, file_row_number FROM (
            SELECT filename, file_row_number,
                   ROW_NUMBER() OVER (
                       PARTITION BY {key} ORDER BY {prefer} DESC, filename, file_row_number
                   ) AS rn
            FROM {src}
        ) WHERE rn > 1
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT s.* EXCLUDE (filename, file_row_number)
            FROM {src} s ANTI JOIN duplicate_rows d USING (filename, file_row_number)
        ) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return _count_rows(con, out)


def _build_shingle_candidates(
    con,
    shingles_glob: Path,
    cols_path: Path | None,
    part_dir: Path,
    hub_out: Path,
    cands_out: Path,
    *,
    max_df: int,
) -> dict[str, Any]:
    if part_dir.exists():
        shutil.rmtree(part_dir)
    con.execute(
        f"""
        COPY (
            SELECT shingle_hash, kind, col_id, paper_id, "offset",
                   CAST(shingle_hash & 255 AS UTINYINT) AS partition
            FROM read_parquet({_sql_quote(shingles_glob)})
        ) TO {_sql_quote(part_dir)}
          (FORMAT PARQUET, PARTITION_BY (partition), COMPRESSION ZSTD)
        """
    )
    part_dirs = sorted(part_dir.glob("partition=*"))
    n_shingles = _count_rows(con, part_dir / "partition=*" / "*.parquet")

    con.execute("CREATE TEMP TABLE hub_shingles (kind UTINYINT, shingle_hash UBIGINT, df BIGINT)")
    con.execute(
        """
        CREATE TEMP TABLE pair_hits (
            paper_a VARCHAR, paper_b VARCHAR, col_a VARCHAR, col_b VARCHAR,
            kind UTINYINT, off_a INTEGER, off_b INTEGER
        )
        """
    )
    for pdir in part_dirs:
        src = f"read_parquet({_sql_quote(pdir / '*.parquet')}, hive_partitioning=false)"
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE shared AS
            SELECT kind, shingle_hash, COUNT(DISTINCT paper_id) AS df
            FROM {src}
            GROUP BY kind, shingle_hash
            HAVING COUNT(DISTINCT paper_id) >= 2
            """
        )
        con.execute(f"INSERT INTO hub_shingles SELECT * FROM shared WHERE df > {int(max_df)}")
        con.execute(
            f"""
            INSERT INTO pair_hits
            WITH s AS MATERIALIZED (
                SELECT kind, shingle_hash, col_id, paper_id, MIN("offset") AS "offset"
                FROM {src}
                SEMI JOIN (SELECT kind, shingle_hash FROM shared WHERE df <= {int(max_df)}) k
                    USING (kind, shingle_hash)
                GROUP BY kind, shingle_hash, col_id, paper_id
            )
            SELECT a.paper_id, b.paper_id, a.col_id, b.col_id, a.kind, a."offset", b."offset"
            FROM s a
            JOIN s b
              ON a.kind = b.kind AND a.shingle_hash = b.shingle_hash AND a.paper_id < b.paper_id
            """
        )
    con.execute(
        f"""
        COPY (SELECT * FROM hub_shingles ORDER BY df DESC)
        TO {_sql_quote(hub_out)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    hubs_by_kind = {
        str(int(kind)): int(cnt)
        for kind, cnt in con.execute(
            "SELECT kind, COUNT(*) FROM hub_shingles GROUP BY kind ORDER BY kind"
        ).fetchall()
    }

    affine = f"kind IN ({SHINGLE_AFFINE_ANGLE_G0}, {SHINGLE_AFFINE_ANGLE_G1})"
    d2 = f"kind IN ({SHINGLE_D2_ANGLE_G0}, {SHINGLE_D2_ANGLE_G1})"
    minhash = f"kind IN ({SHINGLE_MINHASH_BAND}, {SHINGLE_TAIL_MINHASH})"
    lengths = (
        f"SELECT col_id, length FROM read_parquet({_sql_quote(cols_path)})"
        if cols_path is not None
        else "SELECT NULL::VARCHAR AS col_id, NULL::INTEGER AS length LIMIT 0"
    )
    con.execute(
        f"""
        CREATE TEMP TABLE pair_counts AS
        SELECT
            paper_a, paper_b, col_a, col_b,
            LEAST(COUNT(DISTINCT off_a) FILTER ({affine}),
                  COUNT(DISTINCT off_b) FILTER ({affine})) AS n_affine_angle,
            LEAST(COUNT(DISTINCT off_a) FILTER ({d2}),
                  COUNT(DISTINCT off_b) FILTER ({d2})) AS n_d2_angle,
            COUNT(*) FILTER (kind = {SHINGLE_EXACT_4SIG}) AS n_exact_4sig,
            COUNT(*) FILTER (kind = {SHINGLE_MINHASH_BAND}) AS n_minhash,
            COUNT(*) FILTER (kind = {SHINGLE_TAIL_TUPLE}) AS n_tail_tuple,
            COUNT(*) FILTER (kind = {SHINGLE_TAIL_MINHASH}) AS n_tail_minhash,
            COUNT(*) FILTER (kind = {SHINGLE_DX_4GRAM}) AS n_dx_4gram,
            CAST(ROUND(MEDIAN(off_b - off_a) FILTER (NOT {minhash})) AS INTEGER) AS lag_est,
            GREATEST(COUNT(DISTINCT kind) FILTER ({affine}),
                     COUNT(DISTINCT kind) FILTER ({d2})) = 2 AS both_grids
        FROM pair_hits
        GROUP BY paper_a, paper_b, col_a, col_b
        """
    )
    con.execute("DROP TABLE pair_hits")
    con.execute(
        f"""
        COPY (
            WITH lengths AS ({lengths})
            SELECT
                p.paper_a, p.paper_b, p.col_a, p.col_b,
                p.n_affine_angle, p.n_d2_angle, p.n_exact_4sig, p.n_minhash,
                p.n_tail_tuple, p.n_tail_minhash, p.n_dx_4gram,
                p.n_affine_angle + p.n_d2_angle + p.n_exact_4sig + p.n_minhash
                    + p.n_tail_tuple + p.n_tail_minhash + p.n_dx_4gram AS n_total_shingles,
                p.lag_est
            FROM pair_counts p
            LEFT JOIN lengths la ON la.col_id = p.col_a
            LEFT JOIN lengths lb ON lb.col_id = p.col_b
            WHERE p.n_exact_4sig >= 1
               OR p.n_minhash >= 2
               OR p.n_tail_minhash >= 2
               OR p.n_tail_tuple >= 2
               OR p.n_dx_4gram >= 2
               OR p.n_affine_angle >= 2
               OR p.n_d2_angle >= 2
               OR (p.both_grids AND COALESCE(
                       LEAST(la.length + LEAST(p.lag_est, 0), lb.length - GREATEST(p.lag_est, 0)), 0
                   ) < {SHORT_OVERLAP_ROWS})
            ORDER BY n_total_shingles DESC, p.col_a, p.col_b
        ) TO {_sql_quote(cands_out)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute("DROP TABLE pair_counts")
    return {
        "n_shingles": n_shingles,
        "n_partitions": len(part_dirs),
        "hubs_by_kind": hubs_by_kind,
        "n_candidates": _count_rows(con, cands_out),
    }


def _load_curves(
    cols_path: Path, keys_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    vecs: list[np.ndarray] = [np.empty((0, CURVE_VEC_DIM), dtype=np.int8)]
    lens: list[np.ndarray] = [np.empty(0, dtype=np.int32)]
    codes: list[np.ndarray] = [np.empty(0, dtype=np.int32)]
    code_of: dict[str, int] = {}
    n = 0
    schema = pa.schema(
        [("ann_key", pa.uint64()), ("col_id", pa.string()), ("paper_id", pa.string())]
    )
    with pq.ParquetWriter(str(keys_path), schema, compression="zstd") as keys:
        for batch in pq.ParquetFile(str(cols_path)).iter_batches(
            batch_size=CURVE_BLOCK,
            columns=["col_id", "paper_id", "length", "roughness", "public_benchmark_tag", "curve_vec_i8"],
        ):
            has_vec = pc.equal(pc.list_value_length(batch["curve_vec_i8"]), CURVE_VEC_DIM)
            untagged = pc.equal(pc.fill_null(batch["public_benchmark_tag"], ""), "")
            rough = pc.greater_equal(
                pc.fill_null(pc.cast(batch["roughness"], pa.float64()), 1.0), 0.015
            )
            batch = batch.filter(
                pc.and_(pc.and_(pc.fill_null(has_vec, False), untagged), rough)
            )
            if batch.num_rows == 0:
                continue
            flat = batch["curve_vec_i8"].flatten().to_numpy(zero_copy_only=False)
            vecs.append(flat.astype(np.int8).reshape(-1, CURVE_VEC_DIM))
            lens.append(pc.fill_null(batch["length"], 0).to_numpy(zero_copy_only=False).astype(np.int32))
            papers = batch["paper_id"].dictionary_encode()
            batch_codes = np.array(
                [code_of.setdefault(p, len(code_of)) for p in papers.dictionary.to_pylist()],
                dtype=np.int32,
            )
            codes.append(batch_codes[papers.indices.to_numpy(zero_copy_only=False)])
            keys.write_table(
                pa.table(
                    [
                        pa.array(np.arange(n, n + batch.num_rows, dtype=np.uint64)),
                        pc.cast(batch["col_id"], pa.string()),
                        pc.cast(batch["paper_id"], pa.string()),
                    ],
                    schema=schema,
                )
            )
            n += batch.num_rows
    return np.concatenate(vecs), np.concatenate(lens), np.concatenate(codes), list(code_of)


def _build_curve_candidates(
    con,
    cols_path: Path,
    idx_dir: Path,
    cands_out: Path,
    *,
    top_k: int,
    min_curve_cos: float,
    max_df: int,
    force_numpy: bool,
) -> dict[str, Any]:
    keys_path = idx_dir / "curves_keys.parquet"
    mat, lens, codes, paper_names = _load_curves(cols_path, keys_path)
    n = len(mat)
    if n == 0:
        return {"backend": "none", "n_indexed": 0, "n_hub_cols": 0, "n_candidates": 0}
    ann = CurveAnnIndex(CURVE_VEC_DIM, force_numpy=force_numpy)
    ann.add(np.arange(n, dtype=np.uint64), mat)

    rank = np.empty(len(paper_names), dtype=np.int32)
    rank[np.argsort(np.array(paper_names))] = np.arange(len(paper_names), dtype=np.int32)
    paper = rank[codes]
    k = min(int(top_k) + 8, n)
    pair_keys: list[np.ndarray] = [np.empty(0, dtype=np.uint64)]
    pair_sims: list[np.ndarray] = [np.empty(0, dtype=np.float32)]
    for start in range(0, n, CURVE_BLOCK):
        found, sims, counts = ann.search(mat[start : start + CURVE_BLOCK], k=k)
        keep = (sims >= float(min_curve_cos)) & (np.arange(sims.shape[1]) < counts[:, None])
        row, col = np.nonzero(keep)
        q = (row + start).astype(np.uint64)
        hit = found[row, col].astype(np.uint64)
        sim = sims[row, col]
        len_q, len_t = lens[q], lens[hit]
        ok = (paper[q] != paper[hit]) & (
            np.minimum(len_q, len_t).astype(np.int64) * 3 >= np.maximum(len_q, len_t)
        )
        q, hit, sim = q[ok], hit[ok], sim[ok]
        q_first = paper[q] < paper[hit]
        a, b = np.where(q_first, q, hit), np.where(q_first, hit, q)
        pair_keys.append((a << np.uint64(32)) | b)
        pair_sims.append(sim)
    ann.save(idx_dir / "curves_i8.usearch")

    keys, sims = np.concatenate(pair_keys), np.concatenate(pair_sims)
    order = np.lexsort((-sims, keys))
    keys, first = np.unique(keys[order], return_index=True)
    sims = sims[order][first]
    a, b = keys >> np.uint64(32), keys & np.uint64(0xFFFFFFFF)

    neighbors = np.unique(
        np.concatenate(
            [
                (a << np.uint64(32)) | paper[b].astype(np.uint64),
                (b << np.uint64(32)) | paper[a].astype(np.uint64),
            ]
        )
    )
    cols, n_papers = np.unique(neighbors >> np.uint64(32), return_counts=True)
    hubs = cols[n_papers > int(max_df)]
    keep = ~(np.isin(a, hubs) | np.isin(b, hubs))
    n_cands = int(keep.sum())
    if n_cands:
        con.register(
            "curve_pairs",
            pa.table(
                {
                    "a": a[keep],
                    "b": b[keep],
                    "curve_cos": np.round(sims[keep].astype(np.float64), 5),
                }
            ),
        )
        con.execute(
            f"""
            COPY (
                SELECT ka.paper_id AS paper_a, kb.paper_id AS paper_b,
                       ka.col_id AS col_a, kb.col_id AS col_b, p.curve_cos
                FROM curve_pairs p
                JOIN read_parquet({_sql_quote(keys_path)}) ka ON ka.ann_key = p.a
                JOIN read_parquet({_sql_quote(keys_path)}) kb ON kb.ann_key = p.b
                ORDER BY p.curve_cos DESC, col_a, col_b
            ) TO {_sql_quote(cands_out)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.unregister("curve_pairs")
    return {
        "backend": ann.backend,
        "n_indexed": n,
        "n_hub_cols": len(hubs),
        "n_candidates": n_cands,
    }


def _collect_candidate_raw_values(
    con, raw_glob: Path, cols_path: Path, cand_paths: Sequence[Path], out: Path
) -> int:
    cands = ", ".join(_sql_quote(p) for p in cand_paths)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE wanted AS
        WITH ids AS (
            SELECT DISTINCT UNNEST([col_a, col_b]) AS col_id
            FROM read_parquet([{cands}], union_by_name=true)
        ),
        c AS (
            SELECT col_id, book_id, sheet, col_idx, start_row, end_row, window_tag
            FROM read_parquet({_sql_quote(cols_path)}) SEMI JOIN ids USING (col_id)
        )
        SELECT col_id, col_id AS raw_col_id, 1 AS lo, end_row - start_row + 1 AS hi
        FROM c WHERE window_tag = 'full'
        UNION ALL
        SELECT c.col_id, f.col_id, c.start_row - f.start_row + 1, c.end_row - f.start_row + 1
        FROM c
        JOIN read_parquet({_sql_quote(cols_path)}) f
          ON f.book_id = c.book_id AND f.sheet = c.sheet AND f.col_idx = c.col_idx
         AND f.start_row <= c.start_row AND f.end_row >= c.end_row
        WHERE c.window_tag != 'full' AND f.window_tag = 'full'
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT w.col_id, ANY_VALUE(r.paper_id) AS paper_id,
                   ANY_VALUE(r.vals_f64[w.lo:w.hi]) AS vals_f64
            FROM read_parquet({_sql_quote(raw_glob)}) r
            JOIN wanted w ON w.raw_col_id = r.col_id
            GROUP BY w.col_id
            ORDER BY w.col_id
        ) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 4096)
        """
    )
    return _count_rows(con, out)


def compact_and_index(
    work_dir: str | Path,
    *,
    shards_dir: str | Path | None = None,
    max_df: int = DEFAULT_MAX_DF,
    top_k: int = DEFAULT_TOP_K,
    min_curve_cos: float = DEFAULT_MIN_CURVE_COS,
    force_numpy: bool = False,
    duckdb_memory: str = DEFAULT_DUCKDB_MEMORY,
) -> dict[str, Any]:
    """Compact Stage-1 shards, 256-way partition shingles, build hub stoplist & Track 2/4 indices."""
    t0 = time.monotonic()
    work = Path(work_dir)
    sdir = _resolve_shards_dir(work, Path(shards_dir) if shards_dir else None)
    idx_dir = work / "index"
    idx_dir.mkdir(parents=True, exist_ok=True)

    meta_glob = sdir / "meta" / "*.parquet"
    cols_glob = sdir / "cols" / "*.parquet"
    shingles_glob = sdir / "shingles" / "*.parquet"
    raw_glob = sdir / "raw_vals" / "*.parquet"

    has_meta = bool(list((sdir / "meta").glob("*.parquet"))) if (sdir / "meta").is_dir() else False
    has_cols = bool(list((sdir / "cols").glob("*.parquet"))) if (sdir / "cols").is_dir() else False
    has_shingles = (
        bool(list((sdir / "shingles").glob("*.parquet")))
        if (sdir / "shingles").is_dir()
        else False
    )
    has_raw = any((sdir / "raw_vals").glob("*.parquet"))

    con = _connect_duckdb(duckdb_memory, idx_dir / "duckdb_tmp")

    meta_out = idx_dir / "meta.parquet"
    cols_out = idx_dir / "cols.parquet"
    shingles_part_dir = idx_dir / "shingles_part"
    hub_shingles_out = idx_dir / "hub_shingles.parquet"
    shingle_cands_out = idx_dir / "shingle_candidates.parquet"
    curve_cands_out = idx_dir / "curve_candidates.parquet"
    genealogy_cands_out = idx_dir / "genealogy_candidates.parquet"
    raw_out = idx_dir / "raw_vals.parquet"
    for stale in (
        meta_out, cols_out, hub_shingles_out, shingle_cands_out,
        curve_cands_out, genealogy_cands_out, raw_out,
    ):
        stale.unlink(missing_ok=True)

    n_meta = 0
    n_cols = 0
    n_shingles = 0
    n_partitions_written = 0
    hub_shingles_by_kind: dict[str, int] = {}
    total_hub_shingles = 0
    n_shingle_cands = 0

    # 1. Compact meta and cols
    if has_meta:
        n_meta = _compact_unique(con, meta_glob, meta_out, key="book_id", prefer="n_cols_indexed")
    if has_cols:
        n_cols = _compact_unique(con, cols_glob, cols_out, key="col_id", prefer="length")

    # 2. Track 2: 64-D curve ANN index
    curve_backend = "none"
    n_curve_indexed = 0
    n_curve_cands = 0
    n_curve_hub_cols = 0
    if has_cols and n_cols > 0:
        curves = _build_curve_candidates(
            con,
            cols_out,
            idx_dir,
            curve_cands_out,
            top_k=top_k,
            min_curve_cos=min_curve_cos,
            max_df=max_df,
            force_numpy=force_numpy,
        )
        curve_backend = curves["backend"]
        n_curve_indexed = curves["n_indexed"]
        n_curve_hub_cols = curves["n_hub_cols"]
        n_curve_cands = curves["n_candidates"]

    # 3. 256-way hash-partitioned shingle join with per-partition hub stoplist (df > max_df)
    if has_shingles:
        shingles = _build_shingle_candidates(
            con,
            shingles_glob,
            cols_out if has_cols else None,
            shingles_part_dir,
            hub_shingles_out,
            shingle_cands_out,
            max_df=max_df,
        )
        n_shingles = shingles["n_shingles"]
        n_partitions_written = shingles["n_partitions"]
        hub_shingles_by_kind = shingles["hubs_by_kind"]
        total_hub_shingles = sum(hub_shingles_by_kind.values())
        n_shingle_cands = shingles["n_candidates"]

    # 4. Candidate raw values
    n_raw_cols = 0
    cand_paths = [p for p in (shingle_cands_out, curve_cands_out) if p.is_file()]
    if has_raw and has_cols and cand_paths:
        n_raw_cols = _collect_candidate_raw_values(con, raw_glob, cols_out, cand_paths, raw_out)

    # 5. Track 4: OOXML Workbook Genealogy candidates (with hub-DF stoplist)
    n_genealogy_cands = 0
    genealogy_hub_counts: dict[str, int] = {}
    if has_meta and n_meta > 0:
        con.execute(
            f"CREATE TEMP TABLE meta_t AS SELECT * FROM read_parquet({_sql_quote(meta_out)})"
        )
        # Track hub counts per forensic feature
        gen_signals = [
            ("file_sha256", "file_sha256 != '' AND file_size >= 2048"),
            ("workbook_uid", "workbook_uid != ''"),
            ("styles_sha256", "styles_sha256 != ''"),
            ("calc_chain_sha256", "calc_chain_sha256 != ''"),
            ("theme_sha256", "theme_sha256 != ''"),
        ]
        pair_signals: dict[tuple[str, str], dict[str, Any]] = {}
        for col_name, cond in gen_signals:
            hub_cnt = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM (
                        SELECT {col_name}
                        FROM meta_t
                        WHERE {cond}
                        GROUP BY {col_name}
                        HAVING COUNT(DISTINCT paper_id) > {int(max_df)}
                    )
                    """
                ).fetchone()[0]
            )
            genealogy_hub_counts[col_name] = hub_cnt
            rows = con.execute(
                f"""
                WITH df_t AS (
                    SELECT {col_name} AS k, COUNT(DISTINCT paper_id) AS df
                    FROM meta_t
                    WHERE {cond}
                    GROUP BY {col_name}
                    HAVING COUNT(DISTINCT paper_id) BETWEEN 2 AND {int(max_df)}
                )
                SELECT a.paper_id, b.paper_id, a.book_id, b.book_id, d.df
                FROM meta_t a
                JOIN meta_t b
                  ON a.{col_name} = b.{col_name}
                 AND a.paper_id < b.paper_id
                JOIN df_t d ON d.k = a.{col_name}
                WHERE {cond.replace(col_name, 'a.' + col_name).replace('file_size', 'a.file_size')}
                """
            ).fetchall()
            for pa_id, pb_id, ba_id, bb_id, df_val in rows:
                pk = (str(ba_id), str(bb_id))
                entry = pair_signals.get(pk)
                if entry is None:
                    entry = {
                        "paper_a": str(pa_id),
                        "paper_b": str(pb_id),
                        "book_a": str(ba_id),
                        "book_b": str(bb_id),
                        "file_sha256_df": 0,
                        "workbook_uid_df": 0,
                        "styles_sha256_df": 0,
                        "calc_chain_sha256_df": 0,
                        "theme_sha256_df": 0,
                        "created_creator_df": 0,
                    }
                    pair_signals[pk] = entry
                entry[f"{col_name}_df"] = int(df_val)

        # Also check exact (created_ts_sec, dc_creator_norm) non-generic matches
        generic_sql = ", ".join(_sql_quote(g) for g in sorted(GENERIC_CREATORS))
        cc_rows = con.execute(
            f"""
            WITH keyed AS (
                SELECT paper_id, book_id,
                       CAST(created_ts_sec AS VARCHAR) || '|' || dc_creator_norm AS cc_key
                FROM meta_t
                WHERE created_ts_sec > 0
                  AND dc_creator_norm NOT IN ({generic_sql})
            ),
            df_t AS (
                SELECT cc_key, COUNT(DISTINCT paper_id) AS df
                FROM keyed
                GROUP BY cc_key
                HAVING COUNT(DISTINCT paper_id) BETWEEN 2 AND {int(max_df)}
            )
            SELECT a.paper_id, b.paper_id, a.book_id, b.book_id, d.df
            FROM keyed a
            JOIN keyed b ON a.cc_key = b.cc_key AND a.paper_id < b.paper_id
            JOIN df_t d ON d.cc_key = a.cc_key
            """
        ).fetchall()
        for pa_id, pb_id, ba_id, bb_id, df_val in cc_rows:
            pk = (str(ba_id), str(bb_id))
            entry = pair_signals.get(pk)
            if entry is None:
                entry = {
                    "paper_a": str(pa_id),
                    "paper_b": str(pb_id),
                    "book_a": str(ba_id),
                    "book_b": str(bb_id),
                    "file_sha256_df": 0,
                    "workbook_uid_df": 0,
                    "styles_sha256_df": 0,
                    "calc_chain_sha256_df": 0,
                    "theme_sha256_df": 0,
                    "created_creator_df": 0,
                }
                pair_signals[pk] = entry
            entry["created_creator_df"] = int(df_val)

        if pair_signals:
            # Drop theme-only pairs (standalone theme_sha256 never passes Stage-3 genealogy gate)
            gen_list = [
                v
                for v in pair_signals.values()
                if (
                    v["file_sha256_df"] > 0
                    or v["workbook_uid_df"] > 0
                    or v["styles_sha256_df"] > 0
                    or v["calc_chain_sha256_df"] > 0
                    or v["created_creator_df"] > 0
                )
            ]
            n_genealogy_cands = len(gen_list)
            if gen_list:
                pq.write_table(
                    pa.Table.from_pylist(gen_list),
                    str(genealogy_cands_out),
                    compression="zstd",
                )

    con.close()
    shutil.rmtree(idx_dir / "duckdb_tmp", ignore_errors=True)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "work_dir": str(work),
        "shards_dir": str(sdir),
        "max_df": int(max_df),
        "n_meta_books": n_meta,
        "n_cols": n_cols,
        "n_shingles": n_shingles,
        "n_shingle_partitions": n_partitions_written,
        "hub_shingles_stoplisted": total_hub_shingles,
        "hub_shingles_by_kind": hub_shingles_by_kind,
        "n_shingle_candidate_pairs": n_shingle_cands,
        "curve_backend": curve_backend,
        "n_curve_indexed": n_curve_indexed,
        "n_curve_hub_cols": n_curve_hub_cols,
        "n_curve_candidate_pairs": n_curve_cands,
        "min_curve_cos": float(min_curve_cos),
        "n_candidate_raw_columns": n_raw_cols,
        "genealogy_hub_counts": genealogy_hub_counts,
        "n_genealogy_candidate_pairs": n_genealogy_cands,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }
    (idx_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Stage-3 Lazy Column Loader & Mathematical Verification Gates
# ---------------------------------------------------------------------------


class LazyWorkbookColumnLoader:
    """Raw column values from ``raw_vals_path``, falling back to an LRU cache of source workbooks."""

    def __init__(
        self,
        staged_dir: str | Path | None = None,
        *,
        raw_vals_path: str | Path | None = None,
        max_cached_books: int = 128,
    ):
        self.staged_dir = Path(staged_dir) if staged_dir is not None else None
        self.max_cached_books = max(8, int(max_cached_books))
        self._cache: OrderedDict[str, dict[str, v10.Sheet]] = OrderedDict()
        self._raw_path = Path(raw_vals_path) if raw_vals_path is not None else None
        self._raw: dict[str, np.ndarray | None] = {}
        self._con = _connect_duckdb() if self._raw_path is not None else None

    def _read_raw(self, col_ids: Iterable[str]) -> dict[str, np.ndarray | None]:
        found: dict[str, np.ndarray | None] = dict.fromkeys(col_ids)
        if self._con is None or not found:
            return found
        self._con.register("ids", pa.table({"col_id": pa.array(list(found), type=pa.string())}))
        table = self._con.sql(
            f"SELECT col_id, vals_f64 FROM read_parquet({_sql_quote(self._raw_path)}) SEMI JOIN ids USING (col_id)"
        ).to_arrow_table()
        for batch in table.to_batches():
            offsets = batch["vals_f64"].offsets.to_numpy()
            values = batch["vals_f64"].values.to_numpy(zero_copy_only=False)
            for i, col_id in enumerate(batch["col_id"].to_pylist()):
                found[col_id] = values[offsets[i] : offsets[i + 1]].copy()
        return found

    def prefetched(self, chunk: Sequence[tuple]) -> Iterator[tuple]:
        for start in range(0, len(chunk), VERIFY_BATCH):
            batch = chunk[start : start + VERIFY_BATCH]
            self._raw = self._read_raw(str(m["col_id"]) for item in batch for m in item[1:3])
            yield from batch

    def _resolve_path(self, row: dict[str, Any]) -> Path | None:
        src = str(row.get("source_path") or "")
        if src:
            p = Path(src)
            if p.is_file():
                return p
        if self.staged_dir is not None:
            pid = str(row.get("paper_id") or "")
            asset = str(row.get("asset") or "")
            if pid and asset:
                cand = self.staged_dir / pid / asset
                if cand.is_file():
                    return cand
        return None

    def _load_book_sheets(self, path: Path, asset: str) -> dict[str, v10.Sheet]:
        key = str(path.resolve())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        sheets_map: dict[str, v10.Sheet] = {}
        try:
            if path.stat().st_size <= MAX_BOOK_BYTES:
                budget = [v10.PAPER_CELLS]
                for sh in v10.load(path, asset, budget):
                    sheets_map[str(sh.name)] = sh
        except Exception:
            sheets_map = {}

        self._cache[key] = sheets_map
        while len(self._cache) > self.max_cached_books:
            self._cache.popitem(last=False)
        return sheets_map

    def load_column(self, col_meta: dict[str, Any]) -> np.ndarray | None:
        col_id = str(col_meta.get("col_id") or "")
        if col_id not in self._raw:
            self._raw.update(self._read_raw([col_id]))
        raw = self._raw[col_id]
        if raw is not None:
            return raw
        path = self._resolve_path(col_meta)
        if path is None:
            return None
        sheets = self._load_book_sheets(path, str(col_meta.get("asset") or path.name))
        sh = sheets.get(str(col_meta.get("sheet") or ""))
        if sh is None:
            return None
        c_idx = int(col_meta.get("col_idx") or 0) - 1
        r0 = int(col_meta.get("start_row") or 1) - 1
        r1 = int(col_meta.get("end_row") or 0)
        if c_idx < 0 or c_idx >= sh.values.shape[1] or r0 < 0 or r1 <= r0 or r1 > sh.values.shape[0]:
            return None
        arr = sh.values[r0:r1, c_idx]
        if not np.all(np.isfinite(arr)):
            arr = arr[np.isfinite(arr)]
        return np.asarray(arr, dtype=np.float64) if arr.size > 0 else None


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or a.size != b.size:
        return 0.0
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    na = float(np.linalg.norm(da))
    nb = float(np.linalg.norm(db))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(da, db) / (na * nb), -1.0, 1.0))


def _highpass_savgol(x: np.ndarray) -> np.ndarray:
    """Fine-scale Savitzky-Golay high-pass residual (window=7, poly=3) that removes
    smooth exponential/diode knees while preserving genuine experimental wiggles."""
    n = int(x.size)
    if n < 5:
        return x - float(np.mean(x))
    win = min(7, n if n % 2 == 1 else n - 1)
    if win < 5:
        return x - float(np.mean(x))
    poly = min(3, win - 2)
    return x - savgol_filter(x, window_length=win, polyorder=poly)


def _split_half_hp_min(hp_a: np.ndarray, hp_b: np.ndarray) -> float:
    """1D analog of 2x2 tile min ZNCC: both halves must share high-pass structure."""
    n = int(hp_a.size)
    if n < 16:
        return abs(_safe_pearson(hp_a, hp_b))
    mid = n // 2
    h1 = abs(_safe_pearson(hp_a[:mid], hp_b[:mid]))
    h2 = abs(_safe_pearson(hp_a[mid:], hp_b[mid:]))
    return float(min(h1, h2))


def _shifted_null_hp(hp_a: np.ndarray, hp_b: np.ndarray) -> float:
    n = int(hp_a.size)
    if n < 12:
        return 0.0
    shifts = [s for s in (-5, -3, 3, 5) if abs(s) < n - 6]
    vals = []
    for s in shifts:
        if s > 0:
            c = abs(_safe_pearson(hp_a[s:], hp_b[:-s]))
        else:
            c = abs(_safe_pearson(hp_a[:s], hp_b[-s:]))
        vals.append(c)
    return max(vals) if vals else 0.0


def is_temp_paper_id(paper_id: str) -> bool:
    pid = (paper_id or "").strip()
    return not pid or bool(_TEMP_PAPER_ID_RX.match(pid))


def is_shared_repo_asset_pair(asset_a: str, asset_b: str) -> bool:
    """Reject shared GitHub/Zenodo/Figshare repository files and public reference tables."""
    aa = (asset_a or "").strip()
    ab = (asset_b or "").strip()
    is_repo_a = aa.lower().startswith("repo-")
    is_repo_b = ab.lower().startswith("repo-")
    if not (is_repo_a or is_repo_b):
        return False
    if is_repo_a and is_repo_b:
        return True
    base_a = _ASSET_PREFIX_RX.sub("", aa).strip().casefold()
    base_b = _ASSET_PREFIX_RX.sub("", ab).strip().casefold()
    if base_a and base_a == base_b:
        return True
    if (is_repo_a and _SHARED_REPO_FILE_RX.search(aa)) or (
        is_repo_b and _SHARED_REPO_FILE_RX.search(ab)
    ):
        return True
    return False


def is_reference_standard_header_pair(
    header_a: str,
    header_b: str,
    sheet_a: str = "",
    sheet_b: str = "",
) -> bool:
    """Reject pairs where both columns denote shared physical reference foils, COSMIC signatures, or coordinates."""
    ta = f"{sheet_a} {header_a}".strip()
    tb = f"{sheet_b} {header_b}".strip()
    if not ta or not tb:
        return False
    for rx in (_REF_FOIL_HEADER_RX, _REF_SIGNATURE_HEADER_RX, _REF_COORD_OR_ID_HEADER_RX):
        if rx.search(ta) and rx.search(tb):
            return True
    return False


def _is_smooth_or_monotonic_slice(arr: np.ndarray) -> tuple[bool, str]:
    """Reject smooth analytic curves, near-monotonic ramps, uniform grids, and low-entropy discrete slices."""
    n = int(arr.size)
    if n < 10:
        return True, "too_short"
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return True, "constant"
    n_uniq = int(np.unique(np.round(arr, 6)).size)
    if n_uniq < max(12, int(0.45 * n)):
        return True, "low_unique_slice"

    dx = np.diff(arr)
    tol = 1e-9 * max(1.0, sd)
    nz_dx = dx[np.abs(dx) > tol]
    if nz_dx.size < max(6, n // 3):
        return True, "step_plateaus"
    pos_frac = float(np.mean(nz_dx > 0))
    if max(pos_frac, 1.0 - pos_frac) >= VERIFY_MAX_MONO_FRAC:
        return True, "monotonic_slice"

    abs_dx = np.abs(nz_dx)
    mean_adx = float(np.mean(abs_dx))
    if mean_adx > 1e-12 and (float(np.std(abs_dx)) / mean_adx) < 0.05:
        return True, "uniform_step_grid"

    # Reject smooth low-order analytic curves (linear/quadratic/cubic polynomials, exponentials, smooth peaks)
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    poly_deg = min(3, n - 2)
    coef = np.polyfit(t, arr, poly_deg)
    pred = np.polyval(coef, t)
    ss_tot = float(np.sum((arr - float(np.mean(arr))) ** 2))
    ss_res = float(np.sum((arr - pred) ** 2))
    poly_r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    if poly_r2 >= VERIFY_MAX_POLY3_R2:
        return True, "smooth_polynomial_slice"

    hp = _highpass_savgol(arr)
    if (float(np.std(hp)) / sd) < VERIFY_MIN_HP_ENERGY_RATIO:
        return True, "smooth_low_hp_energy"

    d2 = np.diff(arr, 2)
    if (float(np.std(d2)) / sd) < VERIFY_MIN_HP_ENERGY_RATIO:
        return True, "smooth_low_d2_energy"

    # Reject periodic repeating-block columns (e.g. period-2..6 replicate/isotopologue cycles)
    lin_coef = np.polyfit(t, arr, 1)
    detrended = arr - np.polyval(lin_coef, t)
    for k in (2, 3, 4, 5, 6):
        if n - k >= 10 and abs(_safe_pearson(detrended[k:], detrended[:-k])) >= 0.78:
            return True, f"periodic_block_lag{k}"

    return False, ""


def _corr_pvalue_eff(r_val: float, hp_a: np.ndarray, hp_b: np.ndarray, n_params: int = 2) -> float:
    """Two-sided Student-t p-value using autocorrelation-adjusted effective df on high-pass residuals."""
    n = int(hp_a.size)
    r = min(0.999999999, abs(float(r_val)))
    if n <= n_params + 2 or r <= 0.0:
        return 1.0
    ac_a = _safe_pearson(hp_a[:-1], hp_a[1:]) if n >= 6 else 0.0
    ac_b = _safe_pearson(hp_b[:-1], hp_b[1:]) if n >= 6 else 0.0
    bartlett_factor = max(1.0, 1.0 + 2.0 * max(0.0, ac_a * ac_b))
    df_eff = max(3.0, float(n - n_params) / bartlett_factor)
    t_stat = r * math.sqrt(df_eff / max(1e-18, 1.0 - r * r))
    log_p = math.log(2.0) + float(scipy_t.logsf(t_stat, df_eff))
    if log_p < -700.0:
        return 1e-300
    return float(min(1.0, math.exp(log_p)))


def _find_best_hp_lags(x_a: np.ndarray, x_b: np.ndarray, seed_lags: Sequence[int]) -> list[int]:
    """Combine shingle lag estimates with fast FFT high-pass cross-correlation lags."""
    lags: list[int] = []
    for lg in seed_lags:
        if lg not in lags:
            lags.append(int(lg))
    if 0 not in lags:
        lags.append(0)
    # Add top cross-correlation lag when lengths are moderate
    if 10 <= len(x_a) <= 2000 and 10 <= len(x_b) <= 2000:
        hp_a = _highpass_savgol(x_a)
        hp_b = _highpass_savgol(x_b)
        sa, sb = float(np.std(hp_a)), float(np.std(hp_b))
        if sa > 1e-12 and sb > 1e-12:
            za = (hp_a - float(np.mean(hp_a))) / sa
            zb = (hp_b - float(np.mean(hp_b))) / sb
            cc = np.correlate(zb, za, mode="full")
            # cc[k] corresponds to lag = k - (len(za) - 1) where b[i + lag] aligns with a[i]
            top_idx = np.argsort(-np.abs(cc))[:3]
            for idx in top_idx:
                lg = int(idx) - (len(za) - 1)
                if lg not in lags:
                    lags.append(lg)
    return lags


def _slice_at_lag(x_a: np.ndarray, x_b: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Align ``x_a[i]`` with ``x_b[i + lag]`` and return ``(u, v, start_a, start_b)``."""
    start_a = max(0, -lag)
    start_b = max(0, lag)
    n = min(len(x_a) - start_a, len(x_b) - start_b)
    if n <= 0:
        return np.empty(0), np.empty(0), start_a, start_b
    return x_a[start_a : start_a + n], x_b[start_b : start_b + n], start_a, start_b


def _has_genuine_d2_fluctuations(u: np.ndarray, v: np.ndarray) -> bool:
    """Reject analytic smooth curves (1/k, x^3, diode I-V) and single-jump linear axes.

    Requires BOTH ``d2(u)`` and ``d2(v)`` to exhibit:
      1. Multiple sign changes (ruling out strictly convex/concave analytic functions).
      2. Non-spike-dominated energy: top-2 ``d2`` entries must carry <= 70% of ``sum(d2^2)``
         (ruling out linear axes with 1-2 boundary/step jumps that yield artificial corr(d2)=1).
    """
    d2_u = np.diff(u, 2)
    d2_v = np.diff(v, 2)
    if d2_u.size < 6 or d2_v.size < 6:
        return False
    min_crossings = max(3, min(8, int(d2_u.size) // 6))
    for d2 in (d2_u, d2_v):
        sq = d2 * d2
        tot = float(sq.sum())
        if tot <= 1e-24:
            return False
        top2 = float(np.partition(sq, -2)[-2:].sum())
        if top2 / tot > 0.70:
            return False
        # Count sign changes ignoring near-zero noise floor
        nz = d2[np.abs(d2) > 1e-12 * math.sqrt(tot / float(d2.size))]
        if nz.size < min_crossings + 1:
            return False
        crossings = int(np.sum(np.sign(nz[1:]) * np.sign(nz[:-1]) < 0))
        if crossings < min_crossings:
            return False
    return True


def _four_sig_alphabet_size(vals: np.ndarray) -> float:
    """Estimate actual representable 4-sig-fig bin count across the observed value span."""
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    span = hi - lo
    if span <= 1e-12:
        return 1.0
    scale_mag = max(abs(lo), abs(hi), 1e-12)
    ulp_4sig = 10.0 ** (math.floor(math.log10(scale_mag)) - 3)
    return float(min(10000.0, max(1.0, span / max(ulp_4sig, 1e-12))))


def verify_column_affine_gate(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    lag_est: int | None = None,
    allow_drift: bool = False,
    allow_shuffled: bool = False,
    header_a: str = "",
    header_b: str = "",
    sheet_a: str = "",
    sheet_b: str = "",
) -> dict[str, Any] | None:
    """Stage-3 Gate 1: ``batch_v16/cross_paper_column_affine``.

    Verifies exact copy, affine ``a*x + b``, and cropped/shifted sub-blocks while
    rejecting smooth analytic/monotonic curves, regular grids, periodic blocks,
    and shared physical reference standards.
    """
    if x_a.size < VERIFY_MIN_ALIGNED_N or x_b.size < VERIFY_MIN_ALIGNED_N:
        return None
    if v10.is_low_denom_grid(x_a) or v10.is_low_denom_grid(x_b):
        return None
    if is_standard_axis_column(x_a, header_a)[0] or is_standard_axis_column(x_b, header_b)[0]:
        return None
    if is_reference_standard_header_pair(header_a, header_b, sheet_a=sheet_a, sheet_b=sheet_b):
        return None

    seed_lags = [lag_est] if lag_est is not None else []
    best_aligned: dict[str, Any] | None = None

    for lag in _find_best_hp_lags(x_a, x_b, seed_lags):
        u, v, sa, sb = _slice_at_lag(x_a, x_b, lag)
        n = int(u.size)
        if n < VERIFY_MIN_ALIGNED_N:
            continue
        if np.unique(u).size < 12 or np.unique(v).size < 12:
            continue
        if v10.is_low_denom_grid(u) or v10.is_low_denom_grid(v):
            continue
        if v10.is_axis(u) or v10.is_axis(v):
            continue
        if _is_smooth_or_monotonic_slice(u)[0] or _is_smooth_or_monotonic_slice(v)[0]:
            continue

        d2_u = np.diff(u, 2)
        d2_v = np.diff(v, 2)
        if float(np.std(d2_u)) <= 1e-12 or float(np.std(d2_v)) <= 1e-12:
            continue
        if not _has_genuine_d2_fluctuations(u, v):
            continue
        corr_d2 = abs(_safe_pearson(d2_u, d2_v))
        if corr_d2 < VERIFY_MIN_CORR_D2:
            continue

        hp_u = _highpass_savgol(u)
        hp_v = _highpass_savgol(v)
        hp_ncc = abs(_safe_pearson(hp_u, hp_v))
        if hp_ncc < VERIFY_MIN_HP_NCC:
            continue
        half_hp_min = _split_half_hp_min(hp_u, hp_v)
        if half_hp_min < VERIFY_MIN_HALF_HP_NCC:
            continue

        null_hp = _shifted_null_hp(hp_u, hp_v)
        if null_hp > VERIFY_MAX_NULL_HP or (hp_ncc - null_hp) < VERIFY_MIN_NULL_MARGIN:
            continue

        # OLS affine fit: v ~ a*u + b
        A = np.column_stack([u, np.ones(n, dtype=np.float64)])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        pred = A @ coef
        ss_tot = float(np.sum((v - float(np.mean(v))) ** 2))
        ss_res = float(np.sum((v - pred) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
        slope = float(coef[0])
        intercept = float(coef[1])
        drift = 0.0
        n_params = 2
        mode = "exact_copy" if (abs(slope - 1.0) < 1e-4 and abs(intercept) < 1e-4 * max(1.0, float(np.std(u)))) else "affine"

        if r2 < VERIFY_MIN_AFFINE_R2 and allow_drift and n >= VERIFY_MIN_ALIGNED_N:
            idx = np.arange(n, dtype=np.float64)
            A3 = np.column_stack([u, idx, np.ones(n, dtype=np.float64)])
            c3, *_ = np.linalg.lstsq(A3, v, rcond=None)
            pred3 = A3 @ c3
            ss_res3 = float(np.sum((v - pred3) ** 2))
            r2_3 = 1.0 - ss_res3 / max(ss_tot, 1e-30)
            if r2_3 >= VERIFY_MIN_AFFINE_R2:
                r2 = r2_3
                slope = float(c3[0])
                drift = float(c3[1])
                intercept = float(c3[2])
                n_params = 3
                mode = "linear_drift_affine"

        if r2 < VERIFY_MIN_AFFINE_R2 or not (VERIFY_MIN_ABS_SLOPE <= abs(slope) <= VERIFY_MAX_ABS_SLOPE):
            continue

        r_eff = min(corr_d2, math.sqrt(max(0.0, r2)))
        p_val = _corr_pvalue_eff(r_eff, hp_u, hp_v, n_params=n_params)
        if p_val > VERIFY_MAX_P_VALUE:
            continue

        score = round(min(0.999, 0.5 * corr_d2 + 0.5 * hp_ncc), 4)
        cand = {
            "verified": True,
            "rule": RULE_COLUMN_AFFINE,
            "mode": mode,
            "n_aligned": n,
            "lag": int(lag),
            "start_a": int(sa),
            "start_b": int(sb),
            "slope": round(slope, 6),
            "intercept": round(intercept, 6),
            "drift": round(drift, 6),
            "r2": round(float(r2), 6),
            "corr_d2": round(float(corr_d2), 6),
            "hp_ncc": round(float(hp_ncc), 6),
            "half_hp_min": round(float(half_hp_min), 4),
            "null_hp_ncc": round(float(null_hp), 4),
            "p_value": float(p_val),
            "score": score,
        }
        if best_aligned is None or (cand["n_aligned"], cand["corr_d2"]) > (
            best_aligned["n_aligned"],
            best_aligned["corr_d2"],
        ):
            best_aligned = cand

    if best_aligned is not None:
        return best_aligned

    # Row-shuffled clinical column verification (multiset exact overlap)
    if allow_shuffled and x_a.size <= 250 and x_b.size <= 250:
        dec_a = int(np.median(v10.decimals_array(x_a)))
        dec_b = int(np.median(v10.decimals_array(x_b)))
        # Reject 1-decimal percentages / small integers; require >= 2 decimals & >= 4 sig figs
        sig_a = int(np.median([v10.significant(float(v)) for v in x_a[:50]]))
        sig_b = int(np.median([v10.significant(float(v)) for v in x_b[:50]]))
        if min(dec_a, dec_b) < 2 or min(sig_a, sig_b) < 4:
            return None

        toks_a = [_canonical_4sig(float(v)) for v in x_a]
        toks_b = [_canonical_4sig(float(v)) for v in x_b]
        set_a = set(toks_a)
        set_b = set(toks_b)
        if len(set_a) < 10 or len(set_b) < 10:
            return None
        shared = set_a & set_b
        m = len(shared)
        min_u = min(len(set_a), len(set_b))
        max_u = max(len(set_a), len(set_b))
        overlap = float(m) / float(max(min_u, 1))
        jaccard = float(m) / float(max(len(set_a | set_b), 1))
        if m < 10 or min_u < 0.50 * max_u or jaccard < 0.70 or overlap < 0.80:
            return None

        # Use actual empirical 4-sig-fig alphabet over observed range so dense intervals
        # (e.g. percentages in [98.0, 100.0]) are never scored as rare matches.
        shared_vals = np.array([float(s) for s in shared], dtype=np.float64)
        alphabet = max(float(len(set_a | set_b)), _four_sig_alphabet_size(shared_vals))
        if float(len(set_b)) / alphabet > 0.25:
            return None
        q = min(0.5, float(len(set_b)) / alphabet)
        n_a = len(set_a)
        log_comb = float(gammaln(n_a + 1) - gammaln(m + 1) - gammaln(n_a - m + 1))
        log_p = log_comb + m * math.log(max(q, 1e-12))
        p_val = 1e-300 if log_p < -700.0 else float(min(1.0, math.exp(log_p)))
        if p_val > VERIFY_MAX_P_VALUE:
            return None

        return {
            "verified": True,
            "rule": RULE_COLUMN_AFFINE,
            "mode": "row_shuffled_multiset",
            "n_unique_a": len(set_a),
            "n_unique_b": len(set_b),
            "n_shared_unique": m,
            "overlap_frac": round(overlap, 4),
            "jaccard": round(jaccard, 4),
            "p_value": float(p_val),
            "score": round(min(0.995, 0.85 + 0.145 * overlap), 4),
        }

    return None


def verify_curve_reuse_gate(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    header_a: str = "",
    header_b: str = "",
) -> dict[str, Any] | None:
    """Stage-3 Gate 2: ``batch_v16/cross_paper_curve_reuse``.

    Verifies resampled / stretched / affine / sign-flipped curves on the coarser
    grid (never inflating df by upsampling) using ``corr(d2) >= 0.985``,
    ``hp_ncc >= 0.85``, shifted-null margin, and coincidence ``p <= 1e-12``.
    """
    if x_a.size < 16 or x_b.size < 16:
        return None
    if v10.is_low_denom_grid(x_a) or v10.is_low_denom_grid(x_b):
        return None
    if is_standard_axis_column(x_a, header_a)[0] or is_standard_axis_column(x_b, header_b)[0]:
        return None

    # Resample the longer curve onto the shorter curve's grid (capped at 256)
    if len(x_a) <= len(x_b):
        short, long_arr = x_a, x_b
        len_ratio = float(len(x_b)) / float(len(x_a))
    else:
        short, long_arr = x_b, x_a
        len_ratio = float(len(x_a)) / float(len(x_b))

    n_cmp = min(len(short), 256)
    t_cmp = np.linspace(0.0, 1.0, n_cmp)
    t_short = np.linspace(0.0, 1.0, len(short))
    t_long = np.linspace(0.0, 1.0, len(long_arr))

    u = short if len(short) == n_cmp else np.interp(t_cmp, t_short, short)
    if float(np.std(u)) <= 1e-12:
        return None

    candidates_v: list[tuple[str, np.ndarray]] = [
        ("linear", np.interp(t_cmp, t_long, long_arr)),
    ]
    if len(long_arr) >= 4:
        try:
            cs = CubicSpline(t_long, long_arr)
            candidates_v.append(("cubic", np.asarray(cs(t_cmp), dtype=np.float64)))
        except Exception:
            pass

    best: dict[str, Any] | None = None
    shifts = (0, -1, 1, -2, 2) if n_cmp >= 40 else (0,)

    for interp_name, v_full in candidates_v:
        for sh in shifts:
            if sh == 0:
                us, vs = u, v_full
            elif sh > 0:
                us, vs = u[sh:], v_full[:-sh]
            else:
                us, vs = u[:sh], v_full[-sh:]
            n = int(us.size)
            if n < 16:
                continue
            d2_u = np.diff(us, 2)
            d2_v = np.diff(vs, 2)
            if float(np.std(d2_u)) <= 1e-12 or float(np.std(d2_v)) <= 1e-12:
                continue
            if not _has_genuine_d2_fluctuations(us, vs):
                continue
            corr_d2 = abs(_safe_pearson(d2_u, d2_v))
            if corr_d2 < VERIFY_MIN_CORR_D2:
                continue

            hp_u = _highpass_savgol(us)
            hp_v = _highpass_savgol(vs)
            hp_ncc = abs(_safe_pearson(hp_u, hp_v))
            if hp_ncc < VERIFY_MIN_HP_NCC:
                continue
            half_hp_min = _split_half_hp_min(hp_u, hp_v)
            if half_hp_min < VERIFY_MIN_HALF_HP_NCC:
                continue

            null_hp = _shifted_null_hp(hp_u, hp_v)
            if (hp_ncc - null_hp) < VERIFY_MIN_NULL_MARGIN:
                continue

            r_glob = _safe_pearson(us, vs)
            r2 = r_glob * r_glob
            if r2 < VERIFY_MIN_CURVE_R2:
                continue

            r_eff = min(corr_d2, abs(r_glob))
            p_val = _corr_pvalue_eff(r_eff, hp_u, hp_v, n_params=2)
            if p_val > VERIFY_MAX_P_VALUE:
                continue

            cand = {
                "verified": True,
                "rule": RULE_CURVE_REUSE,
                "mode": f"resampled_{interp_name}",
                "len_a": int(len(x_a)),
                "len_b": int(len(x_b)),
                "len_ratio": round(len_ratio, 4),
                "n_cmp": n,
                "shift": int(sh),
                "sign": 1 if r_glob >= 0 else -1,
                "r2": round(float(r2), 6),
                "corr_d2": round(float(corr_d2), 6),
                "hp_ncc": round(float(hp_ncc), 6),
                "half_hp_min": round(float(half_hp_min), 4),
                "null_hp_ncc": round(float(null_hp), 4),
                "p_value": float(p_val),
                "score": round(min(0.998, 0.5 * corr_d2 + 0.5 * hp_ncc), 4),
            }
            if best is None or cand["corr_d2"] > best["corr_d2"]:
                best = cand
    return best


def verify_tail_dx_gate(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    lag_est: int | None = None,
    has_tail_signal: bool = True,
    has_dx_signal: bool = True,
    header_a: str = "",
    header_b: str = "",
) -> dict[str, Any] | None:
    """Stage-3 Gate 3: ``batch_v16/cross_paper_tail_dx_reuse``.

    Verifies:
      - Fractional-tail ``x mod 1`` reuse (aligned or row-shuffled, e.g. integer-edited columns)
      - First-diff ``dx`` reuse (constant-offset / piecewise-shifted curves)
    """
    if x_a.size < 10 or x_b.size < 10:
        return None
    if v10.is_low_denom_grid(x_a) or v10.is_low_denom_grid(x_b):
        return None
    if is_standard_axis_column(x_a, header_a)[0] or is_standard_axis_column(x_b, header_b)[0]:
        return None

    # 3A. Fractional-tail (x mod 1) verification
    if has_tail_signal:
        dec_a = v10.decimals_array(x_a)
        dec_b = v10.decimals_array(x_b)
        ok_a, med_a = is_tail_eligible(x_a, dec_a)
        ok_b, med_b = is_tail_eligible(x_b, dec_b)
        if ok_a and ok_b:
            ta = np.mod(x_a, 1.0)
            tb = np.mod(x_b, 1.0)
            q_prob = 10.0 ** (-min(med_a, med_b, 4))

            # Aligned lag check
            seed_lags = [lag_est] if lag_est is not None else []
            if 0 not in seed_lags:
                seed_lags.append(0)
            best_tail: dict[str, Any] | None = None
            for lag in seed_lags:
                ua, ub, sa, sb = _slice_at_lag(ta, tb, lag)
                xa_s, xb_s, _, _ = _slice_at_lag(x_a, x_b, lag)
                n = int(ua.size)
                if n < 8:
                    continue
                cdiff = np.abs(((ua - ub) + 0.5) % 1.0 - 0.5)
                matches = cdiff <= 5e-5
                k = int(matches.sum())
                if k < 8 or float(k) / float(n) < 0.50:
                    continue
                p_val = float(scipy_binom.sf(k - 1, n, q_prob))
                if p_val > VERIFY_MAX_P_VALUE:
                    continue
                n_int_diff = int(np.sum(np.floor(xa_s[matches]) != np.floor(xb_s[matches])))
                cand = {
                    "verified": True,
                    "rule": RULE_TAIL_DX_REUSE,
                    "mode": "fractional_tail_aligned" if n_int_diff == 0 else "integer_edited_fractional_tail",
                    "n_aligned": n,
                    "n_tail_matches": k,
                    "n_integer_part_edits": n_int_diff,
                    "lag": int(lag),
                    "start_a": int(sa),
                    "start_b": int(sb),
                    "med_dec_a": int(med_a),
                    "med_dec_b": int(med_b),
                    "p_value": p_val,
                    "score": round(min(0.997, 0.88 + 0.115 * (float(k) / float(n))), 4),
                }
                if best_tail is None or cand["n_tail_matches"] > best_tail["n_tail_matches"]:
                    best_tail = cand
            if best_tail is not None:
                return best_tail

            # Shuffled fractional-tail multiset check (bounded to tabular clinical lengths)
            if x_a.size <= 300 and x_b.size <= 300:
                qa = np.rint(ta * 10000.0).astype(np.int64) % 10000
                qb = np.rint(tb * 10000.0).astype(np.int64) % 10000
                sa_set = set(int(v) for v in qa)
                sb_set = set(int(v) for v in qb)
                k = len(sa_set & sb_set)
                min_n = min(len(sa_set), len(sb_set))
                jac_t = float(k) / float(max(len(sa_set | sb_set), 1))
                if k >= 10 and jac_t >= 0.65 and float(k) / float(max(min_n, 1)) >= 0.70:
                    p_hit = min(0.5, float(len(sb_set)) * q_prob)
                    p_val = float(scipy_binom.sf(k - 1, len(sa_set), p_hit))
                    if p_val <= VERIFY_MAX_P_VALUE:
                        return {
                            "verified": True,
                            "rule": RULE_TAIL_DX_REUSE,
                            "mode": "fractional_tail_shuffled",
                            "n_unique_tails_a": len(sa_set),
                            "n_unique_tails_b": len(sb_set),
                            "n_tail_matches": k,
                            "med_dec_a": int(med_a),
                            "med_dec_b": int(med_b),
                            "p_value": p_val,
                            "score": round(min(0.995, 0.86 + 0.13 * (float(k) / float(min_n))), 4),
                        }

    # 3B. First-diff dx verification
    if has_dx_signal:
        dx_a = np.diff(x_a)
        dx_b = np.diff(x_b)
        if (
            dx_a.size >= 9
            and dx_b.size >= 9
            and not v10.is_low_denom_grid(dx_a)
            and not v10.is_low_denom_grid(dx_b)
        ):
            seed_lags = [lag_est] if lag_est is not None else []
            if 0 not in seed_lags:
                seed_lags.append(0)
            for lag in seed_lags:
                u, v, sa, sb = _slice_at_lag(x_a, x_b, lag)
                n = int(u.size)
                if n < 10:
                    continue
                du = np.diff(u)
                dv = np.diff(v)
                if float(np.std(du)) <= 1e-9 or float(np.std(dv)) <= 1e-9:
                    continue
                tol = 1e-3 * max(1.0, float(np.std(du)))
                dx_match = int(np.sum(np.abs(du - dv) <= tol))
                if dx_match < 9 or float(dx_match) / float(du.size) < 0.80:
                    continue
                d2_u = np.diff(u, 2)
                d2_v = np.diff(v, 2)
                corr_d2 = abs(_safe_pearson(d2_u, d2_v))
                if corr_d2 < VERIFY_MIN_CORR_D2:
                    continue
                hp_u = _highpass_savgol(u)
                hp_v = _highpass_savgol(v)
                hp_ncc = abs(_safe_pearson(hp_u, hp_v))
                if hp_ncc < VERIFY_MIN_HP_NCC:
                    continue
                p_val = _corr_pvalue_eff(corr_d2, hp_u, hp_v, n_params=2)
                if p_val > VERIFY_MAX_P_VALUE:
                    continue
                return {
                    "verified": True,
                    "rule": RULE_TAIL_DX_REUSE,
                    "mode": "first_diff_dx_reuse",
                    "n_aligned": n,
                    "n_dx_matches": dx_match,
                    "lag": int(lag),
                    "start_a": int(sa),
                    "start_b": int(sb),
                    "median_offset": round(float(np.median(v - u)), 6),
                    "corr_d2": round(float(corr_d2), 6),
                    "hp_ncc": round(float(hp_ncc), 6),
                    "p_value": float(p_val),
                    "score": round(min(0.996, 0.5 * corr_d2 + 0.5 * hp_ncc), 4),
                }
    return None


def verify_workbook_genealogy_gate(
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    cand_row: dict[str, Any],
    *,
    max_df: int = DEFAULT_MAX_DF,
) -> dict[str, Any] | None:
    """Stage-3 Gate 4: ``batch_v16/cross_paper_workbook_genealogy``.

    Verifies exact workbook copy, cloned non-sentinel ``workbook_uid``, or
    multi-signal non-hub OOXML template cloning (``styles_sha256``,
    ``calc_chain_sha256``, ``theme_sha256``, ``created_ts_sec`` + creator,
    non-generic ``sheet_names_sig``).
    """
    matched_signals: list[str] = []
    signal_dfs: dict[str, int] = {}

    file_df = int(cand_row.get("file_sha256_df") or 0)
    uid_df = int(cand_row.get("workbook_uid_df") or 0)
    styles_df = int(cand_row.get("styles_sha256_df") or 0)
    calc_df = int(cand_row.get("calc_chain_sha256_df") or 0)
    theme_df = int(cand_row.get("theme_sha256_df") or 0)
    cc_df = int(cand_row.get("created_creator_df") or 0)

    if 2 <= file_df <= max_df and meta_a.get("file_sha256"):
        matched_signals.append("file_sha256")
        signal_dfs["file_sha256"] = file_df
    if 2 <= uid_df <= max_df and meta_a.get("workbook_uid"):
        matched_signals.append("workbook_uid")
        signal_dfs["workbook_uid"] = uid_df
    if 2 <= styles_df <= max_df and meta_a.get("styles_sha256"):
        matched_signals.append("styles_sha256")
        signal_dfs["styles_sha256"] = styles_df
    if 2 <= calc_df <= max_df and meta_a.get("calc_chain_sha256"):
        matched_signals.append("calc_chain_sha256")
        signal_dfs["calc_chain_sha256"] = calc_df
    if 2 <= theme_df <= max_df and meta_a.get("theme_sha256"):
        matched_signals.append("theme_sha256")
        signal_dfs["theme_sha256"] = theme_df

    creator_a = str(meta_a.get("dc_creator_norm") or "")
    creator_b = str(meta_b.get("dc_creator_norm") or "")
    same_non_generic_creator = bool(
        creator_a and creator_a == creator_b and creator_a not in GENERIC_CREATORS
    )
    if 2 <= cc_df <= max_df and same_non_generic_creator:
        matched_signals.append("created_ts_and_creator")
        signal_dfs["created_ts_and_creator"] = cc_df

    sig_a = str(meta_a.get("sheet_names_sig") or "")
    sig_b = str(meta_b.get("sheet_names_sig") or "")
    same_custom_sheets = bool(
        sig_a
        and sig_a == sig_b
        and sig_a not in GENERIC_SHEET_SIGS
        and ("|" in sig_a or len(sig_a) >= 12)
    )
    if same_custom_sheets and matched_signals:
        matched_signals.append("sheet_names_sig")

    if not matched_signals:
        return None

    if "file_sha256" in matched_signals:
        mode = "exact_file_sha256"
        p_val = 1e-30
        score = 0.995
    elif "workbook_uid" in matched_signals:
        mode = "cloned_workbook_uid"
        p_val = 1e-30
        score = 0.985 if len(matched_signals) >= 2 else 0.96
    else:
        # Multi-signal forensic template clone without GUID
        has_strong_pair = (
            ("styles_sha256" in matched_signals and "calc_chain_sha256" in matched_signals)
            or ("styles_sha256" in matched_signals and "created_ts_and_creator" in matched_signals)
            or ("calc_chain_sha256" in matched_signals and same_custom_sheets)
            or (
                "styles_sha256" in matched_signals
                and "theme_sha256" in matched_signals
                and same_non_generic_creator
            )
            or (
                "styles_sha256" in matched_signals
                and same_custom_sheets
                and same_non_generic_creator
            )
        )
        if not has_strong_pair:
            return None
        mode = "ooxml_template_clone"
        p_val = 1e-16
        score = min(0.98, 0.90 + 0.025 * len(matched_signals))

    return {
        "verified": True,
        "rule": RULE_WORKBOOK_GENEALOGY,
        "mode": mode,
        "matched_signals": matched_signals,
        "signal_dfs": signal_dfs,
        "workbook_uid": str(meta_a.get("workbook_uid") or ""),
        "styles_sha256": str(meta_a.get("styles_sha256") or "")[:16],
        "calc_chain_sha256": str(meta_a.get("calc_chain_sha256") or "")[:16],
        "dc_creator_a": creator_a,
        "dc_creator_b": creator_b,
        "created_ts_a": int(meta_a.get("created_ts_sec") or 0),
        "created_ts_b": int(meta_b.get("created_ts_sec") or 0),
        "sheet_names_sig_a": sig_a[:120],
        "sheet_names_sig_b": sig_b[:120],
        "p_value": float(p_val),
        "score": round(float(score), 4),
    }


# ---------------------------------------------------------------------------
# Metadata Enrichment (Optional Read-Only DB + Crossref) & Scanner Hit Builder
# ---------------------------------------------------------------------------


def _enrich_paper_metadata_from_db(
    paper_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Best-effort read-only enrichment from Postgres ``grade_s_candidates`` / ``papers``."""
    if not paper_ids:
        return {}
    try:
        from scripts.audit_db import connect as db_connect
    except Exception:
        return {}
    enriched: dict[str, dict[str, Any]] = {}
    id_list = sorted(paper_ids)
    try:
        with db_connect() as conn:
            for tbl in ("papers", "grade_s_candidates"):
                try:
                    cols_info = conn.execute(
                        """SELECT column_name FROM information_schema.columns
                           WHERE table_schema = 'public' AND table_name = %s""",
                        (tbl,),
                    ).fetchall()
                    avail = {r["column_name"] for r in cols_info}
                except Exception:
                    continue
                id_col = "pmcid" if "pmcid" in avail else ("paper_id" if "paper_id" in avail else None)
                if not id_col:
                    continue
                want = [c for c in ("doi", "title", "journal", "year", "authors", "article_type") if c in avail]
                if not want:
                    continue
                sel = ", ".join([id_col, *want])
                rows = conn.execute(
                    f"SELECT {sel} FROM {tbl} WHERE {id_col} = ANY(%s)",
                    (id_list,),
                ).fetchall()
                for row in rows:
                    pid = str(row[id_col])
                    cur = enriched.setdefault(pid, {})
                    for c in want:
                        val = row.get(c)
                        if val and not cur.get(c):
                            cur[c] = val
    except Exception:
        return enriched
    return enriched


def _enrich_doi_from_crossref(
    doi: str,
    cache: dict[str, dict[str, Any]],
    *,
    timeout: float = 6.0,
) -> dict[str, Any]:
    norm = normalize_doi(doi)
    if not norm:
        return {}
    if norm in cache:
        return cache[norm]
    url = f"https://api.crossref.org/works/{quote(norm, safe='')}"
    req = Request(url, headers={"User-Agent": "science-audit-numeric-index/1.0 (mailto:audit@mbuffett.dev)"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        msg = payload.get("message") or {}
        titles = msg.get("title") or []
        title = str(titles[0]) if titles else ""
        authors = []
        for a in msg.get("author") or []:
            if isinstance(a, dict):
                entry: dict[str, Any] = {}
                if a.get("family"):
                    entry["family"] = a["family"]
                if a.get("given"):
                    entry["given"] = a["given"]
                if a.get("ORCID"):
                    entry["orcid"] = a["ORCID"]
                if entry:
                    authors.append(entry)
        containers = msg.get("container-title") or []
        journal = str(containers[0]) if containers else ""
        year = 0
        for date_key in ("published-print", "published-online", "issued", "created"):
            parts = ((msg.get(date_key) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                year = int(parts[0])
                break
        info = {
            "doi": norm,
            "title": title,
            "journal": journal,
            "year": year,
            "authors": authors,
            "article_type": str(msg.get("type") or "research-article").lower(),
        }
    except Exception:
        info = {}
    cache[norm] = info
    return info


def build_numeric_scanner_hit(
    *,
    scanner_name: str,
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    verification: dict[str, Any],
    auth_info: dict[str, Any],
    extra_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``worker.py``-compatible ``scanner_hits`` payload."""
    module, _, rule = scanner_name.partition("/")
    paper_a = str(meta_a.get("paper_id") or "")
    paper_b = str(meta_b.get("paper_id") or "")
    asset_a = str(meta_a.get("asset") or "")
    asset_b = str(meta_b.get("asset") or "")
    sheet_a = str(meta_a.get("sheet") or "")
    sheet_b = str(meta_b.get("sheet") or "")
    auth_rel = str(auth_info.get("author_relation") or "unknown_authors")

    evidence: dict[str, Any] = {
        "paper_a": paper_a,
        "paper_b": paper_b,
        "book": asset_a,
        "asset_a": asset_a,
        "asset_b": asset_b,
        "sheet_a": sheet_a,
        "sheet_b": sheet_b,
        "col_id_a": meta_a.get("col_id", ""),
        "col_id_b": meta_b.get("col_id", ""),
        "book_id_a": meta_a.get("book_id", ""),
        "book_id_b": meta_b.get("book_id", ""),
        "col_idx_a": meta_a.get("col_idx"),
        "col_idx_b": meta_b.get("col_idx"),
        "rows_a": (
            [int(meta_a["start_row"]), int(meta_a["end_row"])]
            if meta_a.get("start_row") is not None
            else None
        ),
        "rows_b": (
            [int(meta_b["start_row"]), int(meta_b["end_row"])]
            if meta_b.get("start_row") is not None
            else None
        ),
        "header_a": meta_a.get("header", ""),
        "header_b": meta_b.get("header", ""),
        "doi_a": meta_a.get("doi", ""),
        "doi_b": meta_b.get("doi", ""),
        "title_a": meta_a.get("title_norm", ""),
        "title_b": meta_b.get("title_norm", ""),
        "journal_a": meta_a.get("journal", ""),
        "journal_b": meta_b.get("journal", ""),
        "year_a": int(meta_a.get("year") or 0),
        "year_b": int(meta_b.get("year") or 0),
        "author_relation": auth_rel,
        "priority": int(auth_info.get("priority", 3)),
        "shared_surnames": auth_info.get("shared_surnames", []),
        "shared_orcids": auth_info.get("shared_orcids", []),
        "verification": verification,
    }
    if extra_evidence:
        evidence.update(extra_evidence)

    fp_parts = [
        scanner_name,
        paper_a,
        paper_b,
        meta_a.get("col_id") or meta_a.get("book_id") or asset_a,
        meta_b.get("col_id") or meta_b.get("book_id") or asset_b,
    ]
    fingerprint = hashlib.sha256(
        json.dumps(fp_parts, sort_keys=True).encode("utf-8")
    ).hexdigest()
    evidence["fingerprint"] = fingerprint

    mode = verification.get("mode", "")
    pval = verification.get("p_value")
    p_str = f"{pval:.2e}" if isinstance(pval, (int, float)) else str(pval)
    loc_a = f"{asset_a}:{sheet_a}" if sheet_a else asset_a
    loc_b = f"{asset_b}:{sheet_b}" if sheet_b else asset_b
    summary = (
        f"Cross-paper {rule.replace('_', ' ')} ({mode}): {paper_a} ({loc_a}) <-> "
        f"{paper_b} ({loc_b}) [{auth_rel}, p={p_str}]"
    )
    return {
        "paper_id": paper_a,
        "rule": rule,
        "module": module,
        "scanner_name": scanner_name,
        "score": round(float(verification.get("score", 0.95)), 4),
        "status": "new",
        "summary": summary,
        "evidence_json": evidence,
    }


def write_hits_to_db(
    hits: Sequence[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Insert verified hits into Postgres ``scanner_hits`` (or validate in dry-run mode)."""
    if dry_run or not hits:
        return {
            "dry_run": bool(dry_run),
            "would_insert": len(hits),
            "inserted": 0,
            "skipped_duplicates": 0,
        }

    from psycopg.types.json import Jsonb
    from scripts.audit_db import connect as db_connect

    inserted = 0
    skipped = 0
    with db_connect() as conn:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(99001)")
            next_id = int(
                conn.execute("SELECT COALESCE(MAX(id),0)+1 AS id FROM scanner_hits").fetchone()["id"]
            )
            for hit in hits:
                ev = hit.get("evidence_json") or {}
                fp = str(ev.get("fingerprint") or "")
                existing = conn.execute(
                    """SELECT id FROM scanner_hits
                       WHERE paper_id = %s AND scanner_name = %s
                         AND evidence_json->>'fingerprint' = %s""",
                    (hit["paper_id"], hit["scanner_name"], fp),
                ).fetchone()
                if existing:
                    skipped += 1
                    continue
                conn.execute(
                    """INSERT INTO scanner_hits
                       (id, paper_id, scanner_name, score, status, summary, evidence_json, is_private, private_scope)
                       VALUES (%s, %s, %s, %s, 'new', %s, %s, FALSE, NULL)""",
                    (
                        next_id,
                        hit["paper_id"],
                        hit["scanner_name"],
                        float(hit.get("score", 0.95)),
                        str(hit.get("summary") or ""),
                        Jsonb(ev),
                    ),
                )
                next_id += 1
                inserted += 1
    return {
        "dry_run": False,
        "would_insert": len(hits),
        "inserted": inserted,
        "skipped_duplicates": skipped,
    }


# ---------------------------------------------------------------------------
# Subcommand 3: query-and-verify
# ---------------------------------------------------------------------------


def _apply_enrichment(row: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    if not extra:
        return row
    out = dict(row)
    if not out.get("doi") and extra.get("doi"):
        out["doi"] = normalize_doi(extra["doi"])
    if not out.get("title_norm") and extra.get("title"):
        out["title_norm"] = normalize_title(extra["title"])
    if not out.get("journal") and extra.get("journal"):
        out["journal"] = str(extra["journal"])
    if not out.get("year") and extra.get("year"):
        out["year"] = int(extra["year"])
    if (not out.get("authors_json") or out.get("authors_json") == "[]") and extra.get("authors"):
        out["authors_json"] = serialize_authors_json(extra["authors"])
    if extra.get("article_type") and (
        not out.get("article_type") or out.get("article_type") == "research-article"
    ):
        out["article_type"] = str(extra["article_type"]).lower()
    return out


def _pre_gate_pair(
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    *,
    title_sim_threshold: float,
    rejected: dict[str, int],
) -> dict[str, Any] | None:
    """Return author overlap info if pair passes dedup/benchmark/preprint/temp/repo gates, else None."""
    pa_id = str(meta_a.get("paper_id") or "")
    pb_id = str(meta_b.get("paper_id") or "")
    if is_temp_paper_id(pa_id) or is_temp_paper_id(pb_id):
        rejected["temp_paper_id"] = rejected.get("temp_paper_id", 0) + 1
        return None
    if pa_id == pb_id:
        rejected["same_paper"] += 1
        return None
    if is_shared_repo_asset_pair(str(meta_a.get("asset") or ""), str(meta_b.get("asset") or "")):
        rejected["shared_repo_file"] = rejected.get("shared_repo_file", 0) + 1
        return None
    doi_a = normalize_doi(meta_a.get("doi"))
    doi_b = normalize_doi(meta_b.get("doi"))
    if doi_a and doi_b and doi_a == doi_b:
        rejected["same_doi"] += 1
        return None
    ta = str(meta_a.get("article_type") or "").strip().lower()
    tb = str(meta_b.get("article_type") or "").strip().lower()
    if ta in EXCLUDED_ARTICLE_TYPES or tb in EXCLUDED_ARTICLE_TYPES:
        rejected["correction_or_retraction"] += 1
        return None
    if meta_a.get("public_benchmark_tag") or meta_b.get("public_benchmark_tag"):
        rejected["public_benchmark"] += 1
        return None
    tsim = title_similarity(
        str(meta_a.get("title_norm") or ""),
        str(meta_b.get("title_norm") or ""),
    )
    if tsim >= float(title_sim_threshold):
        rejected["duplicate_title_preprint"] += 1
        return None
    return classify_author_overlap(meta_a.get("authors_json"), meta_b.get("authors_json"))


def _verify_column_chunk(
    shingle_chunk: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]],
    curve_chunk: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]],
    staged_dir: str | None,
    raw_vals_path: str | None = None,
    include_retired_rules: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Worker-side Stage-3 column load & exact mathematical verification over a partition of pairs."""
    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    loader = LazyWorkbookColumnLoader(
        staged_dir=staged_dir, raw_vals_path=raw_vals_path, max_cached_books=256
    )
    local_hits: list[dict[str, Any]] = []
    local_rej = {"missing_raw_column": 0, "failed_stage3_math": 0}
    verified_col_pairs: set[tuple[str, str]] = set()
    verified_sheet_col_pairs: set[tuple[str, str, str, int, str, str, str, int, str]] = set()

    def _sheet_col_key(ma: dict[str, Any], mb: dict[str, Any], rule: str) -> tuple:
        return (
            str(ma["paper_id"]),
            str(ma["asset"]),
            str(ma["sheet"]),
            int(ma["col_idx"]),
            str(mb["paper_id"]),
            str(mb["asset"]),
            str(mb["sheet"]),
            int(mb["col_idx"]),
            rule,
        )

    for cand, ma, mb, auth_info in loader.prefetched(shingle_chunk):
        ca, cb = str(cand["col_a"]), str(cand["col_b"])
        x_a = loader.load_column(ma)
        x_b = loader.load_column(mb)
        if x_a is None or x_b is None:
            local_rej["missing_raw_column"] += 1
            continue

        lag_est = int(cand["lag_est"]) if cand.get("lag_est") is not None else None
        has_t1 = bool(
            (cand.get("n_affine_angle") or 0)
            + (cand.get("n_d2_angle") or 0)
            + (cand.get("n_exact_4sig") or 0)
            + (cand.get("n_minhash") or 0)
            > 0
        )
        has_tail = bool(
            (cand.get("n_tail_tuple") or 0) + (cand.get("n_tail_minhash") or 0) > 0
        )
        has_dx = bool((cand.get("n_dx_4gram") or 0) > 0)

        ver: dict[str, Any] | None = None
        if has_t1:
            ver = verify_column_affine_gate(
                x_a,
                x_b,
                lag_est=lag_est,
                allow_drift=False,
                allow_shuffled=False,
                header_a=str(ma.get("header") or ""),
                header_b=str(mb.get("header") or ""),
                sheet_a=str(ma.get("sheet") or ""),
                sheet_b=str(mb.get("sheet") or ""),
            )
        if ver is None and include_retired_rules and (has_tail or has_dx):
            ver = verify_tail_dx_gate(
                x_a,
                x_b,
                lag_est=lag_est,
                has_tail_signal=has_tail,
                has_dx_signal=has_dx,
                header_a=str(ma.get("header") or ""),
                header_b=str(mb.get("header") or ""),
            )
        if ver is None:
            local_rej["failed_stage3_math"] += 1
            continue

        rule_name = str(ver["rule"])
        skey = _sheet_col_key(ma, mb, rule_name)
        if skey in verified_sheet_col_pairs:
            continue
        verified_sheet_col_pairs.add(skey)
        verified_col_pairs.add((ca, cb))
        local_hits.append(
            build_numeric_scanner_hit(
                scanner_name=rule_name,
                meta_a=ma,
                meta_b=mb,
                verification=ver,
                auth_info=auth_info,
                extra_evidence={
                    "shingle_counts": {
                        "affine_angle": int(cand.get("n_affine_angle") or 0),
                        "d2_angle": int(cand.get("n_d2_angle") or 0),
                        "exact_4sig": int(cand.get("n_exact_4sig") or 0),
                        "minhash": int(cand.get("n_minhash") or 0),
                        "tail_tuple": int(cand.get("n_tail_tuple") or 0),
                        "tail_minhash": int(cand.get("n_tail_minhash") or 0),
                        "dx_4gram": int(cand.get("n_dx_4gram") or 0),
                    }
                },
            )
        )

    for cand, ma, mb, auth_info in loader.prefetched(curve_chunk if include_retired_rules else []):
        ca, cb = str(cand["col_a"]), str(cand["col_b"])
        if (ca, cb) in verified_col_pairs:
            continue
        if _sheet_col_key(ma, mb, RULE_COLUMN_AFFINE) in verified_sheet_col_pairs:
            continue
        if _sheet_col_key(ma, mb, RULE_CURVE_REUSE) in verified_sheet_col_pairs:
            continue

        x_a = loader.load_column(ma)
        x_b = loader.load_column(mb)
        if x_a is None or x_b is None:
            local_rej["missing_raw_column"] += 1
            continue

        ver = verify_curve_reuse_gate(
            x_a,
            x_b,
            header_a=str(ma.get("header") or ""),
            header_b=str(mb.get("header") or ""),
        )
        if ver is None:
            local_rej["failed_stage3_math"] += 1
            continue

        verified_sheet_col_pairs.add(_sheet_col_key(ma, mb, RULE_CURVE_REUSE))
        verified_col_pairs.add((ca, cb))
        local_hits.append(
            build_numeric_scanner_hit(
                scanner_name=RULE_CURVE_REUSE,
                meta_a=ma,
                meta_b=mb,
                verification=ver,
                auth_info=auth_info,
                extra_evidence={"curve_ann_cos": float(cand.get("curve_cos") or 0.0)},
            )
        )

    return local_hits, local_rej


def query_and_verify(
    work_dir: str | Path,
    staged_dir: str | Path | None = None,
    *,
    max_df: int = DEFAULT_MAX_DF,
    title_sim_dedup: float = DEFAULT_TITLE_SIM_DEDUP,
    enrich_db: bool = True,
    enrich_crossref: bool = False,
    write_db: bool = False,
    dry_run: bool = False,
    workers: int = 1,
    out_path: str | Path | None = None,
    include_retired_rules: bool = False,
) -> dict[str, Any]:
    """Run pre-verification FP gate + exact Stage-3 verification (retired rules disabled by default)."""
    t0 = time.monotonic()
    work = Path(work_dir)
    idx_dir = work / "index"
    if not (idx_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Index manifest not found in {idx_dir}; run compact-and-index first.")

    shingle_cands = (
        pq.read_table(str(idx_dir / "shingle_candidates.parquet")).to_pylist()
        if (idx_dir / "shingle_candidates.parquet").is_file()
        else []
    )
    curve_cands = (
        pq.read_table(str(idx_dir / "curve_candidates.parquet")).to_pylist()
        if (idx_dir / "curve_candidates.parquet").is_file()
        else []
    )
    genealogy_cands = (
        pq.read_table(str(idx_dir / "genealogy_candidates.parquet")).to_pylist()
        if (idx_dir / "genealogy_candidates.parquet").is_file()
        else []
    )

    con = _connect_duckdb()

    def _load_rows(table: str, key: str, ids: set[str]) -> dict[str, dict[str, Any]]:
        path = idx_dir / f"{table}.parquet"
        if not ids or not path.is_file():
            return {}
        con.register("ids", pa.table({key: pa.array(sorted(ids), type=pa.string())}))
        select = "* EXCLUDE (curve_vec_i8)" if table == "cols" else "*"
        rows = _fetch_dicts(
            con, f"SELECT {select} FROM read_parquet({_sql_quote(path)}) SEMI JOIN ids USING ({key})"
        )
        return {str(r[key]): r for r in rows}

    col_by_id = _load_rows(
        "cols",
        "col_id",
        {str(row[c]) for row in (*shingle_cands, *curve_cands) for c in ("col_a", "col_b")},
    )
    meta_by_book = _load_rows(
        "meta", "book_id", {str(row[b]) for row in genealogy_cands for b in ("book_a", "book_b")}
    )
    con.close()

    # Collect candidate paper_ids for optional read-only DB enrichment
    cand_paper_ids: set[str] = set()
    for row in (*shingle_cands, *curve_cands, *genealogy_cands):
        cand_paper_ids.add(str(row["paper_a"]))
        cand_paper_ids.add(str(row["paper_b"]))

    db_meta = _enrich_paper_metadata_from_db(cand_paper_ids) if enrich_db else {}
    crossref_cache: dict[str, dict[str, Any]] = {}

    def _get_enriched_meta(row: dict[str, Any]) -> dict[str, Any]:
        pid = str(row.get("paper_id") or "")
        out = _apply_enrichment(row, db_meta.get(pid, {}))
        if enrich_crossref and out.get("doi") and (
            not out.get("title_norm") or out.get("authors_json") in ("", "[]", None)
        ):
            cr = _enrich_doi_from_crossref(str(out["doi"]), crossref_cache)
            out = _apply_enrichment(out, cr)
        return out

    # Hub-degree quarantine across combined column candidates
    col_neighbors: dict[str, set[str]] = defaultdict(set)
    for row in (*shingle_cands, *curve_cands):
        col_neighbors[str(row["col_a"])].add(str(row["paper_b"]))
        col_neighbors[str(row["col_b"])].add(str(row["paper_a"]))
    hub_cols = {cid for cid, ps in col_neighbors.items() if len(ps) > int(max_df)}

    book_neighbors: dict[str, set[str]] = defaultdict(set)
    for row in genealogy_cands:
        book_neighbors[str(row["book_a"])].add(str(row["paper_b"]))
        book_neighbors[str(row["book_b"])].add(str(row["paper_a"]))
    hub_books = {bid for bid, ps in book_neighbors.items() if len(ps) > int(max_df)}

    rejected: dict[str, int] = {
        "temp_paper_id": 0,
        "shared_repo_file": 0,
        "same_paper": 0,
        "same_doi": 0,
        "correction_or_retraction": 0,
        "public_benchmark": 0,
        "duplicate_title_preprint": 0,
        "hub_quarantined": 0,
        "retired_rule_skipped": 0,
        "missing_raw_column": 0,
        "failed_stage3_math": 0,
    }

    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    hits: list[dict[str, Any]] = []

    def _book_sort_key(cand: dict[str, Any]) -> tuple[str, str, str, str]:
        ma = col_by_id.get(str(cand["col_a"])) or {}
        mb = col_by_id.get(str(cand["col_b"])) or {}
        return (
            str(ma.get("paper_id") or ""),
            str(ma.get("asset") or ""),
            str(mb.get("paper_id") or ""),
            str(mb.get("asset") or ""),
        )

    # Sort by workbook pair so each worker's LRU workbook cache hits maximally.
    shingle_cands.sort(key=_book_sort_key)
    curve_cands.sort(key=_book_sort_key)

    # Pre-gate Track 1/3 shingle candidates and Track 2 curve candidates
    gated_shingles: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for cand in shingle_cands:
        ca, cb = str(cand["col_a"]), str(cand["col_b"])
        if ca in hub_cols or cb in hub_cols:
            rejected["hub_quarantined"] += 1
            continue
        raw_ma, raw_mb = col_by_id.get(ca), col_by_id.get(cb)
        if raw_ma is None or raw_mb is None:
            continue
        ma = _get_enriched_meta(raw_ma)
        mb = _get_enriched_meta(raw_mb)
        auth_info = _pre_gate_pair(
            ma, mb, title_sim_threshold=title_sim_dedup, rejected=rejected
        )
        if auth_info is None:
            continue
        gated_shingles.append((cand, ma, mb, auth_info))

    gated_curves: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    if include_retired_rules:
        for cand in curve_cands:
            ca, cb = str(cand["col_a"]), str(cand["col_b"])
            if ca in hub_cols or cb in hub_cols:
                rejected["hub_quarantined"] += 1
                continue
            raw_ma, raw_mb = col_by_id.get(ca), col_by_id.get(cb)
            if raw_ma is None or raw_mb is None:
                continue
            ma = _get_enriched_meta(raw_ma)
            mb = _get_enriched_meta(raw_mb)
            auth_info = _pre_gate_pair(
                ma, mb, title_sim_threshold=title_sim_dedup, rejected=rejected
            )
            if auth_info is None:
                continue
            gated_curves.append((cand, ma, mb, auth_info))
    else:
        rejected["retired_rule_skipped"] += len(curve_cands)

    # Execute Stage-3 column verification (parallel partitioned by paper_a when workers > 1)
    n_ver_workers = max(1, int(workers))
    total_col_cands = len(gated_shingles) + len(gated_curves)
    staged_str = str(staged_dir) if staged_dir is not None else None
    raw_path = idx_dir / "raw_vals.parquet"
    raw_str = str(raw_path) if raw_path.is_file() else None
    if n_ver_workers == 1 or total_col_cands < 64:
        col_hits, col_rej = _verify_column_chunk(
            gated_shingles,
            gated_curves,
            staged_str,
            raw_str,
            include_retired_rules=include_retired_rules,
        )
        hits.extend(col_hits)
        rejected["missing_raw_column"] += col_rej["missing_raw_column"]
        rejected["failed_stage3_math"] += col_rej["failed_stage3_math"]
    else:
        sh_buckets: list[list] = [[] for _ in range(n_ver_workers)]
        cv_buckets: list[list] = [[] for _ in range(n_ver_workers)]
        for item in gated_shingles:
            b = int(hashlib.blake2b(str(item[1]["paper_id"]).encode(), digest_size=2).hexdigest(), 16) % n_ver_workers
            sh_buckets[b].append(item)
        for item in gated_curves:
            b = int(hashlib.blake2b(str(item[1]["paper_id"]).encode(), digest_size=2).hexdigest(), 16) % n_ver_workers
            cv_buckets[b].append(item)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_ver_workers, mp_context=mp_ctx) as pool:
            futs = [
                pool.submit(
                    _verify_column_chunk,
                    sh_buckets[i],
                    cv_buckets[i],
                    staged_str,
                    raw_str,
                    include_retired_rules,
                )
                for i in range(n_ver_workers)
                if sh_buckets[i] or cv_buckets[i]
            ]
            for fut in as_completed(futs):
                col_hits, col_rej = fut.result()
                hits.extend(col_hits)
                rejected["missing_raw_column"] += col_rej["missing_raw_column"]
                rejected["failed_stage3_math"] += col_rej["failed_stage3_math"]

    # 3. Verify Track 4 OOXML Workbook Genealogy candidates (retired by default: 0/107 precision)
    if include_retired_rules:
        for cand in genealogy_cands:
            ba, bb = str(cand["book_a"]), str(cand["book_b"])
            if ba in hub_books or bb in hub_books:
                rejected["hub_quarantined"] += 1
                continue
            raw_ma, raw_mb = meta_by_book.get(ba), meta_by_book.get(bb)
            if raw_ma is None or raw_mb is None:
                continue
            ma = _get_enriched_meta(raw_ma)
            mb = _get_enriched_meta(raw_mb)
            auth_info = _pre_gate_pair(
                ma, mb, title_sim_threshold=title_sim_dedup, rejected=rejected
            )
            if auth_info is None:
                continue
            ver = verify_workbook_genealogy_gate(ma, mb, cand, max_df=max_df)
            if ver is None:
                rejected["failed_stage3_math"] += 1
                continue
            hits.append(
                build_numeric_scanner_hit(
                    scanner_name=RULE_WORKBOOK_GENEALOGY,
                    meta_a=ma,
                    meta_b=mb,
                    verification=ver,
                    auth_info=auth_info,
                )
            )
    else:
        rejected["retired_rule_skipped"] += len(genealogy_cands)

    # Sort hits by priority (unrelated_authors=1 first) then descending score
    hits.sort(
        key=lambda h: (
            int((h.get("evidence_json") or {}).get("priority", 3)),
            -float(h.get("score", 0.0)),
        )
    )

    out_file = Path(out_path) if out_path else (work / "verified_numeric_hits.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        for h in hits:
            fh.write(json.dumps(h) + "\n")

    db_result = None
    if write_db:
        db_result = write_hits_to_db(hits, dry_run=dry_run)

    hits_by_rule = dict(Counter(h["scanner_name"] for h in hits))
    hits_by_auth = dict(
        Counter((h.get("evidence_json") or {}).get("author_relation", "unknown_authors") for h in hits)
    )
    return {
        "work_dir": str(work),
        "input_shingle_candidates": len(shingle_cands),
        "input_curve_candidates": len(curve_cands),
        "input_genealogy_candidates": len(genealogy_cands),
        "hub_cols_quarantined": len(hub_cols),
        "hub_books_quarantined": len(hub_books),
        "rejected_counts": rejected,
        "verified_hits": len(hits),
        "hits_by_rule": hits_by_rule,
        "hits_by_author_relation": hits_by_auth,
        "db_write": db_result,
        "out": str(out_file),
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _cmd_extract_staged(args: argparse.Namespace) -> int:
    summary = extract_staged_corpus(
        args.input_dir,
        args.output_dir,
        workers=args.workers,
        limit=args.limit,
        flush_every_papers=args.flush_every,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_compact_and_index(args: argparse.Namespace) -> int:
    manifest = compact_and_index(
        args.work_dir,
        shards_dir=args.shards_dir,
        max_df=args.max_df,
        top_k=args.top_k,
        min_curve_cos=args.min_curve_cos,
        force_numpy=args.force_numpy,
        duckdb_memory=args.duckdb_memory,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_query_and_verify(args: argparse.Namespace) -> int:
    summary = query_and_verify(
        args.work_dir,
        staged_dir=args.staged_dir,
        max_df=args.max_df,
        title_sim_dedup=args.title_sim_dedup,
        enrich_db=not args.no_db_enrich,
        enrich_crossref=args.enrich_crossref,
        write_db=args.write_db,
        dry_run=args.dry_run,
        workers=args.workers,
        out_path=args.out,
        include_retired_rules=args.include_retired_rules,
    )
    print(json.dumps(summary, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-Paper Numerical & Curve Index ('Shazam for Source Data')"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser(
        "extract-staged",
        help="Extract Stage-1 Parquet shards from a local staged publisher directory",
    )
    p_ext.add_argument("--input-dir", required=True, help="Directory of staged paper folders")
    p_ext.add_argument("--output-dir", required=True, help="Output directory for meta/cols/shingles/raw_vals shards")
    p_ext.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    p_ext.add_argument("--limit", type=int, default=None, help="Optional cap on number of paper directories")
    p_ext.add_argument("--flush-every", type=int, default=500, help="Papers per Parquet shard flush")
    p_ext.set_defaults(func=_cmd_extract_staged)

    p_idx = sub.add_parser(
        "compact-and-index",
        help="Compact shards, 256-way partition shingles, build hub stoplist & curve/genealogy indices",
    )
    p_idx.add_argument("--work-dir", required=True, help="Working directory containing shards/ and output index/")
    p_idx.add_argument("--shards-dir", default=None, help="Optional explicit shards directory")
    p_idx.add_argument("--max-df", type=int, default=DEFAULT_MAX_DF, help="Hub DF stoplist threshold")
    p_idx.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K neighbors per curve vector")
    p_idx.add_argument(
        "--min-curve-cos", type=float, default=DEFAULT_MIN_CURVE_COS, help="Minimum curve cosine similarity"
    )
    p_idx.add_argument(
        "--force-numpy", action="store_true", help="Force exact numpy cosine search (max 50,000 curves)"
    )
    p_idx.add_argument(
        "--duckdb-memory", default=DEFAULT_DUCKDB_MEMORY, help="DuckDB memory limit before spilling to disk"
    )
    p_idx.set_defaults(func=_cmd_compact_and_index)

    p_qv = sub.add_parser(
        "query-and-verify",
        help="Filter candidates, lazily reload raw columns, and run all 4 Stage-3 verification gates",
    )
    p_qv.add_argument("--work-dir", required=True, help="Working directory containing index/")
    p_qv.add_argument(
        "--staged-dir", default=None, help="Staged publisher directory, for shards without raw_vals"
    )
    p_qv.add_argument("--out", default=None, help="Output JSONL path for verified scanner_hits")
    p_qv.add_argument("--max-df", type=int, default=DEFAULT_MAX_DF)
    p_qv.add_argument("--title-sim-dedup", type=float, default=DEFAULT_TITLE_SIM_DEDUP)
    p_qv.add_argument("--no-db-enrich", action="store_true", help="Skip read-only Postgres metadata enrichment")
    p_qv.add_argument("--enrich-crossref", action="store_true", help="Enrich missing DOIs via Crossref API")
    p_qv.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    p_qv.add_argument(
        "--include-retired-rules",
        action="store_true",
        help="Re-enable retired 0-yield rules (curve_reuse, tail_dx_reuse, workbook_genealogy)",
    )
    p_qv.add_argument("--write-db", action="store_true", help="Write verified hits to Postgres scanner_hits")
    p_qv.add_argument("--dry-run", action="store_true", help="Validate DB write without inserting rows")
    p_qv.set_defaults(func=_cmd_query_and_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
