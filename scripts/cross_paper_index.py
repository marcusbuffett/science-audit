"""Stage-2 Cross-Paper Visual Indexer (USearch HNSW i8), D4 Query Engine, FP Gate & Pixel Verifier.

CLI subcommands:
  - ``build-index``: Build separate 512-D visual (``sscd_i8.usearch``) and
    216-D blot ``|DCT|`` (``blot_i8.usearch``) ANN indices from Stage-1 Parquet shards.
  - ``query-shards``: Query new Parquet shards (with optional 8x D4 + inverted
    asymmetric crop expansion) against an existing index and run the
    pre-download FP gate (hub-degree quarantine, preprint/erratum/same-DOI dedup,
    author overlap stratification).
  - ``verify-candidates``: Lazily load panel crops (local / GCS / optional PMC S3),
    run Stage-2 pixel verification (CLAHE multi-orientation SIFT + homography/affine
    RANSAC + high-pass ZNCC + 2x2 tile min + shifted-null, plus rank-ECC affine
    fallback for low-texture blots), emit ``worker.py``-compatible ``scanner_hits``
    payloads, and optionally render 3x4 triage contact sheets.
  - ``run-pipeline``: End-to-end build -> query -> filter -> verify -> contact sheets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2 as cv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_scanner.detectors import visual_forensics_v12 as v12
from batch_scanner.detectors import visual_forensics_v13 as v13
from batch_scanner.panel_index import (
    BLOT_DCT_DIM,
    EMBED_DIM,
    VisualEmbedder,
    active_fluorescence_channels,
    d4_views,
    is_dark_fluorescence_panel,
    normalize_doi,
    normalize_title,
    rank_normalize_gray,
    read_parquet_shards,
)

# ---------------------------------------------------------------------------
# Constants & thresholds
# ---------------------------------------------------------------------------

DEFAULT_TOP_K = 20
DEFAULT_MIN_COS_VISUAL = 0.62
DEFAULT_MIN_COS_BLOT = 0.72
DEFAULT_MAX_PAPER_DEGREE = 15
DEFAULT_TITLE_SIM_DEDUP = 0.88

# Stage-2 SIFT + ZNCC verification gates
SIFT_MIN_INLIERS = 14
SIFT_MIN_HULL_AREA = 500.0
SIFT_MIN_OVERLAP_PX = 900
SIFT_MIN_HP_ZNCC = 0.72
SIFT_MIN_TILE_ZNCC = 0.40
SIFT_MIN_NULL_MARGIN = 0.35

# Stage-2 Rank-ECC blot verification gates
BLOT_MIN_FLANK_HP = 0.68
BLOT_MIN_BAND_HP = 0.65
BLOT_MIN_MARGIN = 0.30

EXCLUDED_ARTICLE_TYPES = frozenset(
    {
        "correction",
        "erratum",
        "retraction",
        "retraction-notice",
        "corrigendum",
        "expression-of-concern",
        "editorial-note",
    }
)

_ORCID_RX = re.compile(r"\b(\d{4}-\d{4}-\d{4}-\d{3}[\dXx])\b")
_SURNAME_CLEAN_RX = re.compile(r"[^a-z]+")


# ---------------------------------------------------------------------------
# ANN Backend (USearch HNSW i8 with exact numpy cosine fallback)
# ---------------------------------------------------------------------------


def _try_import_usearch():
    try:
        from usearch.index import Index, MetricKind, ScalarKind

        return Index, MetricKind, ScalarKind
    except ImportError:
        return None


class AnnIndex:
    """Cosine ANN index over ``int8`` vectors using USearch HNSW or numpy fallback."""

    def __init__(
        self,
        ndim: int,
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
            self._np_unit: np.ndarray | None = None
            self._np_i8: np.ndarray | None = None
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
            raise ValueError(f"Expected vectors of dim {self.ndim}, got {v_arr.shape}")
        if k_arr.shape[0] != v_arr.shape[0]:
            raise ValueError(
                f"keys length ({k_arr.shape[0]}) != vecs rows ({v_arr.shape[0]})"
            )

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
        self, vecs: np.ndarray, k: int = DEFAULT_TOP_K
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch top-k cosine search.

        Returns ``(keys, similarities, counts)`` where:
        - ``keys`` has shape ``(N, actual_k)`` ``uint64``
        - ``similarities`` has shape ``(N, actual_k)`` ``float32`` in ``[-1, 1]``
        - ``counts`` has shape ``(N,)`` ``int64`` (valid entries per query row)
        """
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
                # USearch returns 1-D Matches when queried with shape (1, D).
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

        assert self._np_keys is not None and self._np_unit is not None
        q_unit = self._unit_rows(q_arr)
        scores = q_unit @ self._np_unit.T  # (n_q, n_idx)
        if actual_k < n_idx:
            part = np.argpartition(scores, n_idx - actual_k, axis=1)[:, -actual_k:]
            row_idx = np.arange(n_q)[:, None]
            part_scores = scores[row_idx, part]
            order = np.argsort(-part_scores, axis=1)
            top_idx = part[row_idx, order]
            top_sims = part_scores[row_idx, order].astype(np.float32)
        else:
            top_idx = np.argsort(-scores, axis=1)
            row_idx = np.arange(n_q)[:, None]
            top_sims = scores[row_idx, top_idx].astype(np.float32)
        top_keys = self._np_keys[top_idx].astype(np.uint64)
        counts = np.full((n_q,), actual_k, dtype=np.int64)
        return top_keys, np.clip(top_sims, -1.0, 1.0), counts

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._backend == "usearch":
            self._index.save(str(p))
            return p
        assert self._np_keys is not None and self._np_i8 is not None
        # Save as .npz (even if caller passed .usearch path, store directly via file handle)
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
            raise FileNotFoundError(f"Index file not found: {p}")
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
# Dual Index Builder & Loader (512-D visual + 216-D blot |DCT|)
# ---------------------------------------------------------------------------


def _is_blot_routed_meta(meta: dict[str, Any]) -> bool:
    """Return True for wide blot/gel strips routed exclusively to ``blot_i8.usearch``."""
    if str(meta.get("modality") or "") == "blot":
        return True
    w = int(meta.get("w") or 0)
    h = int(meta.get("h") or 0)
    if w > 0 and h > 0 and (max(w, h) / max(1, min(w, h))) >= 2.2:
        return True
    return False


def _table_vec_matrix(
    table,
    col_name: str,
    dim: int,
    *,
    exclude_blot_rows: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract non-null fixed-size int8 vector column as ``(row_indices, matrix)``."""
    col = table.column(col_name)
    skip_mask: list[bool] | None = None
    if exclude_blot_rows and all(c in table.column_names for c in ("modality", "w", "h")):
        mods = table.column("modality").to_pylist()
        ws = table.column("w").to_pylist()
        hs = table.column("h").to_pylist()
        skip_mask = [
            (str(m or "") == "blot")
            or (int(w or 0) > 0 and int(h or 0) > 0 and (max(int(w), int(h)) / max(1, min(int(w), int(h)))) >= 2.2)
            for m, w, h in zip(mods, ws, hs)
        ]
    rows: list[int] = []
    vecs: list[list[int]] = []
    for idx, val in enumerate(col.to_pylist()):
        if skip_mask is not None and skip_mask[idx]:
            continue
        if val is not None and len(val) == dim:
            rows.append(idx)
            vecs.append(val)
    if not rows:
        return np.empty((0,), dtype=np.uint64), np.empty((0, dim), dtype=np.int8)
    return np.asarray(rows, dtype=np.uint64), np.asarray(vecs, dtype=np.int8)


def _table_row_meta(table) -> list[dict[str, Any]]:
    """Convert non-vector metadata columns of an Arrow table to a list of dicts."""
    meta_cols = [c for c in table.column_names if c not in ("vec_i8", "blot_dct_i8")]
    col_data = {c: table.column(c).to_pylist() for c in meta_cols}
    n = table.num_rows
    return [{c: col_data[c][i] for c in meta_cols} for i in range(n)]


def build_index_from_shards(
    shards_uri_or_dir: str | Path | Sequence[str | Path],
    index_dir: str | Path,
    *,
    force_numpy: bool = False,
    connectivity: int = 16,
    expansion_add: int = 128,
) -> dict[str, Any]:
    """Build ``sscd_i8.usearch`` (512-D) and ``blot_i8.usearch`` (216-D) from Parquet shards."""
    import pyarrow.parquet as pq

    table = read_parquet_shards(shards_uri_or_dir)
    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = table.schema.metadata or {}
    embedder_version = (
        meta[b"embedder_version"].decode("utf-8")
        if b"embedder_version" in meta
        else (
            str(table.column("embedder_version")[0].as_py())
            if table.num_rows > 0
            else ""
        )
    )

    vis_keys, vis_vecs = _table_vec_matrix(table, "vec_i8", EMBED_DIM, exclude_blot_rows=True)
    blot_keys, blot_vecs = _table_vec_matrix(table, "blot_dct_i8", BLOT_DCT_DIM)

    vis_index = AnnIndex(
        EMBED_DIM,
        connectivity=connectivity,
        expansion_add=expansion_add,
        force_numpy=force_numpy,
    )
    if len(vis_keys):
        vis_index.add(vis_keys, vis_vecs)

    blot_index = AnnIndex(
        BLOT_DCT_DIM,
        connectivity=connectivity,
        expansion_add=expansion_add,
        force_numpy=force_numpy,
    )
    if len(blot_keys):
        blot_index.add(blot_keys, blot_vecs)

    vis_path = out_dir / "sscd_i8.usearch"
    blot_path = out_dir / "blot_i8.usearch"
    meta_path = out_dir / "metadata.parquet"

    if len(vis_index):
        vis_index.save(vis_path)
    if len(blot_index):
        blot_index.save(blot_path)

    # Save metadata without heavy vector blobs for fast memory-light lookup.
    meta_cols = [c for c in table.column_names if c not in ("vec_i8", "blot_dct_i8")]
    meta_table = table.select(meta_cols)
    pq.write_table(meta_table, str(meta_path), compression="zstd")

    manifest = {
        "embedder_version": embedder_version,
        "backend": vis_index.backend,
        "total_rows": int(table.num_rows),
        "visual_count": int(len(vis_index)),
        "blot_count": int(len(blot_index)),
        "visual_index_file": vis_path.name if len(vis_index) else None,
        "blot_index_file": blot_path.name if len(blot_index) else None,
        "metadata_file": meta_path.name,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class CrossPaperIndex:
    """Loaded dual ANN index (512-D visual + 216-D blot) with row metadata."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        mmap: bool = True,
        force_numpy: bool | None = None,
    ):
        import pyarrow.parquet as pq

        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Index manifest not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.embedder_version: str = str(self.manifest.get("embedder_version") or "")
        saved_backend = self.manifest.get("backend", "usearch")
        use_numpy = (saved_backend == "numpy") if force_numpy is None else bool(force_numpy)
        if saved_backend == "numpy":
            use_numpy = True

        meta_table = pq.read_table(str(self.index_dir / self.manifest["metadata_file"]))
        self.rows: list[dict[str, Any]] = _table_row_meta(meta_table)

        self.visual_index = AnnIndex(EMBED_DIM, force_numpy=use_numpy)
        if self.manifest.get("visual_index_file"):
            self.visual_index.load(
                self.index_dir / self.manifest["visual_index_file"], mmap=mmap
            )

        self.blot_index = AnnIndex(BLOT_DCT_DIM, force_numpy=use_numpy)
        if self.manifest.get("blot_index_file"):
            self.blot_index.load(
                self.index_dir / self.manifest["blot_index_file"], mmap=mmap
            )

    @property
    def backend(self) -> str:
        return self.visual_index.backend


# ---------------------------------------------------------------------------
# D4 Asymmetric Query Engine
# ---------------------------------------------------------------------------


def _canonical_pair_key(
    meta_a: dict[str, Any], meta_b: dict[str, Any]
) -> tuple[tuple[str, str, str, str], bool]:
    """Canonical unordered key ``(paper_lo, panel_lo, paper_hi, panel_hi)`` and swap flag."""
    ka = (str(meta_a["paper_id"]), str(meta_a["panel_id"]))
    kb = (str(meta_b["paper_id"]), str(meta_b["panel_id"]))
    if ka <= kb:
        return (ka[0], ka[1], kb[0], kb[1]), False
    return (kb[0], kb[1], ka[0], ka[1]), True


def _infer_track(meta_a: dict[str, Any], meta_b: dict[str, Any], source_track: str) -> str:
    if source_track == "blot":
        return "blot"
    if meta_a.get("channel") in ("R", "G", "B") or meta_b.get("channel") in ("R", "G", "B"):
        return "if_channel"
    return "visual"


def _make_candidate_pair(
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    *,
    score: float,
    track: str,
    d4_transform: str,
) -> dict[str, Any]:
    return {
        "paper_a": meta_a["paper_id"],
        "paper_b": meta_b["paper_id"],
        "panel_a": meta_a["panel_id"],
        "panel_b": meta_b["panel_id"],
        "score": round(float(score), 5),
        "track": track,
        "d4_transform": d4_transform,
        "meta_a": {
            "paper_id": meta_a.get("paper_id", ""),
            "panel_id": meta_a.get("panel_id", ""),
            "doi": meta_a.get("doi", ""),
            "year": int(meta_a.get("year") or 0),
            "journal": meta_a.get("journal", ""),
            "title_norm": meta_a.get("title_norm", ""),
            "authors_json": meta_a.get("authors_json", "[]"),
            "article_type": meta_a.get("article_type", "research-article"),
            "figure": meta_a.get("figure", ""),
            "box": [
                int(meta_a.get("x") or 0),
                int(meta_a.get("y") or 0),
                int(meta_a.get("w") or 0),
                int(meta_a.get("h") or 0),
            ],
            "modality": meta_a.get("modality", ""),
            "channel": meta_a.get("channel", "rgb"),
            "source_path": meta_a.get("source_path", ""),
        },
        "meta_b": {
            "paper_id": meta_b.get("paper_id", ""),
            "panel_id": meta_b.get("panel_id", ""),
            "doi": meta_b.get("doi", ""),
            "year": int(meta_b.get("year") or 0),
            "journal": meta_b.get("journal", ""),
            "title_norm": meta_b.get("title_norm", ""),
            "authors_json": meta_b.get("authors_json", "[]"),
            "article_type": meta_b.get("article_type", "research-article"),
            "figure": meta_b.get("figure", ""),
            "box": [
                int(meta_b.get("x") or 0),
                int(meta_b.get("y") or 0),
                int(meta_b.get("w") or 0),
                int(meta_b.get("h") or 0),
            ],
            "modality": meta_b.get("modality", ""),
            "channel": meta_b.get("channel", "rgb"),
            "source_path": meta_b.get("source_path", ""),
        },
    }


def _load_crop_for_row(
    row: dict[str, Any],
    *,
    image_root: Path | None = None,
    images_by_paper: dict[str, dict[str, np.ndarray]] | None = None,
) -> np.ndarray | None:
    """Resolve raw panel crop for D4 query expansion from memory or local disk."""
    paper_id = str(row.get("paper_id") or "")
    figure = str(row.get("figure") or "")
    img: np.ndarray | None = None
    if images_by_paper and paper_id in images_by_paper:
        img = images_by_paper[paper_id].get(figure)
    if img is None:
        src = str(row.get("source_path") or "")
        if src and Path(src).is_file():
            img = cv.imread(src, cv.IMREAD_COLOR)
    if img is None and image_root is not None:
        cand = image_root / paper_id / figure
        if cand.is_file():
            img = cv.imread(str(cand), cv.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    x = max(0, min(w, int(row.get("x") or 0)))
    y = max(0, min(h, int(row.get("y") or 0)))
    bw = max(0, min(w - x, int(row.get("w") or w)))
    bh = max(0, min(h - y, int(row.get("h") or h)))
    if bw < 8 or bh < 8:
        return None
    crop = img[y : y + bh, x : x + bw]
    ch = str(row.get("channel") or "rgb")
    if ch in ("R", "G", "B"):
        for ch_name, ch_bgr in active_fluorescence_channels(crop):
            if ch_name == ch:
                return ch_bgr
    return crop


def query_index_with_shards(
    index: CrossPaperIndex,
    query_shards_uri_or_dir: str | Path | Sequence[str | Path],
    *,
    top_k: int = DEFAULT_TOP_K,
    min_cos_visual: float = DEFAULT_MIN_COS_VISUAL,
    min_cos_blot: float = DEFAULT_MIN_COS_BLOT,
    d4_expand: bool = False,
    include_inverted: bool = False,
    embedder: VisualEmbedder | None = None,
    image_root: str | Path | None = None,
    images_by_paper: dict[str, dict[str, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """Query ``query_shards`` against ``index`` (512-D visual + 216-D blot tracks).

    When ``d4_expand=True``, raw crops resolved from ``images_by_paper``,
    ``source_path``, or ``image_root`` are expanded into all 8x D4 views
    (+ optional polarity-inverted views), embedded with ``embedder``, queried
    against the 1x canonical index, and deduplicated by best cosine score while
    recording the winning ``d4_transform``.
    """
    q_table = read_parquet_shards(
        query_shards_uri_or_dir,
        expected_embedder_version=index.embedder_version or None,
    )
    q_rows = _table_row_meta(q_table)
    if not q_rows:
        return []

    best_by_pair: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def _record(q_meta: dict[str, Any], idx_meta: dict[str, Any], score: float, track: str, d4_name: str) -> None:
        if q_meta["paper_id"] == idx_meta["paper_id"]:
            return
        pair_key, swapped = _canonical_pair_key(q_meta, idx_meta)
        a_meta, b_meta = (idx_meta, q_meta) if swapped else (q_meta, idx_meta)
        final_track = _infer_track(a_meta, b_meta, track)
        existing = best_by_pair.get(pair_key)
        if existing is None or score > existing["score"]:
            best_by_pair[pair_key] = _make_candidate_pair(
                a_meta,
                b_meta,
                score=score,
                track=final_track,
                d4_transform=d4_name,
            )

    # 1. Visual 512-D track
    if len(index.visual_index) > 0:
        if d4_expand:
            emb = embedder or VisualEmbedder()
            if index.embedder_version and emb.embedder_version != index.embedder_version:
                raise ValueError(
                    f"D4 query embedder {emb.embedder_version!r} does not match index "
                    f"embedder {index.embedder_version!r}"
                )
            root_path = Path(image_root) if image_root is not None else None
            stored_rows, stored_vecs = _table_vec_matrix(
                q_table, "vec_i8", EMBED_DIM, exclude_blot_rows=True
            )
            stored_map = {int(r): v for r, v in zip(stored_rows, stored_vecs)}

            batch_vecs: list[np.ndarray] = []
            batch_origins: list[tuple[int, str]] = []
            crops_to_embed: list[np.ndarray] = []
            crop_origins: list[tuple[int, str]] = []

            for qi, q_meta in enumerate(q_rows):
                if _is_blot_routed_meta(q_meta):
                    continue
                crop = _load_crop_for_row(
                    q_meta, image_root=root_path, images_by_paper=images_by_paper
                )
                if crop is not None:
                    for view_name, view_img in d4_views(
                        crop, include_inverted=include_inverted
                    ):
                        crops_to_embed.append(view_img)
                        crop_origins.append((qi, view_name))
                elif qi in stored_map:
                    batch_vecs.append(stored_map[qi])
                    batch_origins.append((qi, "rot0"))

            if crops_to_embed:
                emb_vecs = emb.embed_batch(crops_to_embed)
                for vec, orig in zip(emb_vecs, crop_origins):
                    batch_vecs.append(vec)
                    batch_origins.append(orig)

            if batch_vecs:
                q_mat = np.stack(batch_vecs, axis=0)
                keys, sims, counts = index.visual_index.search(q_mat, top_k)
                for bi, (qi, d4_name) in enumerate(batch_origins):
                    q_meta = q_rows[qi]
                    for rank in range(int(counts[bi])):
                        sim = float(sims[bi, rank])
                        if sim < min_cos_visual:
                            break
                        idx_row = int(keys[bi, rank])
                        if 0 <= idx_row < len(index.rows):
                            _record(q_meta, index.rows[idx_row], sim, "visual", d4_name)
        else:
            q_row_ids, q_vecs = _table_vec_matrix(
                q_table, "vec_i8", EMBED_DIM, exclude_blot_rows=True
            )
            if len(q_row_ids):
                keys, sims, counts = index.visual_index.search(q_vecs, top_k)
                for bi, qi in enumerate(q_row_ids):
                    q_meta = q_rows[int(qi)]
                    for rank in range(int(counts[bi])):
                        sim = float(sims[bi, rank])
                        if sim < min_cos_visual:
                            break
                        idx_row = int(keys[bi, rank])
                        if 0 <= idx_row < len(index.rows):
                            _record(q_meta, index.rows[idx_row], sim, "visual", "rot0")

    # 2. Blot / Gel 216-D |DCT| track (inherently invariant to 0/hflip/vflip/180 + gamma)
    if len(index.blot_index) > 0:
        b_row_ids, b_vecs = _table_vec_matrix(q_table, "blot_dct_i8", BLOT_DCT_DIM)
        if len(b_row_ids):
            keys, sims, counts = index.blot_index.search(b_vecs, top_k)
            for bi, qi in enumerate(b_row_ids):
                q_meta = q_rows[int(qi)]
                for rank in range(int(counts[bi])):
                    sim = float(sims[bi, rank])
                    if sim < min_cos_blot:
                        break
                    idx_row = int(keys[bi, rank])
                    if 0 <= idx_row < len(index.rows):
                        _record(q_meta, index.rows[idx_row], sim, "blot", "dct_refl_inv")

    results = sorted(best_by_pair.values(), key=lambda c: -float(c["score"]))
    return results


# ---------------------------------------------------------------------------
# Pre-Download Cross-Paper FP Gate (Dedup + Hub Quarantine + Author Stratification)
# ---------------------------------------------------------------------------


def _ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _extract_author_identities(authors_json: Any) -> tuple[set[str], set[str]]:
    """Parse ``authors_json`` into ``(surnames, orcids)`` normalized sets."""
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
            orcid = str(entry.get("orcid") or "").strip()
            if orcid:
                m = _ORCID_RX.search(orcid)
                if m:
                    orcids.add(m.group(1).upper())
            sn = str(entry.get("surname") or entry.get("last") or entry.get("family") or "").strip()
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
                # "Smith, Jane" -> surname before comma
                _add_surname(text.split(",", 1)[0])
            else:
                tokens = [t for t in text.split() if t]
                if len(tokens) >= 2:
                    # "Smith J" / "Smith JA" (short uppercase initials at end) vs "Jane Smith"
                    last_tok = tokens[-1].rstrip(".")
                    if len(last_tok) <= 2 and last_tok.isupper():
                        _add_surname(tokens[0])
                    else:
                        _add_surname(tokens[-1])
                elif tokens:
                    _add_surname(tokens[0])

    return surnames, orcids


def classify_author_overlap(
    authors_a: Any, authors_b: Any
) -> dict[str, Any]:
    """Stratify author overlap into ``unrelated_authors``, ``shared_author``, or ``unknown_authors``."""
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
    """Normalized title similarity combining SequenceMatcher and token Jaccard."""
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


def filter_cross_paper_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    max_paper_degree: int = DEFAULT_MAX_PAPER_DEGREE,
    title_sim_threshold: float = DEFAULT_TITLE_SIM_DEDUP,
) -> dict[str, Any]:
    """Run the Pre-Download Cross-Paper FP Gate.

    1. **Same-Paper / Preprint / Erratum / Graphical Abstract Dedup:**
       Reject identical ``paper_id``, identical normalized ``doi``,
       normalized title similarity ``>= title_sim_threshold`` (0.88),
       correction/erratum/retraction ``article_type``, and graphical abstracts.
    2. **Hub-Degree Quarantine (``degree > max_paper_degree``):**
       Any panel matching ``> max_paper_degree`` distinct papers is quarantined
       into ``hub_clusters`` instead of exploding into O(d^2) pair candidates.
    3. **Author Stratification:**
       Tags every surviving pair as ``unrelated_authors`` (Priority 1),
       ``shared_author`` (Priority 2), or ``unknown_authors`` (Priority 3).
    """
    rejected_counts: dict[str, int] = {
        "same_paper": 0,
        "same_doi": 0,
        "correction_or_retraction": 0,
        "reprint_or_abstract": 0,
        "duplicate_title_preprint": 0,
        "hub_quarantined": 0,
    }

    stage1: list[dict[str, Any]] = []
    for cand in candidates:
        ma = cand.get("meta_a") or {}
        mb = cand.get("meta_b") or {}
        paper_a = str(cand.get("paper_a") or ma.get("paper_id") or "")
        paper_b = str(cand.get("paper_b") or mb.get("paper_id") or "")
        if not paper_a or not paper_b or paper_a == paper_b:
            rejected_counts["same_paper"] += 1
            continue

        doi_a = normalize_doi(ma.get("doi"))
        doi_b = normalize_doi(mb.get("doi"))
        if doi_a and doi_b and doi_a == doi_b:
            rejected_counts["same_doi"] += 1
            continue

        type_a = str(ma.get("article_type") or "").strip().lower()
        type_b = str(mb.get("article_type") or "").strip().lower()
        if type_a in EXCLUDED_ARTICLE_TYPES or type_b in EXCLUDED_ARTICLE_TYPES:
            rejected_counts["correction_or_retraction"] += 1
            continue

        if v12.is_reprint_or_abstract_figure(
            str(ma.get("figure") or ""), str(ma.get("caption") or "")
        ) or v12.is_reprint_or_abstract_figure(
            str(mb.get("figure") or ""), str(mb.get("caption") or "")
        ):
            rejected_counts["reprint_or_abstract"] += 1
            continue

        tsim = title_similarity(
            str(ma.get("title_norm") or ma.get("title") or ""),
            str(mb.get("title_norm") or mb.get("title") or ""),
        )
        if tsim >= title_sim_threshold:
            rejected_counts["duplicate_title_preprint"] += 1
            continue

        stage1.append(cand)

    # Hub-degree calculation: distinct OTHER papers matched by each panel_id.
    panel_neighbors: dict[str, set[str]] = defaultdict(set)
    panel_to_paper: dict[str, str] = {}
    panel_to_fig: dict[str, str] = {}
    for cand in stage1:
        pa_id = str(cand["panel_a"])
        pb_id = str(cand["panel_b"])
        paper_a = str(cand["paper_a"])
        paper_b = str(cand["paper_b"])
        panel_neighbors[pa_id].add(paper_b)
        panel_neighbors[pb_id].add(paper_a)
        panel_to_paper[pa_id] = paper_a
        panel_to_paper[pb_id] = paper_b
        panel_to_fig[pa_id] = str((cand.get("meta_a") or {}).get("figure") or "")
        panel_to_fig[pb_id] = str((cand.get("meta_b") or {}).get("figure") or "")

    hub_panels = {
        pid
        for pid, matched_papers in panel_neighbors.items()
        if len(matched_papers) > max_paper_degree
    }

    survivors: list[dict[str, Any]] = []
    hub_adj: dict[str, set[str]] = defaultdict(set)
    for cand in stage1:
        pa_id = str(cand["panel_a"])
        pb_id = str(cand["panel_b"])
        if pa_id in hub_panels or pb_id in hub_panels:
            rejected_counts["hub_quarantined"] += 1
            hub_adj[pa_id].add(pb_id)
            hub_adj[pb_id].add(pa_id)
            continue

        ma = cand.get("meta_a") or {}
        mb = cand.get("meta_b") or {}
        auth_info = classify_author_overlap(
            ma.get("authors_json"), mb.get("authors_json")
        )
        enriched = dict(cand)
        enriched.update(auth_info)
        survivors.append(enriched)

    # Group quarantined hub panels into connected components for reporting.
    visited: set[str] = set()
    hub_clusters: list[dict[str, Any]] = []
    for node in sorted(hub_adj):
        if node in visited:
            continue
        stack = [node]
        comp_panels: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_panels.append(cur)
            for nxt in hub_adj[cur]:
                if nxt not in visited:
                    stack.append(nxt)
        comp_papers = sorted({panel_to_paper[p] for p in comp_panels if p in panel_to_paper})
        max_deg = max((len(panel_neighbors[p]) for p in comp_panels), default=0)
        sample_figs = sorted(
            {f"{panel_to_paper[p]}:{panel_to_fig[p]}" for p in comp_panels[:5]}
        )
        hub_clusters.append(
            {
                "cluster_id": hashlib.sha256("|".join(sorted(comp_panels)).encode()).hexdigest()[:12],
                "panel_count": len(comp_panels),
                "paper_count": len(comp_papers),
                "max_paper_degree": int(max_deg),
                "paper_ids": comp_papers,
                "panel_ids": sorted(comp_panels),
                "sample_figures": sample_figs,
            }
        )

    survivors.sort(key=lambda c: (int(c.get("priority", 3)), -float(c.get("score", 0.0))))
    return {
        "candidates": survivors,
        "hub_clusters": hub_clusters,
        "rejected_counts": rejected_counts,
    }


# ---------------------------------------------------------------------------
# Stage-2 Lazy Pixel Verification (CLAHE SIFT + Rank-ECC Blot Fallback)
# ---------------------------------------------------------------------------


def _prep_verification_luminance(crop: np.ndarray) -> np.ndarray:
    """Prepare channel-swap-robust luminance uint8 plane for SIFT & ZNCC."""
    if crop.ndim == 2:
        return crop.astype(np.uint8, copy=False)
    if is_dark_fluorescence_panel(crop):
        # Max across BGR channels preserves pure GFP (green) == pure RFP (red).
        return crop.max(axis=2).astype(np.uint8, copy=False)
    return v12._lightness(crop)


def _clahe_u8(gray: np.ndarray) -> np.ndarray:
    low, high = np.percentile(gray, (0.5, 99.5))
    if high > low + 1e-3:
        stretched = np.clip(
            (gray.astype(np.float32) - float(low)) * (255.0 / float(high - low)),
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        stretched = gray.astype(np.uint8, copy=True)
    return cv.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(stretched)


def _verify_sift_multiori(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    min_inliers: int = SIFT_MIN_INLIERS,
    min_hull_area: float = SIFT_MIN_HULL_AREA,
    min_overlap_px: int = SIFT_MIN_OVERLAP_PX,
    min_hp_zncc: float = SIFT_MIN_HP_ZNCC,
    min_tile_zncc: float = SIFT_MIN_TILE_ZNCC,
    min_null_margin: float = SIFT_MIN_NULL_MARGIN,
) -> dict[str, Any] | None:
    """CLAHE multi-orientation SIFT (orig/hflip x normal/inverted) + RANSAC + ZNCC controls."""
    lum_a = _prep_verification_luminance(crop_a)
    lum_b = _prep_verification_luminance(crop_b)

    ha, wa = lum_a.shape[:2]
    hb, wb = lum_b.shape[:2]
    if min(ha, wa, hb, wb) < 28:
        return None

    mask_a = v12._annotation_mask(crop_a)
    mask_b_orig = v12._annotation_mask(crop_b)

    clahe_a = _clahe_u8(lum_a)
    sift = cv.SIFT_create(nfeatures=1200, contrastThreshold=0.025)
    kp_a, desc_a = sift.detectAndCompute(clahe_a, mask_a)
    if desc_a is None or len(kp_a) < min_inliers:
        return None

    hp_a = v12._highpass(clahe_a, sigma=2.5)
    matcher = cv.BFMatcher(cv.NORM_L2)

    orientations = [
        ("normal", False, False, lum_b, mask_b_orig),
        ("hflip", True, False, np.ascontiguousarray(lum_b[:, ::-1]), np.ascontiguousarray(mask_b_orig[:, ::-1])),
        ("inverted", False, True, np.ascontiguousarray(255 - lum_b), mask_b_orig),
        (
            "hflip_inverted",
            True,
            True,
            np.ascontiguousarray((255 - lum_b)[:, ::-1]),
            np.ascontiguousarray(mask_b_orig[:, ::-1]),
        ),
    ]

    best: dict[str, Any] | None = None
    for ori_name, is_mirror, is_inv, lum_b_ori, mask_b_ori in orientations:
        clahe_b = _clahe_u8(lum_b_ori)
        kp_b, desc_b = sift.detectAndCompute(clahe_b, mask_b_ori)
        if desc_b is None or len(kp_b) < min_inliers:
            continue

        raw_pairs = matcher.knnMatch(desc_b, desc_a, k=2)
        good = [m[0] for m in raw_pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < min_inliers:
            continue

        src = np.float32([kp_b[m.queryIdx].pt for m in good])
        dst = np.float32([kp_a[m.trainIdx].pt for m in good])

        # Try Homography first, then Affine2D fallback.
        models: list[tuple[str, np.ndarray, np.ndarray]] = []
        H, mask_h = cv.findHomography(src, dst, cv.RANSAC, 3.0)
        if H is not None and mask_h is not None and int(mask_h.sum()) >= min_inliers:
            models.append(("homography", H.astype(np.float64), mask_h.ravel() > 0))

        A, mask_a_est = cv.estimateAffine2D(src, dst, method=cv.RANSAC, ransacReprojThreshold=3.0)
        if A is not None and mask_a_est is not None and int(mask_a_est.sum()) >= min_inliers:
            A3 = np.vstack([A.astype(np.float64), [0.0, 0.0, 1.0]])
            models.append(("affine", A3, mask_a_est.ravel() > 0))

        for model_name, mat, inlier_mask in models:
            inliers = int(inlier_mask.sum())
            if inliers < min_inliers:
                continue
            s_max, s_min, det = v12._homography_linear_sv(mat)
            if det <= 0.05 or s_min < 0.25 or s_max > 4.0 or (s_max / max(s_min, 1e-6)) > 2.5:
                continue
            if (
                v12._inlier_hull_area(src[inlier_mask]) < min_hull_area
                or v12._inlier_hull_area(dst[inlier_mask]) < min_hull_area
            ):
                continue

            warped_b = cv.warpPerspective(clahe_b, mat, (wa, ha), flags=cv.INTER_LINEAR)
            warped_mask_b = cv.warpPerspective(
                mask_b_ori, mat, (wa, ha), flags=cv.INTER_NEAREST
            )
            valid = cv.bitwise_and(mask_a, warped_mask_b)
            # Trim 2px around warped boundary to avoid interpolation seam artifacts.
            valid = cv.erode(valid, np.ones((5, 5), np.uint8))
            overlap_px = int(cv.countNonZero(valid))
            if overlap_px < min_overlap_px:
                continue

            hp_b = v12._highpass(warped_b, sigma=2.5)
            hp_zncc = v12._zncc(hp_a, hp_b, valid, min_pixels=min_overlap_px)
            if hp_zncc < min_hp_zncc:
                continue

            tile_min = v12._tile_hp_zncc_min(hp_a, hp_b, valid, min_pixels=100)
            if tile_min is not None and tile_min < min_tile_zncc:
                continue

            shift_k = max(9, min(17, min(ha, wa) // 6))
            null_zncc = v12._shifted_null_max(hp_a, hp_b, valid, shifts=(-shift_k, shift_k))
            margin = float(hp_zncc - null_zncc)
            if margin < min_null_margin:
                continue

            score = float(min(0.999, 0.5 * hp_zncc + 0.5 * min(1.0, margin + 0.35)))
            cand_res = {
                "verified": True,
                "method": "sift_ransac",
                "model": model_name,
                "transform": ori_name,
                "mirror": is_mirror,
                "polarity_inverted": is_inv,
                "inliers": inliers,
                "overlap_px": overlap_px,
                "hp_zncc": round(float(hp_zncc), 4),
                "tile_min_zncc": round(float(tile_min), 4) if tile_min is not None else None,
                "null_zncc": round(float(null_zncc), 4),
                "margin": round(margin, 4),
                "score": round(score, 4),
                "matrix": mat.tolist(),
            }
            if best is None or cand_res["hp_zncc"] > best["hp_zncc"]:
                best = cand_res
    return best


def _verify_blot_rank_ecc(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    min_flank_hp: float = BLOT_MIN_FLANK_HP,
    min_band_hp: float = BLOT_MIN_BAND_HP,
    min_margin: float = BLOT_MIN_MARGIN,
) -> dict[str, Any] | None:
    """Rank-ECC affine verifier for low-texture Western blots and gel strips."""
    ga = cv.cvtColor(crop_a, cv.COLOR_BGR2GRAY) if crop_a.ndim == 3 else crop_a
    gb = cv.cvtColor(crop_b, cv.COLOR_BGR2GRAY) if crop_b.ndim == 3 else crop_b
    ha, wa = ga.shape[:2]
    hb, wb = gb.shape[:2]
    if min(ha, wa, hb, wb) < 18:
        return None

    # Normalize working resolution (cap width at 280 px for fast ECC convergence).
    scale = min(1.0, 280.0 / float(max(wa, 1)))
    tw = max(48, int(round(wa * scale)))
    th = max(24, int(round(ha * scale)))
    ga_r = cv.resize(ga, (tw, th), interpolation=cv.INTER_AREA)
    gb_r = cv.resize(gb, (tw, th), interpolation=cv.INTER_AREA)

    # Rank-normalize to [0, 255] float32 (gamma & contrast invariant).
    ra = (rank_normalize_gray(ga_r) + 0.5) * 255.0
    rb_base = (rank_normalize_gray(gb_r) + 0.5) * 255.0

    # Interior mask trimming borders.
    border_y = max(2, int(round(0.06 * th)))
    border_x = max(3, int(round(0.04 * tw)))
    interior = np.zeros((th, tw), dtype=np.uint8)
    interior[border_y : th - border_y, border_x : tw - border_x] = 255
    if cv.countNonZero(interior) < 200:
        return None

    hp_a = v12._highpass(ra, sigma=2.0)
    # Darkest 35% of rank-normalized strip = protein bands; brightest 65% = flanking gel/film.
    band_region = ((ra <= 0.35 * 255.0).astype(np.uint8) * 255) & interior
    flank_region = ((ra > 0.35 * 255.0).astype(np.uint8) * 255) & interior

    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 120, 1e-4)
    orientations = [
        ("normal", False, False, rb_base),
        ("hflip", True, False, np.ascontiguousarray(rb_base[:, ::-1])),
        ("vflip", True, False, np.ascontiguousarray(rb_base[::-1, :])),
        ("rot180", False, False, np.ascontiguousarray(rb_base[::-1, ::-1])),
        ("inverted", False, True, np.ascontiguousarray(255.0 - rb_base)),
        ("hflip_inverted", True, True, np.ascontiguousarray((255.0 - rb_base)[:, ::-1])),
    ]

    best: dict[str, Any] | None = None
    for ori_name, is_mirror, is_inv, rb_ori in orientations:
        warp = np.eye(2, 3, dtype=np.float32)
        converged = False
        try:
            _, warp = cv.findTransformECC(
                ra, rb_ori, warp, cv.MOTION_AFFINE, criteria, inputMask=interior, gaussFiltSize=3
            )
            converged = True
        except cv.error:
            try:
                warp = np.eye(2, 3, dtype=np.float32)
                _, warp = cv.findTransformECC(
                    ra, rb_ori, warp, cv.MOTION_TRANSLATION, criteria, inputMask=interior, gaussFiltSize=3
                )
                converged = True
            except cv.error:
                warp = np.eye(2, 3, dtype=np.float32)

        # Reject degenerate affine warps.
        s_max, s_min, det = v12._homography_linear_sv(warp)
        if det <= 0.25 or s_min < 0.55 or s_max > 1.85:
            warp = np.eye(2, 3, dtype=np.float32)

        warped_b = cv.warpAffine(
            rb_ori,
            warp,
            (tw, th),
            flags=cv.INTER_LINEAR + cv.WARP_INVERSE_MAP,
        )
        warped_int = cv.warpAffine(
            interior,
            warp,
            (tw, th),
            flags=cv.INTER_NEAREST + cv.WARP_INVERSE_MAP,
        )
        valid = cv.bitwise_and(interior, warped_int)
        if cv.countNonZero(valid) < 200:
            continue

        hp_b = v12._highpass(warped_b, sigma=2.0)
        valid_band = cv.bitwise_and(band_region, valid)
        valid_flank = cv.bitwise_and(flank_region, valid)

        band_hp = v12._zncc(hp_a, hp_b, valid_band, min_pixels=80, min_std=1.0)
        flank_hp = v12._zncc(hp_a, hp_b, valid_flank, min_pixels=120, min_std=1.0)
        overall_hp = v12._zncc(hp_a, hp_b, valid, min_pixels=200, min_std=1.0)
        if flank_hp < min_flank_hp or band_hp < min_band_hp:
            continue

        # Shifted-offset null control across horizontal & vertical shifts.
        hx = max(7, min(15, tw // 8))
        hy = max(5, min(11, th // 4))
        null_vals = []
        for axis, shift in ((1, -hx), (1, hx), (0, -hy), (0, hy)):
            m = valid & np.roll(valid, shift, axis=axis)
            c = v12._zncc(hp_a, np.roll(hp_b, shift, axis=axis), m, min_pixels=150, min_std=1.0)
            if c > -0.99:
                null_vals.append(abs(c))
        null_zncc = max(null_vals) if null_vals else 0.0
        combined_hp = 0.5 * (band_hp + flank_hp)
        margin = float(min(overall_hp, combined_hp) - null_zncc)
        if margin < min_margin:
            continue

        mat3 = np.vstack([warp.astype(np.float64), [0.0, 0.0, 1.0]])
        score = float(min(0.999, 0.5 * combined_hp + 0.5 * min(1.0, margin + 0.35)))
        cand_res = {
            "verified": True,
            "method": "rank_ecc_blot",
            "model": "affine_ecc" if converged else "identity",
            "transform": ori_name,
            "mirror": is_mirror,
            "polarity_inverted": is_inv,
            "band_hp": round(float(band_hp), 4),
            "flank_hp": round(float(flank_hp), 4),
            "hp_zncc": round(float(overall_hp), 4),
            "null_zncc": round(float(null_zncc), 4),
            "margin": round(margin, 4),
            "overlap_px": int(cv.countNonZero(valid)),
            "score": round(score, 4),
            "matrix": mat3.tolist(),
        }
        if best is None or cand_res["score"] > best["score"]:
            best = cand_res
    return best


def verify_pair_pixels(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    modality_hint: str | None = None,
    track: str | None = None,
) -> dict[str, Any] | None:
    """Stage-2 exact pixel verifier for a candidate cross-paper panel pair.

    Runs CLAHE multi-orientation SIFT + homography/affine RANSAC + high-pass
    ZNCC + 2x2 tile min + shifted-offset null control first, and falls back to
    rank-ECC affine alignment for low-texture Western blot / gel strips.
    """
    if crop_a is None or crop_b is None or crop_a.size == 0 or crop_b.size == 0:
        return None

    # Reject single text glyphs / flat bimodal B&W vector icons (e.g. rotated 'p' vs 'd')
    for crop in (crop_a, crop_b):
        gray = _prep_verification_luminance(crop)
        full_mask = np.full(gray.shape, 255, dtype=np.uint8)
        if v12._is_bimodal_bw_hatching(gray, full_mask):
            return None
        if v13._non_dark_flat_fill_fraction(gray, min_non_dark=100) >= 0.75:
            return None

    ha, wa = crop_a.shape[:2]
    hb, wb = crop_b.shape[:2]
    aspect_a = float(wa) / float(max(ha, 1))
    aspect_b = float(wb) / float(max(hb, 1))
    is_blot_like = (
        modality_hint == "blot"
        or track == "blot"
        or (aspect_a >= 1.8 and aspect_b >= 1.8)
    )

    if modality_hint == "blot" or track == "blot":
        res = _verify_blot_rank_ecc(crop_a, crop_b)
        if res is not None:
            return res
        return _verify_sift_multiori(crop_a, crop_b)

    res = _verify_sift_multiori(crop_a, crop_b)
    if res is not None:
        return res
    if is_blot_like:
        return _verify_blot_rank_ecc(crop_a, crop_b)
    return None


# ---------------------------------------------------------------------------
# Lazy Figure Fetcher, Scanner Hit Builder & 3x4 Contact Sheet Renderer
# ---------------------------------------------------------------------------


class LazyFigureFetcher:
    """Lazy on-demand figure/crop loader for Stage-2 verification (local / GCS / PMC S3)."""

    def __init__(
        self,
        *,
        image_root: str | Path | None = None,
        images_by_paper: dict[str, dict[str, np.ndarray]] | None = None,
        allow_network: bool = False,
        cache_dir: str | Path | None = None,
    ):
        self.image_root = Path(image_root) if image_root is not None else None
        self.images_by_paper = images_by_paper or {}
        self.allow_network = bool(allow_network)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._mem_cache: dict[str, np.ndarray] = {}
        self._gcs_client = None

    def _load_uri(self, uri: str) -> np.ndarray | None:
        if uri in self._mem_cache:
            return self._mem_cache[uri]
        img: np.ndarray | None = None
        if uri.startswith("gs://"):
            if self._gcs_client is None:
                from google.cloud import storage

                self._gcs_client = storage.Client()
            bucket_name, _, blob_path = uri[5:].partition("/")
            data = self._gcs_client.bucket(bucket_name).blob(blob_path).download_as_bytes()
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv.imdecode(arr, cv.IMREAD_COLOR)
        elif Path(uri).is_file():
            img = cv.imread(uri, cv.IMREAD_COLOR)
            if img is None:
                with Image.open(uri) as pil_im:
                    img = cv.cvtColor(np.asarray(pil_im.convert("RGB")), cv.COLOR_RGB2BGR)
        if img is not None:
            if len(self._mem_cache) > 64:
                self._mem_cache.clear()
            self._mem_cache[uri] = img
        return img

    def fetch_figure(self, meta: dict[str, Any]) -> np.ndarray | None:
        paper_id = str(meta.get("paper_id") or "")
        figure = str(meta.get("figure") or "")
        if paper_id in self.images_by_paper and figure in self.images_by_paper[paper_id]:
            return self.images_by_paper[paper_id][figure]

        src = str(meta.get("source_path") or "")
        if src:
            img = self._load_uri(src)
            if img is not None:
                return img

        if self.image_root is not None and paper_id and figure:
            local_p = self.image_root / paper_id / figure
            if local_p.is_file():
                return self._load_uri(str(local_p))

        if self.allow_network and paper_id.startswith("PMC") and figure:
            try:
                import requests
                from urllib.parse import quote
                from defusedxml import ElementTree as ET
                from batch_scanner.fetch import S3

                r = requests.get(
                    S3, params={"list-type": 2, "prefix": f"{paper_id}."}, timeout=15
                )
                r.raise_for_status()
                keys = [
                    el.text
                    for el in ET.fromstring(r.content).findall("{*}Contents/{*}Key")
                    if el.text
                ]
                match = next((k for k in keys if k.endswith("/" + figure) or Path(k).name == figure), None)
                if match:
                    img_r = requests.get(S3 + quote(match), timeout=20)
                    img_r.raise_for_status()
                    arr = np.frombuffer(img_r.content, dtype=np.uint8)
                    img = cv.imdecode(arr, cv.IMREAD_COLOR)
                    if img is not None:
                        if self.cache_dir is not None:
                            dest = self.cache_dir / paper_id / figure
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(img_r.content)
                        return img
            except Exception:
                return None
        return None

    def fetch_crop(self, meta: dict[str, Any]) -> np.ndarray | None:
        img = self.fetch_figure(meta)
        if img is None:
            return None
        box = meta.get("box")
        if not box or len(box) != 4:
            return img
        h, w = img.shape[:2]
        x, y, bw, bh = (int(round(v)) for v in box)
        x1 = max(0, min(w, x))
        y1 = max(0, min(h, y))
        x2 = max(x1, min(w, x + bw))
        y2 = max(y1, min(h, y + bh))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        return img[y1:y2, x1:x2]


def build_scanner_hit(
    candidate: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    """Emit a ``worker.py``-compatible ``scanner_hits`` payload for a verified pair."""
    track = str(candidate.get("track") or "visual")
    ma = candidate.get("meta_a") or {}
    mb = candidate.get("meta_b") or {}

    if verification.get("method") == "rank_ecc_blot" or track == "blot":
        rule = "blot_reuse"
    elif (
        track == "if_channel"
        or ma.get("channel") in ("R", "G", "B")
        or mb.get("channel") in ("R", "G", "B")
    ):
        rule = "if_channel_reuse"
    else:
        rule = "panel_reuse"

    scanner = f"cross_corpus/{rule}"
    paper_a = str(candidate.get("paper_a") or ma.get("paper_id") or "")
    paper_b = str(candidate.get("paper_b") or mb.get("paper_id") or "")
    fig_a = str(ma.get("figure") or "")
    fig_b = str(mb.get("figure") or "")
    auth_rel = str(candidate.get("author_relation") or "unknown_authors")
    hp = verification.get("hp_zncc")
    margin = verification.get("margin")
    xform = verification.get("transform") or candidate.get("d4_transform") or "normal"

    evidence = {
        "paper_a": paper_a,
        "paper_b": paper_b,
        "panel_a": candidate.get("panel_a"),
        "panel_b": candidate.get("panel_b"),
        "figure": fig_a,
        "figure_a": fig_a,
        "figure_b": fig_b,
        "box_a": ma.get("box"),
        "box_b": mb.get("box"),
        "channel_a": ma.get("channel", "rgb"),
        "channel_b": mb.get("channel", "rgb"),
        "modality_a": ma.get("modality", ""),
        "modality_b": mb.get("modality", ""),
        "doi_a": ma.get("doi", ""),
        "doi_b": mb.get("doi", ""),
        "journal_a": ma.get("journal", ""),
        "journal_b": mb.get("journal", ""),
        "year_a": ma.get("year", 0),
        "year_b": mb.get("year", 0),
        "ann_score": candidate.get("score"),
        "d4_transform": candidate.get("d4_transform"),
        "track": track,
        "author_relation": auth_rel,
        "priority": candidate.get("priority", 3),
        "shared_surnames": candidate.get("shared_surnames", []),
        "shared_orcids": candidate.get("shared_orcids", []),
        "verification": verification,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            [scanner, paper_a, paper_b, candidate.get("panel_a"), candidate.get("panel_b")],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    evidence["fingerprint"] = fingerprint

    summary = (
        f"Cross-paper {rule.replace('_', ' ')}: {paper_a} ({fig_a}) <-> "
        f"{paper_b} ({fig_b}) [{auth_rel}, {xform}, hp_zncc={hp}, margin={margin}]"
    )
    return {
        "paper_id": paper_a,
        "rule": rule,
        "module": "cross_corpus",
        "scanner_name": scanner,
        "score": round(float(verification.get("score", candidate.get("score", 0.9))), 4),
        "status": "new",
        "summary": summary,
        "evidence_json": evidence,
    }


def _fit_tile(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Letterbox-resize an image into ``(th, tw, 3)`` dark canvas."""
    if img.ndim == 2:
        bgr = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    else:
        bgr = img
    h, w = bgr.shape[:2]
    scale = min(float(tw) / max(w, 1), float(th) / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv.resize(bgr, (nw, nh), interpolation=cv.INTER_AREA)
    canvas = np.full((th, tw, 3), 24, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def render_contact_sheet(
    verified_items: Sequence[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    out_path: str | Path,
    *,
    rows: int = 3,
    cols: int = 4,
    cell_w: int = 420,
    cell_h: int = 210,
) -> Path:
    """Render a 3x4 triage contact sheet showing Panel A, Panel B, and alignment banner."""
    max_cells = rows * cols
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 18, dtype=np.uint8)
    header_h = 34
    tile_h = cell_h - header_h - 6
    tile_w = (cell_w - 12) // 2

    for idx, (hit, crop_a, crop_b) in enumerate(verified_items[:max_cells]):
        r = idx // cols
        c = idx % cols
        y0 = r * cell_h
        x0 = c * cell_w

        ev = hit.get("evidence_json") or {}
        ver = ev.get("verification") or {}
        tile_a = _fit_tile(crop_a, tile_w, tile_h)
        tile_b = _fit_tile(crop_b, tile_w, tile_h)

        sheet[y0 + header_h : y0 + header_h + tile_h, x0 + 4 : x0 + 4 + tile_w] = tile_a
        sheet[
            y0 + header_h : y0 + header_h + tile_h,
            x0 + 8 + tile_w : x0 + 8 + 2 * tile_w,
        ] = tile_b

        label1 = f"{ev.get('paper_a', '')} vs {ev.get('paper_b', '')} [{ev.get('author_relation', '')}]"
        label2 = (
            f"{hit.get('rule', '')} | {ver.get('transform', '')} | "
            f"zncc={ver.get('hp_zncc', '')} m={ver.get('margin', '')}"
        )
        cv.putText(
            sheet, label1[:56], (x0 + 6, y0 + 13), cv.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv.LINE_AA
        )
        cv.putText(
            sheet, label2[:56], (x0 + 6, y0 + 27), cv.FONT_HERSHEY_SIMPLEX, 0.34, (130, 225, 255), 1, cv.LINE_AA
        )
        cv.rectangle(sheet, (x0 + 1, y0 + 1), (x0 + cell_w - 2, y0 + cell_h - 2), (65, 65, 65), 1)

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(p), sheet)
    return p


def verify_candidates_batch(
    candidates: Sequence[dict[str, Any]],
    *,
    fetcher: LazyFigureFetcher,
    contact_sheet_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Run Stage-2 lazy pixel verification over a batch of FP-gated candidates."""
    hits: list[dict[str, Any]] = []
    sheet_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    for cand in candidates:
        ma = cand.get("meta_a") or {}
        mb = cand.get("meta_b") or {}
        # Deduplicate panel pairs that matched on multiple channels (e.g. rgb + G).
        dedup_key = (
            str(cand.get("paper_a") or ""),
            str(ma.get("figure") or ""),
            str(cand.get("paper_b") or ""),
            str(mb.get("figure") or ""),
        )
        box_key = (
            str(dedup_key),
            str(ma.get("box")),
            str(mb.get("box")),
            str(cand.get("track")),
        )
        if box_key in seen_pairs:
            continue

        crop_a = fetcher.fetch_crop(ma)
        crop_b = fetcher.fetch_crop(mb)
        if crop_a is None or crop_b is None:
            continue

        ver = verify_pair_pixels(
            crop_a,
            crop_b,
            modality_hint=str(ma.get("modality") or mb.get("modality") or "") or None,
            track=str(cand.get("track") or "") or None,
        )
        if ver is None:
            continue

        seen_pairs.add(box_key)
        hit = build_scanner_hit(cand, ver)
        hits.append(hit)
        sheet_items.append((hit, crop_a, crop_b))

    sheet_paths: list[Path] = []
    if contact_sheet_dir is not None and sheet_items:
        cs_dir = Path(contact_sheet_dir)
        cs_dir.mkdir(parents=True, exist_ok=True)
        for sheet_idx in range(0, len(sheet_items), 12):
            chunk = sheet_items[sheet_idx : sheet_idx + 12]
            out_p = cs_dir / f"contact_sheet_{sheet_idx // 12:03d}.png"
            sheet_paths.append(render_contact_sheet(chunk, out_p))
    return hits, sheet_paths


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------


def _cmd_build_index(args: argparse.Namespace) -> int:
    manifest = build_index_from_shards(
        args.shards,
        args.index_dir,
        force_numpy=args.force_numpy,
        connectivity=args.connectivity,
        expansion_add=args.expansion_add,
    )
    print(json.dumps(manifest))
    return 0


def _cmd_query_shards(args: argparse.Namespace) -> int:
    index = CrossPaperIndex(args.index_dir, mmap=not args.no_mmap)
    embedder = (
        VisualEmbedder(model_path=args.sscd_onnx)
        if args.d4_expand
        else None
    )
    raw_cands = query_index_with_shards(
        index,
        args.query_shards,
        top_k=args.top_k,
        min_cos_visual=args.min_cos,
        min_cos_blot=args.min_cos_blot,
        d4_expand=args.d4_expand,
        include_inverted=args.include_inverted,
        embedder=embedder,
        image_root=args.image_root,
    )
    gated = filter_cross_paper_candidates(
        raw_cands,
        max_paper_degree=args.max_paper_degree,
        title_sim_threshold=args.title_sim_dedup,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(gated, indent=2), encoding="utf-8")
    summary = {
        "raw_candidates": len(raw_cands),
        "surviving_candidates": len(gated["candidates"]),
        "hub_clusters": len(gated["hub_clusters"]),
        "rejected_counts": gated["rejected_counts"],
        "out": str(out_p),
    }
    print(json.dumps(summary))
    return 0


def _cmd_verify_candidates(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    cands = payload["candidates"] if isinstance(payload, dict) else payload
    fetcher = LazyFigureFetcher(
        image_root=args.image_root,
        allow_network=args.allow_network,
        cache_dir=args.cache_dir,
    )
    hits, sheets = verify_candidates_batch(
        cands,
        fetcher=fetcher,
        contact_sheet_dir=args.contact_sheet_dir,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for h in hits:
            fh.write(json.dumps(h) + "\n")
    print(
        json.dumps(
            {
                "input_candidates": len(cands),
                "verified_hits": len(hits),
                "contact_sheets": [str(s) for s in sheets],
                "out": str(out_p),
            }
        )
    )
    return 0


def _cmd_run_pipeline(args: argparse.Namespace) -> int:
    work = Path(args.work_dir)
    index_dir = work / "index"
    cands_path = work / "candidates.json"
    verified_path = work / "verified_hits.jsonl"
    sheets_dir = Path(args.contact_sheet_dir) if args.contact_sheet_dir else (work / "contact_sheets")

    manifest = build_index_from_shards(
        args.shards,
        index_dir,
        force_numpy=args.force_numpy,
    )
    index = CrossPaperIndex(index_dir, mmap=True)
    query_src = args.query_shards or args.shards
    embedder = VisualEmbedder(model_path=args.sscd_onnx) if args.d4_expand else None
    raw_cands = query_index_with_shards(
        index,
        query_src,
        top_k=args.top_k,
        min_cos_visual=args.min_cos,
        min_cos_blot=args.min_cos_blot,
        d4_expand=args.d4_expand,
        include_inverted=args.include_inverted,
        embedder=embedder,
        image_root=args.image_root,
    )
    gated = filter_cross_paper_candidates(
        raw_cands,
        max_paper_degree=args.max_paper_degree,
        title_sim_threshold=args.title_sim_dedup,
    )
    cands_path.write_text(json.dumps(gated, indent=2), encoding="utf-8")

    fetcher = LazyFigureFetcher(
        image_root=args.image_root,
        allow_network=args.allow_network,
        cache_dir=work / "figure_cache",
    )
    hits, sheets = verify_candidates_batch(
        gated["candidates"],
        fetcher=fetcher,
        contact_sheet_dir=sheets_dir,
    )
    with verified_path.open("w", encoding="utf-8") as fh:
        for h in hits:
            fh.write(json.dumps(h) + "\n")

    print(
        json.dumps(
            {
                "manifest": manifest,
                "raw_candidates": len(raw_cands),
                "surviving_candidates": len(gated["candidates"]),
                "hub_clusters": len(gated["hub_clusters"]),
                "verified_hits": len(hits),
                "contact_sheets": [str(s) for s in sheets],
                "verified_path": str(verified_path),
            }
        )
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-2 Cross-Paper Visual Indexer, D4 Query Engine & Pixel Verifier"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-index", help="Build USearch HNSW i8 indices from Parquet shards")
    p_build.add_argument("--shards", required=True, help="Local path or gs:// prefix of Parquet shards")
    p_build.add_argument("--index-dir", required=True, help="Output directory for index files")
    p_build.add_argument("--connectivity", type=int, default=16)
    p_build.add_argument("--expansion-add", type=int, default=128)
    p_build.add_argument("--force-numpy", action="store_true", help="Use exact numpy cosine backend")
    p_build.set_defaults(func=_cmd_build_index)

    p_query = sub.add_parser("query-shards", help="Query Parquet shards against a built index + FP gate")
    p_query.add_argument("--index-dir", required=True)
    p_query.add_argument("--query-shards", required=True)
    p_query.add_argument("--out", required=True, help="Output JSON path for filtered candidates")
    p_query.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_query.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS_VISUAL)
    p_query.add_argument("--min-cos-blot", type=float, default=DEFAULT_MIN_COS_BLOT)
    p_query.add_argument("--max-paper-degree", type=int, default=DEFAULT_MAX_PAPER_DEGREE)
    p_query.add_argument("--title-sim-dedup", type=float, default=DEFAULT_TITLE_SIM_DEDUP)
    p_query.add_argument("--d4-expand", action="store_true", help="Expand query crops across 8x D4 views")
    p_query.add_argument("--include-inverted", action="store_true", help="Also query polarity-inverted views")
    p_query.add_argument("--image-root", default=None, help="Root DIR/paper_id/figure for D4 crop loading")
    p_query.add_argument("--sscd-onnx", default=None, help="Path to sscd_disc_mixup_int8.onnx")
    p_query.add_argument("--no-mmap", action="store_true")
    p_query.set_defaults(func=_cmd_query_shards)

    p_ver = sub.add_parser("verify-candidates", help="Lazily fetch crops and run Stage-2 pixel verification")
    p_ver.add_argument("--candidates", required=True, help="Input JSON from query-shards")
    p_ver.add_argument("--out", required=True, help="Output JSONL of verified scanner_hits")
    p_ver.add_argument("--image-root", default=None)
    p_ver.add_argument("--contact-sheet-dir", default=None)
    p_ver.add_argument("--cache-dir", default=None)
    p_ver.add_argument("--allow-network", action="store_true", help="Allow lazy PMC OA S3 figure downloads")
    p_ver.set_defaults(func=_cmd_verify_candidates)

    p_pipe = sub.add_parser("run-pipeline", help="Run full build -> query -> FP gate -> verify pipeline")
    p_pipe.add_argument("--shards", required=True)
    p_pipe.add_argument("--query-shards", default=None, help="Optional separate query shards (defaults to --shards)")
    p_pipe.add_argument("--work-dir", required=True)
    p_pipe.add_argument("--image-root", default=None)
    p_pipe.add_argument("--contact-sheet-dir", default=None)
    p_pipe.add_argument("--sscd-onnx", default=None)
    p_pipe.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_pipe.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS_VISUAL)
    p_pipe.add_argument("--min-cos-blot", type=float, default=DEFAULT_MIN_COS_BLOT)
    p_pipe.add_argument("--max-paper-degree", type=int, default=DEFAULT_MAX_PAPER_DEGREE)
    p_pipe.add_argument("--title-sim-dedup", type=float, default=DEFAULT_TITLE_SIM_DEDUP)
    p_pipe.add_argument("--d4-expand", action="store_true")
    p_pipe.add_argument("--include-inverted", action="store_true")
    p_pipe.add_argument("--allow-network", action="store_true")
    p_pipe.add_argument("--force-numpy", action="store_true")
    p_pipe.set_defaults(func=_cmd_run_pipeline)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    cv.setNumThreads(1)
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
